"""Combine from-scratch Russian letter, sound and word-piece searches for one microphone turn."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_letter_beam as beam
import ru_letters
import ru_neural_lm
import ru_neural_search
import ru_open_decoder as decoder
import ru_rate_verification
import ru_subwords
import ru_word_acoustic
import ru_word_confidence


ROOT = Path(__file__).resolve().parent
ACOUSTIC_WEIGHTS = np.array([.41, .10, .17, .16, .05, .11])


@lru_cache(maxsize=1)
def models():
    path = ROOT / "models" / "ru_letters_dialogue.npz"
    return ru_letters.load(path), ru_subwords.load(path)


@lru_cache(maxsize=1)
def extended_lexicon():
    return decoder.ContextLexicon(ROOT / "models" / "ru_extended_lm.npz")


@dataclass
class Evidence:
    match: decoder.Search
    leaders: tuple
    probability: float
    min_word_probability: float
    polarity_margin: float = float("inf")
    previous_supported: bool = False
    rate_supported: bool = False


def _priors(choices, lm, wide):
    network = ru_neural_lm.model()
    size = np.array([len(text.split()) for text in choices])
    counts = []
    rare_costs = []
    rare_mass = wide.counts[lm.boundary:wide.boundary].sum()
    for text in choices:
        old = lm.prior(text)
        counts.append(old if np.isfinite(old) else wide.prior(text))
        # A neural unknown symbol covers all extra word forms. Share some of
        # its probability according to the observed frequency of the spelling.
        rare = [w for w in text.split() if w not in lm.indices]
        share = sum(np.log(wide.counts[wide.indices[w]] / rare_mass) for w in rare)
        rare_costs.append(share)
    return .45 * np.asarray(counts) + .5 * network.scores(choices) + 2.15 * size + .12 * np.asarray(rare_costs)


def _acoustic_costs(letters, other, phones, previous, previous_phones, pieces, vocabulary, options):
    spelling = [[beam.SYMBOLS[c] for c in text] for text in options]
    sounds = [[i for w in text.split() for i in ru_word_acoustic.phones(w)] for text in options]
    tokens = [vocabulary.encode(text) for text in options]
    return np.stack([beam._path_costs(frames, words, sum_paths=True) for frames, words in
                     ((letters, spelling), (other, spelling), (phones, sounds), (previous, spelling),
                      (previous_phones, sounds), (pieces, tokens))])


def _polarity_alternatives(text):
    words = tuple(text.split())
    alternatives = set()
    for i, word in enumerate(words):
        before, after = words[:i], words[i + 1:]
        if word == "не":
            alternatives.add(before + after)
            alternatives.add(before + ("мне",) + after)
        else:
            alternatives.add(before + ("не", word) + after)
            if word in {"на", "мне", "ни", "и", "ли"}:
                alternatives.add(before + ("не",) + after)
    return sorted(" ".join(words) for words in alternatives if words)


def _polarity_margin(text, frame_views, vocabulary, lm, wide):
    alternatives = [text, *_polarity_alternatives(text)]
    if len(alternatives) == 1:
        return np.inf
    priors = _priors(alternatives, lm, wide)
    # A language-plausible competing positive/negative reading needs its own
    # acoustic check even when omitted from the normal N-best search.
    active = np.flatnonzero(priors[0] - priors[1:] < np.log(10.)) + 1
    if not len(active):
        return np.inf
    choices = [text, *(alternatives[i] for i in active)]
    costs = _acoustic_costs(*frame_views, vocabulary, choices)
    differences = costs[:, 1:] - costs[:, :1]
    weight = np.array([.29, .18, .18, .12, .08, .15])
    return float(np.min(weight @ differences))


def _retained(older, other, older_phones, views, old, earlier_text, lm, shared):
    # Challenge a possible previous first-pass decision with the old phonetic
    # search as well. Recognition from either version alone is insufficient.
    old_phones = decoder.ru_phone_beam.decode(older_phones, decoder._pronunciations(lm))[:9]
    if not old_phones or old_phones[0][0] != shared:
        return False
    paths = list(dict.fromkeys(t for view in (old, views[1], old_phones) for t, _ in view))
    if earlier_text and earlier_text not in paths and np.isfinite(lm.prior(earlier_text)):
        paths.append(earlier_text)
    fit = decoder.compare(older, other, None, paths, lm, older_phones)
    if fit is None or fit.text != shared:
        return False
    decision = decoder.decide(fit, corroborated=shared == earlier_text, leaders=(shared,) * 3)
    return bool(decision and decision["firstPass"])


def search(features, previous, previous_phones, earlier_text="", *, acoustic=None, wide=None, check_rates=True):
    model, vocabulary = models() if acoustic is None else acoustic
    lm = decoder.lexicon()
    wide = extended_lexicon() if wide is None else wide
    letters, phones, pieces = ru_subwords.scores(features, model)
    other = ru_letters.log_probabilities(features, beam._weights())
    views = decoder.acoustic_views(letters, other, lm, phones)
    old = beam.decode(previous, lm, width=44, lm_weight=.65, word_bonus=1.65)[:8]
    units = ru_subwords.decode(pieces, lm, vocabulary)[:10]
    backwards = ru_neural_search.paths(letters)
    expanded = beam.decode(letters, wide, width=65, lm_weight=.65, word_bonus=1.65)[:15]
    streams = [[text for text, _ in view] for view in (*views, old, units)]
    streams.extend((backwards, [text for text, _ in expanded]))
    choices = list(dict.fromkeys(text for stream in streams for text in stream))
    if earlier_text and earlier_text not in choices and np.isfinite(wide.prior(earlier_text)):
        choices.append(earlier_text)
    if not choices:
        return None
    prior = _priors(choices, lm, wide)
    costs = _acoustic_costs(letters, other, phones, previous, previous_phones, pieces, vocabulary, choices)
    scores = prior - ACOUSTIC_WEIGHTS @ costs
    leaders = tuple(stream[0] if stream else "" for stream in streams)
    # Six searches include three acoustic encoders, a separate sound alphabet,
    # and both directions of word context. Cap their vote so jointly preferred
    # acoustic/lexical evidence can still select a near alternative.
    suggested = leaders[0]
    if suggested and leaders.count(suggested) >= 6 and suggested == leaders[1] == leaders[2] == leaders[3]:
        scores[choices.index(suggested)] += np.log(10.)
    shared = leaders[1]
    retained = None
    if shared and shared == leaders[2] == leaders[3]:
        idx = choices.index(shared)
        # A large disagreement in either the full score or the acoustics
        # deserves confirmation even if older recognizers are unanimous.
        acoustic_score = -ACOUSTIC_WEIGHTS @ costs
        winner = int(np.argmax(scores))
        if (scores[winner] - scores[idx] < np.log(1000.)
                and acoustic_score[winner] - acoustic_score[idx] < np.log(10.)
                and _retained(previous, other, previous_phones, views, old, earlier_text, lm, shared)):
            retained = shared
    match = decoder.compare(letters, other, None, choices, lm, phones, score=scores,
                            prior=prior, costs=costs[:2], preferred=retained)
    if match is None:
        return None
    words = match.text.split()
    supported_lexicon = lm if all(w in lm.indices for w in words) else wide
    word_evidence = ru_word_confidence.features(letters, other, phones, match.text, views, supported_lexicon)
    if word_evidence is None:
        return None
    verifier = ru_word_confidence.model()
    probabilities = ru_word_confidence.word_probabilities(word_evidence, verifier)
    likelihood = ru_word_confidence.probability(word_evidence, match, leaders[:3], verifier)
    result = Evidence(match, leaders, float(likelihood), float(probabilities.min()),
                      previous_supported=retained == match.text)
    preliminary = decide(result, earlier_text)
    already_clear = bool(preliminary and preliminary.get("firstPass"))
    if check_rates and not already_clear:
        result.rate_supported = ru_rate_verification.supports(match.text, features, model, vocabulary, lm)
    if already_clear or result.rate_supported:
        views = letters, other, phones, previous, previous_phones, pieces
        result.polarity_margin = _polarity_margin(match.text, views, vocabulary, lm, wide)
    return result


def decide(evidence, earlier_text):
    if evidence is None:
        return None
    best, leaders = evidence.match, evidence.leaders
    result = decoder.decide(best, best.text == earlier_text, leaders[:3])
    size = len(best.text.replace(" ", ""))
    agree = tuple(text == best.text for text in leaders)
    strong = evidence.probability >= .75 and size >= 7
    strong |= all(agree) and evidence.probability >= .30
    strong |= (size >= 7 and sum(agree) >= 6 and agree[4] and agree[5]
               and evidence.probability >= .45 and evidence.min_word_probability >= .35)
    strong |= evidence.previous_supported
    reliable_local_words = evidence.min_word_probability >= .18 or sum(agree) >= 3
    if not reliable_local_words:
        strong = False
    # One weakly heard word can reverse the speaker's meaning despite a large
    # global language score. A clear rival from another modality calls for a readback.
    if result and result["firstPass"] and (evidence.probability < .20 or not reliable_local_words):
        result.update(firstPass=False, confirm=True, confidence=.85)
    if evidence.polarity_margin < ru_word_confidence.model()["polarity_threshold"]:
        return {"text": decoder.display(best.text), "source": "ru-dialogue-acoustic", "confidence": .85,
                "firstPass": False, "confirm": True}
    if strong or evidence.rate_supported:
        return {"text": decoder.display(best.text), "source": "ru-dialogue-acoustic", "confidence": .96,
                "firstPass": True, "verifiedWords": True, "confirm": False}
    if result:
        return result
    if evidence.probability >= .25 and best.letter_error < .47 and best.phone_error < .48:
        return {"text": decoder.display(best.text), "source": "ru-dialogue-acoustic", "confidence": .85,
                "firstPass": False, "confirm": True}
    return None
