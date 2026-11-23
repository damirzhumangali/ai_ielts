"""Use a second acoustic encoder to verify a disputed Russian voice-chat turn."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_dialogue_search as dialogue
import ru_letter_beam as beam
import ru_letters
import ru_open_decoder as decoder
import ru_subwords
import ru_word_confidence


SECONDARY = Path(__file__).resolve().parent / "models" / "ru_letters_expert.npz"


@lru_cache(maxsize=1)
def model(path):
    return ru_letters.load(path), ru_subwords.load(path)


@lru_cache(maxsize=4096)
def _neighbors(word, wide):
    alphabet = ru_letters.ALPHABET[2:]
    variants = {word[:i] + word[i + 1:] for i in range(len(word))}
    for i in range(len(word) + 1):
        for letter in alphabet:
            variants.add(word[:i] + letter + word[i:])
            if i < len(word):
                variants.add(word[:i] + letter + word[i + 1:])
    variants.discard(word)
    return tuple(w for w in variants if w in wide.indices)


@lru_cache(maxsize=1)
def _frequent_short_words(lm):
    frequent = np.argsort(-lm.counts[:lm.boundary])
    return tuple(w for i in frequent if len(w := lm.words[i]) <= 3)[:48]


def _alternatives(text, wide, short_words):
    words = tuple(text.split())
    alternatives = set()
    for i, word in enumerate(words):
        left, right = words[:i], words[i + 1:]
        alternatives.update(left + (w,) + right for w in _neighbors(word, wide))
        if len(words) > 1:
            alternatives.add(left + right)
    for i in range(len(words) + 1):
        alternatives.update(words[:i] + (w,) + words[i:] for w in short_words)
    return [text, *sorted(" ".join(s) for s in alternatives if s != words)]


def _unchallenged(text, features, previous, previous_phones, acoustic):
    weights, vocabulary = acoustic if acoustic is not None else dialogue.models()
    lm, wide = decoder.lexicon(), dialogue.extended_lexicon()
    letters, phones, pieces = ru_subwords.scores(features, weights)
    other = ru_letters.log_probabilities(features, beam._weights())
    frames = letters, other, phones, previous, previous_phones, pieces
    polarity_margin = dialogue._polarity_margin(text, frames, vocabulary, lm, wide)
    if polarity_margin < ru_word_confidence.model()["polarity_threshold"]:
        return False
    options = _alternatives(text, wide, _frequent_short_words(lm))
    prior = dialogue._priors(options, lm, wide)
    # As in the polarity test, challenge the transcript with contextually
    # plausible rivals. Here the audio itself must prefer the exact wording.
    choices = [options[0], *(options[i + 1] for i in np.flatnonzero(prior[1:] > prior[0] - np.log(10.)))]
    if len(choices) == 1:
        return True
    costs = dialogue.ACOUSTIC_WEIGHTS @ dialogue._acoustic_costs(*frames, vocabulary, choices)
    return bool(np.isfinite(costs[0]) and costs[0] < costs[1:].min())


def refine(evidence, earlier_text, features, previous, previous_phones, *, secondary=SECONDARY, primary=None):
    original = dialogue.decide(evidence, earlier_text)
    if not original or not original.get("confirm") or original.get("firstPass"):
        return original
    text = evidence.match.text
    if evidence.leaders[5] != text or not secondary.is_file():
        return original
    another = dialogue.search(features, previous, previous_phones, earlier_text, acoustic=model(secondary))
    verified = dialogue.decide(another, earlier_text)
    if (not verified or not verified.get("firstPass") or another.match.text != text
            or another.leaders[5] != text):
        return original
    if _unchallenged(text, features, previous, previous_phones, primary):
        return {**verified, "verifiedWords": True}
    return original


def readback(evidence, earlier_text, features, previous, previous_phones):
    """Offer a second hearing only when the first model would ask the speaker to repeat."""
    if not SECONDARY.is_file():
        return None
    another = dialogue.search(features, previous, previous_phones, earlier_text, acoustic=model(SECONDARY))
    verified = dialogue.decide(another, earlier_text)
    if not verified or not verified.get("firstPass"):
        return None
    text = another.match.text
    if evidence is not None and evidence.match.text != text and another.leaders.count(text) < 6:
        return None
    return {"text": verified["text"], "source": "ru-second-reading", "firstPass": False,
            "confirm": True, "confidence": .85}
