"""Recognize a question when its complete meaning survives small changes in speaking rate."""
from functools import lru_cache

import numpy as np

import ru_ctc
import ru_letter_beam as beam
import ru_letters
import ru_lesson_consensus as lesson
import ru_open_decoder
import ru_question_language as grammar


def _speed(features, rate):
    positions = np.arange(0, len(features) - 1, rate)
    index = positions.astype(int)
    blend = (positions - index).astype("f")[:, None]
    return features[index] * (1 - blend) + features[index + 1] * blend


def _path(frames, graph):
    return tuple(ru_ctc.best_path(frames, graph)[0])


@lru_cache(maxsize=512)
def _rivals(path):
    # Compare complete transcripts, including readings which the lesson grammar
    # would never generate. This protects negation, quantities and missing words.
    core = lesson.content(path)
    start = len(path) - len(core)
    options = {candidate for candidate, _ in lesson._alternatives(path)}
    options.update(path + (word,) for word in grammar.vocabulary() if len(word) >= 3 or word == "не")
    if start:
        options.update((word,) + core for word in grammar.vocabulary() if word not in lesson._OPENERS)
    options.discard(path)
    return [path, *sorted(option for option in options if option and lesson.content(option) != core)]


def _margin(letters, phones, path):
    choices = _rivals(path)
    spellings = [lesson._spelling(words) for words in choices]
    pronunciations = [lesson._pronunciation(words) for words in choices]
    a = beam._path_costs(letters, spellings, sum_paths=True)
    b = beam._path_costs(phones, pronunciations, sum_paths=True)
    if len(a) < 2 or not np.isfinite(a[0] + b[0]):
        return -np.inf
    return float(np.min(.5 * ((a[1:] - a[0]) + (b[1:] - b[0]))))


def _alternative_word_wins(letters, phones, words, other_letters):
    """Challenge every predicted word with local open-vocabulary acoustic readings."""
    spelling = lesson._text(words)
    state = beam.aligned_states(letters, spelling)
    if state is None:
        return True
    labels, _, nodes = state
    boundaries = [0, *(int(np.median(np.flatnonzero(nodes == 2 * i + 1)))
                       for i in np.flatnonzero(labels == beam.SYMBOLS[" "])), len(letters)]
    # An orthographic hyphen becomes two spoken tokens in the letter head.
    tokens = tuple(spelling.split())
    prefix_tokens = len(tokens) - len(lesson._text(lesson.content(words)).split())
    onset = boundaries[prefix_tokens]
    if (not lesson.polarity_supported(lesson.content(words), phones[onset:])
            or lesson.prefix_has_content(other_letters, letters, phones, onset)):
        return True
    substitutions = set()
    vocab = tuple(ru_letters.normalize_text(w) for w in grammar.vocabulary())
    for i in range(prefix_tokens, len(tokens)):
        start, end = boundaries[i:i + 2]
        if end <= start:
            return True
        window = letters[start:end]
        phone_window = phones[start:end]
        choices = set(vocab)
        for text, _ in beam.decode(window, beam._lexicon(), width=26, lm_weight=.15)[:5]:
            choices.add(text)
        choices.discard(tokens[i])
        choices = sorted(choices)
        spellings = [lesson._spelling(w.split()) for w in choices]
        sounds = [lesson._pronunciation(w.split()) for w in choices]
        a = beam._path_costs(window, spellings, sum_paths=True)
        b = beam._path_costs(phone_window, sounds, sum_paths=True)
        for index in np.argsort(a + b)[:5]:
            substitutions.add(tokens[:i] + tuple(choices[index].split()) + tokens[i + 1:])
        # A short word can change meaning in the very same slot.
        for short in ("не", "у", "в", "на", "бы", "же", "мне", "я", "мы"):
            substitutions.add(tokens[:i] + (short,) + tokens[i:])
    substitutions.discard(tokens)
    options = [tokens, *sorted(substitutions)]
    spelling = [lesson._spelling(p) for p in options]
    sounds = [lesson._pronunciation(p) for p in options]
    a = beam._path_costs(letters, spelling, sum_paths=True)
    b = beam._path_costs(phones, sounds, sum_paths=True)
    # Syllable reductions and near-homophones can favor different spellings
    # in different encoders. Require corroboration before discarding the turn.
    advantage = np.minimum(a[0] - a[1:], b[0] - b[1:])
    # Use the prior learned from ordinary Russian text to distinguish a contextually
    # plausible alternative from orphaned syllables. A rare name is still allowed
    # to challenge the result when its acoustic evidence is strong.
    lm = ru_open_decoder.lexicon()
    prior = lm.prior(" ".join(tokens[prefix_tokens:]))
    for i, candidate in enumerate(options[1:]):
        other_prior = lm.prior(" ".join(candidate[prefix_tokens:]))
        if np.isfinite(other_prior) and np.isfinite(prior):
            advantage[i] -= np.clip(.7 * (prior - other_prior), 0., 8.)
    remaining = np.flatnonzero(advantage > np.log(10.))
    if not len(remaining):
        return False
    for frames in other_letters:
        narrowed = [spelling[0], *(spelling[i + 1] for i in remaining)]
        values = beam._path_costs(frames, narrowed, sum_paths=True)
        remaining = remaining[values[0] - values[1:] > np.log(3.)]
        if not len(remaining):
            return False
    return True


def _central_agreement(paths):
    common = lesson.content(paths[0])
    if (len(common) < 3 or sum(len(word) >= 3 for word in common) < 2
            or sum(map(len, common)) < 10 or any(lesson.content(path) != common for path in paths[1:])):
        return ()
    return common


def propose(observed, letters, phones, model):
    if observed is None or not 12 <= len(letters) <= 500:
        return None
    graph, phone_graph = beam._lesson_graph(), ru_ctc._graph()
    words = _path(letters, graph)
    phone_words = _path(phones, phone_graph)
    core = _central_agreement([words, phone_words])
    if not core:
        return None
    data = observed[::2]
    paths = [words, phone_words]
    other_letters = []
    for weights in (beam._weights(), beam._verification_weights()):
        other = ru_letters.log_probabilities(data, weights)
        other_letters.append(other)
        paths.append(_path(other, graph))
        if lesson.content(paths[-1]) != core:
            return None
    if _margin(letters, phones, words) < 4.6:
        return None
    # Both time perturbations come from the same microphone turn. No replay,
    # enrolment or second user attempt is needed.
    for rate in (.9, 1.1):
        a, b = ru_letters.both_scores(_speed(data, rate), model)
        alt, alt_phone = _path(a, graph), _path(b, phone_graph)
        if lesson.content(alt) != core or lesson.content(alt_phone) != core or _margin(a, b, alt) < 2.3:
            return None
        paths.extend((alt, alt_phone))
    if _alternative_word_wins(letters, phones, words, other_letters):
        return None
    transcript = words if all(path == words for path in paths) else core
    return {"text": grammar.display(transcript), "source": "ru-stable-question",
            "confidence": .96, "confirm": False, "firstPass": True}
