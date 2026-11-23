"""Check an open Russian transcript against two new acoustic readings of the same audio."""
import numpy as np

import ru_letter_beam as beam
import ru_neural_lm
import ru_open_decoder
import ru_phone_beam
import ru_subwords
import ru_word_acoustic
from ru_stable_question import _speed


def _reading(features, model, vocabulary, lm):
    letters, phones, pieces = ru_subwords.scores(features, model)
    searches = (
        beam.decode(letters, lm, width=58, lm_weight=.65, word_bonus=1.65)[:9],
        ru_phone_beam.decode(phones, ru_open_decoder._pronunciations(lm), width=34)[:7],
        ru_subwords.decode(pieces, lm, vocabulary, width=36)[:7],
    )
    leaders = tuple(view[0][0] if view else "" for view in searches)
    choices = list(dict.fromkeys(text for view in searches for text, _ in view))
    if not choices:
        return "", leaders
    spelling = [[beam.SYMBOLS[c] for c in text] for text in choices]
    sounds = [[p for word in text.split() for p in ru_word_acoustic.phones(word)] for text in choices]
    tokens = [vocabulary.encode(text) for text in choices]
    costs = np.stack([beam._path_costs(frames, labels, sum_paths=True) for frames, labels in
                      ((letters, spelling), (phones, sounds), (pieces, tokens))])
    prior = np.array([.45 * lm.prior(text) + 2.15 * len(text.split()) for text in choices])
    prior += .5 * ru_neural_lm.model().scores(choices)
    scores = prior - np.array([.60, .25, .15]) @ costs
    best = int(np.argmax(scores))
    return (choices[best] if np.isfinite(scores[best]) else ""), leaders


def supports(text, features, model, vocabulary, lm):
    """Require the whole original sentence at both rates and from each sound alphabet."""
    if len(features) < 3 or not text or any(word not in lm.indices for word in text.split()):
        return False
    supported = [False] * 3
    for rate in (.90, 1.11):
        winner, leaders = _reading(_speed(features, rate), model, vocabulary, lm)
        if winner != text:
            return False
        supported = [previous or leader == text for previous, leader in zip(supported, leaders)]
    return all(supported)
