"""Estimate which words and word boundaries have support in continuous Russian speech."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_ctc
import ru_letter_beam as beam
import ru_letters
import ru_word_acoustic as acoustic


def matching_words(hypothesis, reference):
    """Mark exact aligned words. An omitted reference word also invalidates its adjacent boundary."""
    a, b = hypothesis, reference
    cost = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int16)
    cost[:, 0] = np.arange(len(a) + 1)
    cost[0] = np.arange(len(b) + 1)
    for i, left in enumerate(a, 1):
        for j, right in enumerate(b, 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (left != right),
                             cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    i, j = len(a), len(b)
    result = np.zeros(len(a), dtype=bool)
    missed = []
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            result[i - 1] = a[i - 1] == b[j - 1]
            i -= 1
            j -= 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
        else:
            missed.append(max(0, min(len(a) - 1, i)))
            j -= 1
    if len(a):
        result[missed] = False
    return result


def _segments(frames, text):
    aligned = beam.aligned_states(frames, text)
    if aligned is None:
        return None
    labels, chain, nodes = aligned
    cuts = [0, *(int(np.median(np.flatnonzero(nodes == 2 * i + 1)))
                 for i in np.flatnonzero(labels == 1)), len(frames)]
    local_loss = frames.max(axis=1) - frames[np.arange(len(frames)), chain[nodes]]
    letters = np.flatnonzero(labels != 1)
    peaks = [frames[nodes == 2 * i + 1, labels[i]].max() for i in letters]
    offset = 0
    result = []
    for word, start, end in zip(text.split(), cuts, cuts[1:]):
        part = frames[start:end]
        peak = peaks[offset:offset + len(word)]
        offset += len(word)
        spelling = ru_letters.greedy(part).replace(" ", "")
        distance = ru_ctc.edit_distance(word, spelling) / len(word)
        result.append([float(local_loss[start:end].sum()) / len(word), distance,
                       float(np.mean(peak)), min(peak), start, end])
    return result


def features(primary, other, phones, text, views, lm):
    words = text.split()
    all_fits = [_segments(s, text) for s in (primary, other)]
    if not words or any(fit is None for fit in all_fits):
        return None
    # Each vote describes the same word and handles missing pronouns,
    # prepositions and fillers at either end of an utterance.
    votes = []
    for view in views:
        limited = view[:7]
        if not limited:
            votes.extend([np.zeros(len(words)), np.zeros(len(words))])
            continue
        alternatives = np.stack([matching_words(words, t.split()) for t, _ in limited])
        relative = np.array([value for _, value in limited]) - limited[0][1]
        weights = np.exp(np.clip(relative * .6, -40., 0.))
        votes.extend([alternatives[0], weights @ alternatives / weights.sum()])
    values = []
    context = lm.start_context
    for i, word in enumerate(words):
        number = lm.indices.get(word)
        if number is None:
            return None
        first, second = (head[i] for head in all_fits)
        start, end = first[-2:]
        span = phones[start:end]
        sound = acoustic.phones(word)
        if not len(span) or not sound:
            return None
        path = span.argmax(axis=1)
        free = path[(path != 0) & np.r_[True, path[1:] != path[:-1]]]
        phone_distance = ru_ctc.edit_distance(list(sound), list(free)) / len(sound)
        phone_cost = beam._path_costs(span, [sound], sum_paths=True)[0] / len(sound)
        prior = lm.conditional(context, number)
        context = lm.advance(context, number)
        values.append([*first[:4], *second[:4], phone_distance, min(10., phone_cost),
                       *[float(v[i]) for v in votes], min(len(word), 16), min(len(words), 15),
                       int(i == 0), int(i == len(words) - 1), prior, np.log(lm.prob[number]),
                       abs(start - second[-2]) / len(word), abs(end - second[-1]) / len(word)])
    return np.clip(np.array(values, dtype=np.float32), -35., 35.)


def word_probabilities(matrix, weights):
    values = np.clip((matrix - weights["word_mean"]) / weights["word_scale"], -5., 5.)
    logit = values @ weights["word_coef"] + weights["word_bias"]
    return 1. / (1. + np.exp(-np.clip(logit, -25., 25.)))


def word_summary(probabilities):
    p = np.sort(np.clip(probabilities, .001, .999))
    return (np.log(p).sum(), p[0], p[min(1, len(p) - 1)], p.mean(), np.mean(p >= .8), min(len(p), 15.))


def utterance_evidence(probabilities, hypothesis, leaders):
    return np.asarray([
        *word_summary(probabilities), min(hypothesis.gap, 15.), np.clip(hypothesis.acoustic_gap, -15., 15.),
        float(hypothesis.best_on_both), hypothesis.letter_error, hypothesis.other_error,
        hypothesis.worst_word, hypothesis.other_worst, hypothesis.cost, hypothesis.other_cost,
        hypothesis.mean_peak, hypothesis.phone_error, hypothesis.min_peak,
        *(float(text == hypothesis.text) for text in leaders[:3]),
    ], dtype=np.float32)


def probability(word_features, hypothesis, leaders, weights):
    p = word_probabilities(word_features, weights)
    features = utterance_evidence(p, hypothesis, leaders)
    values = np.clip((features - weights["utt_mean"]) / weights["utt_scale"], -5., 5.)
    logit = float(values @ weights["utt_coef"] + weights["utt_bias"])
    return 1. / (1. + np.exp(-np.clip(logit, -25., 25.)))


@lru_cache(maxsize=1)
def model():
    path = Path(__file__).resolve().parent / "models" / "ru_word_confidence.npz"
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file}
