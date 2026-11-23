"""Combine aligned word hypotheses from Sam's acoustic readers."""

from collections import Counter
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=65536)
def _similarity(a, b):
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    left = set(zip("^" + a, a + "$"))
    right = set(zip("^" + b, b + "$"))
    return 2.0 * len(left & right) / (len(left) + len(right))


def align(anchor, sequence):
    """Map a word sequence to anchor words and the gaps surrounding them."""
    n, m = len(anchor), len(sequence)
    cost = np.empty((n + 1, m + 1))
    cost[:, 0] = np.arange(n + 1)
    cost[0] = np.arange(m + 1)
    back = np.zeros((n + 1, m + 1), np.int8)
    for i, ref in enumerate(anchor, 1):
        for j, word in enumerate(sequence, 1):
            moves = (
                cost[i - 1, j - 1] + 1.0 - _similarity(ref, word),
                cost[i, j - 1] + 1.0,
                cost[i - 1, j] + 1.0,
            )
            move = min(range(3), key=moves.__getitem__)
            cost[i, j], back[i, j] = moves[move], move
    words = [""] * n
    gaps = [[] for _ in range(n + 1)]
    i, j = n, m
    while i or j:
        if i and j and back[i, j] == 0:
            words[i - 1] = sequence[j - 1]
            i, j = i - 1, j - 1
        elif j and (not i or back[i, j] == 1):
            gaps[i].append(sequence[j - 1])
            j -= 1
        else:
            i -= 1
    return words, [g[::-1] for g in gaps]


def columns(sources, reference=None):
    anchor = sources[0].split()
    alignments = [align(anchor, s.split()) for s in sources]
    truth = align(anchor, reference.split()) if reference is not None else None
    for index in range(len(anchor) + 1):
        gaps = [g[index] for _, g in alignments]
        for j in range(max(map(len, gaps))):
            words = [g[j] if j < len(g) else "" for g in gaps]
            actual = truth[1][index] if truth else []
            yield words, actual[j] if j < len(actual) else ""
        if index < len(anchor):
            yield [w[index] for w, _ in alignments], truth[0][index] if truth else ""


def sources(readout, rank, winner):
    texts = readout["paths"]
    scores = np.asarray(readout["x"]) @ rank
    indices = np.argsort(np.nan_to_num(scores, nan=-1e8))[::-1]
    best = [texts[i] for i in indices[:5]]
    best += [best[0]] * (5 - len(best))
    return [texts[winner], *readout["opts"], *readout["greedy"], *best]


def features(words):
    votes = Counter(words)
    values = list(votes)
    data = []
    for w in values:
        hard = np.asarray([w == v for v in words], dtype=float)
        soft = [_similarity(w, v) for v in words]
        blank = not w
        data.append(
            [
                *hard,
                *soft,
                float(blank),
                np.log1p(len(w)),
                np.log1p(votes[w]),
                hard[1:9].sum() ** 0.5,
                hard[1:4].sum() ** 0.5,
                float(len(w) <= 2),
                np.mean(soft),
                float(blank) * hard.sum(),
                float(bool(w) and w == words[0]),
            ]
        )
    return values, np.asarray(data)


def combine(sources, weights):
    chosen = []
    for column, _ in columns(sources):
        labels, x = features(column)
        w = labels[int(np.argmax(x @ weights))]
        if w:
            chosen.append(w)
    return " ".join(chosen)
