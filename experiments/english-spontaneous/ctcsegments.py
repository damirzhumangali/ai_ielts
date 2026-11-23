"""Experimental segmental ASR: variable word boundaries and independent complete-word acoustics."""

from pathlib import Path
from functools import lru_cache
from itertools import groupby
import json, math, numpy as np
import english_word_segments as seg, english_spelling as sp, english_phone_ctc as pc, english_spoken_readback as sr

P = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def vocab():
    net = seg.model()
    indices = {w: i for i, w in enumerate(pc.lexicon(P / "grammar.gz").words)}
    return [indices.get(w, -1) for w in net["words"]]


@lru_cache(maxsize=1)
def phlist():
    return [pc.pronunciation_ids(w) for w in seg.model()["words"]]


def constrained_penalties(frames, spans, labels):
    # Difference from the best unconstrained framewise score; permit an explicit
    # word edge to coincide with the silence at the end of a proposed segment.
    frames = frames.copy()
    frames[:, 0] = np.maximum(frames[:, 0], frames[:, 1])
    frames -= frames.max(axis=1, keepdims=True)
    output = []
    for start in range(0, len(spans), 450):
        pairs = np.asarray(spans[start : start + 450])
        units = labels[start : start + 450]
        count = len(units)
        lengths = np.array([len(u) for u in units])
        width = 2 * lengths.max() + 1
        target = np.zeros((count, width), dtype=int)
        for k, u in enumerate(units):
            target[k, 1 : 2 * len(u) : 2] = u
        skip = np.zeros((count, width), bool)
        skip[:, 2:] = (target[:, 2:] != target[:, :-2]) & (target[:, 2:] != 0)
        state = np.full((count, width), -1e5, dtype="f")
        state[:, 0] = 0
        rr = np.arange(count)
        for t in range((pairs[:, 1] - pairs[:, 0]).max()):
            loc = np.minimum(pairs[:, 0] + t, pairs[:, 1] - 1)
            nexts = state.copy()
            nexts[:, 1:] = np.maximum(nexts[:, 1:], state[:, :-1])
            nexts[:, 2:] = np.maximum(
                nexts[:, 2:], np.where(skip[:, 2:], state[:, :-2], -1e5)
            )
            nexts += frames[loc[:, None], target]
            state = np.where((pairs[:, 0] + t < pairs[:, 1])[:, None], nexts, state)
        last = 2 * lengths
        scores = -np.maximum(state[rr, last], state[rr, (last - 1).clip(0)])
        output.extend(np.minimum(scores, 45.0).tolist())
    return output


def prep(obs):
    n = len(obs)
    net = seg.model()
    ph = sp.log_probabilities(obs, sr.models()[0])
    le = sp.log_probabilities(obs, sp.model())
    fr = np.column_stack((obs, np.exp(0.45 * ph), np.exp(0.45 * le))).astype("f")
    pmax = np.exp(ph).copy()
    pmax[:, :2] = 0
    cmax = np.exp(le).copy()
    cmax[:, :2] = 0
    strength = np.maximum(pmax.max(1), cmax.max(1))
    active = np.flatnonzero(strength > 0.40)
    if not len(active):
        return None
    lo = max(0, active[0] - 2)
    hi = min(n, active[-1] + 3)
    boundary = np.maximum(np.exp(ph[:, 1]), np.exp(le[:, 1]))
    peaks = np.flatnonzero(
        (boundary >= np.r_[0, boundary[:-1]])
        & (boundary >= np.r_[boundary[1:], 0])
        & (boundary > 0.12)
    )
    edges = sorted({*range(lo, hi, 4), hi, *(int(x) for x in peaks if lo < x < hi)})
    spans = [(a, b) for a in edges for b in edges if a + 3 <= b <= a + 65]
    if not spans:
        return None
    bounds = np.array(spans)
    h = (seg.pool(fr, bounds) - net["mean"]) / net["scale"]
    dur = bounds[:, 1] - bounds[:, 0]
    network = np.column_stack((h.reshape(len(h), -1), np.log(dur / 14).astype("f")))
    hidden = (
        np.maximum(0, network @ net["first"] + net["bias"]) @ net["second"]
        + net["out_bias"]
    )
    hidden /= np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-5)
    char = le.argmax(1)
    phone = ph.argmax(1)
    interior = (
        (boundary > 0.40)
        & (boundary >= np.r_[0, boundary[:-1]])
        & (boundary >= np.r_[boundary[1:], 0])
    )
    choices = {a: [] for a in edges}
    words = net["words"]
    voc = vocab()
    seqs = phlist()
    for j in range(0, len(spans), 100):
        logits = 20 * hidden[j : j + 100] @ net["prototypes"]
        mv = logits.max(1)
        logp = logits - mv[:, None]
        logp -= np.log(np.exp(logp).sum(1, keepdims=True))
        top = np.argpartition(logits, -7, axis=1)[:, -7:]
        for k, ids in enumerate(top):
            a, b = spans[j + k]
            skipped = interior[a + 3 : max(a + 3, b - 2)].sum()
            near = boundary[max(lo, b - 2) : min(hi, b + 2)].max(initial=0.001)
            gre = [i for i, g in groupby(phone[a:b]) if i > 1]
            letter = "".join(sp.ALPHABET[i] for i, g in groupby(char[a:b]) if i > 1)
            for i in ids:
                if voc[i] < 0 or not seqs[i]:
                    continue
                wp = seg.edit(gre, seqs[i]) + 0.45 * seg.edit(letter, words[i])
                # Classifier score, greedy-symbol mismatch and explicit boundary mismatch.
                choices[a].append(
                    (
                        b,
                        words[i],
                        voc[i],
                        float(logp[k, i]),
                        float(wp),
                        float(skipped),
                        float(near),
                        len(seqs[i]),
                        b - a,
                    )
                )
            if strength[a:b].max(initial=0) < 0.38:
                choices[a].append((b, "", -1, 0.0, 0.0, 0.0, 0.0, 0, b - a))
    records = [
        (a, k, row)
        for a, opts in choices.items()
        for k, row in enumerate(opts)
        if row[1]
    ]
    allspans = [(a, row[0]) for a, k, row in records]
    if records:
        phone_pen = constrained_penalties(
            ph, allspans, [pc.pronunciation_ids(row[1]) for a, k, row in records]
        )
        char_pen = constrained_penalties(
            le, allspans, [[sp.SYMBOLS[x] for x in row[1]] for a, k, row in records]
        )
        for (a, k, row), p, c in zip(records, phone_pen, char_pen):
            choices[a][k] = (*row, p, c)
    return edges, choices


def decode(
    pre,
    alpha=0.5,
    bonus=3.0,
    distance=0.55,
    skipcost=2.0,
    beam=12,
    pcost=0.22,
    ccost=0.12,
):
    if not pre:
        return []
    edges, choices = pre
    lex = pc.lexicon(P / "grammar.gz")
    paths = {a: {} for a in edges}
    paths[edges[0]][()] = 0.0

    @lru_cache(maxsize=150000)
    def lm(hist, i):
        return lex.prob(hist, i)

    for a in edges[:-1]:
        if not paths[a]:
            continue
        hypotheses = sorted(paths[a].items(), key=lambda x: -x[1])[:beam]
        for b, word, wi, lp, dist, skip, near, nph, duration, *pen in choices[a]:
            acoustic = (
                lp
                + bonus
                - distance * dist
                - skipcost * skip
                + 0.32 * math.log(0.05 + near)
            )
            if word:
                acoustic -= pcost * pen[0] + ccost * pen[1]
            else:
                acoustic = -0.06 * duration
            out = paths[b]
            for h, sc in hypotheses:
                if word:
                    tar = h + (wi,)
                    score = sc + acoustic + alpha * lm(h[-3:], wi)
                else:
                    tar = h
                    score = sc + acoustic
                if out.get(tar, -1e15) < score:
                    out[tar] = score
        paths[a].clear()
    result = [
        (s + alpha * lm(h[-3:], 0), " ".join(lex.words[i] for i in h))
        for h, s in paths[edges[-1]].items()
        if h
    ]
    return sorted(result, reverse=True)[:12]
