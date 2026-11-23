"""Join independently aligned word alternatives across the complete recording."""

from collections import defaultdict, Counter
from itertools import groupby
from functools import lru_cache
from heapq import nlargest
import numpy as np
import english_spelling as sp, english_phone_ctc as pc


def encode_words(words, mode, tok):
    enc = []
    who = []
    for i, w in enumerate(words):
        if i and mode != "bpe":
            enc.append(1)
            who.append(-1)
        if mode == "char":
            labels = [sp.SYMBOLS[k] for k in w]
        elif mode == "phones":
            labels = pc.pronunciation_ids(w)
        else:
            labels = tok.encode_word(w)
        if not labels:
            return [], []
        enc.extend(labels)
        who.extend([i] * len(labels))
    return enc, who


def align(f, text, mode, tok):
    ws = text.split()
    seq, owner = encode_words(ws, mode, tok)
    if not seq:
        return []
    states = np.zeros(len(seq) * 2 + 1, "i")
    states[1::2] = seq
    skip = np.zeros(len(states), bool)
    skip[2:] = (states[2:] != 0) & (states[2:] != states[:-2])
    lp = np.full(len(states), -1e7, "f")
    lp[0] = 0.0
    previous = np.zeros((len(f), len(states)), "b")
    for t, frame in enumerate(f):
        step = np.r_[-1e7, lp[:-1]]
        jump = np.where(skip, np.r_[-1e7, -1e7, lp[:-2]], -1e7)
        mv = (step > lp).astype("b")
        mx = np.maximum(lp, step)
        mv = np.where(jump > mx, 2, mv)
        lp = np.maximum(mx, jump) + frame[states]
        previous[t] = mv
    j = len(states) - (1 if lp[-1] >= lp[-2] else 2)
    if lp[j] < -1e6:
        return []
    at = np.full(len(f), -1, dtype="i")
    for i in range(len(f) - 1, -1, -1):
        if j % 2:
            at[i] = owner[j // 2]
        j -= int(previous[i, j])
    valid = [np.flatnonzero(at == i) for i in range(len(ws))]
    if not all(len(n) for n in valid):
        return []
    boundaries = [
        0,
        *[(a[-1] + b[0] + 1) // 2 for a, b in zip(valid, valid[1:])],
        len(f),
    ]
    return [(int(l), int(h), w) for l, h, w in zip(boundaries, boundaries[1:], ws)]


class Shortlist:
    def __init__(self, lex):
        self.idx = defaultdict(list)
        self.words = lex.words
        self.reverse = {w: i for i, w in enumerate(lex.words)}
        self.unigrams = lex.gram.unigram
        for i, w in enumerate(lex.words[1:], 1):
            if len(w) > 19 or self.unigrams[i] < 2e-6:
                continue
            for lang, seq in [("c", tuple(w)), ("p", pc.pronunciation_ids(w))]:
                for feature in self.grams(seq):
                    self.idx[lang, feature].append(i)

    @staticmethod
    def grams(s):
        if not s:
            return set()
        return {("BEG", s[0]), ("END", s[-1]), *zip(s, s[1:]), *zip(s, s[1:], s[2:])}

    def close(self, letters, phones):
        c = Counter()
        for mode, s in [("c", letters), ("p", phones)]:
            for token in self.grams(s):
                ids = self.idx.get((mode, token), ())
                if len(ids) > 2200:
                    continue
                wt = (1 if len(token) == 2 else 2.0) / (2 + np.log1p(len(ids)))
                for i in ids:
                    c[i] += wt
        scores = [
            (
                v / (max(2, len(self.words[k])) ** 0.5)
                + 0.010 * np.log(self.unigrams[k]),
                self.words[k],
            )
            for k, v in c.items()
        ]
        return [word for s, word in nlargest(5, scores)]


def merge_bounds(bound, n):
    counts = Counter(bound)
    interior = sorted(
        (x for x in counts if 2 < x < n - 2), key=lambda x: (-counts[x], x)
    )
    anchors = [0, n]
    for v in interior:
        if min(abs(a - v) for a in anchors) > 3:
            anchors.append(v)
    return np.array(sorted(anchors))


def decode(frames, options, tok, lex, wordlist):
    modes = ("char", "bpe", "phones")
    n = len(frames[0])
    rows = []
    bounds = []
    for f, opts, mode in zip(frames, options, modes):
        for i, (t, dp) in enumerate(opts[:4]):
            seq = align(f, t, mode, tok)
            rows.extend(seq)
            bounds.extend([a for a, b, w in seq] * (3 if i == 0 else 1))
    if not rows:
        return []
    cut = merge_bounds(bounds, n)
    by_edge = defaultdict(set)
    for a, b, w in rows:
        i, j = int(abs(cut - a).argmin()), int(abs(cut - b).argmin())
        if i < j:
            by_edge[i, j].add(w)
    edges = defaultdict(list)
    blend = [0.32, 0.40, 0.28]
    cm = frames[0].argmax(1)
    pm = frames[2].argmax(1)
    for (i, j), proposed in list(by_edge.items()):
        a, b = cut[i], cut[j]
        width = b - a
        if width <= 2:
            continue
        group = proposed.copy()
        for q, w, nm in rows:
            overlap = max(0, min(b, w) - max(a, q)) / max(1, max(b, w) - min(a, q))
            if overlap > 0.45:
                group.add(nm)
        cs = "".join(sp.ALPHABET[c] for c, _ in groupby(cm[a:b]) if c > 1)
        ps = [c for c, _ in groupby(pm[a:b]) if c > 1]
        for w in wordlist.close(tuple(cs), ps):
            group.add(w)
        candidates = sorted(
            w for w in group if w in wordlist.reverse and pc.pronunciation_ids(w)
        )
        if not candidates:
            continue
        scores = np.zeros(len(candidates))
        for f, mode, weight in zip(frames, modes, blend):
            seqs = [encode_words([w], mode, tok)[0] for w in candidates]
            slice = f[a:b].copy()
            if mode != "bpe":
                slice[:, 0] = np.logaddexp(slice[:, 0], slice[:, 1])
            costs = sp.ctc_costs(slice, seqs)
            # Subtracting the same greedy frame reference for all paths preserves comparability across word edges.
            scores += weight * (-np.minimum(20.0, costs) * width - slice.max(1).sum())
        for k in np.argsort(scores)[-7:]:
            w = candidates[k]
            edges[i].append((j, wordlist.reverse[w], float(scores[k])))
    beam = defaultdict(dict)
    beam[0][()] = 0.0
    for i in range(len(cut) - 1):
        best = nlargest(28, beam[i].items(), key=lambda pair: pair[1])
        for h, s in best:
            for j, w, local in edges[i]:
                v = s + local + 0.60 * lex.prob(h[-3:], w) + 1.6
                path = h + (w,)
                if v > beam[j].get(path, -1e15):
                    beam[j][path] = v
    end = beam[len(cut) - 1]
    return [
        (" ".join(lex.words[k] for k in h), s + 0.60 * lex.prob(h[-3:], 0))
        for h, s in nlargest(
            9, end.items(), key=lambda pair: pair[1] + 0.60 * lex.prob(pair[0][-3:], 0)
        )
    ]
