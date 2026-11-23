import numpy as np
from segments import encode_words


def verify_all(f, texts, mode, tok):
    """Viterbi margins on whole words and on the beginning/end of the entire recording."""
    encoded = [encode_words(text.split(), mode, tok) for text in texts]
    len_ = [len(seq) for seq, owner in encoded]
    count = len(texts)
    size = 2 * max(len_, default=0) + 1
    state = np.zeros((count, size), dtype=int)
    for i, (s, o) in enumerate(encoded):
        state[i, 1 : 2 * len(s) : 2] = s
    jump = np.zeros_like(state, dtype=bool)
    jump[:, 2:] = (state[:, 2:] != 0) & (state[:, 2:] != state[:, :-2])
    previous = np.zeros((len(f), count, size), "b")
    cost = np.full((count, size), -1e7, "f")
    cost[:, 0] = 0
    for n, row in enumerate(f):
        move = np.zeros_like(state, dtype="b")
        prev = cost.copy()
        advance = cost[:, :-1]
        mv = advance > prev[:, 1:]
        prev[:, 1:] = np.maximum(prev[:, 1:], advance)
        move[:, 1:] = mv
        adv = np.where(jump[:, 2:], cost[:, :-2], -1e7)
        mv = adv > prev[:, 2:]
        prev[:, 2:] = np.maximum(prev[:, 2:], adv)
        move[:, 2:] = np.where(mv, 2, move[:, 2:])
        previous[n] = move
        cost = prev + row[state]
    idx = np.arange(count)
    finish = np.asarray(len_) * 2
    before = np.maximum(0, finish - 1)
    j = np.where(cost[idx, finish] > cost[idx, before], finish, before)
    traced = np.zeros((count, len(f)), int)
    for t in range(len(f) - 1, -1, -1):
        traced[:, t] = j
        j -= previous[t, idx, j]
    result = []
    best = f.max(1)
    nonblank = f[:, 1:].max(1)
    tt = np.arange(len(f))
    for n, (s, o) in enumerate(encoded):
        path = traced[n]
        y = state[n, path]
        lp = f[tt, y]
        token = path % 2 == 1
        ext = y > 1
        positions = path[token] // 2
        if not len(s) or not token.any():
            result.append([-8.0] * 12)
            continue
        margins = lp[token] - nonblank[token]
        peaks = np.full(len(s), -12.0, "f")
        np.maximum.at(peaks, positions, margins)
        owner = np.asarray(o)
        mask = owner >= 0
        wc = np.bincount(owner[mask])
        w = np.bincount(owner[mask], weights=peaks[mask]) / np.maximum(wc, 1)
        delta = np.minimum(0.0, lp - best)
        active = np.flatnonzero(ext)
        first = active[0] if len(active) else 0
        last = active[-1] if len(active) else len(f) - 1
        win = np.convolve(
            delta, np.ones(min(6, len(delta))) / min(6, len(delta)), mode="valid"
        )
        result.append(
            [
                float(peaks[mask].mean()),
                float((peaks[mask] > -0.65).mean()),
                float(np.quantile(peaks[mask], 0.12)),
                float(w.min()),
                float(np.quantile(w, 0.20)),
                float(w[0]),
                float(w[-1]),
                float(delta.mean()),
                float(win.min()),
                float(delta[: max(1, first + 1)].sum() / max(6, first + 1)),
                float(delta[last:].sum() / max(6, len(f) - last)),
                len(set(positions)) / max(1, len(s)),
            ]
        )
    return np.asarray(result)
