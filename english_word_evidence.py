"""Wordwise phone and character alignments and acoustic checks for nearby English readings."""

from functools import lru_cache
import numpy as np
import question_verifier as q, word_dictation as wd, english_spelling as sp


@lru_cache(maxsize=6000)
def diagram(path):
    labels = wd._acoustic_model()["labels"].tolist()
    phone_id = {p: i for i, p in enumerate(labels)}
    emit, prev, join, other, token = [phone_id["pau"]], [0], [], [], [0]
    previous = [0]
    for idx, word in enumerate(path, 1):
        terminals = []
        for form in q._word_forms(word):
            begin = len(emit)
            for sym in form:
                emit.extend((phone_id[sym],) * 2)
            prev.extend(range(begin - 1, len(emit) - 1))
            prev[begin] = previous[0]
            token.extend([idx] * (len(emit) - begin))
            join.extend([begin] * (len(previous) - 1))
            other.extend(previous[1:])
            terminals.append(len(emit) - 1)
        previous = terminals
    return tuple(
        np.array(arr, dtype=np.int32)
        for arr in (emit, prev, join, other, token, previous)
    ), phone_id["pau"]


def phone_words(path, frames):
    (emit, prev, join, other, tok, ends), sil = diagram(path)
    size = len(emit)
    scores = np.full(size, -1e9, dtype="f")
    scores[0] = 0.0
    hist = np.zeros((len(frames), size), dtype=np.int32)
    logits = frames[:, emit]
    stay = np.maximum(logits, frames[:, [sil]] - 0.22)
    ids = np.arange(size)
    for t in range(len(frames)):
        pred = prev.copy()
        for j, prev_j in zip(join, other):
            if scores[prev_j] > scores[pred[j]]:
                pred[j] = prev_j
        go = scores[pred] + logits[t]
        rest = scores + stay[t]
        take = go > rest
        hist[t] = np.where(take, pred, ids)
        scores = np.maximum(go, rest)
        scores[0] = -1e9
    current = ends[np.argmax(scores[ends])]
    states = []
    for prev_t in hist[::-1]:
        states.append(current)
        current = prev_t[current]
    states = np.array(states[::-1])
    t = np.arange(len(states))
    father = hist[t, states]
    ac = np.where(father == states, stay[t, states], logits[t, states])
    pen = frames.max(1) - ac
    tokens = tok[states]
    out = []
    for i in range(1, len(path) + 1):
        pos = np.flatnonzero(tokens == i)
        if not len(pos):
            out.append([4.0, 4.0, 4.0, 0.0, 0.0, 0.0])
            continue
        v = pen[pos]
        distinct = np.r_[True, np.diff(states[pos]) != 0]
        v2 = v[distinct]
        out.append(
            [
                v.mean(),
                np.percentile(v, 80),
                v2.mean(),
                (v2 < 0.5).mean(),
                len(v) / max(1, len(q._word_forms(path[i - 1])[0])) / 8.0,
                len(v) / len(frames),
            ]
        )
    return np.array(out)


def char_words(path, frames):
    text = " ".join(path)
    encoded = [sp.SYMBOLS[c] for c in text]
    labs = np.zeros(2 * len(text) + 1, dtype="i")
    labs[1::2] = encoded
    rawidx = np.cumsum([c == " " for c in text]) + 1
    tok = np.zeros(len(labs), dtype="i")
    tok[1::2] = np.where(np.array(list(text)) == " ", 0, rawidx)
    tok[2::2] = tok[1::2]
    tok[0] = 1
    skip = (labs != 0) & (labs != np.roll(labs, 2))
    skip[:2] = False
    sc = np.full(len(labs), -1e9, dtype="f")
    sc[0] = 0.0
    hist = np.zeros((len(frames), len(labs)), dtype=np.int8)
    ac = frames[:, labs]
    n = len(sc)
    for t, emit in enumerate(ac):
        step = np.r_[-1e9, sc[:-1]]
        hop = np.where(skip, np.r_[[-1e9] * 2, sc[:-2]], -1e9)
        m = np.maximum(sc, step)
        hist[t] = np.where(hop > m, 2, np.where(step > sc, 1, 0))
        sc = np.maximum(m, hop) + emit
    cur = n - 2 + (sc[-1] > sc[-2])
    states = []
    for row in hist[::-1]:
        states.append(cur)
        cur = cur - row[cur]
    states = np.array(states[::-1])
    t = np.arange(len(states))
    tokens = tok[states]
    cost = frames.max(1) - ac[t, states]
    out = []
    for i, word in enumerate(path, 1):
        pos = np.flatnonzero(tokens == i)
        if not len(pos):
            out.append([4.0, 4.0, 4.0, 4.0, 0.0, 0.0])
            continue
        chars = np.unique(states[pos][labs[states[pos]] != 0])
        peak = [min(cost[(states == label)]) for label in chars]
        peak = np.array(peak if peak else [4.0])
        out.append(
            [
                cost[pos].mean(),
                peak.mean(),
                peak.max(),
                np.percentile(peak, 75),
                (peak < 0.7).mean(),
                len(peak) / len(word),
            ]
        )
    return np.array(out)


def word_matrix(path, frames, l, paths):
    groups = [phone_words(path, mat) for mat in frames]
    import difflib

    overlaps = []
    for alternative in paths:
        matches = [
            i
            for a, b, n in difflib.SequenceMatcher(
                None, path, alternative, autojunk=False
            ).get_matching_blocks()
            for i in range(a, a + n)
        ]
        overlaps.append(np.isin(np.arange(len(path)), matches))
    pos = np.arange(len(path))
    wordlen = np.array([len(w) for w in path])
    function = np.array(
        [
            w
            in {
                "and",
                "the",
                "i",
                "to",
                "a",
                "of",
                "it",
                "in",
                "you",
                "we",
                "is",
                "on",
                "that",
                "my",
                "for",
            }
            for w in path
        ]
    )
    sup = np.mean(overlaps, axis=0)
    return np.column_stack(
        (
            *groups,
            char_words(path, l),
            sup,
            pos / len(path),
            pos == 0,
            pos + 1 == len(path),
            wordlen / 5.0,
            function,
            np.full(len(path), len(path) / 10.0),
        )
    )


import english_phone_ctc as units
import statement_recognition as st
from collections import defaultdict


@lru_cache(maxsize=1)
def vocabulary():
    table = defaultdict(set)
    freq = {}
    for gram, ids in st._languages():
        for w, i in ids.items():
            if i == 0:
                continue
            freq[w] = max(freq.get(w, 1e-10), float(gram.unigram[i]))
            form = units.pronunciation_ids(w)
            if not form:
                continue
            for key in [form, *[form[:j] + form[j + 1 :] for j in range(len(form))]]:
                table[key].add(w)
    return table, freq


@lru_cache(maxsize=12000)
def choices(w):
    table, freq = vocabulary()
    form = units.pronunciation_ids(w)
    alts = set()
    if not form:
        return ()
    for seq in [form, *[form[:j] + form[j + 1 :] for j in range(len(form))]]:
        alts.update(table[seq])
    alts.discard(w)
    return tuple(
        sorted(
            alts,
            key=lambda v: (st._distance(form, units.pronunciation_ids(v)), -freq[v]),
        )[:35]
    )


def token_bounds(path, frames):
    tokens = []
    ids = []
    for i, word in enumerate(path):
        if tokens:
            tokens.append(1)
            ids.append(-1)
        phone = units.pronunciation_ids(word)
        for p in phone:
            tokens.append(p)
            ids.append(i)
    if not tokens:
        return [(0, len(frames)) for w in path]
    seq = np.zeros(2 * len(tokens) + 1, dtype=int)
    seq[1::2] = tokens
    idx = np.repeat(ids, 2).tolist()
    idx = np.array([0, *idx])
    skip = (seq != 0) & (seq != np.roll(seq, 2))
    skip[:2] = False
    sc = np.full(len(seq), -1e8, dtype="f")
    sc[0] = 0.0
    hist = np.zeros((len(frames), len(seq)), dtype=np.int8)
    for t, fr in enumerate(frames[:, seq]):
        step = np.r_[-1e8, sc[:-1]]
        hop = np.where(skip, np.r_[[-1e8] * 2, sc[:-2]], -1e8)
        m = np.maximum(sc, step)
        hist[t] = np.where(hop > m, 2, np.where(step > sc, 1, 0))
        sc = np.maximum(m, hop) + fr
    current = len(seq) - 2 + (sc[-1] > sc[-2])
    states = []
    for row in hist[::-1]:
        states.append(current)
        current = current - row[current]
    token = idx[np.array(states[::-1])]
    out = []
    for i, w in enumerate(path):
        pos = np.flatnonzero(token == i)
        if len(pos):
            out.append((max(0, pos[0] - 1), min(len(frames), pos[-1] + 2)))
        else:
            out.append((0, min(2, len(frames))))
    return out


def evidence(path, pf, letters):
    # Independent phone CTC aligns the whole statement, then nominates acoustically similar
    # competing words. Rescore with the entire audio to allow word boundaries to move.
    bounds = token_bounds(path, pf)
    cmp = []
    local = []
    for i, (word, (lo, hi)) in enumerate(zip(path, bounds)):
        alt = choices(word)
        segment = pf[lo:hi]
        sratio = len(letters) / len(pf)
        lseg = letters[max(0, int(lo * sratio) - 1) : max(1, int(hi * sratio) + 1)]
        vals = units.sequence_costs(segment, [word, *alt]).clip(0.0, 7) * len(segment)
        texts = sp.sequence_costs(lseg, [word, *alt]).clip(0.0, 7) * len(lseg)
        if len(vals) > 1:
            ix = np.argsort(vals[1:] + 0.5 * texts[1:])[:4]
            choices_here = [alt[j] for j in ix]
        else:
            ix = []
            choices_here = []
        other = list(dict.fromkeys([*choices_here, ""]))
        comps = [path[:i] + tuple(v.split()) + path[i + 1 :] for v in other]
        comps = [v for v in comps if v]
        if not comps:
            comps = [path]
        cmp.append(comps)
        local.append(
            [
                float(np.min((vals[1:] - vals[0]))) if len(vals) > 1 else 3.0,
                float(np.min(texts[1:] - texts[0])) if len(texts) > 1 else 3.0,
                float(vals[0]) / max(1, hi - lo),
                float(texts[0]) / len(lseg),
            ]
        )
    forms = [" ".join(path), *[" ".join(v) for ls in cmp for v in ls]]
    char = sp.sequence_costs(letters, forms) * len(letters)
    phone = units.sequence_costs(pf, forms) * len(pf)
    lm, ids = st._languages()[1]
    prior = np.array([q._prior(q.wording(t), lm, ids) for t in forms])
    j = 1
    feats = []
    for inrow, ls in zip(local, cmp):
        n = len(ls)
        costs = np.stack(
            (
                phone[j : j + n] - phone[0],
                char[j : j + n] - char[0],
                prior[j : j + n] - prior[0],
            ),
            axis=1,
        )
        costs = np.clip(np.nan_to_num(costs, nan=0, posinf=60, neginf=-60), -60, 60)
        j += n
        comb = costs @ np.array([0.65, 0.35, 0.85])
        i = np.argmin(comb)
        feats.append(
            [*inrow, *costs.min(0), comb[i], *costs[i, :2], np.sort(comb)[:2].mean()]
        )
    return np.stack(feats).clip(-20, 20)


def alternatives(path):
    group = [
        (("i",), ("i'm",), ("i've",)),
        (("me",), ("him",), ("her",), ("them",), ("us",), ("you",)),
        (("it",), ("this",), ("that",)),
        (("want", "to"), ("won't",), ("wanted", "to")),
        (("was",), ("is",), ("wasn't",), ("isn't",)),
        (("we",), ("we're",), ("we've",)),
        (("you",), ("you're",), ("you've",)),
    ]
    # Modal reductions such as "should've" and "shouldn't have" have very different meanings.
    for w in ("should", "would", "might", "must", "could", "will"):
        negative = "won't" if w == "will" else w + "n't"
        group.extend(
            (
                ((w,), (negative,), (w, "not")),
                ((w + "'ve",), (w, "have"), (negative, "have"), (w, "not", "have")),
            )
        )
    changes = set()
    for i, w in enumerate(path):
        for members in group:
            for phrase in members:
                if path[i : i + len(phrase)] != phrase:
                    continue
                changes.update(
                    path[:i] + other + path[i + len(phrase) :]
                    for other in members
                    if other != phrase
                )
        if i <= 4 and (
            i == 0
            or path[:1] in [("i",), ("we",), ("they",), ("you",), ("he",), ("she",)]
        ):
            if w in {"just", "really", "only", "also", "never", "always"}:
                changes.add(path[:i] + path[i + 1 :])
            if (
                i
                and w
                not in {
                    "is",
                    "am",
                    "are",
                    "was",
                    "were",
                    "did",
                    "do",
                    "does",
                    "only",
                    "really",
                }
                and not w.endswith("n't")
            ):
                for extra in [("only",), ("don't",), ("didn't",), ("never",)]:
                    changes.add(path[:i] + extra + path[i:])
    changes.update(st.rivals(path))
    changes.discard(path)
    return [p for p in sorted(changes) if p]


def measures(path, frames, letters, phones):
    ps = [path, *alternatives(path)]
    ss = [" ".join(p) for p in ps]
    if len(ps) < 2:
        return np.full(8, 4.0)
    ctc = units.sequence_costs(phones, ss) * len(phones)
    spell = sp.sequence_costs(letters, ss) * len(letters)
    labels = wd._acoustic_model()["labels"].tolist()
    a = q.alignment_costs(frames[1], ss, labels) * len(frames[1])
    b = q.alignment_costs(frames[2], ss, labels) * len(frames[2])
    combined = (
        0.35 * (a - a[0])
        + 0.35 * (b - b[0])
        + 0.18 * (ctc - ctc[0])
        + 0.12 * (spell - spell[0])
    )

    # Separate truly negative variants from identical strings such as should've/should have.
    def norm(s):
        return (
            s.replace("'ve", " have")
            .replace("n't", " not")
            .replace("'m", " am")
            .replace("'re", " are")
        )

    valid = np.array([norm(s) != norm(ss[0]) for s in ss])
    if not valid.any():
        return np.full(8, 4.0)
    cost = np.column_stack(
        (a - a[0], b - b[0], ctc - ctc[0], spell - spell[0], combined)
    )[valid]
    worst = np.argmin(cost[:, -1])
    return np.r_[
        cost.min(0),
        cost[worst, 2],
        cost[worst, 3],
        np.partition(cost[:, -1], min(2, len(cost) - 1))[:3].mean(),
    ].clip(-30, 30)
