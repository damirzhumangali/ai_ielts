from pathlib import Path
from collections import defaultdict, Counter
import hashlib, json, math, sys
from functools import lru_cache
import numpy as np

import word_dictation
from distance import error

P = Path(__file__).resolve().parent
CONTRACTIONS = {
    "i'm": "i am",
    "i've": "i have",
    "i'd": "i would",
    "i'll": "i will",
    "we're": "we are",
    "we've": "we have",
    "we'll": "we will",
    "they're": "they are",
    "they've": "they have",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they'll": "they will",
    "you're": "you are",
    "you've": "you have",
    "he's": "he is",
    "she's": "she is",
    "i'd": "i would",
    "won't": "will not",
    "can't": "can not",
    "cannot": "can not",
    "don't": "do not",
    "isn't": "is not",
    "wasn't": "was not",
    "didn't": "did not",
    "weren't": "were not",
    "haven't": "have not",
    "hadn't": "had not",
    "hasn't": "has not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "favourite": "favorite",
    "favourites": "favorites",
    "colours": "colors",
    "colour": "color",
    "okay": "ok",
}
FILLER = {"uh", "um", "erm", "er", "hmm", "mhm", "ah"}
FUNCTION = set(
    "i me we us he him she her it its you yours my mine our their them the this these a an and but of in at or on to for do does did be am is are was were if like think know mean have had has yes yeah okay ok oh well as so that what how can could would should right there more really actually probably just very with about than got get go going let to they them from will by your all something things stuff too much only bit quite very".split()
)
TRAILING = set(
    "a an the our my his her their very to because and uh than for if of from this these has have is was are were should could would will that".split()
)


@lru_cache(maxsize=32768)
def canonical(text):
    ws = []
    for orig in text.lower().split():
        if orig in FILLER:
            continue
        for w in CONTRACTIONS.get(orig, orig).split():
            if w in {"a", "an", "the"}:
                continue
            if not ws and w in {"well", "oh", "so"}:
                continue
            if ws and ws[-1] == w:
                continue
            ws.append(w)
    return tuple(ws)


@lru_cache(maxsize=32768)
def eligible(text):
    ws = text.split()
    if len(ws) < 2 or not ws or ("unk" in ws):
        return False
    head = list(ws)
    while head and head[0] in FILLER | {"well", "okay", "ok", "so", "and", "but"}:
        head.pop(0)
    if not head or word_dictation.asks_question(head):
        return False
    content = canonical(text)
    if not content or ws[-1] in TRAILING or not set(content) - FUNCTION:
        return False
    return len(set(content)) >= 2


@lru_cache(maxsize=131072)
def sim(a, b):
    return 1 - error(a, b) / max(1, len(a), len(b))


def evidence(r, scores, rank, i):
    s = scores @ rank
    cand = r["paths"][i]
    canonical_cand = canonical(cand)
    sims = np.array(
        [sim(canonical_cand, canonical(t)) if t else 0 for t in r["opts"]], dtype=float
    )

    # Agreement among independently trained whole-word, previous and new encoders.
    def fam(items):
        v = [sims[i] for i in items if i < len(sims)]
        return max(v) if v else 0.0

    modalities = [fam([0, 1, 2, 3, 4]), fam([5]), fam([6, 7])]
    ds = [k for k, w in enumerate(r["paths"]) if canonical(w) != canonical_cand]
    gap = s[i] - max(s[ds]) if ds else 0
    x = scores[i]
    n = r["n"]
    c = len(canonical_cand)
    agree = np.mean(sims >= 0.999)
    coherence = np.mean(sims)
    high = np.sort(sims)[-2:].mean()
    base = [
        *x[:6],
        x[12],
        x[13],
        np.log1p(n),
        np.log1p(c),
        len(cand) / n,
        gap,
        agree,
        coherence,
        high,
        *modalities,
        min(modalities),
        sum(a >= 0.999 for a in modalities),
    ]
    # Evidence from the weakest word and any speech left before or after the alignment.
    if len(x) >= 72:
        for k in (30, 42, 54):
            base.extend(
                [
                    x[k],
                    x[k + 2],
                    x[k + 3],
                    x[k + 5],
                    x[k + 6],
                    x[k + 8],
                    x[k + 9],
                    x[k + 10],
                ]
            )
    return np.array(base, dtype=float)


def probs(x, model):
    mu, sd, ww = model
    return 1 / (1 + np.exp(-np.clip((x - mu) / sd @ ww[:-1] + ww[-1], -40, 40)))


def choose(r, rank, model):
    x = np.nan_to_num(np.asarray(r["x"]), nan=-9.0, neginf=-9.0, posinf=9.0)
    s = x @ rank
    order = np.argsort(s)[::-1][:6]
    # Conditional whole-answer classifier breaks ties among complete readings.
    fx = np.stack([evidence(r, x, rank, i) for i in order])
    p = probs(fx, model)
    combined = s[order] + 0.42 * np.log(np.maximum(0.00001, p))
    j = int(combined.argmax())
    i = int(order[j])
    return i, float(p[j]), bool(eligible(r["paths"][i]))
