"""Estimate which positions in a tentative microphone reading need a closer look."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

import english_spoken_readback as readback

MODEL = Path(__file__).with_name("models") / "english_answer_support.npz"
FILL = {"um", "uh", "erm", "er", "hmm", "mhm", "ah"}
LIGHT = FILL | {"a", "an", "the"}
NEGATION = {
    "no",
    "not",
    "never",
    "neither",
    "nor",
    "nobody",
    "nothing",
    "without",
    "hardly",
}
NUMBERS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "hundred",
    "thousand",
    "first",
    "second",
    "last",
}
WEAK = (
    readback.GENERAL
    | readback.UNFINISHED
    | readback.FILLERS
    | readback.DEICTIC
    | {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "am",
        "i'm",
        "i've",
        "we'd",
        "they're",
        "it's",
        "that's",
        "good",
        "great",
        "okay",
        "yes",
        "no",
        "actually",
        "probably",
        "people",
        "person",
        "stuff",
        "kind",
        "thing",
        "things",
        "basically",
        "different",
        "say",
        "said",
        "look",
        "looking",
        "using",
        "want",
        "wanted",
        "think",
        "thought",
    }
)
CONTRACTIONS = {
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "let's": "let us",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "ok": "okay",
    "favourite": "favorite",
    "colour": "color",
}


def tokens(text):
    words = []
    for word in re.findall("[a-z]+(?:'[a-z]+)*|[0-9]+", text.lower().replace("’", "'")):
        expansion = CONTRACTIONS.get(word, word)
        for suffix, ending in (("n't", " not"), ("'ve", " have"), ("'ll", " will")):
            if expansion.endswith(suffix):
                expansion = expansion[: -len(suffix)] + ending
                break
        words.extend(expansion.split())
    return words


def align(base, other):
    """Align by minimum word edits. Keep insertions in their correct inter-word gaps."""
    n, m = len(base), len(other)
    costs = [list(range(m + 1))]
    for i, token in enumerate(base, 1):
        prev = costs[-1]
        row = [i]
        for j, target in enumerate(other, 1):
            row.append(min(prev[j - 1] + (token != target), prev[j] + 1, row[-1] + 1))
        costs.append(row)
    matched = np.zeros(n)
    extra = [[] for _ in range(n + 1)]
    i, j = n, m
    while i or j:
        if (
            i
            and j
            and costs[i][j] == costs[i - 1][j - 1] + (base[i - 1] != other[j - 1])
        ):
            matched[i - 1] = base[i - 1] == other[j - 1]
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            extra[i].append(other[j - 1])
            j -= 1
    gap_clear = np.array([not (set(ws) - LIGHT) for ws in extra], dtype=float)
    return matched, gap_clear


def measurements(base, options, frames):
    reads = [tokens(s) for s in options]
    word_votes, gap_votes = zip(*(align(base, s) for s in reads))
    word_votes, gap_votes = np.array(word_votes), np.array(gap_votes)
    length = len(base)
    ratio = np.array([len(s) / length for s in reads])
    common = [
        length / 20,
        frames / (length * 20),
        word_votes.mean(),
        ratio.mean(),
        ratio.std(),
        gap_votes.mean(),
    ]

    def context(votes, i):
        return votes[:, i].mean() if 0 <= i < votes.shape[1] else 0.5

    words = []
    for i, w in enumerate(base):
        words.append(
            [
                *word_votes[:, i],
                *common,
                i == 0,
                i == length - 1,
                w in LIGHT,
                w in WEAK,
                w in NEGATION or w in NUMBERS,
                min(len(w), 10) / 10,
                context(word_votes, i - 1),
                context(word_votes, i + 1),
                context(gap_votes, i),
                context(gap_votes, i + 1),
            ]
        )
    gaps = [
        [
            *gap_votes[:, i],
            *common,
            i == 0,
            i == length,
            context(word_votes, i - 1),
            context(word_votes, i),
        ]
        for i in range(length + 1)
    ]
    return np.array(words), np.array(gaps)


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as f:
        return dict(f)


def probabilities(features, model, name):
    return 1 / (
        1 + np.exp(-np.clip(features @ model[name][:-1] + model[name][-1], -30, 30))
    )


def readings_support(raw, frames):
    """Mark uncertain words in the original, editable text of a tentative reading."""
    base = tokens(raw.get("text", ""))
    opts = [*raw.get("readings", ()), *raw.get("greedy", ())]
    if (
        raw.get("firstPass")
        or not 3 <= len(base) <= 140
        or len(opts) != 10
        or not MODEL.exists()
    ):
        return raw
    model = _model()
    wf, gf = measurements(base, opts, frames)
    wp, gp = probabilities(wf, model, "word"), probabilities(gf, model, "gap")
    # Keep the decoder's original spelling and contractions in the editable
    # draft. Display uncertain positions without passing them into exam feedback.
    weak = []
    offset = 0
    for index, token in enumerate(raw["text"].split()):
        width = len(tokens(token))
        if width and (
            wp[offset : offset + width].min() < 0.55
            or gp[offset : offset + width + 1].min() < 0.55
        ):
            weak.append(index)
        offset += width
    return {**raw, "uncertainWords": weak}
