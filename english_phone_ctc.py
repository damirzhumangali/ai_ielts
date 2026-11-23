"""Word-boundary and phoneme CTC for open English answer decoding."""

from functools import lru_cache
from pathlib import Path
import gzip
import json
import math
from heapq import nlargest

import numpy as np

import english_spelling
import pronunciation
import word_dictation

MODEL = Path(__file__).resolve().parent / "models" / "english_sequence_phones.npz"
GRAMMAR = MODEL.with_name("english_spoken_words.json.gz")
LABELS = (
    "",
    "|",
    *tuple(
        p for p in word_dictation._acoustic_model()["labels"].tolist() if p != "pau"
    ),
)
SYMBOLS = {phone: index for index, phone in enumerate(LABELS)}


@lru_cache(maxsize=16384)
def pronunciation_ids(word):
    if (
        word not in pronunciation._dictionary()
        and word not in pronunciation.LOCAL_NAMES
    ):
        return ()
    return tuple(SYMBOLS[phone] for phone in pronunciation.pronunciation(word))


def encode(text):
    labels = []
    for word in english_spelling.normalize(text).split():
        phones = pronunciation_ids(word)
        if not phones:
            return None
        if labels:
            labels.append(1)
        labels.extend(phones)
    return labels


@lru_cache(maxsize=1)
def model():
    return english_spelling.load_model(MODEL, LABELS)


def log_probabilities(observations):
    return english_spelling.log_probabilities(observations, model())


def sequence_costs(frames, sentences):
    paths = [encode(text) for text in sentences]
    costs = english_spelling.ctc_costs(frames, [path or [] for path in paths])
    for index, path in enumerate(paths):
        if path is None:
            costs[index] = np.inf
    return costs


S = -1.0e15


def add(x, y):
    hi, lo = (x, y) if x > y else (y, x)
    return hi if hi - lo > 12 or hi == S else hi + math.log1p(math.exp(lo - hi))


def merge(out, key, a, b):
    old = out.get(key)
    if old is None:
        out[key] = (a, b)
    else:
        out[key] = (add(a, old[0]), add(b, old[1]))


class Lexicon:
    """Phone trie with homophones and the project's word-sequence probabilities."""

    def __init__(self, model):
        with gzip.open(model, "rt") as f:
            base = json.load(f)
        self.words = base["words"]
        self.gram = word_dictation.WordTransitions(base)
        self.children = [{}]
        self.ends = [[]]
        self.last = [0]
        self.pot = [0.0]
        with gzip.open(pronunciation.DICTIONARY, "rt", encoding="ascii") as f:
            others = {}
            for line in f:
                name, _, s = line.partition(" ")
                if "(" in name:
                    word = name.split("(")[0]
                    phones = tuple(
                        SYMBOLS.get("ax" if p == "AH0" else p.rstrip("012").lower(), -1)
                        for p in s.partition("#")[0].split()
                    )
                    if -1 not in phones:
                        others.setdefault(word, set()).add(phones)
        for i, word in enumerate(self.words[1:], 1):
            pron = pronunciation_ids(word)
            if not pron:
                continue
            frequency = math.log(max(1.0e-15, self.gram.unigram[i]))
            for seq in {pron, *others.get(word, ())}:
                node = 0
                for label in seq:
                    dest = self.children[node].get(label)
                    if dest is None:
                        dest = len(self.children)
                        self.children[node][label] = dest
                        self.children.append({})
                        self.ends.append([])
                        self.last.append(label)
                        self.pot.append(frequency)
                    node = dest
                    self.pot[node] = max(self.pot[node], frequency)
                self.ends[node].append(i)

    @lru_cache(maxsize=262144)
    def prob(self, context, i):
        return float(self.gram.next_score(context, i))


def decode(frames, lex, width=50, alpha=0.69, bonus=1.65):
    beam = {((), 0): (0.0, S)}
    for frame, top in zip(
        frames.tolist(), np.argpartition(frames, -6, axis=1)[:, -6:].tolist()
    ):
        out = {}
        for (hist, node), (pb, pn) in beam.items():
            total = add(pb, pn)
            last = lex.last[node] or (1 if hist else 0)
            merge(out, (hist, node), total + frame[0], pn + frame[last] if last else S)
            for label in top:
                if label < 2:
                    continue
                dest = lex.children[node].get(label)
                if dest is None:
                    continue
                parent = pb if last == label else total
                score = parent + frame[label] + alpha * (lex.pot[dest] - lex.pot[node])
                merge(out, (hist, dest), S, score)
            if node:
                for i in lex.ends[node]:
                    score = (
                        total
                        + frame[1]
                        + alpha * (lex.prob(hist[-3:], i) - lex.pot[node])
                        + bonus
                    )
                    merge(out, (hist + (i,), 0), S, score)
        best = nlargest(width, out.items(), key=lambda v: max(v[1]))
        beam = dict(best)
    result = {}
    for (hist, node), (pb, pn) in beam.items():
        total = add(pb, pn)
        options = [(hist, total)] if not node and hist else []
        for i in lex.ends[node]:
            options.append(
                (
                    hist + (i,),
                    total + alpha * (lex.prob(hist[-3:], i) - lex.pot[node]) + bonus,
                )
            )
        for path, v in options:
            score = v + alpha * lex.prob(path[-3:], 0)
            result[path] = add(result.get(path, S), score)
    return [
        (" ".join(lex.words[i] for i in k), v)
        for k, v in nlargest(15, result.items(), key=lambda kv: kv[1])
    ]


@lru_cache(maxsize=2)
def lexicon(model):
    return Lexicon(model)


def proposals(frames, written_grammar):
    paths = {}
    for grammar, alpha, bonus, width in [
        (GRAMMAR, 0.66, 1.35, 56),
        (written_grammar, 0.98, 2.0, 72),
    ]:
        for text, score in decode(frames, lexicon(grammar), width, alpha, bonus)[:8]:
            paths.setdefault(text, None)
    return list(paths)
