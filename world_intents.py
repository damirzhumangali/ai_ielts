"""Learn a small local intent model for geographic operations, independent of place names."""
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


MODEL = Path(__file__).resolve().parent / "models/world_intents.npz"
# Entity strings are replaced with a generic marker before classification.
TOKEN = re.compile(r"[a-z]+|@")
STOP = {"a", "the", "an", "my", "their", "me", "you", "i", "your", "please", "there", "that", "it"}


def features(shape):
    words = [word for word in TOKEN.findall(shape) if word not in STOP]
    return {*("w:" + w for w in words), *("p:" + " ".join(pair) for pair in zip(words, words[1:]))}


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as archive:
        return archive["labels"].tolist(), {w: i for i, w in enumerate(archive["words"].tolist())}, archive["weights"]


def classify(shape):
    labels, vocabulary, weights = _model()
    ids = [vocabulary[f] for f in features(shape) if f in vocabulary]
    if not ids:
        return None
    scores = weights[0] + weights[np.array(ids) + 1].sum(axis=0)
    scores = np.exp(scores - max(scores))
    order = np.argsort(scores)
    best = order[-1]
    if scores[best] / sum(scores) < .59 or scores[best] < 2 * scores[order[-2]]:
        return None
    intent = labels[best]
    return None if intent == "other" else intent


def fit(examples, output):
    labels = sorted(examples)
    rows = [(features(q), i) for i, label in enumerate(labels) for q in examples[label]]
    terms = Counter(word for row, _ in rows for word in row)
    words = sorted(terms)
    vocab = {w: i for i, w in enumerate(words)}
    x = np.zeros((len(rows), len(words) + 1))
    y = np.zeros((len(rows), len(labels)))
    x[:, 0] = 1.
    for i, (items, label) in enumerate(rows):
        x[i, [vocab[k] + 1 for k in items]] = 1.
        y[i, label] = 1.
    weights = np.zeros((len(words) + 1, len(labels)))
    for _ in range(220):
        logits = x @ weights
        proba = np.exp(logits - logits.max(axis=1, keepdims=True))
        proba /= proba.sum(axis=1, keepdims=True)
        weights += 1.3 * (x.T @ (y - proba) / len(rows) - .0006 * weights)
    np.savez_compressed(output, weights=weights.astype("float32"), labels=labels, words=words)
