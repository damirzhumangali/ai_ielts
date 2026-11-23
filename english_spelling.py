"""Local English grapheme CTC model for comparing full spoken transcripts."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np

import multispeaker_acoustic
import starter


ALPHABET = ("", " ", "'", *"abcdefghijklmnopqrstuvwxyz")
SYMBOLS = {c: i for i, c in enumerate(ALPHABET)}
DILATIONS = (1, 2, 4, 8, 1)
MODEL = Path(__file__).resolve().parent / "models/english_spelling.npz"


def normalize(text):
    return " ".join(re.findall("[a-z]+(?:'[a-z]+)*", text.lower().replace("’", "'")))


def observations(sound):
    spectrum = starter._spectrum(sound)
    mel = multispeaker_acoustic.mel_features(spectrum)
    phone = np.exp(0.5 * multispeaker_acoustic.scores(spectrum))
    return np.column_stack((mel, phone)).astype("f")[::2]


@lru_cache(maxsize=1)
def model():
    return load_model(MODEL, ALPHABET)


def load_model(path, alphabet):
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive["alphabet"]) != alphabet or tuple(archive["dilations"]) != DILATIONS:
            raise ValueError("Incompatible English CTC model")
        return {k: v.astype("f") for k, v in archive.items() if k not in {"alphabet", "dilations"}}


def log_probabilities(observed, weights):
    x = (observed - weights["mean"]) / weights["scale"]
    x = np.maximum(0.0, x @ weights["input.weight"].T + weights["input.bias"])
    for i, dilation in enumerate(DILATIONS):
        pad = np.pad(x, ((dilation, dilation), (0, 0)))
        window = np.column_stack((pad[: len(x)], x, pad[2 * dilation :]))
        y = window @ weights[f"blocks.{i}.weight"].T + weights[f"blocks.{i}.bias"]
        y -= y.mean(1, keepdims=True)
        y /= np.sqrt((y * y).mean(1, keepdims=True) + 1e-5)
        x = x + 0.6 * np.maximum(0.0, y * weights[f"norms.{i}.weight"] + weights[f"norms.{i}.bias"])
    logits = x @ weights["head.weight"].T + weights["head.bias"]
    logits -= logits.max(1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(1, keepdims=True))


def sequence_costs(frames, texts):
    return ctc_costs(frames, [[SYMBOLS[c] for c in normalize(text)] for text in texts])


def ctc_costs(frames, encoded):
    """Negative CTC log likelihood per audio frame, summing all valid alignments."""
    if not encoded:
        return np.empty(0, dtype="f")
    ends = 2 * np.array([len(x) for x in encoded])
    states = int(max(ends)) + 1
    labels = np.zeros((len(encoded), states), dtype=np.intp)
    for i, ids in enumerate(encoded):
        labels[i, 1 : 2 * len(ids) : 2] = ids
    skip = np.zeros_like(labels, dtype=bool)
    skip[:, 2:] = (labels[:, 2:] != 0) & (labels[:, 2:] != labels[:, :-2])
    scores = np.full((len(encoded), states), -np.inf, dtype="f")
    scores[:, 0] = 0
    for frame in frames:
        paths = scores.copy()
        paths[:, 1:] = np.logaddexp(paths[:, 1:], scores[:, :-1])
        paths[:, 2:] = np.logaddexp(paths[:, 2:], np.where(skip[:, 2:], scores[:, :-2], -np.inf))
        scores = paths + frame[labels]
    rows = np.arange(len(encoded))
    last = np.where(ends > 0, scores[rows, np.maximum(0, ends - 1)], -np.inf)
    return -np.logaddexp(last, scores[rows, ends]) / max(1, len(frames))

