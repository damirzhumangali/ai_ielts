"""English phoneme probabilities for unconstrained IELTS answers, on a 10-ms grid."""

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "english_answer_phones.npz"
DILATIONS = (1, 2, 4, 8, 2, 1)


def available():
    return MODEL.is_file()


@lru_cache(maxsize=1)
def _filters():
    frequencies = np.arange(257) * (16000 / 512)
    mel = 1127 * np.log1p(frequencies / 700)
    edges = np.linspace(1127 * np.log1p(55 / 700), 1127 * np.log1p(7650 / 700), 42)
    return np.maximum(
        0.0,
        np.minimum(
            (mel[:, None] - edges[:-2]) / np.diff(edges)[:-1], (edges[2:] - mel[:, None]) / np.diff(edges)[1:]
        ),
    ).astype("f")


def features(spectrum):
    bands = np.log(np.maximum(spectrum @ _filters(), 1e-8))
    energy = np.log(np.maximum(spectrum.sum(1), 1e-8))
    energy -= np.percentile(energy, 85)
    speech = energy > -3.8
    if np.any(speech):
        bands -= 0.85 * bands[speech].mean(axis=0)
    return np.column_stack((bands, energy)).astype("f")


@lru_cache(maxsize=1)
def model():
    with np.load(MODEL, allow_pickle=False) as weights:
        return dict(weights)


def frame_scores(observations, weights):
    values = (observations - weights["mean"]) / weights["scale"]
    for block, dilation in enumerate(DILATIONS):
        kernel = weights[f"w{block}"]
        pad = (len(kernel) // 2) * dilation
        padded = np.pad(values, ((pad, pad), (0, 0)))
        response = sum(
            padded[k * dilation : k * dilation + len(values)] @ item for k, item in enumerate(kernel)
        )
        response = np.maximum(response + weights[f"b{block}"], 0.0)
        values = response if block == 0 else 0.65 * values + response
    logits = values @ weights["head"] + weights["head_bias"]
    logits -= logits.max(1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(1, keepdims=True))


def scores(spectrum):
    return frame_scores(features(spectrum), model())
