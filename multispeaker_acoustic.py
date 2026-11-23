"""Local temporal-convolutional phone recognizer for different speakers and accents."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import starter


MODEL = Path(__file__).resolve().parent / "models/talk_multispeaker.npz"
DILATIONS = (1, 2, 4, 8)


def mel_features(spectrum, warp=1.):
    filters = starter._filterbank()[0] if warp == 1. else starter._warped_filters(warp)
    bands = np.log(np.maximum(spectrum @ filters, 1.e-8))
    energy = np.log(np.maximum(spectrum.sum(1), 1.e-8))
    energy -= np.percentile(energy, 85)
    speech = energy > -3.
    if speech.any():
        bands -= .75 * bands[speech].mean(axis=0)
    return np.column_stack((bands, energy)).astype("f")


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL) as saved:
        return dict(saved)


def scores(spectrum):
    """Produce a normalized log probability per frame for every tutor phoneme."""
    model = _model()
    values = (mel_features(spectrum) - model["mean"]) / model["scale"]
    for i, dilation in enumerate(model["dilations"]):
        kernels = model[f"w{i}"]
        pad = len(kernels) // 2 * dilation
        padded = np.pad(values, ((pad, pad), (0, 0)))
        output = sum(padded[k*dilation:k*dilation+len(values)] @ kernel
                     for k, kernel in enumerate(kernels))
        output = np.maximum(output + model[f"b{i}"], 0.)
        values = output if i == 0 else output + .5 * values
    logits = values @ model["head"] + model["head_bias"]
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
