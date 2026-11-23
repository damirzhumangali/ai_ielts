"""NumPy inference for the tutor's Russian character-level CTC network."""
from pathlib import Path
import re

import numpy as np


ALPHABET = ("", " ", *"абвгдежзийклмнопрстуфхцчшщъыьэюя")
HEAD_SLOPES = (.005, .025, .075, .20)
KEY_STRIDE = 3
DILATIONS = (1, 2, 3, 5, 9, 15)
MODEL = Path(__file__).resolve().parent / "models" / "ru_letters.npz"


def normalize_text(text):
    return " ".join(re.findall("[а-я]+", text.lower().replace("ё", "е")))


def load(path=MODEL):
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive["alphabet"]) != ALPHABET or tuple(archive["dilations"]) != DILATIONS:
            raise ValueError("Incompatible Russian letter model")
        if "phone_alphabet" in archive:
            from ru_word_acoustic import LABELS
            if tuple(archive["phone_alphabet"]) != LABELS:
                raise ValueError("Incompatible Russian phoneme readout")
        return {name: archive[name].astype(np.float32) for name in archive.files
                if name not in ("alphabet", "dilations", "phone_alphabet", "piece_symbols", "piece_merges")}


def normalize_features(observed, mean, scale):
    values = (np.asarray(observed, dtype=np.float32) - mean) / scale
    values -= .65 * np.mean(values, axis=0)
    return np.clip(values, -7., 7.)


def _context(values, weights, prefix):
    """Bidirectional strided-key self-attention and positionwise feedforward update."""
    def linear(x, name):
        return x @ weights[prefix + name + ".weight"].T + weights[prefix + name + ".bias"]

    def norm(x, name):
        centered = x - x.mean(axis=-1, keepdims=True)
        unit = centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1.e-5)
        return unit * weights[prefix + name + ".weight"] + weights[prefix + name + ".bias"]

    time, width = values.shape
    heads = len(HEAD_SLOPES)
    depth = width // heads
    x = norm(values, "norm")
    query = linear(x, "query").reshape(time, heads, depth).transpose(1, 0, 2)
    key, val = np.split(linear(x[::KEY_STRIDE], "key_value"), 2, axis=-1)
    key = key.reshape(-1, heads, depth).transpose(1, 2, 0)
    val = val.reshape(-1, heads, depth).transpose(1, 0, 2)
    positions = np.arange(time, dtype=np.float32)
    distance = np.abs(positions[:, None] - positions[None, ::KEY_STRIDE])
    scores = (query @ key) * (depth ** -.5) - np.asarray(HEAD_SLOPES, dtype="f")[:, None, None] * distance
    scores -= scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    attended = (probabilities @ val).transpose(1, 0, 2).reshape(time, width)
    values = values + linear(attended, "output")
    return values + linear(np.maximum(linear(norm(values, "ff_norm"), "expand"), 0.), "contract")


def _encoded_features(observed20, weights):
    observed20 = np.asarray(observed20)
    if observed20.ndim != 2 or observed20.shape[1] != len(weights["mean"]):
        raise ValueError("Unexpected Russian acoustic feature dimensions")
    if not len(observed20):
        return np.empty((0, len(weights["input.bias"])), dtype=np.float32)
    features = normalize_features(observed20, weights["mean"], weights["scale"])
    values = np.maximum(features @ weights["input.weight"].T + weights["input.bias"], 0.)
    for index, dilation in enumerate(DILATIONS):
        prefix = f"blocks.{index}."
        padded = np.pad(values, ((dilation, dilation), (0, 0)))
        window = np.concatenate((padded[:len(values)], values, padded[2*dilation:]), axis=-1)
        update = np.maximum(window @ weights[prefix + "weight"].T + weights[prefix + "bias"], 0.)
        mixed = values + update
        mixed -= mixed.mean(axis=-1, keepdims=True)
        values = mixed / np.sqrt((mixed ** 2).mean(axis=-1, keepdims=True) + 1.e-5)
        values = values * weights[f"norms.{index}.weight"] + weights[f"norms.{index}.bias"]
    block = 0
    while f"context.{block}.query.weight" in weights:
        values = _context(values, weights, f"context.{block}.")
        block += 1
    return values


def _readout(values, weights, name):
    logits = values @ weights[name + ".weight"].T + weights[name + ".bias"]
    logits -= logits.max(axis=-1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))


def log_probabilities(observed20, weights):
    """Return log probabilities [time, alphabet] from 20 ms tutor acoustic features."""
    if np.ndim(observed20) == 2 and len(observed20) == 0 and observed20.shape[1] == len(weights["mean"]):
        return np.empty((0, len(ALPHABET)), dtype=np.float32)
    return _readout(_encoded_features(observed20, weights), weights, "head")


def both_scores(observed20, weights):
    """Read letters and Russian phonemes at the same 20 ms positions from one encoder."""
    if "phone_head.weight" not in weights:
        raise ValueError("This Russian model has no phoneme readout")
    values = _encoded_features(observed20, weights)
    return _readout(values, weights, "head"), _readout(values, weights, "phone_head")


def greedy(logp):
    tokens = logp.argmax(axis=-1)
    repeated = np.r_[False, tokens[1:] == tokens[:-1]] if len(tokens) else tokens.astype(bool)
    return " ".join("".join(ALPHABET[i] for i in tokens[~repeated] if i).split())

