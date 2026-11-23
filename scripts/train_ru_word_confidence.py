"""Fit word-boundary and complete-transcript reliability on labeled local acoustic evidence."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ru_word_confidence as confidence


def logistic(x, labels, group_weights, regularization):
    weights = group_weights / group_weights.mean()
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)).clip(.10)
    normalized = np.column_stack((np.clip((x - mean) / scale, -5., 5.), np.ones(len(x))))
    coef = np.zeros(normalized.shape[1])
    penalty = np.eye(len(coef)) * regularization
    penalty[-1, -1] = 1.e-5
    for _ in range(18):
        pred = 1. / (1. + np.exp(-np.clip(normalized @ coef, -35., 35.)))
        gradient = normalized.T @ ((pred - labels) * weights) / len(labels) + penalty @ coef
        curvature = (pred * (1. - pred) * weights)[:, None] * normalized
        hessian = normalized.T @ curvature / len(labels) + penalty
        coef -= np.linalg.solve(hessian, gradient)
    return {"mean": mean, "scale": scale, "coef": coef[:-1], "bias": coef[-1]}


def balance(groups, exponent):
    counts = Counter(groups)
    return np.array([(counts[g] / len(groups)) ** -exponent for g in groups])


def train(data):
    ends, groups, folds = data["offsets"], data["groups"], data["folds"]
    group_per_word = np.repeat(groups, np.diff(ends))
    used = np.repeat(folds < 4, np.diff(ends))
    word = logistic(data["x"][used], data["y"][used], balance(group_per_word[used], .45), .03)
    weights = {"word_" + key: value for key, value in word.items()}
    windows = np.flatnonzero((folds >= 4) & data["top"])
    utterances = []
    for i in windows:
        probs = confidence.word_probabilities(data["x"][ends[i]:ends[i + 1]], weights)
        utterances.append([*confidence.word_summary(probs), *data["utterance"][i]])
    sentence = logistic(np.stack(utterances), data["exact"][windows], balance(groups[windows], .5), .007)
    weights.update({"utt_" + key: value for key, value in sentence.items()})
    # On actual negative utterances, score the transcript with "не" omitted.
    # Keep 97.5% of each source's acoustically plausible negatives in contention.
    margin_by_source = []
    for group in np.unique(data["polarity_group"]):
        rows = (data["polarity_group"] == group) & data["negative"]
        if rows.any():
            margin_by_source.append(np.quantile(data["polarity_delta"][rows], .975))
    weights["polarity_threshold"] = np.ceil(max(margin_by_source) * 2.) / 2.
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/ru_word_confidence_training.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "models/ru_word_confidence.npz")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as rows:
        fitted = train(rows)
    np.savez_compressed(args.output, **fitted)
