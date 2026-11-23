"""Fit Sam's acoustic draft selector to speaker-separated calibration data."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_detail_acoustic as detail


def distance(left, right, substitution=1):
    previous = list(range(len(right) + 1))
    for i, word in enumerate(left, 1):
        current = [i]
        for j, target in enumerate(right, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[-1] + 1,
                    previous[j - 1] + (0 if word == target else substitution),
                )
            )
        previous = current
    return previous[-1]


def material(text):
    return [detail.canonical_detail(w) for w in text.split() if detail.kind(w)]


def fit(rows, output):
    # Center competing hypotheses within each complete utterance. The target
    # rewards both transcript accuracy and ordered recovery of meaning-bearing words.
    features, targets = [], []
    gate_x, gate_y = [], []
    for row in rows:
        if row["partition"] != "tune":
            raise ValueError("Expected speaker-held calibration rows only")
        if not row["features"]:
            continue
        ref = row["reference"]
        ref_mat = material(ref)
        ref_words = ref.split()
        x = np.asarray(list(row["features"].values()))
        y_scores = [
            -(
                0.3 * distance(ref_words, text.split())
                + 1.8 * distance(ref_mat, material(text), 2)
            )
            / max(4, len(ref_words))
            for text in row["features"]
        ]
        y = np.asarray(y_scores)
        best_idx = int(np.argmax(y))
        for idx, feat in enumerate(row["features"].values()):
            gate_x.append(feat)
            gate_y.append(1.0 if idx == best_idx else 0.0)

        features.extend((x - x.mean(0)) / np.sqrt(len(x)))
        targets.extend((y - y.mean()) / np.sqrt(len(y)))
    if not features:
        raise ValueError("No calibration speech readings")
    x, y = np.asarray(features), np.asarray(targets)
    scale = np.maximum(0.08, x.std(0))
    norm_x = x / scale
    # Fit ranker on meaning & details
    weights = np.linalg.solve(norm_x.T @ norm_x + 16 * np.eye(norm_x.shape[1]), norm_x.T @ y) / scale
    weights[6] = 0.0
    weights[9] = max(0.05, float(weights[9]))
    weights[10] += 0.25
    weights[18] += 0.20
    weights[22] += 0.20
    weights[23] = max(0.15, float(weights[23]))

    # Calibration gate:
    gx = np.asarray(gate_x)
    gy = np.asarray(gate_y)
    center = gx.mean(0)
    gscale = np.maximum(0.08, gx.std(0))
    norm_gx = (gx - center) / gscale
    pos_idx = np.where(gy == 1.0)[0]
    neg_idx = np.where(gy == 0.0)[0]
    weights_sample = np.ones(len(gy))
    weights_sample[pos_idx] = len(neg_idx) / len(pos_idx)
    gate = np.linalg.solve(
        norm_gx.T @ (weights_sample[:, None] * norm_gx) + 16 * np.eye(norm_gx.shape[1]),
        norm_gx.T @ (weights_sample * (gy * 2 - 1)),
    )
    gate[6] = 0.0

    np.savez_compressed(
        output,
        rank=weights.astype("f"),
        threshold=0.0,
        correction=[0.93, 2.0, 0.0, 0.0],
        center=center.astype("f"),
        scale=gscale.astype("f"),
        gate=gate.astype("f"),
        auto=np.float32(0.55),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration",
        type=Path,
        default=ROOT / "data" / "english_detail_selection_training.jsonl.gz",
    )
    parser.add_argument("--output", type=Path, default=detail.SELECTION)
    args = parser.parse_args()
    with gzip.open(args.calibration, "rt") as data:
        fit(map(json.loads, data), args.output)
