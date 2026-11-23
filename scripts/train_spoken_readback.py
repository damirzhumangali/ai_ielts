"""Fit the decision for offering a different tentative IELTS transcript."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_statement_policy import logistic


def train(measurements, output):
    with np.load(measurements, allow_pickle=False) as data:
        x = data["features"]
        target = data["target"]
        importance = data["sample_weight"]
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .015)
    design = np.column_stack(((x - center) / scale, np.ones(len(x))))
    weight = logistic(design, target, importance, 9.)
    np.savez_compressed(output, weight=weight, center=center, scale=scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/english_spoken_readback_fit.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "models/english_spoken_readback.npz")
    args = parser.parse_args()
    train(args.data, args.output)
