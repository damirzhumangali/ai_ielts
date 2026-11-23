"""Fit whole-utterance ranking and confidence using the release calibration measurements."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_conversational_ctc as reader
import english_spelling
from scripts.train_statement_policy import logistic, rank_weights


def fit(records):
    examples = []
    for row in records:
        reference = reader.normalized(row["text"])
        errors = np.array(
            [
                reader.edit(reader.normalized(t), reference) / max(len(reference), 1)
                for t in row["paths"]
            ]
        )
        examples.append((np.array(row["x"]), errors))
    rank = rank_weights(examples)
    vectors = []
    correct = []
    improvement = []
    comparable = []
    for row, (features, errors) in zip(records, examples):
        current = english_spelling.normalize(row["previous"])
        meta = {"length": row["n"], "mean": row["fm"], "word": row["wm"]}
        vector, index, old = reader.decision_features(
            row["paths"], features, meta, current, rank
        )
        vectors.append(vector)
        text = row["paths"][index]
        correct.append(reader.equivalent(text) == reader.equivalent(row["text"]))
        comparable.append(old is not None and abs(errors[index] - errors[old]) > 0.001)
        improvement.append(old is not None and errors[index] < errors[old])
    x = np.stack(vectors)
    center = x.mean(0)
    scale = np.maximum(0.04, x.std(0))
    design = np.column_stack(((x - center) / scale, np.ones(len(x))))
    gate = logistic(design, np.array(correct), np.ones(len(x)), 2.0)
    take = np.array(comparable)
    readback = logistic(
        design[take], np.array(improvement)[take], np.ones(sum(take)), 8.0
    )
    return dict(rank=rank, center=center, scale=scale, gate=gate, readback=readback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records",
        type=Path,
        default=ROOT / "data/english_conversational_calibration.jsonl.gz",
    )
    parser.add_argument("--out", type=Path, default=reader.POLICY)
    args = parser.parse_args()
    by_stage = defaultdict(list)
    with gzip.open(args.records, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            by_stage[row["stage"]].append(row)
    final = fit(by_stage["final"])
    initial = fit(by_stage["initial"])
    final.update(
        {"early_" + key: initial[key] for key in ("rank", "center", "scale", "gate")}
    )
    np.savez(args.out, **final, threshold=np.float32(0.81), agreement=np.float32(0.52))
    print("Saved calibrated ranking and confirmation weights to", args.out)


if __name__ == "__main__":
    main()
