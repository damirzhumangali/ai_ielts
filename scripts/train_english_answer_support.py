"""Fit word and omission confidence from Sam decoder traces and human transcriptions."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_answer_support as support

sys.path.insert(0, str(ROOT / "scripts"))
import english_extended_worker as decoder


def fit(X, y):
    X = np.column_stack((X, np.ones(len(X))))
    w = np.zeros(X.shape[1])
    penalty = np.diag([2.0] * (len(w) - 1) + [0.01])
    for _ in range(24):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        dw = np.linalg.solve(
            (X.T * (p * (1 - p))) @ X + penalty, X.T @ (p - y) + penalty @ w
        )
        w -= dw
        if np.abs(dw).max() < 1e-5:
            break
    return w


def fit_group(rows):
    merged = lambda index: np.concatenate([r[index] for r in rows])
    return {"word": fit(merged(1), merged(3)), "gap": fit(merged(2), merged(4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=support.MODEL)
    parser.add_argument("--exclude-texts", type=Path)
    parser.add_argument("--exclude-speakers", type=Path)
    args = parser.parse_args()
    with np.load(ROOT / "experiments/english-spontaneous/final-policy.npz") as f:
        calibration = (f["rank"], (f["mean"], f["scale"], f["gate"]))
    votes = np.load(ROOT / "models/english_extended_word_votes.npy")
    groups = defaultdict(list)
    seen = set()
    texts = set(args.exclude_texts.read_text().split()) if args.exclude_texts else set()
    speakers = (
        set(args.exclude_speakers.read_text().split())
        if args.exclude_speakers
        else set()
    )
    digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
    for trace in args.traces:
        with trace.open() as lines:
            for line in lines:
                r = json.loads(line)
                if (
                    r["key"] in seen
                    or not r.get("paths")
                    or digest(r["ref"]) in texts
                    or digest(r["speaker"].lower()) in speakers
                ):
                    continue
                seen.add(r["key"])
                path = decoder.select_result(r, calibration, votes)["text"]
                base = support.tokens(path)
                if len(base) < 3:
                    continue
                wf, gf = support.measurements(base, r["opts"] + r["greedy"], r["n"])
                ref = support.tokens(r["ref"])
                yw, yg = support.align(base, ref)
                groups[r["speaker"]].append((base, wf, gf, yw, yg, ref))
    # Cross-validate by speaker, including gap deletions in the reference.
    observed = {"word": [], "gap": []}
    for speaker, held in groups.items():
        model = fit_group([r for s, rr in groups.items() if s != speaker for r in rr])
        for _, wf, gf, yw, yg, _ in held:
            for name, features, target in (("word", wf, yw), ("gap", gf, yg)):
                predicted = support.probabilities(features, model, name)
                observed[name].extend(zip(predicted, target))
    metrics = {}
    for name, samples in observed.items():
        preds, actual = np.array(samples).T
        marked = preds < 0.55
        metrics[name] = {
            "positions": len(samples),
            "brier": round(float(np.mean((preds - actual) ** 2)), 4),
            "flagged": int(marked.sum()),
            "fraction_incorrect_among_flagged": round(
                float((1 - actual[marked]).mean()), 4
            )
            if marked.any()
            else None,
        }
    model = fit_group([r for rr in groups.values() for r in rr])
    np.savez(args.output, **model)
    print(
        json.dumps(
            {
                "rows": sum(map(len, groups.values())),
                "speakers": len(groups),
                "cross_validation": metrics,
            }
        )
    )


if __name__ == "__main__":
    main()
