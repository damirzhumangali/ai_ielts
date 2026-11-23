"""Train the acoustic quotation verifier from speaker-labelled development decoder outputs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import english_acoustic_excerpt as verifier
import english_extended_worker as worker

# Fixed before feature extraction and model selection. C11 is reserved as a whole conversation.
HELD = {"MIO076", "asc-4", "EDACC-C11-A", "EDACC-C11-B"}


def training_rows(paths):
    with np.load(worker.ARCHIVE / "final-policy.npz") as config:
        calibration = config["rank"], (config["mean"], config["scale"], config["gate"])
    votes = np.load(ROOT / "models/english_extended_word_votes.npy", allow_pickle=False)
    inputs = {}
    for p in paths:
        with p.open() as file:
            for line in file:
                r = json.loads(line)
                inputs[r["key"]] = r
    rows = []
    for r in inputs.values():
        raw = worker.select_result(r, calibration, votes)
        spans, x = verifier.candidates(raw)
        ref = verifier.words(r["ref"])
        safe = verifier.unsafe_spans([ref])
        correct = {
            ref[i:i + width] for i in range(len(ref))
            for width in range(3, min(8, len(ref) - i) + 1)
        } - safe
        y = np.array([p in correct for p in spans], dtype="float32")
        rows.append((r["speaker"], x, y, len(ref)))
    return rows


def fit(rows):
    x = np.concatenate([x for _, x, y, _ in rows if len(y)]).astype("float64")
    y = np.concatenate([y for _, _, y, _ in rows if len(y)])
    center, scale = x.mean(0), np.maximum(x.std(0), .12)
    z = (x - center) / scale
    z = np.column_stack((z, np.ones(len(z))))
    w = np.zeros(z.shape[1])
    damping = np.diag([12.] * (len(w) - 1) + [.01])
    for _ in range(18):
        probs = 1 / (1 + np.exp(-np.clip(z @ w, -35, 35)))
        grad = z.T @ (probs - y) + damping @ w
        hessian = z.T @ (z * (probs * (1 - probs))[:, None]) + damping
        update = np.linalg.solve(hessian, grad)
        w -= update
        if np.linalg.norm(update) < 1.e-5:
            break
    # The readers share acoustic heads. A small forest learns interactions
    # between head agreement, the independent greedy traces and word boundaries.
    random = np.random.default_rng(6807)
    trees = []
    for _ in range(40):
        nodes = []
        def node(indices, depth):
            index = len(nodes)
            positives = y[indices].sum()
            posterior = (positives + .75) / (len(indices) + 4.)
            nodes.append([-1, 0, 0, 0, posterior])
            if depth == 0 or min(positives, len(indices) - positives) < 2 or len(indices) < 14:
                return index
            best = None
            for feature in random.choice(x.shape[1], size=12, replace=False):
                values = x[indices, feature]
                for cut in np.unique(np.quantile(values, [.25, .5, .75])):
                    inside = values <= cut
                    n1, n2 = int(inside.sum()), int((~inside).sum())
                    if min(n1, n2) < 5:
                        continue
                    p1 = y[indices[inside]].sum()
                    p2 = positives - p1
                    gain = p1 * p1 / n1 + p2 * p2 / n2 - positives * positives / len(indices)
                    if best is None or gain > best[0]:
                        best = gain, feature, cut, inside
            if best is not None and best[0] > .025:
                _, feature, cut, inside = best
                nodes[index][:4] = [feature, cut, node(indices[inside], depth-1),
                                     node(indices[~inside], depth-1)]
            return index
        node(random.choice(len(x), size=int(.85 * len(x)), replace=False), 4)
        trees.append(nodes)
    width = max(map(len, trees))
    forest = np.zeros((len(trees), width, 5), dtype="float32")
    for i, tree in enumerate(trees):
        forest[i, :len(tree)] = tree
    return dict(center=center, scale=scale, weights=w[:-1], bias=w[-1], forest=forest)


def predictions(rows, model):
    out = []
    for speaker, x, y, length in rows:
        if len(y):
            values = verifier.scores(x, model)
            i = int(np.argmax(values))
            out.append((speaker, float(values[i]), bool(y[i]), length))
        else:
            out.append((speaker, -np.inf, False, length))
    return out


def select_cutoff(pred):
    # Every calibration prediction comes from a model fitted to other speakers.
    # For rare events require several positives, plus a clean high-confidence tail.
    ranked = sorted((p for p in pred if np.isfinite(p[1])), key=lambda p: -p[1])
    valid = []
    correct = 0
    speakers = set()
    for i, (speaker, score, hit, _) in enumerate(ranked, 1):
        correct += hit
        speakers.add(speaker)
        if i < 6 or len(speakers) < 2 or (i < len(ranked) and ranked[i][1] == score):
            continue
        if correct / i >= .965:
            valid.append(score)
    return min(valid, default=1e6)


def summary(pred, cutoff):
    def count(values):
        accepted = [r for r in values if r[1] >= cutoff]
        return dict(recordings=len(values), accepted=len(accepted),
                    correct=sum(r[2] for r in accepted))
    return dict(total=count(pred), long_at_least_8_words=count([p for p in pred if p[3] >= 8]),
                by_speaker={s: count([p for p in pred if p[0] == s]) for s in sorted({p[0] for p in pred})})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path, help="Development decoder JSONL, older first; a later version of the same recording supersedes the earlier version.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = training_rows(args.inputs)
    dev = [row for row in rows if row[0] not in HELD]
    held = [row for row in rows if row[0] in HELD]
    speakers = {row[0] for row in dev}
    oof = []
    for speaker in sorted(speakers):
        model = fit([row for row in dev if row[0] != speaker])
        oof.extend(predictions([row for row in dev if row[0] == speaker], model))
    threshold = select_cutoff(oof)
    final = fit(dev)
    np.savez(args.output, **final, threshold=threshold)
    # Operating point for diagnosis even when the production threshold abstains.
    # Choose the most precise prefix of at least ten on out-of-speaker calibration only.
    ranked = sorted((p for p in oof if np.isfinite(p[1])), key=lambda r: -r[1])
    levels = []
    for i in range(10, len(ranked) + 1):
        if i < len(ranked) and ranked[i-1][1] == ranked[i][1]:
            continue
        if len({v[0] for v in ranked[:i]}) >= 2:
            levels.append((sum(v[2] for v in ranked[:i]) / i, i, ranked[i-1][1]))
    diagnostic = max(levels)[2] if levels else 1e6
    held_predictions = predictions(held, final)
    result = dict(cutoff=threshold, protocol="Fixed held speakers. Threshold selected using leave-one-speaker-out predictions on the remaining speakers. Exact contiguous raw tokens, includes articles and disfluencies, rejects negation scope.", training_recordings=len(dev),
                  crossfit=summary(oof, threshold), held=summary(held_predictions, threshold),
                  exploratory={"cutoff": diagnostic, "crossfit": summary(oof, diagnostic),
                               "held": summary(held_predictions, diagnostic)},
                  selection_unit="Distinct decoder keys; some AMI observations are crops of the same source turn. Later decodes of a key replace earlier ones. No weights or thresholds fit on held speakers.",
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.inputs})
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
