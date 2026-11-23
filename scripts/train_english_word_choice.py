"""Fit the local acoustic word selector on reference transcriptions from calibration speakers.

A calibration JSONL or JSONL.GZ has the feature manifest fields plus ref, pred,
opts (eight independent readings), greedy, paths and rank. Predictions must come
from an earlier frozen decoder. Output is a NumPy vector suitable for the
word_choice entry in the extended acoustic checkpoint.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/english-spontaneous"
sys.path[:0] = [str(ARCHIVE), str(ROOT)]
from net import BPE
import policy
import english_extended_consensus as consensus
from english_extended_units import checkpoint_network, checkpoint_state
from english_extended_word_choice import candidate_features
from train_extended_acoustic import observations


def records(rows, checkpoint, retained=False, reviewed_drafts=False):
    config = json.loads((ARCHIVE / "tokenizer.json").read_text())
    tok = BPE(merges=config["merges"])
    with np.load(checkpoint, allow_pickle=False) as d:
        network = checkpoint_network(d, tok).eval()
        network.load_state_dict(checkpoint_state(network, d))
        mean, scale = d["obs_mean"], d["obs_scale"]
    for row in rows:
        if not Path(row["path"]).is_absolute():
            row = {**row, "path": str(ROOT / row["path"])}
        sound = observations(row).astype("f")
        with torch.inference_mode():
            a, b, p, _, memory = network(torch.from_numpy((sound - mean) / scale)[None],
                                         torch.tensor([len(sound)]))
            frames = [v[0].log_softmax(-1).numpy()
                      for v in (a, b, p, network.unit_head(memory))]
        text = row.get("reviewed_pred", row["pred"]) if reviewed_drafts else row["pred"]
        correct = consensus.align(text.split(), row["ref"].split())[0]
        order = np.argsort(row["rank"])[::-1]
        top = row["alternatives"][:5] if retained else [row["paths"][k] for k in order[:5]]
        if not top:
            continue
        top.extend([top[0]] * (5 - len(top)))
        sources = [*row["opts"], *row["greedy"], *top]
        columns = [(j, words, x, correct[j]) for j, words, x in
                   candidate_features(text, sources, frames, tok, network.units)]
        yield row["speaker"], row["ref"], text, columns


def fit(items):
    features, groups, targets, weights = [], [], [], []
    for _, _, _, columns in items:
        for _, words, x, reference in columns:
            if reference not in words:
                continue
            groups.extend([len(targets)] * len(words))
            targets.append(len(features) + words.index(reference))
            features.extend(x)
            weights.append(1.5 if reference not in policy.FUNCTION else 1.)
    if not targets:
        raise ValueError("No reference words match calibration alternatives")
    data = torch.tensor(np.asarray(features))
    group = torch.tensor(groups)
    target = torch.tensor(targets)
    weight = torch.tensor(weights)
    params = torch.zeros(data.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([params], max_iter=60, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        score = data @ params
        maxima = torch.full((len(target),), -1.e9)
        maxima.scatter_reduce_(0, group, score.detach(), reduce="amax")
        normalizers = torch.zeros(len(target)).scatter_add_(
            0, group, (score - maxima[group]).exp())
        nll = maxima + normalizers.log() - score[target]
        objective = (nll * weight).sum() / weight.sum() + .002 * params.square().sum()
        objective.backward()
        return objective

    opt.step(loss)
    return params.detach().numpy()


def assess(items, params, margin=0.):
    before = after = total = detail_errors = 0
    for _, ref, text, columns in items:
        words = text.split()
        for i, alternatives, x, _ in columns:
            scores = x @ params
            best = int(scores.argmax())
            if scores[best] - scores[alternatives.index(words[i])] >= margin:
                words[i] = alternatives[best]
        before += policy.error(ref.split(), text.split())
        after += policy.error(ref.split(), words)
        total += len(ref.split())
        human = Counter(w for w in policy.canonical(ref) if w not in policy.FUNCTION)
        heard = Counter(w for w in policy.canonical(" ".join(words)) if w not in policy.FUNCTION)
        detail_errors += sum((human - heard).values()) + sum((heard - human).values())
    return np.asarray([before, after, total, detail_errors])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("acoustic", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--retained-search", action="store_true")
    parser.add_argument("--package-output", type=Path,
                        help="Write the deployment checkpoint containing both acoustic and selector weights")
    parser.add_argument("--reviewed-calibration", type=Path,
                        help="Calibrate trust on drafts that have already passed the detail reviewer")
    parser.add_argument("--margin-output", type=Path,
                        help="Choose a conservative replacement margin from held-speaker folds")
    args = parser.parse_args()
    torch.set_num_threads(1)
    opener = gzip.open if args.calibration.suffix == ".gz" else open
    with opener(args.calibration, "rt") as source:
        items = list(records((json.loads(s) for s in source if s.strip()), args.acoustic,
                             retained=args.retained_search))
    speakers = sorted({r[0] for r in items}, key=lambda s: hashlib.sha256(s.encode()).digest())
    reviewed = items
    if args.reviewed_calibration:
        opener = gzip.open if args.reviewed_calibration.suffix == ".gz" else open
        with opener(args.reviewed_calibration, "rt") as source:
            reviewed = list(records((json.loads(line) for line in source if line.strip()),
                                    args.acoustic, retained=args.retained_search, reviewed_drafts=True))
    if len(speakers) < 3:
        raise ValueError("Cross-validation requires at least three speakers")
    margins = (0., .5, 1., 1.5, 2., 2.5, 3., 4., 6.) if args.margin_output else (0.,)
    scores = {margin: np.zeros(4, dtype=int) for margin in margins}
    for fold in range(3):
        held = set(speakers[fold::3])
        train = [r for r in items if r[0] not in held]
        test = [r for r in reviewed if r[0] in held]
        weights = fit(train)
        for margin in margins:
            scores[margin] += assess(test, weights, margin)
    # Count invented and missed content words as additional errors when
    # deciding how strongly two acoustic word scores must differ.
    margin = min(margins, key=lambda v: (scores[v][1] + scores[v][3], scores[v][1], -v))
    print(len(items), "recordings;", len(speakers), "speakers; CV edits before/after/reference words/content errors",
          scores[margin], "replacement margin", margin)
    if args.margin_output:
        np.save(args.margin_output, np.asarray(margin, dtype=np.float32))
    weights = fit(items)
    np.save(args.output, weights)
    if args.package_output:
        with np.load(args.acoustic, allow_pickle=False) as saved:
            state = {name: saved[name] for name in saved.files}
        state["word_choice"] = weights
        state["choice_margin"] = np.asarray(margin, dtype=np.float32)
        args.package_output.parent.mkdir(parents=True, exist_ok=True)
        pending = args.package_output.with_suffix(".part.npz")
        np.savez_compressed(pending, **state)
        pending.replace(args.package_output)


if __name__ == "__main__":
    main()
