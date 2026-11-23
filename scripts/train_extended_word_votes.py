"""Fit word-level consensus on local labeled English decoder readouts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments" / "english-spontaneous"
sys.path[:0] = [str(ARCHIVE), str(ROOT)]
import english_extended_consensus as consensus
import policy


def fit(examples):
    matrices, groups, targets = [], [], []
    offset = 0
    for labels, features, reference in examples:
        if len(labels) < 2 or reference not in labels:
            continue
        matrices.append(features)
        groups.extend([len(targets)] * len(labels))
        targets.append(offset + labels.index(reference))
        offset += len(labels)
    if not targets:
        raise ValueError("No aligned word alternatives with a human reference")
    scores = torch.tensor(np.concatenate(matrices), dtype=torch.float32)
    group = torch.tensor(groups)
    targets = torch.tensor(targets)
    weights = torch.zeros(scores.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights], lr=0.7, max_iter=65, line_search_fn="strong_wolfe"
    )

    def objective():
        optimizer.zero_grad()
        logits = scores @ weights
        peak = torch.full((len(targets),), -1e9)
        peak.scatter_reduce_(0, group, logits.detach(), reduce="amax")
        exponentials = torch.exp(logits - peak[group])
        normalizer = torch.zeros_like(peak).scatter_add_(0, group, exponentials)
        loss = (
            peak + normalizer.log() - logits[targets]
        ).mean() + 0.001 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return weights.detach().numpy()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "readouts",
        type=Path,
        nargs="+",
        help="Training/calibration JSONL with ref, paths, x, opts, greedy and n",
    )
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--held-texts", type=Path)
    cli.add_argument("--held-speakers", type=Path)
    args = cli.parse_args()
    held_texts = set(args.held_texts.read_text().split()) if args.held_texts else set()
    held_speakers = (
        set(args.held_speakers.read_text().split()) if args.held_speakers else set()
    )
    torch.set_num_threads(1)
    with np.load(ARCHIVE / "final-policy.npz", allow_pickle=False) as d:
        rank, gate = d["rank"], (d["mean"], d["scale"], d["gate"])
    examples = []
    for path in args.readouts:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf8") as f:
            for line in f:
                record = json.loads(line)
                text = record["ref"]
                if hashlib.sha256(text.encode()).hexdigest() in held_texts:
                    continue
                if (
                    hashlib.sha256(record["speaker"].lower().encode()).hexdigest()
                    in held_speakers
                ):
                    continue
                winner, _, _ = policy.choose(record, rank, gate)
                sources = consensus.sources(record, rank, winner)
                for words, correct in consensus.columns(sources, text):
                    labels, matrix = consensus.features(words)
                    examples.append((labels, matrix, correct))
    np.save(args.output, fit(examples), allow_pickle=False)


if __name__ == "__main__":
    main()
