"""Estimate whether an individual English content word is genuinely present in an utterance."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit", type=Path, default=root / "data/english_word_spotting_fit.npz"
    )
    parser.add_argument(
        "--out", type=Path, default=root / "models/english_word_spotting.npz"
    )
    args = parser.parse_args()
    with np.load(args.fit, allow_pickle=False) as archive:
        features = archive["features"]
        target = torch.from_numpy(archive["labels"])
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(0.1)
    standardized = torch.from_numpy((features - mean) / scale)
    torch.manual_seed(3123)
    model = nn.Linear(features.shape[1], 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.05)
    for _ in range(350):
        score = model(standardized).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(score, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    np.savez(
        args.out,
        weight=model.weight.detach().numpy()[0],
        bias=model.bias.item(),
        mean=mean,
        scale=scale,
    )


if __name__ == "__main__":
    main()
