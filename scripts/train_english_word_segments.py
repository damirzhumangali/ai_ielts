"""Train a word embedding on annotated or locally CTC-aligned English word segments."""

import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import english_phone_ctc as phones

ROOT = Path(__file__).resolve().parents[1]


def phone_code(word):
    ids = phones.pronunciation_ids(word)
    code = np.zeros((7, len(phones.LABELS)), dtype="f")
    for pos, symbol in enumerate(ids):
        center = (pos + 0.5) * 5 / len(ids)
        for bin_id in range(5):
            code[bin_id, symbol] += max(0, 1 - abs(center - bin_id - 0.5))
    if ids:
        code[5, ids[0]] = code[6, ids[-1]] = 1
    return code.flatten()


class SegmentReader(nn.Module):
    def __init__(self, width, codes):
        super().__init__()
        self.first = nn.Linear(width, 256)
        self.second = nn.Linear(256, 112)
        self.words = nn.Linear(codes.shape[1], 112, bias=False)
        self.adjust = nn.Parameter(torch.zeros(len(codes), 112))
        self.register_buffer("codes", codes)

    def prototypes(self):
        return F.normalize(self.words(self.codes) + self.adjust)

    def forward(self, x):
        hidden = F.dropout(F.relu(self.first(x)), 0.14, self.training)
        return 20 * F.normalize(self.second(hidden)) @ self.prototypes().T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", type=Path)
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/english_word_segments_training.tsv.gz",
    )
    p.add_argument(
        "--out", type=Path, default=ROOT / "models/english_word_segments.npz"
    )
    args = p.parse_args()
    torch.manual_seed(7224)
    rng = np.random.default_rng(7224)
    with gzip.open(args.manifest, "rt") as f:
        roles = {r["key"]: r["split"] for r in csv.DictReader(f, delimiter="\t")}
    shards = []
    for path in sorted(args.shards.glob("tokens-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            mask = np.array([key in roles for key in data["key"]])
            role = np.array([roles[key] for key in data["key"][mask]])
            shards.append(
                (
                    data["x"][mask],
                    data["duration"][mask],
                    data["word"][mask],
                    data["group"][mask],
                    role,
                )
            )
    x, duration, strings, groups, roles = [np.concatenate(v) for v in zip(*shards)]
    del shards
    train = np.flatnonzero(roles == "train")
    counts = Counter(strings[train])
    words = ["<other>", *sorted(w for w, n in counts.items() if n >= 2)]
    lookup = {w: i for i, w in enumerate(words)}
    y = np.array([lookup.get(w, 0) for w in strings])
    sampled = x[rng.choice(train, 1800)].astype("f")
    mean = sampled.mean((0, 1))
    scale = sampled.std((0, 1)).clip(0.06)

    def batch(ids):
        signals = (x[ids].astype("f") - mean) / scale
        lens = np.log(np.maximum(duration[ids], 1) / 14).astype("f")
        return torch.from_numpy(
            np.column_stack((signals.reshape(len(ids), -1), lens))
        ).to(args.device)

    def arr(a):
        return a.detach().cpu().numpy()

    net = SegmentReader(
        x.shape[1] * x.shape[2] + 1,
        torch.from_numpy(np.stack([phone_code(w) for w in words])),
    ).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.008)
    freq = np.bincount(y[train])[y[train]].clip(1)
    sampling = (
        np.where(np.isin(groups[train], ["ami", "ami-extended", "ascend"]), 2.4, 1.0)
        / freq**0.33
    )
    sampling /= sampling.sum()
    checks = np.flatnonzero((roles == "dev") & np.isin(groups, ["ami", "ascend"]))
    checks = rng.choice(checks, min(2100, len(checks)), replace=False)
    print(len(train), len(checks), len(words), x.shape, flush=True)
    best = -1
    for step in range(1, args.steps + 1):
        ids = rng.choice(train, 256, p=sampling)
        logits = net(batch(ids))
        loss = F.cross_entropy(
            logits, torch.from_numpy(y[ids]).to(args.device), label_smoothing=0.025
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 and step != args.steps:
            continue
        net.eval()
        with torch.no_grad():
            preds = np.concatenate(
                [
                    arr(net(batch(checks[i : i + 192])).argmax(1))
                    for i in range(0, len(checks), 192)
                ]
            )
            acc = np.mean((preds == y[checks]) & (y[checks] != 0))
            print(step, round(float(acc), 3), flush=True)
            if acc > best:
                best = acc
                np.savez_compressed(
                    args.out,
                    words=words,
                    mean=mean,
                    scale=scale,
                    first=arr(net.first.weight.T),
                    bias=arr(net.first.bias),
                    second=arr(net.second.weight.T),
                    out_bias=arr(net.second.bias),
                    prototypes=arr(net.prototypes().T).astype("f2"),
                )
        net.train()


if __name__ == "__main__":
    main()
