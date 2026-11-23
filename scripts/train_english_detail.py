"""Fit a direct word/detail head using single-speaker, project-approved training utterances."""

import argparse
import gzip
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_detail_acoustic as detail
from scripts.train_extended_acoustic import observations


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def fit_pairs(rows, vocabulary, destination):
    """Bound lexical preferences using pairs observed in the same training phrases."""
    ids = {word: i for i, word in enumerate(vocabulary)}
    left, right, pairs = Counter(), Counter(), Counter()
    for row in rows:
        tokens = [ids.get(w, -2) for w in row["text"].split()]
        for previous, current in zip([-1, *tokens], tokens):
            if previous >= -1 and current >= 0:
                left[previous] += 1
                right[current] += 1
                pairs[previous, current] += 1
    size = sum(pairs.values())
    keys, bonuses = [], []
    for (previous, current), count in pairs.items():
        if count < 2:
            continue
        lift = ((count + 0.35) / (left[previous] + 6)) / (right[current] / size)
        keys.append((previous + 1) * len(vocabulary) + current)
        bonuses.append(np.clip(np.log1p(lift), 0.0, 5.0))
    np.savez_compressed(
        destination, pairs=np.asarray(keys, "i"), bonus=np.asarray(bonuses, "float16")
    )


def fit_context(vocabulary, destination, grammar):
    """Distil the project's existing English text counts onto the acoustic vocabulary."""
    with gzip.open(grammar, "rt") as f:
        source = json.load(f)
    ids = {word: i for i, word in enumerate(vocabulary)}
    old = [-1, *(ids.get(w, -2) for w in source["words"][1:])]
    total = sum(source["uni"])
    pairs = {(a, b): n for a, b, n in source["bi"]}
    ids2, vals2, ids3, vals3 = [], [], [], []
    size = len(vocabulary)
    for (a, b), count in pairs.items():
        if old[a] < -1 or old[b] < 0 or count < 5:
            continue
        lift = count * total / ((source["uni"][a] + 10) * source["uni"][b])
        if lift > 1.0:
            ids2.append((old[a] + 1) * size + old[b])
            vals2.append(min(4.0, np.log(lift)))
    for a, b, c, count in source["tri"]:
        if old[a] < -1 or old[b] < -1 or old[c] < 0 or count < 5:
            continue
        # Score incremental evidence beyond the immediately preceding word.
        lift = (
            (count + 0.5)
            * (source["uni"][b] + 10)
            / ((pairs.get((a, b), 0) + 7) * (pairs.get((b, c), 0) + 0.5))
        )
        if lift > 1.0:
            ids3.append(((old[a] + 1) * (size + 1) + old[b] + 1) * size + old[c])
            vals3.append(min(4.0, np.log(lift)))
    np.savez_compressed(
        destination,
        pairs=np.array(ids2, "i"),
        pairBonus=np.array(vals2, "float16"),
        triples=np.array(ids3, "int64"),
        tripleBonus=np.array(vals3, "float16"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        nargs="?",
        default=ROOT / "data/english_detail_training.jsonl.gz",
        help="Training-only manifest with feature paths.",
    )
    parser.add_argument(
        "--allowlist", type=Path, default=ROOT / "data/english_extended_training.tsv.gz"
    )
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=Path("/tmp"),
        help="Parent directory of the project's previously built feature caches",
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=detail.HEAD)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7737)
    parser.add_argument("--max-rows", type=int, default=35000)
    args = parser.parse_args()
    import csv

    with gzip.open(args.allowlist, "rt") as f:
        allowed = {r["key"]: r for r in csv.DictReader(f, delimiter="\t")}
    records = []
    with gzip.open(args.manifest, "rt") as f:
        for line in f:
            row = json.loads(line)
            item = allowed.get(row["key"])
            words = row["text"].split()
            if (
                not item
                or not row.get("path")
                or row["group"]
                not in {
                    "ami",
                    "ascend",
                    "edacc",
                    "regional",
                    "libri",
                    "ocean",
                    "fleurs",
                    "arctic-bdl",
                    "arctic-slt",
                }
            ):
                continue
            if item["text_sha256"] != hashlib.sha256(row["text"].encode()).hexdigest():
                continue
            if not (1 <= len(words) <= 80) or not all(
                detail.WORD.fullmatch(w) for w in words
            ):
                continue
            path = Path(row["path"])
            if not path.is_absolute():
                path = (
                    ROOT if path.parts[0] == "corpus" else args.feature_cache
                ) / path
            if "offset" in row and not (path.parent / "scale.npz").is_file():
                folder = {
                    "ami": "ami-conversations",
                    "edacc": "edacc-conversations",
                    "regional": "regional-interviews",
                }[row["group"]]
                path = ROOT / "corpus" / folder / path.name
            row["path"] = str(path)
            records.append(row)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    records = records[: args.max_rows]
    counts = Counter(w for row in records for w in row["text"].split())
    words = sorted(w for w, n in counts.items() if n >= 4)
    labels = {w: i for i, w in enumerate(words)}
    fit_pairs(records, words, args.output.with_name("english_detail_pairs.npz"))
    fit_context(
        words,
        args.output.with_name("english_detail_context.npz"),
        detail.ARCHIVE / "grammar.gz",
    )
    torch.set_num_threads(args.threads)
    encoder, tokenizer, _, _ = detail.encoder()
    encoder.to(args.device)
    args.work.mkdir(parents=True, exist_ok=True)
    dim = 3 * encoder.pairs.in_features + 1
    feature_file, label_file = (
        args.work / "word-vectors.f16",
        args.work / "word-labels.i32",
    )
    groups = Counter()
    total = 0
    with feature_file.open("wb") as feat, label_file.open("wb") as ys:
        for block in batches(records, 120):
            obs = [(r, observations(r)) for r in block]
            obs = sorted(
                (x for x in obs if 6 <= len(x[1]) <= 820), key=lambda p: len(p[1])
            )
            for batch in batches(obs, 6):
                outputs = detail.encode_batch([s for _, s in batch])
                for (row, _), (logits, frames) in zip(batch, outputs):
                    tokens = row["text"].split()
                    spans = detail.align(logits, tokens, tokenizer)
                    if spans:
                        use = [i for i, w in enumerate(tokens) if w in labels]
                        if not use:
                            continue
                        detail.vectors(frames, [spans[i] for i in use]).astype(
                            "float16"
                        ).tofile(feat)
                        np.asarray([labels[tokens[i]] for i in use], "i").tofile(ys)
                        groups[row["group"]] += 1
                        total += len(use)
            if groups.total() // 1200 != (groups.total() - len(block)) // 1200:
                print(groups.total(), total, flush=True)
    print("Collected", total, "segments", groups, flush=True)
    (args.work / "vocabulary.json").write_text(json.dumps(words))
    xs = np.memmap(feature_file, dtype="float16", mode="r").reshape(-1, dim)
    ys = np.memmap(label_file, dtype="i", mode="r")
    fit(xs, ys, words, args.output, args.seed, args.device)


def fit(xs, ys, words, output, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    input_dim, width = xs.shape[1], 384
    network = torch.nn.Sequential(
        torch.nn.Linear(input_dim, width),
        torch.nn.LayerNorm(width),
        torch.nn.SiLU(),
        torch.nn.Dropout(0.12),
        torch.nn.Linear(width, len(words)),
    ).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.0016, weight_decay=0.02)
    x = torch.from_numpy(np.asarray(xs, dtype="f")).to(device)
    y = torch.from_numpy(np.asarray(ys, dtype="int64")).to(device)
    for epoch in range(12):
        if epoch in (6, 9):
            for group in optimizer.param_groups:
                group["lr"] *= 0.4
        order = torch.as_tensor(rng.permutation(len(y)), device=device)
        total = 0
        for ids in order.split(512):
            logits = network(x[ids])
            loss = torch.nn.functional.cross_entropy(
                logits, y[ids], label_smoothing=0.015
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 3)
            optimizer.step()
            total += loss.detach() * len(ids)
        print(epoch, float(total.cpu()) / len(y), flush=True)
        if epoch in (2, 5, 8, 11):
            arrays = {
                k: p.detach().cpu().numpy().astype("float16")
                for k, p in network.state_dict().items()
            }
            np.savez_compressed(
                output,
                words=words,
                counts=np.bincount(ys, minlength=len(words)),
                **arrays,
            )


if __name__ == "__main__":
    main()
