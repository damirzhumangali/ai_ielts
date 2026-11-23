"""Prepare feature caches and train the tutor's English spelling network from scratch."""

import argparse
import csv
import hashlib
import gzip
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_spelling as spelling
import starter


def read_audio(path):
    if path.suffix.lower() == ".wav":
        try:
            return starter.read_wav(path.read_bytes(), max_seconds=34)
        except ValueError:
            pass
    import imageio_ffmpeg

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(pcm, "<i2").astype("f") / 32768


def prepare(args):
    from concurrent.futures import ThreadPoolExecutor

    args.cache.mkdir(exist_ok=True, parents=True)
    rows = {}
    for manifest in args.manifests:
        with manifest.open() as source:
            for row in csv.DictReader(source, delimiter="\t"):
                path = Path(row["path"])
                words = spelling.normalize(row["text"])
                if path.exists() and 2 <= len(words.split()) <= 60 and not re.search(r"\d", row["text"]):
                    rows[row["group"], path.stem] = (path, words, row["group"], row["speaker"])
    if args.arctic_text:
        for line in args.arctic_text.read_text().splitlines():
            prompt = re.fullmatch(r'\( (arctic_[ab](\d+)) "(.+)" \)', line.strip())
            if not prompt or int(prompt[2]) % 8 == 0:
                continue
            for speaker in ("bdl", "slt"):
                source = ROOT / "corpus" / speaker / "wav" / (prompt[1] + ".wav")
                group = "arctic-" + speaker
                if source.is_file():
                    rows[group, source.stem] = (source, spelling.normalize(prompt[3]), group, speaker)

    def make(row):
        path, words, group, speaker = row
        out = args.cache / (group + "-" + path.stem + ".npy")
        if not out.exists():
            raw = read_audio(path)
            if not 6400 <= len(raw) <= 32 * 16000:
                return None
            sound = starter.prepare_mic(raw)
            if sound is None or len(sound) < 320 * (len(words) + 3):
                return None
            feature = spelling.observations(sound)
            np.save(out, feature.astype("f2"), allow_pickle=False)
        return (out, words, group, speaker)

    with ThreadPoolExecutor(args.workers) as pool:
        output = [r for r in pool.map(make, rows.values()) if r is not None]
    temp = args.cache / "manifest.tmp"
    with temp.open("w") as dest:
        writer = csv.writer(dest, delimiter="\t")
        writer.writerow(("path", "text", "group", "speaker"))
        writer.writerows(output)
    temp.replace(args.cache / "manifest.tsv")
    print("Prepared", len(output), flush=True)


def train(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.units == "phones":
        import english_phone_ctc as phones

        alphabet = phones.LABELS
        encode = phones.encode
    else:
        alphabet = spelling.ALPHABET

        def encode(text):
            return [spelling.SYMBOLS[t] for t in text]

    class SpellingNet(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.input = nn.Linear(70, width)
            self.blocks = nn.ModuleList(nn.Linear(3 * width, width) for _ in spelling.DILATIONS)
            self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in spelling.DILATIONS)
            self.head = nn.Linear(width, len(alphabet))

        def forward(self, values):
            x = F.relu(self.input(values))
            for block, norm, d in zip(self.blocks, self.norms, spelling.DILATIONS):
                pad = F.pad(x, (0, 0, d, d))
                window = torch.cat([pad[:, : -2 * d], x, pad[:, 2 * d :]], dim=-1)
                x = x + 0.6 * F.relu(norm(block(window)))
            return self.head(x)

    with (args.cache / "manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if args.release_stage:
        selection = ROOT / "data" / "english_spelling_training.tsv.gz"
        with gzip.open(selection, "rt") as f:
            chosen = list(csv.DictReader(f, delimiter="\t"))
        if args.release_stage == "warm":
            chosen = sorted((r for r in chosen if r["warm_index"]), key=lambda r: int(r["warm_index"]))
        by_key = {Path(row["path"]).stem: row for row in rows}
        rows = [by_key[record["key"]] for record in chosen]
        if any(
            hashlib.sha256(r["text"].encode()).hexdigest() != record["text_sha256"]
            for r, record in zip(rows, chosen)
        ):
            raise ValueError("Training transcripts do not match the release manifest")
    if args.blocked:
        blocked = set(args.blocked.read_text().splitlines())

        def forbidden(row):
            key = spelling.normalize(row["text"])
            return hashlib.sha256((args.salt + key).encode()).hexdigest() in blocked

        rows = [r for r in rows if not forbidden(r)]
    if not rows:
        raise ValueError("No eligible speech recordings")
    rows = [r for r in rows if encode(r["text"]) is not None]
    features = [np.load(row["path"]) for row in rows]
    labels = [np.array(encode(r["text"]), dtype=np.int64) for r in rows]
    groups = [r["group"] for r in rows]
    device = torch.device(args.device)

    def valid_id(row):
        return hashlib.sha256(("en-spell-eval/" + row["text"]).encode()).digest()[0] < 18

    train_ids = [i for i, r in enumerate(rows) if not valid_id(r)]
    held_ids = [i for i, r in enumerate(rows) if valid_id(r)]
    by_source = {g: np.array([i for i in train_ids if groups[i] == g]) for g in sorted(set(groups))}
    by_source = {g: v for g, v in by_source.items() if len(v)}
    print("train", {g: len(indices) for g, indices in by_source.items()}, "held", len(held_ids), flush=True)
    moments = np.vstack([features[i][::10].astype("f") for i in train_ids])
    mean = moments.mean(0)
    scale = np.maximum(moments.std(0), 0.05)
    del moments
    net = SpellingNet(args.width).to(device)
    if args.resume:
        with np.load(args.resume) as old:
            keys = net.state_dict()
            if args.units == "phones" and tuple(old["alphabet"]) == spelling.ALPHABET:
                # Transfer only the encoder trained by this project. The new
                # phoneme and word-boundary prediction head starts at random.
                keys = [k for k in keys if not k.startswith("head.")]
            elif tuple(old["alphabet"]) != alphabet:
                raise ValueError("Checkpoint alphabet does not match prediction units")
            net.load_state_dict({k: torch.as_tensor(old[k].astype("f")) for k in keys},
                                strict=len(keys) == len(net.state_dict()))
            mean = old["mean"]
            scale = old["scale"]
    data_mean = torch.as_tensor(mean, device=device)
    data_scale = torch.as_tensor(scale, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0005)
    source_groups = list(by_source)
    mass = np.array(
        [
            {"ami": 0.56, "tatoeba": 0.29, "libri": 0.37, "fleurs": 0.14, "ocean": 0.20}.get(g, 0.12)
            for g in source_groups
        ]
    )
    mass /= mass.sum()

    def batch(ids, training):
        signals = []
        for i in ids:
            a = features[i].astype("f")
            if training and args.rate_jitter and rng.random() < 0.45:
                step = rng.uniform(0.84, 1.19)
                at = np.arange(0, len(a) - 1, step)
                left = at.astype(int)
                weight = (at - left).astype("f")[:, None]
                if len(at) > len(labels[i]) + 4:
                    a = a[left] * (1 - weight) + a[left + 1] * weight
            signals.append(a)
        sizes = [len(a) for a in signals]
        x = np.zeros((len(ids), max(sizes), 70), dtype="f")
        y = []
        for j, (i, a) in enumerate(zip(ids, signals)):
            x[j, : len(a)] = a
            y.extend(labels[i])
        x = (torch.as_tensor(x, device=device) - data_mean) / data_scale
        if training:
            x = x + 0.05 * torch.randn_like(x)
            for j in range(len(ids)):
                if rng.random() < 0.45:
                    start = int(rng.integers(0, 25))
                    x[j, :, start : start + 4] = 0
                if rng.random() < 0.35:
                    start = int(rng.integers(0, max(1, sizes[j] - 4)))
                    x[j, start : start + 4] = 0
        logits = net(x).log_softmax(-1).transpose(0, 1).contiguous().cpu()
        return F.ctc_loss(
            logits,
            torch.tensor(y, dtype=torch.long),
            sizes,
            [len(labels[i]) for i in ids],
            zero_infinity=True,
        )

    log = Path(str(args.output) + ".tsv")
    best = float("inf")
    check_ids = held_ids[:120]
    if args.rate_jitter:
        check_ids = []
        for group in source_groups:
            candidates = [i for i in held_ids if groups[i] == group]
            check_ids.extend(
                sorted(
                    candidates,
                    key=lambda i: hashlib.sha256(rows[i]["path"].split("/")[-1].encode()).digest(),
                )[:28]
            )
    output_training = args.output.with_suffix(".training.tsv")
    with output_training.open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(("id", "group", "text", "split"))
        for i, r in enumerate(rows):
            w.writerow((Path(r["path"]).stem, r["group"], r["text"], "dev" if valid_id(r) else "train"))
    for step in range(1, args.steps + 1):
        group = rng.choice(source_groups, p=mass)
        pool = by_source[group]
        # Similar-length batches reduce wasted time on padding audiobook excerpts.
        ids = rng.choice(pool, size=args.batch * 3, replace=True)
        ids = sorted(ids, key=lambda i: len(features[i]))
        start = int(rng.integers(0, len(ids) - args.batch + 1))
        ids = ids[start : start + args.batch]
        for pg in opt.param_groups:
            pg["lr"] = args.lr * (0.30 + 0.70 * (1 + np.cos(np.pi * step / args.steps)) / 2)
        net.train()
        loss = batch(ids, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        opt.step()
        if step % args.check_every == 0 or step == args.steps:
            net.eval()
            with torch.no_grad():
                dev = np.mean(
                    [float(batch(check_ids[j : j + 8], False)) for j in range(0, len(check_ids), 8)]
                )
            print(step, round(float(loss.detach()), 3), round(dev, 3), flush=True)
            with log.open("a") as f:
                f.write(f"{step}\t{dev}\n")
            if dev <= best:
                best = dev
                weights = {k: v.detach().cpu().numpy().astype("f") for k, v in net.state_dict().items()}
                tmp = args.output.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    **weights,
                    mean=mean,
                    scale=scale,
                    alphabet=alphabet,
                    dilations=spelling.DILATIONS,
                )
                tmp.replace(args.output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("cache", type=Path)
    p.add_argument("manifests", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    t = sub.add_parser("train")
    t.add_argument("cache", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--resume", type=Path)
    t.add_argument("--units", choices=("letters", "phones"), default="letters")
    t.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    t.add_argument("--threads", type=int, default=2)
    t.add_argument("--batch", type=int, default=12)
    t.add_argument("--steps", type=int, default=1200)
    t.add_argument("--width", type=int, default=80)
    t.add_argument("--check-every", type=int, default=100)
    t.add_argument("--seed", type=int, default=731)
    t.add_argument("--lr", type=float, default=0.0014)
    t.add_argument("--blocked", type=Path)
    t.add_argument("--salt", default="")
    t.add_argument("--rate-jitter", action="store_true")
    p.add_argument("--arctic-text", type=Path)
    t.add_argument("--release-stage", choices=["warm", "full"])
    args = cli.parse_args()
    (prepare if args.cmd == "prepare" else train)(args)
