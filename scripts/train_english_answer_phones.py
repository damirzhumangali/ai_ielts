"""Train the English IELTS acoustic readout on transcript-aligned and manually labeled human speech."""

import argparse
import csv
import gzip
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_phone_model as acoustic
import multispeaker_acoustic
import starter
import word_dictation
from scripts.train_multispeaker import LABELS, SILENCE, UNKNOWN, align


def decode(path):
    if path.suffix.lower() == ".wav":
        return starter.read_wav(path.read_bytes(), max_seconds=35)
    import imageio_ffmpeg

    raw = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype="<i2").astype("f") / 32768


def transcription_hash(text):
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.casefold().replace("’", "'"))
    return hashlib.sha256(("sam-ielts-v2-blind/" + " ".join(words)).encode()).hexdigest()


def prepare(args):
    excluded = set(args.exclude_text_hashes.read_text().splitlines()) if args.exclude_text_hashes else set()
    if excluded and args.arctic and not args.arctic_text:
        raise ValueError("Pass --arctic-text to check ARCTIC prompt transcriptions against the exclusions.")
    prompts = {}
    if args.arctic_text:
        prompts = dict(
            re.findall(r'^\(\s*(arctic_[ab]\d+)\s+"(.*?)"\s*\)', args.arctic_text.read_text(), re.MULTILINE)
        )
    selected = []
    cache = args.cache
    cache.mkdir(exist_ok=True, parents=True)
    for folder in args.arctic:
        for lab in sorted((folder / "lab").glob("arctic_*.lab")):
            dst = cache / ("arctic-" + folder.name + "-" + lab.stem + ".npz")
            number = int(lab.stem[-4:])
            # Preserve the original project's held-out prompt numbers.
            if number % 8 == 0 or number % 16 == 1:
                continue
            digest = transcription_hash(prompts[lab.stem]) if prompts else ""
            if digest in excluded:
                continue
            selected.append((dst.stem, digest))
            if dst.is_file():
                continue
            x = decode(folder / "wav" / (lab.stem + ".wav"))
            z = acoustic.features(starter._spectrum(x))
            rows = [r.split() for r in lab.read_text().splitlines() if len(r.split()) == 3]
            ends = np.array([float(r[0]) for r in rows])
            phones = [LABELS.index(r[2]) if r[2] in LABELS else UNKNOWN for r in rows] + [UNKNOWN]
            y = np.array(phones, dtype="i2")[np.searchsorted(ends, np.arange(len(z)) * 0.01)]
            np.savez(dst, x=z.astype("f2"), y=y)
    for manifest in args.manifest:
        with manifest.open() as stream:
            for index, row in enumerate(csv.DictReader(stream, delimiter="\t")):
                group = row["group"]
                src = Path(row["path"])
                dst = cache / (group + "-" + src.stem + ".npz")
                digest = transcription_hash(row["text"])
                if digest in excluded:
                    continue
                selected.append((dst.stem, digest))
                if dst.exists():
                    continue
                words = re.findall(r"[a-z]+(?:'[a-z]+)*", row["text"].lower().replace("’", "'"))
                if not words or len(words) > 65:
                    continue
                x = decode(src)
                if not 6000 <= len(x) <= 30 * 16000:
                    continue
                spectrum = starter._spectrum(x)
                primary = word_dictation._acoustic_frames(spectrum, word_dictation._acoustic_model())
                alternate = multispeaker_acoustic.scores(spectrum)
                y, fit = align(0.5 * primary + 0.5 * alternate, words)
                if fit > 1.6 or (y == UNKNOWN).mean() > 0.12:
                    continue
                np.savez(dst, x=acoustic.features(spectrum).astype("f2"), y=y.astype("i2"))
                if index % 250 == 0:
                    print("alignment", group, index, flush=True)

    if args.selection:
        args.selection.write_text(
            "".join(
                f"{key}\t{digest}\n" for key, digest in sorted(selected) if (cache / (key + ".npz")).exists()
            )
        )


def create_network(torch):
    nn = torch.nn

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList()
            for index, dilation in enumerate(acoustic.DILATIONS):
                size = 7 if not index else 3
                self.blocks.append(
                    nn.Sequential(
                        nn.Conv1d(
                            41 if not index else 104,
                            104,
                            size,
                            dilation=dilation,
                            padding=(size // 2) * dilation,
                        ),
                        nn.BatchNorm1d(104),
                        nn.ReLU(),
                        nn.Dropout(0.08),
                    )
                )
            self.phone = nn.Conv1d(104, len(LABELS), 1)
            self.state = nn.Conv1d(104, 2 * len(LABELS), 1)
            self.ctc = nn.Conv1d(104, len(LABELS) + 1, 1)

        def forward(self, x):
            for i, layer in enumerate(self.blocks):
                changed = layer(x)
                x = changed if i == 0 else 0.65 * x + changed
            return self.phone(x), self.state(x), self.ctc(x)

    return Network()


def export(net, mean, scale, destination):
    weights = {
        "mean": mean,
        "scale": scale,
        "labels": np.array(LABELS),
        "head": net.phone.weight.detach().cpu().numpy()[:, :, 0].T,
        "head_bias": net.phone.bias.detach().cpu().numpy(),
    }
    for index, layer in enumerate(net.blocks):
        conv, bn = layer[:2]
        gain = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().cpu().numpy()
        weights[f"w{index}"] = (conv.weight.detach().cpu().numpy() * gain[:, None, None]).transpose(2, 1, 0)
        weights[f"b{index}"] = (
            conv.bias - bn.running_mean
        ).detach().cpu().numpy() * gain + bn.bias.detach().cpu().numpy()
    temp = destination.with_suffix(".partial.npz")
    np.savez_compressed(temp, **weights)
    temp.replace(destination)


def train(args):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    rng = np.random.default_rng(args.seed)
    net = create_network(torch).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.012)
    entries = []
    groups = {}
    selected = None
    if args.selection:
        opener = gzip.open if args.selection.suffix == ".gz" else open
        with opener(args.selection, "rt", encoding="utf-8") as rows:
            selected = {row.rstrip("\n").split("\t", 1)[0] for row in rows if row.strip()}
        missing = selected - {path.stem for path in args.cache.glob("*.npz")}
        if missing:
            raise ValueError(f"Missing {len(missing)} selected utterances in {args.cache}.")
    for path in sorted(args.cache.glob("*.npz")):
        if selected is not None and path.stem not in selected:
            continue
        with np.load(path) as data:
            x = data["x"]
            y = data["y"]
        if len(x) < 55:
            continue
        group = path.name.partition("-")[0]
        groups.setdefault(group, []).append(len(entries))
        p = np.zeros(len(y), "i2")
        starts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1]
        ends = np.r_[starts[1:], len(y)]
        for start, stop in zip(starts, ends):
            p[(start + stop + 1) // 2 : stop] = 1
        entries.append((x, y, p))
    chosen = rng.choice(len(entries), min(1200, len(entries)), replace=False)
    sample = np.concatenate([entries[i][0][::8] for i in chosen]).astype("f")
    mean = sample.mean(0)
    scale = np.maximum(sample.std(0), 0.25)
    print(
        "Training",
        {k: len(v) for k, v in groups.items()},
        "frames",
        sum(len(x) for x, _, _ in entries),
        flush=True,
    )
    steps = args.steps
    segment = 104
    names = list(groups)
    priors = np.array(
        [{"arctic": 0.20, "libri": 0.32, "fleurs": 0.23, "ocean": 0.25}.get(k, 0.15) for k in names]
    )
    priors /= priors.sum()
    frequency = np.arange(40)
    for step in range(steps):
        xs = []
        ys = []
        ps = []
        for group in rng.choice(names, args.batch, p=priors):
            x, y, p = entries[rng.choice(groups[group])]
            speed = rng.uniform(0.83, 1.18) if rng.random() < 0.68 else 1.0
            take = int(np.ceil(segment * speed))
            start = rng.integers(max(1, len(x) - take + 1))
            t = np.minimum(len(x) - 1, start + np.arange(segment) * speed)
            left = t.astype("i4")
            right = np.minimum(len(x) - 1, left + 1)
            f = x[left].astype("f") + (t - left)[:, None] * (x[right].astype("f") - x[left])
            ind = np.minimum(len(x) - 1, np.rint(t).astype("i4"))
            if rng.random() < 0.70:
                idx = np.clip(frequency * rng.uniform(0.89, 1.11) + rng.uniform(-1.0, 1.0), 0, 39)
                a = idx.astype("i4")
                b = np.minimum(39, a + 1)
                f[:, :40] = f[:, a] + (idx - a) * (f[:, b] - f[:, a])
            f = (f - mean) / scale
            if rng.random() < 0.42:
                low = rng.integers(0, 36)
                f[:, low : low + rng.integers(1, 6)] = 0.0
            xs.append(f.T)
            ys.append(y[ind])
            ps.append(p[ind])
        x = torch.from_numpy(np.stack(xs).astype("f")).to(args.device)
        y = torch.from_numpy(np.stack(ys).astype("i8")).to(args.device)
        p = torch.from_numpy(np.stack(ps).astype("i8")).to(args.device)
        if step > steps * 0.8:
            opt.param_groups[0]["lr"] = 0.00035
        elif step > steps * 0.52:
            opt.param_groups[0]["lr"] = 0.0008
        phone, state, ctc = net(x)
        phone = phone[:, :, 6:-6]
        state = state[:, :, 6:-6]
        y = y[:, 6:-6]
        p = p[:, 6:-6]
        loss = F.cross_entropy(phone, y, label_smoothing=0.015) + 0.40 * F.cross_entropy(
            state, (2 * y + p).masked_fill(y < 0, UNKNOWN), label_smoothing=0.015
        )
        if step % 3 == 0:
            sequence = [
                row[(row >= 0) & (row != SILENCE)] for row in (torch.unique_consecutive(z) for z in y.cpu())
            ]
            lengths = torch.tensor([len(z) for z in sequence])
            lp = ctc[:, :, 6:-6].log_softmax(1).permute(2, 0, 1).cpu().contiguous()
            aux = F.ctc_loss(
                lp,
                torch.cat(sequence),
                torch.full_like(lengths, lp.shape[0]),
                lengths,
                blank=len(LABELS),
                zero_infinity=True,
            )
            loss = loss + 0.3 * aux.to(args.device)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        opt.step()
        if (step + 1) % 250 == 0 or step + 1 == steps:
            export(net, mean, scale, args.output)
            print("step", step + 1, "loss", round(float(loss.detach().cpu()), 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    p = subs.add_parser("prepare")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--arctic", type=Path, nargs="*", default=[])
    p.add_argument("--manifest", type=Path, action="append", default=[])
    p.add_argument("--exclude-text-hashes", type=Path)
    p.add_argument("--arctic-text", type=Path)
    p.add_argument("--selection", type=Path)
    p = subs.add_parser("train")
    p.add_argument("--selection", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=36)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=1741)
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else train)(args)
