"""Train Sam's acoustic encoder on labeled local speech features with CTC and an attention decoder.

Each JSONL row has key, group, speaker, text, split and path (a [time,70] NumPy
matrix). Packed uint8 rows also need offset, length and a sibling scale.npz
containing low and step. Optional meeting/begin/end metadata permits joining
adjacent turns of a single speaker during training. No remote services are used.
"""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import copy
import gzip
import hashlib
import json
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments" / "english-spontaneous"
sys.path[:0] = [str(ARCHIVE), str(ROOT)]
from net import BPE, LocalEncoder, Network
from english_extended_units import ExtendedNetwork, WordUnits, aligned_unit_loss
import english_spelling as spelling
import english_phone_ctc as phone

BUCKETS = [48, 96, 160, 240, 352, 480, 704, 1008]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_manifest(path, feature_root):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as source:
        if path.name.removesuffix(".gz").endswith(".json"):
            rows = json.load(source)
        else:
            rows = [json.loads(line) for line in source if line.strip()]
    for row in rows:
        if "path" in row and not Path(row["path"]).is_absolute():
            row["path"] = str(feature_root / row["path"])
    return rows


def exclusions(paths):
    return {
        line.strip()
        for path in paths
        for line in path.read_text().splitlines()
        if line.strip()
    }


def aliases(speaker):
    name = speaker.lower()
    return {
        speaker,
        name,
        name.replace("ascend-", "asc-"),
        name.replace("asc-", "ascend-"),
        name.replace("asc-", "ASCEND-"),
        name.replace("speechocean-", "ocean-"),
        name.replace("ocean-", ""),
        name.replace("speechocean-", ""),
    }


def load_data(args):
    dev = [
        r
        for p in args.development
        for r in read_manifest(p, args.feature_root)
        if r.get("split", "dev") in {"dev", "tune", "validation", "development"}
    ]
    held_speakers = exclusions(args.held_speakers)
    blocked = exclusions(args.held_texts)
    for r in dev:
        r["text"] = spelling.normalize(r["text"])
        blocked.add(digest(r["text"]))
        held_speakers.update(digest(s) for s in aliases(r["speaker"]))
    selected = {}
    for f in args.training:
        for r in read_manifest(f, args.feature_root):
            r["text"] = spelling.normalize(r["text"])
            if r.get("split") != "train" or not r["text"] or "unk" in r["text"].split():
                continue
            if digest(r["text"]) in blocked or any(
                digest(s) in held_speakers for s in aliases(r["speaker"])
            ):
                continue
            selected[r["key"]] = r
    rows = list(selected.values())
    # Same-speaker neighboring segments supply training examples for natural pacing and clause boundaries.
    sessions = defaultdict(list)
    for r in rows:
        if "begin" in r and "end" in r and "meeting" in r:
            sessions[(r["meeting"], r["speaker"])].append(r)
    joined = []
    for group in sessions.values():
        group.sort(key=lambda r: float(r["begin"]))
        for k, left in enumerate(group[:-1]):
            parts = [left]
            start = float(left["begin"])
            for right in group[k + 1 : k + 4]:
                gap = float(right["begin"]) - float(parts[-1]["end"])
                if not -0.02 <= gap <= 0.35 or float(right["end"]) - start > 14.0:
                    break
                parts.append(right)
                text = " ".join(r["text"] for r in parts)
                if (
                    9 <= len(text.split()) <= 40
                    and 3.8 <= float(right["end"]) - start
                    and digest(text) not in blocked
                ):
                    if not (len(parts) == 2 and len(parts[0]["text"].split()) >= 14):
                        joined.append(
                            dict(
                                key="join-" + "+".join(r["key"] for r in parts),
                                text=text,
                                group="joined",
                                speaker=left["speaker"],
                                split="train",
                                pieces=[r["key"] for r in parts],
                            )
                        )
                    break
    rows.extend(joined)
    print(
        "Training utterances:",
        len(rows),
        "including neighboring-turn joins:",
        len(joined),
        flush=True,
    )
    return rows, dev


@lru_cache(maxsize=24)
def packed(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


@lru_cache(maxsize=8)
def quantizer(folder):
    with np.load(Path(folder) / "scale.npz", allow_pickle=False) as q:
        return q["low"], q["step"]


def observations(r):
    if "offset" not in r:
        return np.load(r["path"], allow_pickle=False)
    start = int(r["offset"])
    frames = packed(r["path"])[start : start + int(r["length"])]
    if np.issubdtype(frames.dtype, np.floating):
        return frames.astype("f", copy=False)
    low, step = quantizer(Path(r["path"]).parent)
    return frames.astype("f") * step + low


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training", type=Path, nargs="+", required=True)
    ap.add_argument("--development", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--feature-root",
        type=Path,
        default=Path.cwd(),
        help="Base directory for feature paths in the manifests",
    )
    ap.add_argument(
        "--initial",
        type=Path,
        help="Own earlier acoustic checkpoint in portable npz format",
    )
    ap.add_argument("--held-texts", type=Path, nargs="*", default=[])
    ap.add_argument("--held-speakers", type=Path, nargs="*", default=[])
    ap.add_argument("--balance-units", action="store_true", help="Balance aligned unit identities by training frequency")
    ap.add_argument("--aligned-units", action="store_true", help="Teach mixed word/subword labels using the existing BPE emissions as alignments")
    ap.add_argument("--word-units", type=int, default=0, help="Train an additional mixed word/subword CTC head")
    ap.add_argument("--extra-layers", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1900)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=0.00031)
    ap.add_argument("--seed", type=int, default=134212)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    if args.steps < 1 or args.batch < 1:
        ap.error("Positive steps and batch size are required")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rows, dev = load_data(args)
    dev = [r for r in dev if len(observations(r)) <= BUCKETS[-1]]
    if not rows or not dev:
        raise ValueError("At least one training and development example is required")
    config = json.loads((ARCHIVE / "tokenizer.json").read_text())
    tok = BPE(merges=config["merges"])
    words = []
    layers = config["layers"] + args.extra_layers
    if args.initial:
        with np.load(args.initial, allow_pickle=False) as previous:
            if "unit_vocabulary" in previous:
                words = previous["unit_vocabulary"].tolist()
                layers = sum(k.endswith(".qkv.weight") for k in previous.files) + args.extra_layers
    if not words and args.word_units:
        words = list(WordUnits.fit(tok, (r["text"] for r in rows), args.word_units).words)
    net = (ExtendedNetwork(tok, words, config["width"], layers) if words else
           Network(len(tok.labels), config["width"], layers))
    with np.load(ROOT / "models" / "english_spelling.npz") as d:
        mean, scale = d["mean"], d["scale"]
    if args.initial:
        with np.load(args.initial, allow_pickle=False) as saved:
            state = {k: torch.from_numpy(saved[k]) for k in net.state_dict() if k in saved}
            if isinstance(net, ExtendedNetwork):
                net.warm_start(state)
            else:
                net.load_state_dict(state)
            mean, scale = saved["obs_mean"], saved["obs_scale"]
    net.to(args.device)
    net.train()
    ema = copy.deepcopy(net).eval()
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.008
    )
    dev = sorted(
        dev, key=lambda r: hashlib.sha256(("validation/" + r["key"]).encode()).digest()
    )
    data = rows + dev
    positions = defaultdict(list)
    lookup = {r["key"]: r for r in data}
    lengths = []
    def features(r):
        if "pieces" in r:
            return np.concatenate([observations(lookup[k]) for k in r["pieces"]])
        return observations(r)
    def frame_count(r):
        if "pieces" in r:
            return sum(frame_count(lookup[k]) for k in r["pieces"] if k in lookup)
        if "length" in r:
            return int(r["length"])
        return len(packed(r["path"]))

    for i, r in enumerate(data):
        enc = tok.encode(r["text"])
        r["tok"] = enc
        r["chars"] = [spelling.SYMBOLS[c] for c in r["text"]]
        r["phones"] = phone.encode(r["text"]) or []
        if words:
            r["units"] = net.units.encode(r["text"])
            r["unit_spans"] = []
            cursor = 0
            for word in r["text"].split():
                parts = tok.encode_word(word)
                if word in net.units.ids:
                    r["unit_spans"].append((net.units.ids[word], cursor, cursor + len(parts)))
                else:
                    r["unit_spans"].extend((v, cursor + j, cursor + j + 1)
                                         for j, v in enumerate(parts))
                cursor += len(parts)
        for name in ("tok", "phones", "chars", *(["units"] if words else [])):
            seq = r[name]
            # A repeated CTC label needs an extra blank frame between occurrences.
            r[name + "_frames"] = len(seq) + sum(a == b for a, b in zip(seq, seq[1:]))
        n = frame_count(r)
        lengths.append(n)
        if i >= len(rows):
            continue
        if any(k not in lookup for k in r.get("pieces", [])):
            continue
        if n < r["chars_frames"] or n > 930 or len(enc) > 132:
            continue
        b = next(
            j for j, t in enumerate(BUCKETS)
            if t >= min(1008, round(n * 1.10) + 1)
        )
        positions[r["group"], b].append(i)
    unit_weights = None
    if words and args.balance_units:
        eligible = [i for indices in positions.values() for i in indices]
        counts = np.bincount([u for i in eligible for u in data[i]["units"]],
                             minlength=len(net.units.labels))[1:]
        # Temper the frequency correction so repeated short words remain
        # learnable and rare content units get useful gradient on their frames.
        frequency = np.maximum(counts, 1)
        weights = np.clip((np.median(frequency) / frequency) ** .25, .55, 2.0)
        unit_weights = torch.tensor(weights.astype("f"), device=args.device)
    m = torch.tensor(mean, device=args.device)
    sc = torch.tensor(scale, device=args.device)
    bos = len(tok.labels)
    eos = bos + 1
    mass = {
        "ami": 0.36,
        "ascend": 0.035,
        "edacc": 0.36,
        "joined": 0.15,
        "ocean": 0.06,
        "voxpopuli": 0.24,
        "interview-long": 0.22,
        "libri": 0.10,
        "fleurs": 0.025,
        "arctic-bdl": 0.017,
        "arctic-slt": 0.017,
    }
    group_list = sorted(set(g for g, b in positions))
    if "regional" in group_list:
        mass.update(ami=0.27, regional=0.35, edacc=0.21, joined=0.10)
    if not group_list:
        raise ValueError("No eligible training examples after CTC frame/label limits")
    gm = np.array([mass.get(g, 0.10) for g in group_list])
    gm /= gm.sum()
    bucket = {}
    for g in group_list:
        bins = [j for t, j in positions if t == g]
        v = np.array(
            [
                len(positions[g, j]) ** 0.86 * (1.35 if 2 <= j <= 4 else 0.80)
                for j in bins
            ]
        )
        bucket[g] = (bins, v / v.sum())
    print(
        "rows",
        len(rows),
        "groups",
        [
            (g, sum(len(v) for (a, b), v in positions.items() if g == a))
            for g in group_list
        ],
        "params",
        sum(n.numel() for n in net.parameters()),
        "labels",
        len(tok.labels),
        flush=True,
    )
    # Soft frame alignments from an earlier independently trained project phoneme network.
    teacher = LocalEncoder()
    teacher.head = nn.Linear(80, len(phone.LABELS))
    with np.load(
        ROOT / "models/english_conversation_phones.npz", allow_pickle=False
    ) as f:
        teacher.load_state_dict(
            {k: torch.tensor(f[k].astype("f")) for k in teacher.state_dict()}
        )
    teacher = teacher.to(args.device).eval()
    teacher.requires_grad_(False)

    def batch(idx, padded, aug):
        b = len(idx)
        x = np.zeros((b, padded, 70), "f")
        ls = []
        max_tok = max(len(data[i]["tok"]) for i in idx) + 1
        lm_size = 8 * ((max_tok + 7) // 8)
        ins = np.zeros((b, lm_size), "i8")
        ys = np.full((b, lm_size), -100, "i8")
        ys[:, 0] = eos
        for j, i in enumerate(idx):
            v = features(data[i]).astype("f")
            if aug and rng.random() < 0.5:
                at = np.arange(0, len(v) - 1, rng.uniform(0.88, 1.16))
                k = at.astype("i")
                q = (at - k)[:, None].astype("f")
                if len(k) >= data[i]["chars_frames"] and len(k) <= padded:
                    v = v[k] * (1 - q) + v[k + 1] * q
            v = v[:padded]
            x[j, : len(v)] = v
            ls.append(len(v))
            tar = data[i]["tok"]
            ins[j, : len(tar) + 1] = [bos, *tar]
            ys[j, : len(tar) + 1] = [*tar, eos]
        obs = (torch.tensor(x, device=args.device) - m) / sc
        target = None
        if aug:
            mask = (
                torch.arange(padded, device=args.device)[None, :]
                < torch.tensor(ls, device=args.device)[:, None]
            )[:, :, None].float()
            with torch.no_grad():
                target = (teacher.head(teacher(obs, mask)) / 1.30).softmax(-1)
            obs = obs + 0.05 * torch.randn_like(obs)
            for j, n in enumerate(ls):
                if rng.random() < 0.60:
                    obs[j, :, :28] = (
                        obs[j, :, :28] * float(rng.uniform(0.88, 1.15))
                        + torch.randn(28, device=args.device) * 0.10
                    )
                if rng.random() < 0.7:
                    off = rng.integers(0, 28)
                    obs[j, :, off : off + rng.integers(2, 7)] = 0
                if rng.random() < 0.7 and n >= 25:
                    span = rng.integers(2, min(13, n // 7))
                    off = rng.integers(0, n - span)
                    obs[j, off : off + span] = 0
        active = net if aug else ema
        a, w, p, lm, memory = active(
            obs,
            torch.tensor(ls, device=args.device),
            torch.tensor(ins, device=args.device),
        )
        losses = []
        units = active.unit_head(memory) if words else None
        if aug and args.aligned_units and words:
            losses.append(.35 * aligned_unit_loss(units, w, idx, ls, data, unit_weights).cpu())
        for name, logits, weight in [
            ("chars", a, 0.52),
            ("tok", w, 0.55),
            ("phones", p, 0.19),
            *([("units", units, 0.52)] if words else []),
        ]:
            use = [j for j, i in enumerate(idx) if data[i][name] and ls[j] >= data[i][name + "_frames"]]
            targets = [data[idx[j]][name] for j in use]
            if not use:
                continue
            lp = logits[use].log_softmax(-1).transpose(0, 1).contiguous().cpu()
            losses.append(
                weight
                * F.ctc_loss(
                    lp,
                    torch.LongTensor([n for seq in targets for n in seq]),
                    [ls[j] for j in use],
                    [len(s) for s in targets],
                    reduction="sum",
                    zero_infinity=False,
                ) / sum(map(len, targets))
            )
        aux = F.cross_entropy(
            lm.permute(0, 2, 1),
            torch.tensor(ys, device=args.device),
            label_smoothing=0.05,
        )
        loss = sum(losses) + 0.30 * aux.cpu()
        if target is not None:
            confidence = (1.10 - target[:, :, 0]) * mask[:, :, 0]
            divergence = F.kl_div(
                (p / 1.30).log_softmax(-1), target, reduction="none"
            ).sum(-1)
            loss += (
                0.18 * (confidence * divergence).sum().cpu() / confidence.sum().cpu()
            )
        return loss

    best = 1e9
    for step in range(1, args.steps + 1):
        g = rng.choice(group_list, p=gm)
        bins, p = bucket[g]
        k = rng.choice(bins, p=p)
        pad = BUCKETS[k]
        count = args.batch if pad <= 352 else max(4, args.batch // 2)
        ix = rng.choice(positions[g, k], count)
        lr = (
            args.lr
            * min(1.0, step / (30 if args.initial else 75))
            * (0.35 + 0.65 * (1 + math.cos(math.pi * step / args.steps)) / 2)
        )
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = batch(ix, pad, True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        opt.step()
        if step % 8 == 0 or step == args.steps:
            with torch.no_grad():
                for ew, w in zip(ema.parameters(), net.parameters()):
                    ew.lerp_(w, 0.045 if step > 160 else 0.12)
        if step % 200 == 0 or step == args.steps:
            net.eval()
            dv = []
            with torch.no_grad():
                for i in range(len(rows), min(len(data), len(rows) + 90), 6):
                    idx = list(range(i, min(i + 6, len(rows) + 90, len(data))))
                    pad = next(
                        q for q in BUCKETS if q >= max(lengths[j] for j in idx)
                    )
                    dv.append(float(batch(idx, pad, False)))
            metric = float(np.mean(dv))
            print(step, "development loss", round(metric, 4), flush=True)
            if metric < best:
                best = metric
                args.output.parent.mkdir(parents=True, exist_ok=True)
                tmp = args.output.with_suffix(".part.npz")
                np.savez_compressed(
                    tmp,
                    **{
                        k: v.detach().cpu().numpy() for k, v in ema.state_dict().items()
                    },
                    obs_mean=mean,
                    obs_scale=scale,
                    training_step=np.array(step),
                    training_dev_loss=np.array(metric),
                    training_seed=np.array(args.seed),
                    **({"unit_vocabulary": np.asarray(words)} if words else {}),
                )
                tmp.replace(args.output)
            net.train()


if __name__ == "__main__":
    main()
