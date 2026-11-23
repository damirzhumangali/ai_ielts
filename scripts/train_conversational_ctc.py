"""Learn open word/phoneme CTC with conversational and read recordings."""

from collections import Counter
from pathlib import Path
import argparse, csv, gzip, hashlib, sys, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_phone_ctc as pc
import english_spelling as sp

RECORDS = ROOT / "data/english_conversational_ctc_records.tsv.gz"


class Network(nn.Module):
    def __init__(self, n, recurrent=False):
        super().__init__()
        self.input = nn.Linear(70, 80)
        self.blocks = nn.ModuleList(nn.Linear(240, 80) for d in sp.DILATIONS)
        self.norms = nn.ModuleList(nn.LayerNorm(80) for _ in sp.DILATIONS)
        self.qkv = nn.Linear(80, 240)
        self.context = nn.Linear(80, 80)
        self.cnorm = nn.LayerNorm(80)
        self.head = nn.Linear(80, n)
        self.rnn = (
            nn.GRU(80, 64, batch_first=True, bidirectional=True) if recurrent else None
        )
        if recurrent:
            self.bridge = nn.Linear(128, 80)

    def forward(self, x, lens):
        x = F.relu(self.input(x))
        for block, norm, d in zip(self.blocks, self.norms, sp.DILATIONS):
            p = F.pad(x, (0, 0, d, d))
            x = x + 0.6 * F.relu(
                norm(block(torch.cat([p[:, : -2 * d], x, p[:, 2 * d :]], -1)))
            )
        n, t, w = x.shape
        q, k, v = self.qkv(x).reshape(n, t, 3, 4, 20).permute(2, 0, 3, 1, 4).unbind(0)
        at = torch.arange(t, device=x.device)
        rel = (at[:, None] - at[None, :]).abs()[None, None, :, :]
        bias = torch.tensor([0.12, 0.05, 0.025, 0.008], device=x.device)[
            None, :, None, None
        ]
        scores = q @ k.transpose(-2, -1) / math.sqrt(20.0) - rel * bias
        scores = scores.masked_fill(
            at[None, None, None, :] >= lens[:, None, None, None], -1e4
        )
        y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(n, t, w)
        x = x + 0.4 * self.context(self.cnorm(y))
        if self.rnn is not None:
            x = x + 0.5 * self.bridge(self.rnn(x)[0])
        return self.head(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("mixed", "phones", "broader", "final"))
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--features",
        nargs="+",
        required=True,
        type=Path,
        help="Directories containing the per-recording 70-dimensional NPY observations",
    )
    ap.add_argument(
        "--resume", type=Path, help="Initialize using this local project checkpoint"
    )
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    mixed = args.stage == "mixed"
    extended = args.stage in ("broader", "final")
    args.steps = 3000 if mixed else (1450 if extended else 2000)
    args.batch = 20 if mixed else 16
    args.lr = 0.0011 if mixed else (0.00055 if extended else 0.00085)
    args.seed = 23716 if extended else 2714
    args.units = 280
    if args.stage == "final":
        args.steps, args.lr, args.seed = 700, 0.00045, 4951
    stop = 1650 if mixed else (args.steps if extended else 900)
    if extended and args.resume is None:
        ap.error(
            "The broader and final stages require --resume from the preceding local stage."
        )
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    paths = {}
    for folder in args.features:
        for path in folder.rglob("*.npy"):
            paths[path.stem] = path
    with gzip.open(RECORDS, "rt") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    stages = {
        "mixed": {"original"},
        "phones": {"original", "extended"},
        "broader": {"original", "extended", "broader"},
        "final": {"original", "extended", "broader", "final"},
    }[args.stage]
    rows = [r for r in rows if r["stage"] in stages]
    for row in rows:
        key = row["key"]
        candidate = paths.get(key) or paths.get("ami-" + key)
        if (
            not candidate
            or hashlib.sha256(candidate.read_bytes()).hexdigest()
            != row["features_sha256"]
        ):
            raise ValueError("Supply the release acoustic observations for " + key)
        row["path"] = str(candidate)
    train = [r for r in rows if r["split"] == "train"]
    counts = Counter()
    for r in train:
        for w in r["text"].split():
            counts[w] += 3 if r["group"] in {"ascend", "ami", "coraal"} else 1
    vocab = (
        [w for w, n in counts.most_common(args.units) if len(w) < 18] if mixed else []
    )
    ids = {w: i + len(pc.LABELS) for i, w in enumerate(vocab)}
    for r in rows:
        ws = r["text"].split()
        r["tokens"] = [(ids.get(w), pc.pronunciation_ids(w)) for w in ws]
    rows = [r for r in rows if all(a is not None or b for a, b in r["tokens"])]
    X = [np.load(r["path"]) for r in rows]
    n = len(pc.LABELS) + len(vocab)
    device = torch.device(args.device)
    net = Network(n, recurrent=not mixed)
    with np.load(args.resume or ROOT / "models/english_conversation_phones.npz") as d:
        wts = net.state_dict()
        for key in wts:
            if key not in d:
                continue
            value = torch.tensor(d[key].astype("f"))
            if tuple(wts[key].shape) == tuple(value.shape):
                wts[key] = value
            elif key.startswith("head."):
                wts[key][: len(value)] = value
        net.load_state_dict(wts)
        mean = d["mean"]
        scale = d["scale"]
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0006)
    m = torch.tensor(mean, device=device)
    s = torch.tensor(scale, device=device)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["group"], r["split"]), []).append(i)
    mass_dict = {
        "ascend": 0.36,
        "ami": 0.31,
        "coraal": 0.13,
        "libri": 0.13,
        "fleurs": 0.05,
        "ocean": 0.10,
    }
    if not mixed:
        mass_dict = (
            {"ascend": 0.23, "ami": 0.39, "libri": 0.14, "fleurs": 0.045, "ocean": 0.12}
            if not extended
            else {
                "ascend": 0.21,
                "ami": 0.52,
                "libri": 0.10,
                "fleurs": 0.04,
                "ocean": 0.08,
            }
        )
    pools = {
        group: np.array(v) for (group, split), v in groups.items() if split == "train"
    }
    keys = sorted(pools)
    mass = np.array([mass_dict.get(g, 0.035) for g in keys])
    mass /= mass.sum()
    dv = []
    for (g, split), v in groups.items():
        if split == "train":
            continue
        limit = 28 if g in ("ami", "ascend", "coraal") else 8
        dv.extend(
            sorted(v, key=lambda i: hashlib.sha256(rows[i]["key"].encode()).digest())[
                :limit
            ]
        )

    def batch(ix, aug):
        seq = []
        tg = []
        full = []
        n1 = []
        n2 = []
        ll = []
        for i in ix:
            a = X[i].astype("f")
            tokens = rows[i]["tokens"]
            if aug and rng.random() < 0.45:
                at = np.arange(0, len(a) - 1, rng.uniform(0.84, 1.17))
                k = at.astype("i")
                q = (at - k).astype("f")[:, None]
                if len(at) > len(tokens) * 2 + 2:
                    a = a[k] * (1 - q) + a[k + 1] * q
            seq.append(a)
            ll.append(len(a))
            targets = []
            phones = []
            for word, pron in tokens:
                if targets:
                    targets.append(1)
                if phones:
                    phones.append(1)
                if word is not None and (not pron or not aug or rng.random() > 0.10):
                    targets.append(word)
                else:
                    targets.extend(pron)
                if pron:
                    phones.extend(pron)
                else:
                    phones.append(word)
            tg.extend(targets)
            full.extend(phones)
            n1.append(len(targets))
            n2.append(len(phones))
        padded = ((max(ll) + 31) // 32) * 32 if extended else max(ll)
        x = np.zeros((len(ix), padded, 70), "f")
        for j, a in enumerate(seq):
            x[j, : len(a)] = a
        signal = (torch.as_tensor(x, device=device) - m) / s
        if aug:
            signal += 0.075 * torch.randn_like(signal)
            for j in range(len(ix)):
                if rng.random() < 0.4:
                    b = rng.integers(0, 29)
                    signal[j, :, b : b + 5] = 0
        logits = net(signal, torch.tensor(ll, device=device))
        lp = logits.log_softmax(-1).transpose(0, 1).contiguous().cpu()
        primary = F.ctc_loss(lp, torch.LongTensor(tg), ll, n1, zero_infinity=True)
        if not aug or not mixed:
            return primary
        return primary + 0.24 * F.ctc_loss(
            lp, torch.LongTensor(full), ll, n2, zero_infinity=True
        )

    dest = args.output
    best = 1e10
    print(
        "training",
        args.stage,
        {k: len(v) for k, v in groups.items()},
        "total labels",
        n,
        "dev",
        len(dv),
        flush=True,
    )
    for step in range(1, stop + 1):
        pool = pools[rng.choice(keys, p=mass)]
        sel = sorted(rng.choice(pool, size=args.batch * 4), key=lambda i: len(X[i]))
        start = rng.integers(0, len(sel) - args.batch + 1)
        ix = sel[start : start + args.batch]
        for g in opt.param_groups:
            g["lr"] = args.lr * (
                0.32 + 0.68 * (1 + math.cos(math.pi * step / args.steps)) / 2
            )
        loss = batch(ix, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        opt.step()
        if step % (100 if extended else 150) == 0 or step == stop:
            with torch.no_grad():
                metric = np.mean(
                    [float(batch(dv[j : j + 7], False)) for j in range(0, len(dv), 7)]
                )
            print(
                step,
                round(float(loss.detach()), 3),
                round(metric, 3),
                time.strftime("%T"),
                flush=True,
            )
            if metric < best:
                best = metric
                weights = {
                    k: v.cpu().detach().numpy() for k, v in net.state_dict().items()
                }
                np.savez_compressed(
                    dest.with_suffix(".tmp.npz"),
                    **weights,
                    mean=mean,
                    scale=scale,
                    vocab=vocab,
                )
                dest.with_suffix(".tmp.npz").replace(dest)


if __name__ == "__main__":
    main()
