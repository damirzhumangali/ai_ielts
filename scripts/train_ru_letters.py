"""Train the tutor's Russian character-level recognizer on transcribed recordings."""
import argparse
import copy
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ru_letters
import ru_subwords
import ru_word_acoustic
import starter


class ContextBlock(nn.Module):
    """All query frames attend to a strided bank of past and future acoustic frames."""
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 2 * width)
        self.contract = nn.Linear(2 * width, width)
        # Start near the identity when expanding our convolutional encoder.
        nn.init.normal_(self.output.weight, std=.002)
        nn.init.normal_(self.contract.weight, std=.002)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.contract.bias)

    def forward(self, values, mask):
        batch, time, width = values.shape
        heads = len(ru_letters.HEAD_SLOPES)
        depth = width // heads
        x = self.norm(values)
        query = self.query(x).reshape(batch, time, heads, depth).transpose(1, 2)
        key, value = self.key_value(x[:, ::ru_letters.KEY_STRIDE]).chunk(2, dim=-1)
        key = key.reshape(batch, -1, heads, depth).transpose(1, 2)
        value = value.reshape(batch, -1, heads, depth).transpose(1, 2)
        times = torch.arange(time, device=values.device, dtype=values.dtype)
        distance = (times[:, None] - times[None, ::ru_letters.KEY_STRIDE]).abs()
        slopes = values.new_tensor(ru_letters.HEAD_SLOPES)[:, None, None]
        bias = (-slopes * distance).unsqueeze(0).masked_fill(
            ~mask[:, None, ::ru_letters.KEY_STRIDE, 0].unsqueeze(2), -10000.)
        scores = torch.matmul(query, key.transpose(-1, -2)) * (depth ** -.5)
        attended = torch.matmul(torch.softmax(scores + bias, dim=-1), value)
        joined = attended.transpose(1, 2).reshape(batch, time, width)
        values = values + F.dropout(self.output(joined), .12, self.training)
        update = self.contract(F.dropout(F.relu(self.expand(self.ff_norm(values))), .12, self.training))
        return (values + F.dropout(update, .12, self.training)) * mask


class LetterNet(nn.Module):
    def __init__(self, features, width, context_layers=0, phone_head=False, pieces=None):
        super().__init__()
        self.input = nn.Linear(features, width)
        self.blocks = nn.ModuleList(nn.Linear(width * 3, width) for _ in ru_letters.DILATIONS)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in ru_letters.DILATIONS)
        self.context = nn.ModuleList(ContextBlock(width) for _ in range(context_layers))
        self.head = nn.Linear(width, len(ru_letters.ALPHABET))
        self.phone_head = nn.Linear(width, len(ru_word_acoustic.LABELS)) if phone_head else None
        self.piece_head = nn.Linear(width, len(pieces.symbols)) if pieces is not None else None
        self.pieces = pieces

    def forward(self, x, mask, *, return_phones=False, return_pieces=False):
        values = F.relu(self.input(x)) * mask
        for dilation, layer, norm in zip(ru_letters.DILATIONS, self.blocks, self.norms):
            padded = F.pad(values, (0, 0, dilation, dilation))
            window = torch.cat((padded[:, :-2*dilation], values, padded[:, 2*dilation:]), -1)
            update = F.dropout(F.relu(layer(window)), .12, self.training)
            values = norm(values + update) * mask
        for layer in self.context:
            values = layer(values, mask)
        letters = self.head(values)
        if return_pieces:
            return letters, self.phone_head(values), self.piece_head(values)
        if return_phones:
            return letters, self.phone_head(values)
        return letters


@dataclass
class Example:
    features: np.ndarray
    labels: np.ndarray
    text: str
    path: Path
    group: str
    training: bool
    question: bool


def load(manifests):
    examples, paths, dev_texts = [], set(), set()
    for manifest in manifests:
        with manifest.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                path = (manifest.parent / row["path"]).resolve()
                if path in paths or row["split"] not in ("train", "dev"):
                    continue
                text = ru_letters.normalize_text(row["text"])
                if not text:
                    continue
                if path.suffix == ".npy":
                    features = np.load(path, allow_pickle=False)
                else:
                    clip = starter.prepare_mic(starter.read_wav(path.read_bytes(), max_seconds=30))
                    if clip is None:
                        continue
                    features = ru_word_acoustic.observations(clip)[0][::2]
                labels = np.array([ru_letters.ALPHABET.index(c) for c in text], dtype=np.int64)
                if len(labels) + (labels[1:] == labels[:-1]).sum() > len(features) or len(features) < 5:
                    continue
                training = row["split"] == "train"
                if not training:
                    dev_texts.add(text)
                paths.add(path)
                examples.append(Example(features.astype(np.float16), labels, text, path,
                                        manifest.parent.name, training, "?" in row["text"]))
    # Exclude repeated prompts across sources even when their speakers differ.
    return [x for x in examples if not x.training or x.text not in dev_texts]


def distance(left, right):
    prev = list(range(len(right) + 1))
    for i, a in enumerate(left):
        this = [i + 1]
        for j, b in enumerate(right):
            this.append(min(this[-1]+1, prev[j+1]+1, prev[j]+(a != b)))
        prev = this
    return prev[-1]


def moments(train):
    probe = np.concatenate([x.features[::10].astype("f") for x in train[::3]])
    return probe.mean(0), probe.std(0).clip(.04)


def make_batch(rows, mean, scale, rng=None, *, reading_expert=False):
    lengths = np.array([len(r.features) for r in rows])
    if rng is not None:
        # Vary speaking rate without changing the transcript. CTC also needs
        # an extra time step between adjacent identical letters.
        shortest = [len(r.labels) + np.sum(r.labels[1:] == r.labels[:-1]) for r in rows]
        lengths = np.maximum(shortest, np.rint(lengths * rng.uniform(.87, 1.14, len(rows))).astype(int))
    length = max(lengths)
    times = np.arange(((length+15)//16)*16)
    padded = np.zeros((len(rows), len(times), len(mean)), dtype=np.float32)
    mask = times[None, :] < lengths[:, None]
    for i, row in enumerate(rows):
        values = ru_letters.normalize_features(row.features, mean, scale)
        if rng is not None:
            locations = np.linspace(0, len(values) - 1, lengths[i], dtype=np.float32)
            left = locations.astype(int)
            right = np.minimum(left + 1, len(values) - 1)
            fraction = (locations - left).astype(np.float32)[:, None]
            values = (1 - fraction) * values[left] + fraction * values[right]
            values += rng.normal(0., .12, size=(1, values.shape[1])).astype(np.float32)
            count = 1 if reading_expert and len(values) < 90 else 2
            mask_width = min(11, max(3, len(values) // 22)) if reading_expert else 8
            for _ in range(count):
                start = rng.integers(0, len(values))
                values[start:start+rng.integers(0, mask_width)] = 0.
            if reading_expert and rng.random() < .45:
                # Model a slowly changing microphone response on the log-mel bands.
                drift = rng.normal(0., .17, 5)
                curve = np.interp(np.linspace(0., 4., 26), np.arange(5), drift)
                slope = np.linspace(rng.uniform(.25, .7), 1., len(values), dtype=np.float32)
                values[:, :26] += slope[:, None] * curve[None, :]
            if rng.random() < .60:
                first = rng.integers(0, 26)
                values[:, first:first+rng.integers(1, 5)] = 0.
        padded[i, :len(values)] = values
    return torch.from_numpy(padded), torch.from_numpy(mask[:, :, None]), torch.from_numpy(lengths)


def batches(training, batch_size, rng, frame_budget=0):
    by_length = sorted(training, key=lambda x: len(x.features))
    while True:
        groups = []
        for i in range(0, len(training), batch_size*8):
            chunk = by_length[i:i+batch_size*8]
            rng.shuffle(chunk)
            for j in range(0, len(chunk), batch_size):
                group = chunk[j:j+batch_size]
                limit = len(group)
                if frame_budget:
                    limit = max(1, min(limit, frame_budget // max(len(row.features) for row in group)))
                groups.extend(group[k:k+limit] for k in range(0, len(group), limit))
        rng.shuffle(groups)
        yield from groups


@torch.no_grad()
def evaluate(model, dev, mean, scale, device):
    model.eval()
    outputs, counts = [], {}
    for group in sorted({x.group for x in dev}):
        exact = we = ce = words = letters = 0
        piece_errors = phone_errors = phone_count = 0
        records = sorted([x for x in dev if x.group == group], key=lambda x: len(x.features))
        for i in range(0, len(records), 16):
            rows = records[i:i+16]
            padded, mask, _ = make_batch(rows, mean, scale)
            joint = model.pieces is not None
            output = model(padded.to(device), mask.to(device), return_phones=joint, return_pieces=joint)
            logits = (output[0] if joint else output).log_softmax(-1).cpu().numpy()
            if joint:
                phones = output[1].argmax(-1).cpu().numpy()
                pieces = output[2].argmax(-1).cpu().numpy()
            for index, (row, values) in enumerate(zip(rows, logits)):
                values = values[:len(row.features)]
                hyp = ru_letters.greedy(values)
                ce += distance(row.text, hyp)
                we += distance(row.text.split(), hyp.split())
                letters += len(row.text)
                words += len(row.text.split())
                exact += hyp == row.text
                if joint:
                    ids = pieces[index, :len(values)]
                    distinct = ids[(ids != 0) & np.r_[True, ids[1:] != ids[:-1]]]
                    transcription = "".join(model.pieces.symbols[i] for i in distinct).strip()
                    piece_errors += distance(row.text, transcription)
                    labels = phones[index, :len(values)]
                    sequence = labels[(labels != 0) & np.r_[True, labels[1:] != labels[:-1]]].tolist()
                    target = [p for word in row.text.split() for p in ru_word_acoustic.phones(word)]
                    phone_errors += distance(target, sequence)
                    phone_count += len(target)
                outputs.append((row, hyp, values.astype("f2")))
        counts[group] = dict(clips=len(records), exact=exact, cer=round(ce/max(1,letters),4),
                             wer=round(we/max(1,words),4), chars=letters, words=words)
        if model.pieces is not None:
            counts[group].update(piece_cer=piece_errors / max(letters, 1), phone_per=phone_errors / max(phone_count, 1))
    model.train()
    return counts, outputs


def validation_score(metrics):
    return np.mean([(.4 * group["cer"] + .35 * group["piece_cer"] + .25 * group["phone_per"]
                     if "piece_cer" in group else group["cer"]) for group in metrics.values()])


def export(model, mean, scale, path):
    tensors = {k: v.detach().cpu().numpy().astype("f2") for k,v in model.state_dict().items()}
    temporary = path.with_suffix(".pending.npz")
    metadata = {"phone_alphabet": ru_word_acoustic.LABELS} if model.phone_head is not None else {}
    if model.pieces is not None:
        metadata.update(piece_symbols=model.pieces.symbols, piece_merges=model.pieces.merges)
    np.savez_compressed(temporary, alphabet=ru_letters.ALPHABET, dilations=ru_letters.DILATIONS,
                        mean=mean, scale=scale, **metadata, **tensors)
    temporary.replace(path)


def train(args):
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    examples = load(args.manifest)
    training = [x for x in examples if x.training]
    dev = []
    for group, block in itertools.groupby(sorted((x for x in examples if not x.training),
                                                 key=lambda x: x.group), key=lambda x: x.group):
        # Stable small development sample for quick checkpoint selection.
        rows = sorted(block, key=lambda x: hashlib.sha256(x.path.name.encode()).digest())
        dev.extend(rows[:args.dev_limit])
    if not training or not dev:
        raise ValueError("Both train and development audio are required")
    mean, scale = moments(training)
    resumed = torch.load(args.resume, weights_only=True, map_location="cpu") if args.resume else None
    pieces = None
    if args.piece_loss:
        if resumed and "piece_symbols" in resumed:
            pieces = ru_subwords.Vocabulary(resumed["piece_symbols"], resumed["piece_merges"])
        elif args.initialize and "piece_head.weight" in ru_letters.load(args.initialize):
            pieces = ru_subwords.load(args.initialize)
        elif resumed and args.output.exists():
            pieces = ru_subwords.load(args.output)
        else:
            pieces = ru_subwords.learn((row.text for row in training), args.piece_vocab)
    model = LetterNet(len(mean), args.width, args.context_layers, args.phone_loss > 0, pieces).to(device)
    if args.initialize:
        initial = ru_letters.load(args.initialize)
        mean, scale = initial.pop("mean"), initial.pop("scale")
        missing, unexpected = model.load_state_dict(
            {k: torch.from_numpy(v) for k, v in initial.items()}, strict=False)
        if any(not name.startswith(("context.", "phone_head.", "piece_head.")) for name in missing) or unexpected:
            raise ValueError("Initializer is incompatible with this Russian acoustic network")
        if "phone_head.weight" in missing:
            # Retain the timing learned by our letter CTC while the new target
            # learns Russian vowel reduction, voicing, and word boundaries.
            with torch.no_grad():
                for i, phone in enumerate(ru_word_acoustic.LABELS):
                    letters = {"_": [""], "ə": ["а", "о"]}.get(phone, [phone])
                    ids = [ru_letters.ALPHABET.index(letter) for letter in letters]
                    model.phone_head.weight[i].copy_(model.head.weight[ids].mean(0))
                    model.phone_head.bias[i].copy_(model.head.bias[ids].mean())
        if "piece_head.weight" in missing:
            # Single-character pieces keep the trained blank and letter calibration.
            # Initial multi-character symbols pool their constituent letter readouts.
            with torch.no_grad():
                for i, piece in enumerate(pieces.symbols):
                    ids = [ru_letters.ALPHABET.index(c) for c in piece] or [0]
                    model.piece_head.weight[i].copy_(model.head.weight[ids].mean(0))
                    model.piece_head.bias[i].copy_(model.head.bias[ids].mean())
    averaged = copy.deepcopy(model).requires_grad_(False) if args.ema else None
    acoustic = [v for name, v in model.named_parameters()
                if not name.startswith(("context.", "phone_head.", "piece_head."))]
    optimizer_groups = [{"params": acoustic, "relative_lr": .45 if args.context_layers else 1.}]
    if args.context_layers:
        optimizer_groups.append({"params": model.context.parameters(), "relative_lr": 1.})
    if model.phone_head is not None:
        optimizer_groups.append({"params": model.phone_head.parameters(), "relative_lr": 1.6})
    if model.piece_head is not None:
        optimizer_groups.append({"params": model.piece_head.parameters(), "relative_lr": 2.})
    opt = torch.optim.AdamW(optimizer_groups, lr=args.lr, weight_decay=.01)
    step = 0
    best = float("inf")
    if resumed:
        state = resumed
        model.load_state_dict(state["model"])
        if averaged is not None:
            averaged.load_state_dict(state.get("averaged", state["model"]))
        opt.load_state_dict(state["optimizer"])
        mean, scale, step = state["mean"].numpy(), state["scale"].numpy(), state["step"]
        if args.output.exists():
            # A resumed run should only replace the existing export when its
            # result improves on the current set of development recordings.
            previous = ru_letters.load(args.output)
            previous_model = copy.deepcopy(model)
            previous_model.load_state_dict({k: torch.from_numpy(v) for k, v in previous.items()
                                            if k not in ("mean", "scale")})
            previous_metrics, _ = evaluate(previous_model, dev, previous["mean"], previous["scale"], device)
            best = validation_score(previous_metrics)
            del previous_model
    print(json.dumps(dict(train=len(training), trimmed_hours=sum(len(x.features) for x in training)/180000,
                          dev=len(dev), device=str(device), start_step=step)), flush=True)
    start = time.monotonic()
    sample_pool = training + [row for row in training if row.question] * args.question_replay
    if args.reading_expert:
        sample_pool += [row for row in training if row.group in ("new-cv", "new-cv-mics", "fleurs-train")] * 2
    stream = batches(sample_pool, args.batch, rng, args.frames_per_batch)
    phone_sequences = {}
    piece_sequences = {}
    if args.phone_loss:
        for row in training:
            if row.text not in phone_sequences:
                phones = [p for word in row.text.split() for p in ru_word_acoustic.phones(word)]
                phone_sequences[row.text] = np.asarray(phones, dtype=np.int64)
                if pieces is not None:
                    piece_sequences[row.text] = np.asarray(pieces.encode(row.text), dtype=np.int64)
    last_update = min(args.steps, args.stop_after) if args.stop_after else args.steps
    while step < last_update:
        batch = next(stream)
        x, mask, lengths = make_batch(batch, mean, scale, rng, reading_expert=args.reading_expert)
        x = x.to(device)
        output = model(x + torch.randn_like(x)*.04, mask.to(device), return_phones=bool(args.phone_loss),
                       return_pieces=bool(args.piece_loss))
        logits = output[0] if args.phone_loss else output
        targets = torch.from_numpy(np.concatenate([x.labels for x in batch]))
        target_lengths = torch.tensor([len(x.labels) for x in batch])
        logp = logits.log_softmax(-1).transpose(0, 1).contiguous().cpu()
        loss = F.ctc_loss(logp, targets, lengths, target_lengths, zero_infinity=True)
        if args.phone_loss:
            sequences = [phone_sequences[row.text] for row in batch]
            phone_targets = torch.from_numpy(np.concatenate(sequences))
            phone_lengths = torch.tensor([len(sequence) for sequence in sequences])
            phone_logp = output[1].log_softmax(-1).transpose(0, 1).contiguous().cpu()
            loss = loss + args.phone_loss * F.ctc_loss(
                phone_logp, phone_targets, lengths, phone_lengths, zero_infinity=True)
            if pieces is not None:
                targets = [piece_sequences[row.text] for row in batch]
                piece_logits = output[2].log_softmax(-1).transpose(0, 1).contiguous().cpu()
                loss = loss + args.piece_loss * F.ctc_loss(
                    piece_logits, torch.from_numpy(np.concatenate(targets)), lengths,
                    torch.tensor([len(x) for x in targets]), zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 4.)
        for item in opt.param_groups:
            item["lr"] = args.lr * item.get("relative_lr", 1.) * min(1., (step + 1) / 30.) * max(.22, 1. - .76 * step / args.steps)
        opt.step()
        step += 1
        if averaged is not None and step % 8 == 0:
            with torch.no_grad():
                # Average the last few hundred updates; early checkpoints have
                # less history and receive a correspondingly larger update.
                fraction = max(.045, 8 / step)
                for target, live in zip(averaged.parameters(), model.parameters()):
                    target.lerp_(live, fraction)
        if step % 25 == 0:
            print(f"step={step} loss={loss.detach().item():.3f} seconds={time.monotonic()-start:.1f}",
                  flush=True)
        if step % args.evaluate == 0 or step == last_update:
            evaluated = averaged if averaged is not None else model
            metrics, outputs = evaluate(evaluated, dev, mean, scale, device)
            if args.export_last and step == last_update:
                export(evaluated, mean, scale, args.export_last)
            score = validation_score(metrics)
            record = dict(step=step, metrics=metrics)
            print(json.dumps(record), flush=True)
            with (args.work / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            if score < best:
                best = score
                export(evaluated, mean, scale, args.output)
                target = args.work / "dev"
                target.mkdir(exist_ok=True)
                with (target/"manifest.tsv").open("w", newline="") as f:
                    writer = csv.writer(f, delimiter="\t")
                    writer.writerow(("path","text","group","greedy","features"))
                    for i, (r, hyp, values) in enumerate(outputs):
                        file = target / f"{i:04}.npy"
                        np.save(file, values, allow_pickle=False)
                        writer.writerow((file, r.text, r.group, hyp, r.path))
            checkpoint = args.work / "last.pt"
            temp = args.work / "pending.pt"
            state = dict(model=model.state_dict(), optimizer=opt.state_dict(), mean=torch.from_numpy(mean),
                         scale=torch.from_numpy(scale), step=step)
            if pieces is not None:
                state.update(piece_symbols=pieces.symbols, piece_merges=pieces.merges)
            if averaged is not None:
                state["averaged"] = averaged.state_dict()
            torch.save(state, temp)
            temp.replace(checkpoint)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True, action="append")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", choices=["cpu","mps"], default="cpu")
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=714)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--stop-after", type=int, default=0,
                   help="Finish at this update while retaining the --steps learning-rate schedule")
    p.add_argument("--dev-limit", type=int, default=96)
    p.add_argument("--evaluate", type=int, default=200)
    p.add_argument("--lr", type=float, default=.0016)
    p.add_argument("--question-replay", type=int, choices=range(4), default=0,
                   help="Extra passes over training examples marked as questions per epoch")
    p.add_argument("--frames-per-batch", type=int, default=0,
                   help="Cap padded acoustic frames per training batch on unified-memory devices")
    p.add_argument("--phone-loss", type=float, default=0.,
                   help="Weight of the optional joint phoneme CTC loss")
    p.add_argument("--piece-loss", type=float, default=0., help="Weight of a joint word-piece CTC loss")
    p.add_argument("--piece-vocab", type=int, default=400, help="Number of symbols in the word-piece readout")
    p.add_argument("--context-layers", type=int, choices=(0, 1, 2, 3, 4), default=0)
    p.add_argument("--reading-expert", action="store_true",
                   help="Use the broader read-speech mix and microphone augmentation for our fourth context block")
    p.add_argument("--export-last", type=Path,
                   help="Additionally export the last evaluated update regardless of character error")
    p.add_argument("--initialize", type=Path, help="Start from our own exported convolutional or context model")
    p.add_argument("--ema", action="store_true")
    args = p.parse_args()
    if (not np.isfinite(args.piece_loss) or args.piece_loss < 0 or
            args.piece_loss and (args.phone_loss <= 0 or args.piece_vocab <= len(ru_letters.ALPHABET))):
        p.error("Word-piece training requires a positive phoneme loss and a vocabulary larger than the alphabet")
    if min(args.frames_per_batch, args.stop_after) < 0 or not np.isfinite(args.phone_loss) or args.phone_loss < 0:
        p.error("Frame budget, stopping update and phoneme loss weight must be nonnegative")
    if args.context_layers and args.width % len(ru_letters.HEAD_SLOPES):
        p.error("Attention width must be divisible by the number of heads")
    train(args)
