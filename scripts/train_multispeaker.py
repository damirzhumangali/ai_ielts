"""Train the tutor's optional multi-speaker acoustic model on public speech corpora."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import multispeaker_acoustic
import pronunciation
import starter
import word_dictation


LABELS = word_dictation._acoustic_model()["labels"].tolist()
SILENCE = LABELS.index("pau")
LIBRI_HOLDOUT = {"1272", "2035", "260", "3752", "5142", "6241", "7850", "8842"}
UNKNOWN = -100
SEGMENT = 80


@lru_cache(maxsize=1)
def pronunciations():
    variants = {}
    with gzip.open(pronunciation.DICTIONARY, "rt") as dictionary:
        for line in dictionary:
            word, _, rest = line.partition(" ")
            word = word.partition("(")[0]
            phones = ["ax" if p == "AH0" else p.rstrip("012").lower()
                      for p in rest.partition("#")[0].split()]
            if phones and all(p in LABELS for p in phones):
                entries = variants.setdefault(word, [])
                if phones not in entries:
                    entries.append(phones)
    reductions = {"and": "ax n", "you": "y ax", "your": "y er", "to": "t ax",
                  "for": "f er", "of": "ax v", "a": "ax", "can": "k ax n", "them": "dh ax m",
                  "is": "ax z", "was": "w ax z", "from": "f r ax m", "do": "d ax"}
    for word, phones in reductions.items():
        if phones.split() not in variants.setdefault(word, []):
            variants[word].append(phones.split())
    return variants


def align(frames, words):
    """Viterbi-align phones with optional pauses and alternate pronunciations."""
    wildcard = len(LABELS)
    labels, sources, ends = [SILENCE], [[]], [0]
    for word in words:
        # An unknown name may absorb frames. Such frames receive no training target.
        choices = pronunciations().get(word)
        if not choices:
            wildcard_length = max(3, min(18, len(word)))
            choices = [["?"] * wildcard_length]
        tails = []
        for phones in choices:
            previous = ends
            for phone in phones:
                sources.append(previous)
                previous = [len(labels)]
                labels.append(wildcard if phone == "?" else LABELS.index(phone))
            tails.extend(previous)
        sources.append(tails)
        labels.append(SILENCE)
        ends = [*tails, len(labels)-1]
    if wildcard in labels:
        frames = np.column_stack((frames, frames.max(1) - 1.25))
    labels = np.asarray(labels)
    count = len(labels)
    predecessors = np.full((max(map(len, sources)), count), count, dtype=int)
    for i, parents in enumerate(sources):
        predecessors[:len(parents), i] = parents
    costs = np.full(count+1, -1e8, dtype="f")
    costs[0] = 0.
    states = np.arange(count)
    history = np.empty((len(frames), count), dtype="i2")
    for t, frame in enumerate(frames):
        best = costs[:count] - .12
        previous = states
        for row in predecessors:
            advance = costs[row] - .87
            improve = advance > best
            best = np.where(improve, advance, best)
            previous = np.where(improve, row, previous)
        costs[:count] = best + frame[labels]
        history[t] = previous
    state = ends[np.argmax(costs[ends])]
    if costs[state] < -1e7:
        return None
    path = np.empty(len(frames), dtype="i2")
    for t in reversed(range(len(frames))):
        path[t] = labels[state]
        state = history[t, state]
    fit = np.mean(frames.max(axis=1) - frames[np.arange(len(frames)), path])
    path[path == wildcard] = UNKNOWN
    return path, fit


def save_example(file, spectrum, labels, seed_key):
    if len(spectrum) != len(labels):
        raise ValueError(f"Frame count differs for {file}")
    seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:4], "little")
    warp = np.random.default_rng(seed).uniform(.86, 1.14)
    features = multispeaker_acoustic.mel_features(spectrum)
    alternate = multispeaker_acoustic.mel_features(spectrum, warp)
    temporary = file.with_suffix(".tmp.npz")
    np.savez(temporary, features=features.astype("f2"), alternate=alternate.astype("f2"), labels=labels)
    temporary.replace(file)


def prepare_arctic(folder, cache):
    for annotation in sorted((folder/"lab").glob("arctic_*.lab")):
        number = int(annotation.stem[-4:])
        key = folder.name + "_" + annotation.stem
        file = cache / (key + ".npz")
        if number % 8 == 0 or number % 16 == 1 or file.exists():
            continue
        samples = starter.read_wav((folder/"wav"/annotation.with_suffix(".wav").name).read_bytes())
        rows = [line.split() for line in annotation.read_text().splitlines() if len(line.split()) == 3]
        if rows:
            ends = [float(row[0]) for row in rows]
            ids = [LABELS.index(row[2]) if row[2] in LABELS else UNKNOWN for row in rows]
            index = np.searchsorted(ends, np.arange(len(samples)//160+1) * .01)
            save_example(file, starter._spectrum(samples), np.asarray([*ids, UNKNOWN], dtype="i2")[index], key)


def align_example(file, samples, words, seed_key):
    spectrum = starter._spectrum(samples)
    frames = word_dictation._acoustic_frames(spectrum, word_dictation._acoustic_model())
    aligned = align(frames, words)
    if aligned is not None and aligned[1] < 1.55:
        save_example(file, spectrum, aligned[0], seed_key)


def prepare_libri(folder, cache):
    import soundfile

    transcripts = sorted(folder.rglob("*.trans.txt"))
    if not transcripts:
        raise ValueError(f"No LibriSpeech chapter transcripts in {folder}")
    for chapter in transcripts:
        for line in chapter.read_text().splitlines():
            key, text = line.split(" ", 1)
            file = cache / (key + ".npz")
            speaker, _, number = key.split("-")
            if speaker in LIBRI_HOLDOUT or int(number) % 8 == 0 or file.exists():
                continue
            words = re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower())
            if not words or sum(w not in pronunciations() for w in words) > .3*len(words):
                continue
            samples, rate = soundfile.read(chapter.parent / (key + ".flac"), dtype="float32")
            if rate == 16000 and .5 < len(samples)/rate < 32:
                align_example(file, samples, words, key)


def metadata(folder, field):
    return dict(line.split(maxsplit=1) for line in (folder/"train"/field).read_text().splitlines())


def prepare_ocean(folder, cache):
    text = metadata(folder, "text")
    speakers = metadata(folder, "utt2spk")
    recordings = metadata(folder, "wav.scp")
    ratings = json.loads((folder/"resource"/"scores.json").read_text())
    by_hash = sorted(set(speakers.values()), key=lambda s: hashlib.sha256(("acoustic_dev"+s).encode()).digest())
    held = set(by_hash[:15])
    for key, transcript in text.items():
        file = cache / ("l2-" + key + ".npz")
        if speakers[key] in held or file.exists():
            continue
        scores = ratings[key]
        if scores["accuracy"] < 5 or scores["completeness"] < 8:
            continue
        samples = starter.read_wav((folder/recordings[key]).read_bytes(), max_seconds=30)
        words = re.findall(r"[a-z]+(?:'[a-z]+)*", transcript.lower())
        align_example(file, samples, words, key)


def dataset(cache):
    groups = {"studio": [], "books": [], "l2": []}
    entries = []
    for file in sorted(cache.glob("*.npz")):
        with np.load(file) as example:
            labels = example["labels"].astype("i8")
            if len(labels) < SEGMENT:
                continue
            starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1])+1]
            ends = np.r_[starts[1:], len(labels)]
            # The auxiliary task splits each phoneme segment into its two halves.
            phase = np.zeros_like(labels)
            for start, end in zip(starts, ends):
                phase[(start+end+1)//2:end] = 1
            group = "l2" if file.stem.startswith("l2-") else "books" if file.stem[0].isdigit() else "studio"
            groups[group].append(len(entries))
            entries.append((example["features"], example["alternate"], labels, phase))
    for group, ids in groups.items():
        if not ids:
            raise ValueError(f"Missing {group} examples in {cache}")
    return groups, entries


def create_network(nn):
    class AcousticNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList()
            for i, dilation in enumerate(multispeaker_acoustic.DILATIONS):
                width = 5 if i == 0 else 3
                self.blocks.append(nn.Sequential(
                    nn.Conv1d(29 if i == 0 else 112, 112, width, dilation=dilation, padding=width//2*dilation),
                    nn.BatchNorm1d(112), nn.ReLU(), nn.Dropout(.06)))
            self.head = nn.Conv1d(112, len(LABELS), 1)
            self.ctc = nn.Conv1d(112, len(LABELS)+1, 1)
            self.phase = nn.Conv1d(112, 2*len(LABELS), 1)

        def forward(self, x):
            for i, block in enumerate(self.blocks):
                output = block(x)
                x = output if i == 0 else output + .5*x
            return self.head(x), self.ctc(x), self.phase(x)

    return AcousticNetwork()


def batch(rng, groups, entries, mean, scale):
    import torch

    ids = np.concatenate([rng.choice(groups[name], size=count) for name, count in
                          (("studio", 12), ("books", 22), ("l2", 14))])
    features, targets, phases = [], [], []
    for idx in ids:
        plain, alternate, labels, phase = entries[idx]
        start = rng.integers(0, len(labels)-SEGMENT+1)
        window = slice(start, start+SEGMENT)
        recording = plain if rng.random() < .55 else alternate
        values = (recording[window].astype("f") - mean) / scale
        if rng.random() < .38:
            band = rng.integers(0, 25)
            values[:, band:band+rng.integers(1, 5)] = 0.
        features.append(values.T)
        targets.append(labels[window])
        phases.append(phase[window])
    return [torch.from_numpy(np.stack(array)) for array in (features, targets, phases)]


def training_loss(network, features, labels, phases):
    import torch
    import torch.nn.functional as F

    phone, sequence, substate = (logits[:, :, 6:-6] for logits in network(features))
    labels, phases = labels[:, 6:-6], phases[:, 6:-6]
    targets = [phones[(phones >= 0) & (phones != SILENCE)]
               for phones in (torch.unique_consecutive(row) for row in labels)]
    lengths = torch.tensor([len(row) for row in targets], dtype=torch.long)
    ctc = F.ctc_loss(sequence.log_softmax(1).permute(2, 0, 1).contiguous(), torch.cat(targets),
                     torch.full_like(lengths, labels.shape[1]), lengths, blank=len(LABELS), zero_infinity=True)
    state_labels = (2*labels+phases).masked_fill(labels < 0, UNKNOWN)
    return (.45*F.cross_entropy(phone, labels, label_smoothing=.02) + .27*ctc
            + .28*F.cross_entropy(substate, state_labels, label_smoothing=.02))


def export_model(out, network, mean, scale):
    weights = {"mean": mean, "scale": scale, "labels": np.asarray(LABELS),
               "dilations": np.asarray(multispeaker_acoustic.DILATIONS), "architecture": np.array("tdnn")}
    for i, block in enumerate(network.blocks):
        conv, norm = block[:2]
        gain = norm.weight.detach().numpy() / np.sqrt(norm.running_var.numpy() + norm.eps)
        weights[f"w{i}"] = (gain[:, None, None]*conv.weight.detach().numpy()).transpose(2, 1, 0).copy()
        weights[f"b{i}"] = (conv.bias.detach().numpy()-norm.running_mean.numpy())*gain + norm.bias.detach().numpy()
    weights["head"] = network.head.weight.detach().numpy()[:, :, 0].T
    weights["head_bias"] = network.head.bias.detach().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **weights)
    temporary.replace(out)


def train(args):
    import torch

    torch.manual_seed(31)
    torch.set_num_threads(3)
    rng = np.random.default_rng(31)
    groups, entries = dataset(args.cache)
    print("Training utterances", {k: len(v) for k, v in groups.items()}, flush=True)
    sample = np.concatenate([x[::40].astype("f") for x, _, _, _ in entries])
    mean, scale = sample.mean(0), sample.std(0).clip(.1)
    network = create_network(torch.nn)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0014)
    for epoch in range(args.epochs):
        if epoch in (7, 11):
            for group in optimizer.param_groups:
                group["lr"] *= .5
        losses = []
        for _ in range(args.batches):
            loss = training_loss(network, *batch(rng, groups, entries, mean, scale))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f"Epoch {epoch+1}, mean loss {np.mean(losses):.3f}", flush=True)
    export_model(args.output, network.eval(), mean, scale)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare", help="Align public transcribed speech into a fresh or resumable training cache")
    prepare.add_argument("--cache", type=Path, required=True, help="Dedicated directory for training examples")
    prepare.add_argument("--arctic", type=Path, nargs="+", required=True)
    prepare.add_argument("--libri", type=Path, nargs="+", required=True)
    prepare.add_argument("--speechocean", type=Path, required=True)
    fit = actions.add_parser("train")
    fit.add_argument("--cache", type=Path, required=True)
    fit.add_argument("--output", type=Path, default=multispeaker_acoustic.MODEL)
    fit.add_argument("--epochs", type=int, default=16)
    fit.add_argument("--batches", type=int, default=175)
    args = cli.parse_args()
    if args.action == "train":
        if args.epochs < 1 or args.batches < 1:
            cli.error("epochs and batches must be positive")
        train(args)
    else:
        args.cache.mkdir(parents=True, exist_ok=True)
        for source in args.arctic:
            if not (source/"lab").is_dir() or not (source/"wav").is_dir():
                cli.error(f"Missing ARCTIC wav/lab in {source}")
            prepare_arctic(source, args.cache)
        for source in args.libri:
            prepare_libri(source, args.cache)
        prepare_ocean(args.speechocean, args.cache)


if __name__ == "__main__":
    main()
