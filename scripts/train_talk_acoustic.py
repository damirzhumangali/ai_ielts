"""Train a wider-context phoneme classifier for free dictation from CMU ARCTIC audio and labels."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import starter
import word_dictation

OFFSETS = np.array([-12, -9, -6, -3, -1, 0, 1, 3, 6, 9, 12])
PHONEMES = "aa ae ah ao aw ax ay b ch d dh eh er ey f g hh ih iy jh k l m n ng ow oy p pau r s sh t th uh uw v w y z zh".split()


def collect(folders, labels, normalization):
    sets = {"train": [], "validation": []}
    counts = {key: 0 for key in sets}
    rng = np.random.default_rng(81)
    for folder in folders:
        for annotation in sorted((folder / "lab").glob("arctic_*.lab")):
            number = int(annotation.stem[-4:])
            if number % 8 == 0:
                continue  # Same untouched test split as the original acoustic classifier.
            split = "validation" if number % 16 == 1 else "train"
            wav = folder / "wav" / annotation.with_suffix(".wav").name
            if not wav.is_file():
                continue
            rows = [line.split() for line in annotation.read_text().splitlines() if len(line.split()) == 3]
            if not rows:
                continue
            samples = starter.read_wav(wav.read_bytes())
            warp = 1. if split == "validation" or rng.random() < .35 else rng.uniform(.86, 1.14)
            features = word_dictation.context_features(samples, OFFSETS, warp, normalize=normalization)
            ends = np.array([float(row[0]) for row in rows])
            phones = np.array([labels.index(row[2]) if row[2] in labels else -1 for row in rows])
            frames = np.arange(int(rng.integers(2)), len(features), 2)
            indices = np.searchsorted(ends, frames * .01)
            keep = indices < len(rows)
            frames, indices = frames[keep], indices[keep]
            keep = phones[indices] >= 0
            if keep.any():
                sets[split].append((features[frames[keep]], phones[indices[keep]]))
                counts[split] += 1
    print("Utterances", counts, flush=True)
    return {key: tuple(np.concatenate(items) for items in zip(*rows)) for key, rows in sets.items()}


def export(model, mean, scale, labels, dest, normalization, compact):
    weights = {"mean": mean, "scale": scale, "offsets": OFFSETS, "labels": labels, "normalize": normalization}
    # Fold batch normalization into the preceding affine transform. Runtime uses NumPy only.
    for layer, (linear, norm) in enumerate(((0, 1), (4, 5), (8, 9), (11, None))):
        weight = model[linear].weight.detach().numpy()
        bias = model[linear].bias.detach().numpy()
        if norm is not None:
            bn = model[norm]
            gain = bn.weight.detach().numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
            weight = weight * gain[:, None]
            bias = (bias - bn.running_mean.numpy()) * gain + bn.bias.detach().numpy()
        weights[f"w{layer}"], weights[f"b{layer}"] = weight.T, bias
    if compact:
        weights = {name: value.astype(np.float16) if isinstance(value, np.ndarray) and value.dtype == np.float32
                   else value for name, value in weights.items()}
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **weights)
    tmp.replace(dest)


def train(folders, destination, epochs, normalization, compact):
    import torch
    from torch import nn

    torch.manual_seed(37)
    torch.set_num_threads(3)
    labels = PHONEMES
    sets = collect(folders, labels, normalization)
    x, y = sets.pop("train")
    mean, scale = x.mean(0), x.std(0).clip(.1)
    x -= mean
    x /= scale
    x = torch.from_numpy(np.clip(x, -7, 7, out=x))
    y = torch.from_numpy(y)
    xv, yv = sets.pop("validation")
    xv = torch.from_numpy(np.clip((xv-mean)/scale, -7, 7))
    yv = torch.from_numpy(yv)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.10),
        nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.12),
        nn.Linear(256, 192), nn.BatchNorm1d(192), nn.ReLU(), nn.Linear(192, len(labels)),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    best = 0.
    for epoch in range(epochs):
        if epoch in (10, 15):
            for group in optimizer.param_groups:
                group["lr"] *= .4
        model.train()
        for batch in torch.randperm(len(y)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            accuracy = (model(xv).argmax(1) == yv).float().mean().item()
        print(f"Epoch {epoch+1}: validation frame accuracy {accuracy:.4f}", flush=True)
        if accuracy > best:
            export(model, mean, scale, labels, destination, normalization, compact)
            best = accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=word_dictation.ACOUSTIC)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--normalization", type=float, default=0.)
    parser.add_argument("--compact", action="store_true", help="Store float parameters at half precision for confirmation")
    args = parser.parse_args()
    train(args.folders, args.output, args.epochs, args.normalization, args.compact)
