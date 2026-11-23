"""Fit the lesson's phoneme classifier from random weights on two labeled audio corpora."""
import argparse
import json
from pathlib import Path

import numpy as np

import starter


def load_corpus(folders):
    examples = {"train": [], "validation": [], "test": []}
    counts = {split: 0 for split in examples}
    phones = set()
    for folder in folders:
        for path in sorted((folder / "lab").glob("arctic_*.lab")):
            wav = folder / "wav" / path.with_suffix(".wav").name
            if not wav.is_file():
                continue
            segments = [line.split() for line in path.read_text().splitlines() if len(line.split()) == 3]
            ends = np.array([float(row[0]) for row in segments])
            names = [row[-1] for row in segments]
            if not names or not np.all(np.diff(ends) >= 0):
                continue
            number = int(path.stem[-4:])
            split = "test" if number % 8 == 0 else "validation" if number % 16 == 1 else "train"
            x = starter.features(starter.read_wav(wav.read_bytes()))
            frame_time = np.arange(len(x)) * .01
            index = np.searchsorted(ends, frame_time)
            keep = (index < len(names)) & (np.arange(len(x)) % (2 if split == "train" else 4) == 0)
            target = [names[i] for i in index[keep]]
            if not target:
                continue
            counts[split] += 1
            phones.update(target)
            examples[split].append((x[keep], target))
    labels = sorted(phones)
    index = {p: i for i, p in enumerate(labels)}
    data = {}
    for split, samples in examples.items():
        data[split] = (np.concatenate([a for a, _ in samples]),
                       np.array([index[p] for _, y in samples for p in y], dtype=np.int64))
    return data, labels, counts


def train(folders, epochs, device):
    import torch
    from torch import nn

    torch.manual_seed(21)
    torch.set_num_threads(3)
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    print("Preparing labeled frames...", flush=True)
    sets, labels, counts = load_corpus(folders)
    x, y = sets["train"]
    mean = x.mean(0)
    scale = x.std(0).clip(.1)
    def tensors(pair):
        inputs, targets = pair
        a = torch.from_numpy(np.clip((inputs-mean)/scale, -7, 7)).to(device)
        b = torch.from_numpy(targets).to(device)
        return a, b
    x, y = tensors((x,y))
    xv, yv = tensors(sets["validation"])
    xt, yt = tensors(sets["test"])
    model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, len(labels))).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=.002)
    best = -1.
    best_state = None
    print(f"Fitting on {len(x)} labeled frames on {device}.", flush=True)
    for epoch in range(epochs):
        perm = torch.randperm(len(y)).to(device)
        for batch in perm.split(1024):
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            val = float((model(xv).argmax(1)==yv).float().mean().item())
        print(f"Epoch {epoch+1}: validation frame accuracy {val:.3f}", flush=True)
        if val > best:
            best = val
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        correct = model(xt).argmax(1) == yt
        speech = yt != labels.index("pau")
        test_acc = float(correct.float().mean().item())
        speech_acc = float(correct[speech].float().mean().item())
    report = {"speakers":[d.name for d in folders], "utterances":counts, "train_frames":len(x),
              "validation_frame_accuracy":best, "test_frame_accuracy":test_acc,
              "test_speech_frame_accuracy":speech_acc, "epochs":epochs, "device":device}
    output = starter.MODEL
    output.parent.mkdir(exist_ok=True)
    tmp = output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, labels=labels, mean=mean, scale=scale,
                        w1=best_state["0.weight"].numpy().T, b1=best_state["0.bias"].numpy(),
                        w2=best_state["2.weight"].numpy().T, b2=best_state["2.bias"].numpy())
    tmp.replace(output)
    (output.parent/"starter_asr_report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", choices=["mps","cpu"])
    options = parser.parse_args()
    train(options.folders, options.epochs, options.device)
