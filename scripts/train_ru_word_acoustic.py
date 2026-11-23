"""Train the local Russian phone network from transcripts, without word or phone timestamps."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ru_question_language
import starter


DEV_SENTENCES = (
    "Какая валюта в Италии?", "Напомни, как мне стать инженером?",
    "Сэм, как научиться плавать?", "Как сказать книгу по-английски?",
    "Сколько миллилитров в двух литрах?", "Кстати, какая столица у Канады?",
    "Какие деньги в Японии?", "Можно новую тему?", "Скажи, как улучшить произношение?",
    "Как быстрее научиться рисовать?", "Что означает слово эпл?", "Как стать поваром?",
)
OTHER_SENTENCES = (
    "На улице стоит пожарная машина.", "Я уже купила два новых платья.",
    "Деньги лежат возле телефона.", "Повар открыл дверь на кухню.",
    "Почему сейчас горит фонарь?", "Мы запомнили название фильма.",
    "Утром брат поехал на завод.", "Куда ушла последняя электричка?",
    "Париж увидим через неделю.", "Как нарисовать северное сияние?",
)


def prepare(directory):
    """Mix words into fresh, non-question training sequences. Validation uses connected questions."""
    directory.mkdir(exist_ok=True, parents=True)
    vocab = ru_question_language.vocabulary()
    jobs = [(word, "train") for word in vocab]
    rng = random.Random(3581)
    for rep in range(5):
        words = list(vocab); rng.shuffle(words)
        for i in range(0, len(words) - 3, 4):
            sequence = words[i:i + 4]
            if rep % 2:
                sequence.insert(1, rng.choice(("и", "как", "тоже", "надо", "для", "уже")))
            jobs.append((" ".join(sequence), "train"))
    jobs += [(s, "dev") for s in DEV_SENTENCES] + [(s, "negative") for s in OTHER_SENTENCES]
    def render(job):
        index, (line, split) = job
        rate = (147, 185, 209, 167)[index % 4] if split == "train" else 176
        path = directory / (hashlib.sha256(f"{rate}:{line}".encode()).hexdigest()[:18] + ".wav")
        if not path.exists() or path.stat().st_size < 1000:
            subprocess.run(["/usr/bin/say", "-v", "Milena", "-r", str(rate), "-o", str(path),
                            "--data-format=LEI16@16000", line], check=True)
        if path.stat().st_size < 1000:
            raise RuntimeError("The local Russian system voice produced no audio.")
        return path.name, line, "Milena", split
    with ThreadPoolExecutor(max_workers=5) as pool:
        items = list(pool.map(render, enumerate(jobs)))
    with (directory / "synthetic.tsv").open("w", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(("path", "text", "speaker", "split"))
        writer.writerows(items)
    print("Prepared local synthetic training and validation rows:", Counter(i[3] for i in items), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"models/ru_word_acoustic.npz")
    opts = parser.parse_args()
    if opts.prepare:
        prepare(opts.work)
    if opts.manifest:
        train(opts)


def align(frames, words):
    """Find a monotonic forced phone alignment, allowing silence between words."""
    import ru_word_acoustic as acoustic
    labels = [0]
    for word in words:
        path = acoustic.phones(word)
        if path:
            labels.extend(path)
            labels.append(0)
    labels = np.asarray(labels)
    n = len(labels)
    if n < 2 or np.count_nonzero(labels) > len(frames):
        return None
    nodes = np.arange(n, dtype="i2")
    skip = np.flatnonzero((labels[1:-1] == 0)) + 2
    score = np.full(n, -1.e8, dtype="f")
    score[0] = 0.
    history = np.empty((len(frames), n), dtype="i2")
    for t, frame in enumerate(frames):
        better = score.copy() - .15
        advance = score[:-1] - .45
        taken = advance > better[1:]
        previous = nodes.copy()
        previous[1:] -= taken
        better[1:] = np.maximum(advance, better[1:])
        crossing = score[skip - 2] - .52
        jump = skip[crossing > better[skip]]
        previous[jump] = jump - 2
        better[skip] = np.maximum(crossing, better[skip])
        history[t] = previous
        score = better + frame[labels]
    i = n - 2 + int(score[-1] >= score[-2])
    aligned = np.empty(len(frames), dtype="i2")
    for t in range(len(frames)-1, -1, -1):
        aligned[t] = labels[i]
        i = history[t, i]
    return aligned


def load_data(opts):
    import ru_word_acoustic as acoustic
    rows = []
    cache = opts.work / "features"
    cache.mkdir(exist_ok=True, parents=True)
    for source in opts.manifest:
        with source.open(newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["split"] != "train":
                    continue
                path = source.parent / row["path"]
                if not path.exists():
                    continue
                words = re.findall(r"[а-яё]+(?:-[а-яё]+)*", row["text"].lower())
                if not words or re.search(r"[a-z0-9]", row["text"], re.I):
                    continue
                digest = hashlib.sha256((row["speaker"] + path.stem).encode()).hexdigest()
                features = cache / (digest + ".npz")
                if not features.exists():
                    try:
                        samples = starter.prepare_mic(starter.read_wav(path.read_bytes(), max_seconds=20))
                    except ValueError:
                        continue
                    if samples is None: continue
                    rng = np.random.default_rng(int(digest[:8], 16))
                    observed, english = acoustic.observations(samples)
                    initial = acoustic.initial_scores(english)
                    aligned = align(initial, words)
                    if aligned is None: continue
                    warp = rng.uniform(.83, 1.18)
                    # Change gain, vocal-tract scale, room echo, and background.
                    augmented = samples.copy()
                    tap = int(rng.uniform(.005,.04)*16000)
                    augmented[tap:] += rng.uniform(.13,.48) * samples[:-tap]
                    augmented += rng.normal(0, np.std(samples)*rng.uniform(.014,.12), len(samples)).astype("f")
                    alternate, _ = acoustic.observations(augmented, warp)
                    np.savez_compressed(features, plain=observed.astype("float16"), alternate=alternate.astype("float16"),
                                        first=aligned, guide=initial.astype("float16"))
                with np.load(features) as data:
                    rows.append((words,row["speaker"],data["plain"].astype("f"),data["alternate"].astype("f"),
                                 data["guide"].astype("f"),align(data["guide"].astype("f"), words)))
    print("Acoustic training utterances:", Counter(r[1] for r in rows), flush=True)
    return rows


def train(opts):
    import ru_word_acoustic as acoustic
    import torch
    from torch import nn
    torch.manual_seed(507)
    torch.set_num_threads(4)
    rng = np.random.default_rng(507)
    rows = load_data(opts)
    if not rows:
        raise ValueError("No training examples.")
    sample = np.concatenate([r[2][::4] for r in rows])
    mean = sample.mean(axis=0).astype("f")
    scale = np.maximum(sample.std(axis=0), .055).astype("f")
    model = nn.Sequential(nn.Linear(len(mean) * len(acoustic._OFFSETS), 192), nn.ReLU(), nn.Dropout(.12),
                          nn.Linear(192, 160), nn.ReLU(), nn.Dropout(.10), nn.Linear(160, len(acoustic.LABELS)))
    optim = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.0008)
    def export():
        weights = {"mean":mean,"scale":scale}
        for j, layer in enumerate((model[0],model[3],model[6])):
            weights[f"w{j}"] = layer.weight.detach().numpy().T.copy()
            weights[f"b{j}"] = layer.bias.detach().numpy().copy()
        return weights
    labels = [r[-1] for r in rows]
    for stage in range(3):
        if stage:
            weights = export()
            labels = [align(.85 * acoustic.emissions(plain,weights) + .15 * np.maximum(guide,-8.),words)
                      for words, speaker, plain, alternate, guide, previous in rows]
        prepared, targets = [], []
        for (_, speaker, plain, alternate, _, _), label in zip(rows, labels):
            if label is None: continue
            # Downsample long quiet spans, which mostly describe the synthesizer's padding.
            keep = np.flatnonzero((label != 0) | (rng.random(len(label)) < .17))
            for version in (plain, alternate):
                features = acoustic.context((version-mean)/scale)
                chosen = keep[(rng.random(len(keep)) < .53)]
                prepared.append(features[chosen])
                targets.append(label[chosen])
        x = torch.from_numpy(np.concatenate(prepared)); y = torch.from_numpy(np.concatenate(targets).astype("int64"))
        del prepared, targets
        counts = torch.bincount(y,minlength=len(acoustic.LABELS)).clamp(min=1)
        balancing = (counts.float()/counts.float().mean()).clamp(min=.2,max=6.).pow(-.20)
        for ep in range(5):
            model.train()
            total = 0.
            for idx in torch.randperm(len(y)).split(512):
                prediction = model(x[idx])
                loss = nn.functional.cross_entropy(prediction, y[idx], weight=balancing)
                optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
                total += float(loss.detach())*len(idx)
            print("realignment", stage+1, "epoch", ep+1, "loss", round(total/len(y),3), flush=True)
        del x, y
        weights = export()
        dest = opts.output.with_suffix(".pending.npz")
        np.savez_compressed(dest, **{key: val.astype("float16") for key,val in weights.items()})
        dest.replace(opts.output)


if __name__ == "__main__":
    main()
