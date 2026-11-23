"""Fit text and voice question-ending classifiers from scratch on the tutor's local data."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class QuestionNet(nn.Module):
    def __init__(self, size, suffixes):
        super().__init__()
        self.word = nn.Embedding(size, 24, padding_idx=size - 2)
        self.ending = nn.Embedding(suffixes, 12, padding_idx=0)
        self.audio_text = nn.Linear(36 * 8 + 3, 72)
        self.classify = nn.Linear(72, 1)

    def forward(self, ids, endings, length):
        slots = torch.cat((self.word(ids), self.ending(endings)), dim=-1)
        hidden = torch.cat((slots.flatten(1), length), dim=1)
        return self.classify(torch.tanh(self.audio_text(hidden))).flatten()


def fit_text(corpus_dir, steps):
    torch.manual_seed(382)
    torch.set_num_threads(2)
    rng = np.random.default_rng(509)
    corpus = np.load(corpus_dir / "tokens.npy", mmap_mode="r")
    with np.load(corpus_dir / "index.npz", allow_pickle=False) as data:
        words, offsets, labels = data["words"], data["offsets"], data["questions"]
    suffixes = sorted({word[-3:] for word in words})
    ending_ids = {ending: i + 1 for i, ending in enumerate(suffixes)}
    endings = np.asarray([ending_ids[word[-3:]] for word in words] + [0, 0])
    ids = np.arange(len(labels))
    train = ids[(ids % 37 != 0) & (ids % 31 != 0)]
    dev = ids[ids % 37 == 0]
    rng.shuffle(dev)

    def batch(rows):
        begin, end = offsets[rows] + 1, offsets[rows + 1] - 1
        length = end - begin
        positions = np.column_stack((np.minimum(begin[:, None] + np.arange(4), end[:, None]),
                                     np.maximum(begin[:, None] - 1, end[:, None] + np.arange(-4, 0))))
        tokens = corpus[positions].astype("int64")
        metadata = np.column_stack((np.minimum(length, 20) / 20, length <= 3, length >= 7)).astype("f")
        return tuple(torch.from_numpy(a) for a in (tokens, endings[tokens], metadata, labels[rows].astype("f")))

    network = QuestionNet(len(words) + 2, len(suffixes) + 1)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.003, weight_decay=.001)
    valid = batch(dev[:7000])
    best = float("inf")
    result = {}
    for step in range(1, steps + 1):
        ids, affixes, lengths, truth = batch(rng.choice(train, 384))
        ids[rng.random(ids.shape) < .09] = len(words) + 1
        loss = F.binary_cross_entropy_with_logits(network(ids, affixes, lengths), truth)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == int(steps * .7):
            optimizer.param_groups[0]["lr"] *= .45
        if step == 1 or step % 500 == 0 or step == steps:
            with torch.no_grad():
                score = F.binary_cross_entropy_with_logits(network(*valid[:3]), valid[3]).item()
            print(f"Step {step}, text development loss {score:.5f}", flush=True)
            if score < best:
                best = score
                result = {key: value.detach().numpy().astype("f2") for key, value in network.named_parameters()}
                result.update(words=words, suffixes=suffixes, dev_loss=best, step=step, training_sentences=len(train))
    return result


def fit_pitch(path):
    with np.load(path, allow_pickle=False) as data:
        x, labels, speakers = data["contours"].astype("f8"), data["questions"], data["sources"]
    counts = Counter(zip(speakers, labels))
    weights = np.asarray([len(x) / counts[key] / len(counts) for key in zip(speakers, labels)])
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights)).clip(.1)
    predictors = np.c_[np.clip((x - center) / scale, -5, 5), np.ones(len(x))]
    coefficients = np.zeros(predictors.shape[1])
    penalty = 25 * np.eye(len(coefficients))
    penalty[-1, -1] = 0.
    for _ in range(15):
        prob = 1 / (1 + np.exp(-np.clip(predictors @ coefficients, -30., 30.)))
        gradient = predictors.T @ (weights * (prob - labels)) + penalty @ coefficients
        hessian = (predictors.T * (weights * prob * (1 - prob))) @ predictors + penalty
        coefficients -= np.linalg.solve(hessian + .001 * np.eye(len(coefficients)), gradient)
    return dict(pitch_center=center.astype("f"), pitch_scale=scale.astype("f"),
                pitch_weights=coefficients.astype("f"), training_utterances=len(x))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text_corpus", type=Path, help="Directory prepared by train_ru_neural_lm.py")
    p.add_argument("contours", type=Path, help="Training pitch measurements from real Russian recordings")
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=6000)
    args = p.parse_args()
    np.savez_compressed(args.output, **fit_text(args.text_corpus, args.steps), **fit_pitch(args.contours))
