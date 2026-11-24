"""Score missing and extra words against the whole recording with Sam's own CTC heads."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import ctc_loss

import english_detail_acoustic as detail
import english_extended_consensus as consensus
import english_phone_ctc as phonetic
import english_spelling as spelling


MODEL = Path(__file__).resolve().parent / "models" / "english_extended_length_edits.npz"
PROTECTED = {"number", "negation", "time", "person"}


def proposals(words, readings, greedy, alternatives):
    if len(readings) != 8 or len(greedy) != 2 or not 4 <= len(words) <= 160:
        return
    sources = [*readings, *greedy, *alternatives[:4]]
    sources.extend([""] * (14 - len(sources)))
    aligned = [consensus.align(words, source.split()) for source in sources]
    for index in range(len(words) + 1):
        gaps = [row[index][0] if len(row[index]) == 1 else "" for _, row in aligned]
        options = [
            ("insert", word, gaps)
            for word, count in Counter(gaps[:10]).items()
            if word and count >= 2
        ]
        if index < len(words):
            values = [row[index] for row, _ in aligned]
            if values[:10].count("") >= 2:
                options.append(("remove", "", values))
        for mode, word, votes in options:
            original = words[index] if mode == "remove" else ""
            if detail.kind(word or original) in PROTECTED:
                continue
            hits = np.array([value == word for value in votes])
            left, right = index - 1, index + int(mode == "remove")
            context = [
                (left < 0 or row[left] == words[left]) and
                (right == len(words) or row[right] == words[right])
                for row, _ in aligned
            ]
            features = [
                1., *hits, hits[:8].mean(), hits[8:10].mean(), hits[10:].mean(),
                (hits & context).mean(), words.count(word) / len(words),
                float(left < 0 or right == len(words)), min(len(word), 10) / 10,
                min(len(original), 10) / 10, float(bool(detail.kind(word))),
                float(bool(detail.kind(original))), min(len(words), 30) / 30,
            ]
            yield index, mode, word, features


def edited(words, index, mode, word):
    return words[:index] + ([word] if word else []) + words[index + int(mode == "remove"):]


def labels(words, head, tokenizer, units):
    if head == 0:
        return [spelling.SYMBOLS[c] for c in " ".join(words)]
    if head == 1:
        return [token for word in words for token in tokenizer.encode_word(word)]
    if head == 2:
        sequence = []
        for word in words:
            phones = phonetic.pronunciation_ids(word)
            if not phones:
                return []
            if sequence:
                sequence.append(1)
            sequence.extend(phones)
        return sequence
    return units.encode(" ".join(words))


def path_costs(frame, paths, head, tokenizer, units):
    # Limit the CTC workspace independently of the length of the student's turn.
    frame = torch.as_tensor(frame)
    costs = []
    for start in range(0, len(paths), 8):
        batch = [labels(words, head, tokenizer, units) for words in paths[start:start + 8]]
        sizes = [len(tokens) for tokens in batch]
        targets = torch.tensor([token for tokens in batch for token in tokens], dtype=torch.long)
        loss = ctc_loss(frame[:, None, :].expand(-1, len(batch), -1), targets,
                        [len(frame)] * len(batch), sizes, reduction="none").numpy()
        loss[np.asarray(sizes) == 0] = np.inf
        costs.extend(loss)
    values = np.asarray(costs)
    if not np.isfinite(values[0]):
        return np.zeros(len(paths))
    values[~np.isfinite(values)] = values[0] + 15.
    return np.clip(values[0] - values, -15., 15.) / 5.


def candidates(anchor, readings, greedy, alternatives, frames, tokenizer, units):
    words = anchor.split()
    options = list(proposals(words, readings, greedy, alternatives))
    if not options:
        return []
    # CTC may align the surrounding words differently after adding or removing
    # one token. Scoring complete paths lets it choose those boundaries again.
    paths = [words, *(edited(words, index, mode, word) for index, mode, word, _ in options)]
    evidence = np.stack([
        path_costs(frame, paths, head, tokenizer, units) for head, frame in enumerate(frames)
    ], axis=1)
    return [
        (index, mode, word, np.asarray([*features, *signal, signal.mean(), signal.min(), signal.max()]))
        for (index, mode, word, features), signal in zip(options, evidence[1:])
    ]


def apply(anchor, options, weights, thresholds):
    best = {}
    for index, mode, word, features in options:
        if mode not in weights:
            continue
        gain = float(features @ weights[mode])
        if gain >= thresholds[mode] and gain > best.get((index, mode), (-np.inf, ""))[0]:
            best[index, mode] = gain, word
    words = anchor.split()
    result = []
    for index in range(len(words) + 1):
        if (index, "insert") in best:
            result.append(best[index, "insert"][1])
        if index < len(words) and (index, "remove") not in best:
            result.append(words[index])
    return " ".join(result) or anchor


@lru_cache(maxsize=1)
def parameters():
    with np.load(MODEL, allow_pickle=False) as saved:
        modes = saved["modes"].tolist()
        return {m: saved[m] for m in modes}, {m: float(saved["threshold_" + m]) for m in modes}


def revise(anchor, readings, greedy, alternatives, frames, tokenizer, units):
    weights, thresholds = parameters()
    options = candidates(anchor, readings, greedy, alternatives, frames, tokenizer, units)
    return apply(anchor, options, weights, thresholds)
