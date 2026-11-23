"""Project-trained word/subword CTC units for English conversational speech."""

from collections import Counter
import numpy as np
import torch
from torch import nn
from net import Network


class WordUnits:
    """Frequent whole words are one acoustic unit. Other words retain their BPE spelling."""

    def __init__(self, bpe, words):
        self.bpe = bpe
        self.words = tuple(words)
        self.labels = list(bpe.labels) + ["▁" + w for w in self.words]
        self.ids = {w: len(bpe.labels) + i for i, w in enumerate(self.words)}

    @classmethod
    def fit(cls, bpe, texts, limit):
        counts = Counter(w for text in texts for w in text.split())
        words = sorted(counts, key=lambda w: (-counts[w], w))
        return cls(bpe, [w for w in words if len(bpe.encode_word(w)) > 1][:limit])

    def encode_word(self, word):
        if word in self.ids:
            return (self.ids[word],)
        return self.bpe.encode_word(word)

    def encode(self, text):
        return [i for word in text.split() for i in self.encode_word(word)]

    def decode(self, tokens):
        return "".join(self.labels[i] for i in tokens).replace("▁", " ").strip()


class ExtendedNetwork(Network):
    def __init__(self, bpe, words, width, layers):
        super().__init__(len(bpe.labels), width, layers)
        self.units = WordUnits(bpe, words)
        self.unit_head = nn.Linear(width, len(self.units.labels))

    @torch.no_grad()
    def warm_start(self, previous):
        missing = self.load_state_dict(previous, strict=False).missing_keys
        if "unit_head.weight" in missing:
            count = self.pairs.out_features
            self.unit_head.weight[:count].copy_(self.pairs.weight)
            self.unit_head.bias[:count].copy_(self.pairs.bias)
            for word, token in self.units.ids.items():
                parts = list(self.units.bpe.encode_word(word))
                self.unit_head.weight[token].copy_(self.pairs.weight[parts].mean(0))
                self.unit_head.bias[token].copy_(self.pairs.bias[parts].mean() - 3.)
        for i, block in enumerate(self.blocks):
            if f"blocks.{i}.out.weight" in missing:
                for projection in [block.out, block.pwo, block.ff2]:
                    nn.init.zeros_(projection.weight)
                    nn.init.zeros_(projection.bias)


def checkpoint_network(saved, tok):
    width = saved["proj.weight"].shape[0]
    layers = sum(k.startswith("blocks.") and k.endswith(".qkv.weight") for k in saved)
    if "unit_vocabulary" in saved:
        return ExtendedNetwork(tok, saved["unit_vocabulary"].tolist(), width, layers)
    return Network(len(tok.labels), width, layers)


def checkpoint_state(net, saved):
    return {k: torch.from_numpy(np.array(saved[k])) for k in net.state_dict()}


def batch_token_peaks(log_probs, labels, lengths):
    """Recover peak frames on a forced CTC path for every utterance in a batch."""
    batch = len(labels)
    states = 2 * max(map(len, labels)) + 1
    ids = np.zeros((batch, states), dtype=np.intp)
    ends = 2 * np.array(list(map(len, labels)), dtype=np.intp)
    for i, seq in enumerate(labels):
        ids[i, 1:ends[i]:2] = seq
    costs = np.full((batch, states), -np.inf, dtype=np.float32)
    costs[:, 0] = 0
    skip = (ids[:, 2:] != 0) & (ids[:, 2:] != ids[:, :-2])
    steps = np.zeros((max(lengths), batch, states), dtype=np.int8)
    one = np.full_like(costs, -np.inf)
    two = np.full_like(costs, -np.inf)
    best = np.empty_like(costs)
    final = np.zeros(batch, dtype=np.intp)
    valid = np.zeros(batch, dtype=bool)
    rows = np.arange(batch)
    frame_limits = np.asarray(lengths) - 1
    for t in range(max(lengths)):
        one[:, 1:] = costs[:, :-1]
        two[:, 2:] = np.where(skip, costs[:, :-2], -np.inf)
        steps[t] = one > costs
        np.maximum(costs, one, out=best)
        steps[t][two > best] = 2
        np.maximum(best, two, out=costs)
        costs += np.take_along_axis(log_probs[:, t], ids, axis=1)
        done = frame_limits == t
        if done.any():
            at = np.where(costs[rows, ends] >= costs[rows, ends - 1], ends, ends - 1)
            final[done] = at[done]
            valid[done] = np.isfinite(costs[rows, at])[done]
    output = []
    for i, seq in enumerate(labels):
        if not valid[i]:
            output.append(None)
            continue
        pos = int(final[i])
        peaks = np.full(len(seq), -1, dtype=np.intp)
        for t in range(lengths[i] - 1, -1, -1):
            if pos % 2:
                j = pos // 2
                old = peaks[j]
                if old < 0 or log_probs[i, t, seq[j]] > log_probs[i, old, seq[j]]:
                    peaks[j] = t
            pos -= int(steps[t, i, pos])
        output.append(peaks)
    return output


def token_peaks(log_probs, labels):
    return batch_token_peaks(log_probs[None], [labels], [len(log_probs)])[0]


def aligned_unit_loss(unit_logits, pair_logits, indices, lengths, data, class_weights=None):
    """Supervise word identities at CTC-aligned BPE peaks in the training audio."""
    device = unit_logits.device
    pairs = pair_logits.detach().log_softmax(-1).cpu().numpy()
    samples, frames, targets = [], [], []
    alignments = batch_token_peaks(pairs, [data[i]["tok"] for i in indices], lengths)
    for b, (i, peaks) in enumerate(zip(indices, alignments)):
        row = data[i]
        if peaks is None:
            continue
        for unit, begin, end in row["unit_spans"]:
            # Centre the word over its own constituent acoustic peaks. An OOV
            # subword keeps its individual aligned emission frame.
            at = peaks[begin + (end - begin - 1) // 2]
            samples.append(b)
            frames.append(int(at))
            targets.append(unit - 1)
    if not targets:
        return unit_logits.sum() * 0.
    # Bound the number of Metal graph shapes when different utterances contain
    # different numbers of target words. Padded indices have no loss.
    size = 128 * ((len(targets) + 127) // 128)
    indices = np.zeros(size, dtype=np.int64)
    labels = np.full(size, -100, dtype=np.int64)
    labels[:len(targets)] = targets
    indices[:len(targets)] = np.array(samples) * unit_logits.shape[1] + np.array(frames)
    scores = unit_logits.flatten(0, 1).index_select(0, torch.from_numpy(indices).to(device))
    return nn.functional.cross_entropy(scores[:, 1:], torch.from_numpy(labels).to(device),
                                       weight=class_weights, label_smoothing=.025)


class RetainedSearch(nn.Module):
    """Retain the earlier search lattice and use the expanded network on its disputed words."""

    def __init__(self, trained, retained):
        super().__init__()
        self.trained = trained
        self.retained = retained
        self.units = trained.units
        self.retained_encoding = None
        self.local_frames = None

    def forward(self, observed, lengths):
        new = self.trained(observed, lengths)
        heads = [*new[:3], self.trained.unit_head(new[4])]
        self.local_frames = [x[0].log_softmax(-1).numpy() for x in heads]
        old = self.retained(observed, lengths)
        self.retained_encoding = (old[1][0].numpy(), old[4][0].numpy())
        return old

    def score(self, memory, masks, seq):
        return self.retained.score(memory, masks, seq)
