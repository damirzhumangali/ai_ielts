"""Fit a bidirectional factored word language model from random weights using local text."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Predictor(nn.Module):
    def __init__(self, slots):
        super().__init__()
        vocabulary = int(slots.max()) + 1
        self.word = nn.Embedding(vocabulary, 64)
        self.direction = nn.Embedding(2, 24)
        self.hidden = nn.Linear(5 * 64 + 24, 192)
        self.classes = nn.Linear(192, len(slots))
        self.projection = nn.Linear(192, 48)
        self.local = nn.Embedding(vocabulary, 48)
        self.bias = nn.Parameter(torch.zeros(vocabulary))
        groups = np.zeros(vocabulary, dtype='i8')
        indices = np.zeros(vocabulary, dtype='i8')
        for group, row in enumerate(slots):
            valid = np.flatnonzero(row >= 0)
            groups[row[valid]] = group
            indices[row[valid]] = valid
        self.register_buffer('groups', torch.from_numpy(groups))
        self.register_buffer('ranks', torch.from_numpy(indices))
        self.register_buffer('slots', torch.from_numpy(slots.astype('i8')))
        nn.init.normal_(self.local.weight, std=.10)

    def forward(self, history, direction, target):
        inp = torch.cat((self.word(history).flatten(1), self.direction(direction)), dim=1)
        hidden = F.gelu(self.hidden(inp), approximate='tanh')
        group = self.groups[target]
        allowed = self.slots[group]
        available = allowed.clamp_min(0)
        scores = (self.projection(hidden)[:, None, :] * self.local(available)).sum(-1) + self.bias[available]
        scores = scores.masked_fill(allowed < 0, -10000.)
        return F.cross_entropy(self.classes(hidden), group) + F.cross_entropy(scores, self.ranks[target])


def sample(corpus, offsets, questions, all_ids, rng, batch):
    regular = rng.choice(all_ids, batch - batch // 3)
    ids = np.r_[regular, rng.choice(questions, batch // 3)]
    direction = rng.integers(0, 2, batch)
    lengths = offsets[ids + 1] - offsets[ids]
    ahead = rng.integers(1, lengths)
    pos = np.where(direction, offsets[ids + 1] - 1 - ahead, offsets[ids] + ahead)
    step = (1 - 2 * direction)[:, None]
    history = pos[:, None] - step * np.arange(5, 0, -1)
    history = np.clip(history, offsets[ids, None], offsets[ids + 1, None] - 1)
    return corpus[history], direction, corpus[pos]


def run(args):
    torch.manual_seed(4281)
    torch.set_num_threads(3)
    rng = np.random.default_rng(args.seed)
    corpus = np.load(args.work/'tokens.npy', mmap_mode='r')
    with np.load(args.work/'index.npz', allow_pickle=False) as data:
        offsets, questions, words, slots = [data[k] for k in ('offsets','questions','words','slots')]
    sentences = np.arange(len(questions))
    train = sentences[sentences % 137 != 0]
    held = sentences[sentences % 137 == 0]
    model = Predictor(slots).to(args.device)
    previous_steps = 0
    if args.initialize:
        with np.load(args.initialize, allow_pickle=False) as prev, torch.no_grad():
            if not np.array_equal(prev['slots'], slots) or not np.array_equal(prev['words'], words):
                raise ValueError("Initialization vocabulary differs from the training corpus")
            for name, param in model.named_parameters():
                param.copy_(torch.from_numpy(prev[name].astype('f')))
            previous_steps = int(prev['steps'])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0002)
    def batch(pool, qry, random, n):
        return [torch.as_tensor(a.astype('int64', copy=False), device=args.device)
                for a in sample(corpus, offsets, qry, pool, random, n)]
    train_q = train[questions[train]]
    dev_q = held[questions[held]]
    dev_rng = np.random.default_rng(997)
    dev = [batch(held, dev_q, dev_rng, args.batch) for _ in range(12)]
    best = float('inf')
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        if step == 1 + int(args.steps * .72):
            for group in opt.param_groups:
                group['lr'] *= .48
        loss = model(*batch(train, train_q, rng, args.batch))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 4.)
        opt.step()
        if step in (1, 50) or step % args.evaluate == 0 or step == args.steps:
            with torch.no_grad():
                score = float(torch.stack([model(*row) for row in dev]).mean().item())
            print(f'{step}/{args.steps} dev nll {score:.4f} train {loss.item():.4f}, '
                  f'{step / max(time.monotonic() - start, .01):.2f} batches/s', flush=True)
            if score < best:
                best = score
                arrays = {name: value.detach().cpu().numpy().astype('f2')
                          for name, value in model.named_parameters()}
                temp = args.output.with_suffix('.tmp.npz')
                np.savez_compressed(temp, **arrays, words=words, slots=slots, steps=previous_steps + step,
                                    training_sentences=len(train), holdout_nll=score)
                temp.replace(args.output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--device', default='cpu', choices=['cpu','mps'])
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--evaluate', type=int, default=500)
    p.add_argument('--lr', type=float, default=.002)
    p.add_argument('--initialize', type=Path)
    p.add_argument('--seed', type=int, default=517)
    run(p.parse_args())
