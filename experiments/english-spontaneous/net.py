from pathlib import Path
from collections import Counter
from functools import lru_cache
import json, math, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import english_spelling as spelling
import english_phone_ctc as phone

P = Path(__file__).resolve().parent


class BPE:
    def __init__(self, recs=None, merges=None, size=192):
        self.base = ["'", *"abcdefghijklmnopqrstuvwxyz", "▁"]
        if merges is None:
            frequencies = Counter()
            for r in recs:
                wgt = 2 if r["group"] in ("ami", "ascend") else 1
                for w in r["text"].split():
                    frequencies[w] += wgt
            forms = {w: tuple("▁" + w) for w in frequencies}
            merges = []
            for _ in range(size - len(self.base) - 1):
                counts = Counter()
                for w, items in forms.items():
                    for a, b in zip(items, items[1:]):
                        counts[a, b] += frequencies[w]
                if not counts:
                    break
                (a, b), n = counts.most_common(1)[0]
                if n < 3:
                    break
                merges.append((a, b))
                for w, items in forms.items():
                    if a in items and b in items:
                        forms[w] = self.apply(items, a, b)
        self.merges = [tuple(p) for p in merges]
        self.labels = ["", *self.base, *[a + b for a, b in self.merges]]
        self.ids = {t: i for i, t in enumerate(self.labels)}

    @staticmethod
    def apply(items, a, b):
        out = []
        i = 0
        while i < len(items):
            if i + 1 < len(items) and items[i] == a and items[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(items[i])
                i += 1
        return tuple(out)

    @lru_cache(maxsize=65536)
    def encode_word(self, w):
        seq = tuple("▁" + w)
        for a, b in self.merges:
            if a in seq and b in seq:
                seq = self.apply(seq, a, b)
        return tuple(self.ids[t] for t in seq)

    def encode(self, text):
        return [v for w in text.split() for v in self.encode_word(w)]

    def decode(self, idx):
        return "".join(self.labels[k] for k in idx).replace("▁", " ").strip()


class LocalEncoder(nn.Module):
    def __init__(self, width=80):
        super().__init__()
        self.input = nn.Linear(70, width)
        self.blocks = nn.ModuleList(
            nn.Linear(3 * width, width) for d in spelling.DILATIONS
        )
        self.norms = nn.ModuleList(nn.LayerNorm(width) for d in spelling.DILATIONS)
        self.head = nn.Linear(width, len(spelling.ALPHABET))

    def forward(self, x, mask):
        x = F.relu(self.input(x)) * mask
        for b, n, d in zip(self.blocks, self.norms, spelling.DILATIONS):
            p = F.pad(x, (0, 0, d, d))
            x = (
                x
                + 0.6 * F.relu(n(b(torch.cat((p[:, : -2 * d], x, p[:, 2 * d :]), -1))))
            ) * mask
        return x


class Block(nn.Module):
    def __init__(self, width, drop=0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.pw = nn.Linear(width, 2 * width)
        self.dw = nn.Conv1d(width, width, 11, padding=5, groups=width)
        self.pwo = nn.Linear(width, width)
        self.norm3 = nn.LayerNorm(width)
        self.ff1 = nn.Linear(width, 3 * width)
        self.ff2 = nn.Linear(3 * width, width)
        self.drop = nn.Dropout(drop)
        self.nh = 4

    def forward(self, x, mask, att):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, self.nh, d // self.nh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // self.nh) + att
        y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.out(y))
        y = F.glu(self.pw(self.norm2(x)), -1) * mask
        y = F.silu(self.dw(y.transpose(1, 2)).transpose(1, 2))
        x = x + self.drop(self.pwo(y))
        return (
            x + self.drop(self.ff2(self.drop(F.silu(self.ff1(self.norm3(x))))))
        ) * mask


class Network(nn.Module):
    def __init__(self, n, width=144, layers=4):
        super().__init__()
        self.local = LocalEncoder()
        self.proj = nn.Linear(80, width)
        self.raw = nn.Linear(70, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.characters = nn.Linear(width, len(spelling.ALPHABET))
        self.pairs = nn.Linear(width, n)
        self.phones = nn.Linear(width, len(phone.LABELS))
        self.embedding = nn.Embedding(n + 2, width)
        self.pos = nn.Embedding(256, width)
        self.language = nn.TransformerDecoderLayer(
            width, 4, 2 * width, 0.1, batch_first=True, norm_first=True
        )
        self.lm_head = nn.Linear(width, n + 2)

    def forward(self, x, lens, seq=None):
        n, t, _ = x.shape
        at = torch.arange(t, device=x.device)
        valid = at[None, :] < lens[:, None]
        mask = valid[:, :, None].to(x.dtype)
        z = self.local(x, mask)
        y = (self.proj(z) + self.raw(x)) * mask
        dist = abs(at[:, None] - at[None, :]).float()
        att = (
            -torch.tensor([0.15, 0.05, 0.015, 0.002], device=x.device)[
                None, :, None, None
            ]
            * dist[None, None]
        )
        att = att.masked_fill(~valid[:, None, None, :], -1e4)
        for blk in self.blocks:
            y = blk(y, mask, att)
        y = self.norm(y)
        a = self.characters(y) + self.local.head(z)
        w = self.pairs(y)
        p = self.phones(y)
        lm = self.score(y, valid, seq) if seq is not None else None
        return a, w, p, lm, y

    def score(self, memory, masks, seq):
        length = seq.shape[1]
        positions = torch.arange(length, device=seq.device)
        if length <= self.pos.num_embeddings:
            location = self.pos(positions)
        else:
            # A densely spoken long turn can require more subwords than the
            # learned position table. Preserve its full causal history.
            location = F.interpolate(self.pos.weight.T[None], size=length,
                                     mode="linear", align_corners=True)[0].T
        z = self.embedding(seq) + location[None, :, :]
        causal = positions[None, :] > positions[:, None]
        return self.lm_head(
            self.language(z, memory, tgt_mask=causal, memory_key_padding_mask=~masks)
        )
