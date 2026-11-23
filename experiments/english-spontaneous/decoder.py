from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path
import math, gzip, json, heapq, itertools
import numpy as np
import english_phone_ctc as pc, english_spelling as sp, word_dictation
from net import P


class Lex:
    def __init__(self, base, mode, tok, transitions=None):
        self.words = base["words"]
        self.gram = transitions if transitions is not None else word_dictation.WordTransitions(base)
        self.children = [{}]
        self.ends = [[]]
        self.pot = [0.0]
        self.last = [0]
        for i, w in enumerate(self.words[1:], 1):
            if any(c not in sp.SYMBOLS or c == " " for c in w):
                continue
            if mode == "char":
                seq = [sp.SYMBOLS[x] for x in w]
            elif mode == "bpe":
                seq = tok.encode_word(w)
            else:
                seq = pc.pronunciation_ids(w)
            if not seq:
                continue
            f = math.log(max(1e-14, self.gram.unigram[i]))
            node = 0
            for label in seq:
                dst = self.children[node].get(label)
                if dst is None:
                    dst = len(self.children)
                    self.children[node][label] = dst
                    self.children.append({})
                    self.ends.append([])
                    self.pot.append(f)
                    self.last.append(label)
                node = dst
                self.pot[node] = max(self.pot[node], f)
            self.ends[node].append(i)

    @lru_cache(maxsize=262144)
    def prob(self, hist, w):
        return float(self.gram.next_score(hist, w))


def bpe_decode(f, lex, width=42, alpha=0.72, bonus=1.5):
    S = pc.S
    beam = {((), 0): (0.0, S)}
    for row, top in zip(f.tolist(), np.argpartition(f, -9, axis=1)[:, -9:].tolist()):
        out = {}
        for (hist, node), (pb, pn) in beam.items():
            total = pc.add(pb, pn)
            last = lex.last[node]
            pc.merge(out, (hist, node), total + row[0], pn + row[last] if last else S)
            for label in top:
                if not label:
                    continue
                score = (pb if label == last else total) + row[label]
                dst = lex.children[node].get(label)
                if dst is not None:
                    pc.merge(
                        out,
                        (hist, dst),
                        S,
                        score + alpha * (lex.pot[dst] - lex.pot[node]),
                    )
                if node and lex.ends[node] and label in lex.children[0]:
                    root = lex.children[0][label]
                    for j in lex.ends[node]:
                        q = (
                            score
                            + bonus
                            + alpha
                            * (lex.prob(hist[-3:], j) - lex.pot[node] + lex.pot[root])
                        )
                        pc.merge(out, (hist + (j,), root), S, q)
        beam = dict(heapq.nlargest(width, out.items(), key=lambda kv: max(kv[1])))
    out = {}
    for (hist, node), (pb, pn) in beam.items():
        for j in lex.ends[node]:
            path = hist + (j,)
            score = (
                pc.add(pb, pn)
                + bonus
                + alpha
                * (lex.prob(hist[-3:], j) - lex.pot[node] + lex.prob(path[-3:], 0))
            )
            out[path] = pc.add(out.get(path, S), score)
    return [
        (" ".join(lex.words[i] for i in k), v)
        for k, v in heapq.nlargest(10, out.items(), key=lambda kv: kv[1])
    ]
