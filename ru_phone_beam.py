"""Open Russian word search over CTC phones, with word boundaries inferred during decoding."""
from functools import lru_cache
from heapq import nlargest
from math import log

import numpy as np

import ru_letter_beam as beam
import ru_word_acoustic


class Pronunciations:
    def __init__(self, lexicon, encode_word=ru_word_acoustic.phones):
        self.lm = lexicon
        self.children = [{}]
        self.ends = [[]]
        self.potential = [0.]
        self.last = [0]
        self.paths = []
        for word_id, word in enumerate(lexicon.words):
            sequence = encode_word(word)
            node, path = 0, []
            freq = log(lexicon.prob[word_id])
            for phone in sequence:
                if phone not in self.children[node]:
                    self.children[node][phone] = len(self.children)
                    self.children.append({})
                    self.ends.append([])
                    self.potential.append(freq)
                    self.last.append(phone)
                node = self.children[node][phone]
                path.append(node)
                self.potential[node] = max(freq, self.potential[node])
            self.paths.append(path)
            if path:
                self.ends[node].append(word_id)

    @lru_cache(maxsize=700)
    def _lookahead(self, context):
        frequent, fallback = self.lm.likely_words(context)
        values = {}
        for word, prior in frequent:
            for node in self.paths[word]:
                values[node] = max(prior, values.get(node, -100.))
        return values, fallback

    def prefix(self, context, node):
        if node == 0:
            return 0.
        values, lower = self._lookahead(context)
        return max(values.get(node, -100.), lower + self.potential[node])


def decode(frames, trie, width=44, language_weight=.75, word_bonus=1.2, symbols_per_frame=7):
    if not len(frames):
        return []
    lm = trie.lm
    minus_inf = -np.inf
    # Store blank and nonblank paths separately. Completing a word takes no audio
    # frame, so the identical last and first phones of two words still need a blank.
    active = {(lm.start_context, 0): [0., minus_inf]}
    values = np.argsort(frames, axis=1)[:, -symbols_per_frame:]
    for row, top in zip(frames.tolist(), values.tolist()):
        cutoff = max(row) - 7.
        options = [label for label in top if label and row[label] >= cutoff]
        pending = {}
        for (history, node), (blank, nonblank) in active.items():
            ctx = history[-2:]
            total = beam._log_add(blank, nonblank)
            stay = pending.setdefault((history, node), [minus_inf, minus_inf])
            stay[0] = beam._log_add(stay[0], total + row[0])
            last = trie.last[node]
            if last:
                stay[1] = beam._log_add(stay[1], nonblank + row[last])
            prefix = trie.prefix(ctx, node)
            origins = [(history, node, ctx, -language_weight * prefix)]
            for word in trie.ends[node]:
                completed = language_weight * (lm.conditional(ctx, word) - prefix) + word_bonus
                origins.append((history + (word,), 0, lm.advance(ctx, word), completed))
            for words, root, next_ctx, bonus in origins:
                for phone in options:
                    target = trie.children[root].get(phone)
                    if target is None:
                        continue
                    origin = blank if phone == last else total
                    if origin == minus_inf:
                        continue
                    score = origin + row[phone] + bonus + language_weight * trie.prefix(next_ctx, target)
                    key = words, target
                    if key in pending:
                        path = pending[key]
                        path[1] = beam._log_add(path[1], score)
                    else:
                        pending[key] = [minus_inf, score]
        active = dict(nlargest(width, pending.items(), key=lambda item: beam._log_add(*item[1])))
    final = []
    for (history, node), pair in active.items():
        ctx = history[-2:]
        for word in trie.ends[node]:
            end = lm.conditional(ctx, word) + lm.conditional(lm.advance(ctx, word), lm.boundary)
            score = beam._log_add(*pair) + language_weight * (end - trie.prefix(ctx, node)) + word_bonus
            final.append((" ".join(lm.words[i] for i in (*history[2:], word)), score))
    return sorted(final, key=lambda item: -item[1])
