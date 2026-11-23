"""Word beam search that can use subsequent speech to disambiguate an earlier word."""
from functools import lru_cache

import numpy as np

import ru_letter_beam as beam
import ru_neural_lm as neural
import ru_open_decoder as decoder


class DirectedLexicon:
    def __init__(self, counts, network, reverse):
        self.counts = counts
        self.network = network
        if any(network.ids.get(word) != i for i, word in enumerate(counts.words)):
            raise ValueError('The neural and count lexicons have different word IDs')
        self.children = counts.children
        self.terminal = counts.terminal
        self.boundary = counts.boundary
        self.start_context = (self.boundary,) * 5
        self.reverse = int(reverse)

    def advance(self, context, word):
        return (*context[1:], word)

    @lru_cache(maxsize=4096)
    def _context(self, history):
        n = self.network
        inputs = np.r_[n.word[list(history)].ravel(), n.direction[self.reverse]]
        h = inputs @ n.hidden + n.hidden_bias
        h = .5 * h * (1 + np.tanh(.79788456 * (h + .044715 * h ** 3)))
        return neural.log_softmax(h @ n.classes + n.class_bias), h @ n.projection + n.projection_bias

    @lru_cache(maxsize=8192)
    def _group(self, history, group):
        coarse, projected = self._context(history)
        n = self.network
        indices = n.slots[group]
        scores = n.local[indices] @ projected + n.bias[indices]
        scores[indices < 0] = -np.inf
        return neural.log_softmax(scores) + coarse[group]

    @lru_cache(maxsize=65536)
    def conditional(self, history, word):
        n = self.network
        neural_score = self._group(history, int(n.groups[word]))[n.ranks[word]]
        return .50 * self.counts.conditional(history[-2:], word) + .50 * float(neural_score)

    @lru_cache(maxsize=1024)
    def _neural_prefixes(self, history):
        coarse, _ = self._context(history)
        values = {}
        num_groups = min(7, len(coarse))
        for group in np.argpartition(coarse, -num_groups)[-num_groups:]:
            probs = self._group(history, int(group))
            num_words = min(8, len(probs))
            for slot in np.argpartition(probs, -num_words)[-num_words:]:
                word = self.network.slots[group, slot]
                if word < 0 or word >= self.boundary:
                    continue
                for node in self.counts.paths[word]:
                    values[node] = max(values.get(node, -99.), float(probs[slot]))
        return values

    @lru_cache(maxsize=98304)
    def prefix_score(self, history, node):
        if node == 0:
            return 0.
        count = self.counts.prefix_score(history[-2:], node)
        neural_score = self._neural_prefixes(history).get(node, self.counts.potential[node] - .5)
        return .5 * count + .5 * neural_score


@lru_cache(maxsize=1)
def reversed_counts():
    return decoder.ContextLexicon(decoder.MODEL, reverse=True)


@lru_cache(maxsize=1)
def _backwards():
    return DirectedLexicon(reversed_counts(), neural.model(), True)


def paths(frames):
    """New candidates from the end of the same recording, returned in normal word order."""
    alternatives = beam.decode(frames[::-1], _backwards(), width=60, lm_weight=.78, word_bonus=1.7)
    return [text[::-1] for text, _ in alternatives[:15]]
