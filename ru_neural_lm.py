"""Score novel Russian word sequences using the tutor's locally trained word embeddings."""
from functools import lru_cache
from pathlib import Path

import numpy as np


def log_softmax(values):
    values = values - values.max(axis=-1, keepdims=True)
    return values - np.log(np.exp(values).sum(axis=-1, keepdims=True))


class WordContext:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.ids = {word: i for i, word in enumerate(data['words'].tolist())}
            self.slots = data['slots']
            w = {name:data[name].astype('f') for name in data if '.' in name or name == 'bias'}
        self.word, self.direction = w['word.weight'], w['direction.weight']
        self.hidden, self.hidden_bias = w['hidden.weight'].T, w['hidden.bias']
        self.classes, self.class_bias = w['classes.weight'].T, w['classes.bias']
        self.projection, self.projection_bias = w['projection.weight'].T, w['projection.bias']
        self.local, self.bias = w['local.weight'], w['bias']
        self.boundary = len(self.ids)
        self.unknown = self.boundary + 1
        groups, ranks = np.nonzero(self.slots >= 0)
        self.groups = np.zeros(self.unknown + 1, dtype='i4')
        self.ranks = np.zeros_like(self.groups)
        self.groups[self.slots[groups, ranks]] = groups
        self.ranks[self.slots[groups, ranks]] = ranks

    def scores(self, texts):
        """Average the forward and backward log probabilities including utterance boundaries."""
        if not texts:
            return np.empty(0, dtype='f')
        histories, requests = {}, {}
        rows, events = [], []
        for i, text in enumerate(texts):
            tokens = tuple(self.ids.get(w, self.unknown) for w in text.split())
            for direction, path in enumerate((tokens, tokens[::-1])):
                history = (self.boundary,) * 5
                for target in (*path, self.boundary):
                    context = (direction, *history)
                    h = histories.setdefault(context, len(histories))
                    request = (h, int(self.groups[target]))
                    distribution = requests.setdefault(request, len(requests))
                    rows.append(i)
                    events.append((distribution, self.ranks[target]))
                    history = (*history[1:], target)
        contexts = np.asarray(list(histories), dtype=np.int32)
        vectors = np.column_stack((self.word[contexts[:, 1:]].reshape(len(contexts), -1),
                                   self.direction[contexts[:, 0]]))
        hidden = vectors @ self.hidden + self.hidden_bias
        hidden = .5 * hidden * (1 + np.tanh(.79788456 * (hidden + .044715 * hidden ** 3)))
        coarse = log_softmax(hidden @ self.classes + self.class_bias)
        projected = hidden @ self.projection + self.projection_bias
        h, group = np.asarray(list(requests), dtype=int).T
        ids = self.slots[group]
        local = np.einsum('nd,nwd->nw', projected[h], self.local[ids], optimize=False) + self.bias[ids]
        local[ids < 0] = -np.inf
        distribution, rank = np.asarray(events, dtype=int).T
        scores = (log_softmax(local) + coarse[h, group, None])[distribution, rank]
        return .5 * np.bincount(rows, weights=scores, minlength=len(texts))


@lru_cache(maxsize=1)
def model():
    return WordContext(Path(__file__).resolve().parent/'models/ru_neural_lm.npz')
