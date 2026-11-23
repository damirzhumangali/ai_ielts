"""Build and score a third acoustic alphabet made of frequent pieces of Russian words."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_letters


def learn(texts, size):
    """Train byte-pair merges on individual word spellings with an explicit left boundary."""
    words = Counter(word for text in texts for word in text.split())
    sequences = {word: tuple(" " + word) for word in words}
    symbols = list(ru_letters.ALPHABET)
    used = set(symbols)
    counts, where = Counter(), defaultdict(set)

    def update(word, sequence, sign):
        for pair, frequency in Counter(zip(sequence, sequence[1:])).items():
            counts[pair] += sign * words[word] * frequency
            if sign == 1:
                where[pair].add(word)
            else:
                where[pair].discard(word)

    for word, sequence in sequences.items():
        update(word, sequence, 1)
    merges = []
    while len(symbols) < size and counts:
        pair = max(counts, key=lambda k: (counts[k], k))
        if counts[pair] < 2:
            break
        symbol = "".join(pair)
        for word in list(where[pair]):
            old = sequences[word]
            update(word, old, -1)
            joined = []
            i = 0
            while i < len(old):
                if old[i:i+2] == pair:
                    joined.append(symbol)
                    i += 2
                else:
                    joined.append(old[i])
                    i += 1
            sequences[word] = tuple(joined)
            update(word, joined, 1)
        del counts[pair]
        if symbol not in used:
            used.add(symbol)
            symbols.append(symbol)
        merges.append(pair)
    return Vocabulary(symbols, merges)


class Vocabulary:
    def __init__(self, symbols, merges):
        self.symbols = tuple(symbols)
        self.merges = tuple(tuple(pair) for pair in merges)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.ids = {symbol: i for i, symbol in enumerate(self.symbols)}

    @lru_cache(maxsize=65536)
    def word(self, word):
        pieces = list(" " + word)
        while len(pieces) > 1:
            choices = [(self.ranks[pair], i) for i, pair in enumerate(zip(pieces, pieces[1:])) if pair in self.ranks]
            if not choices:
                break
            _, i = min(choices)
            pieces[i:i+2] = [pieces[i] + pieces[i+1]]
        return tuple(self.ids[piece] for piece in pieces)

    def encode(self, text):
        return [piece for word in ru_letters.normalize_text(text).split() for piece in self.word(word)]

    def greedy(self, frames):
        best = frames.argmax(axis=1)
        keep = (best != 0) & np.r_[True, best[1:] != best[:-1]]
        return "".join(self.symbols[i] for i in best[keep]).strip()


@lru_cache(maxsize=4)
def load(path):
    with np.load(Path(path), allow_pickle=False) as data:
        symbols = tuple(data["piece_symbols"].tolist())
        if symbols[:len(ru_letters.ALPHABET)] != ru_letters.ALPHABET or len(set(symbols)) != len(symbols):
            raise ValueError("Incompatible Russian word-piece alphabet")
        if "piece_head.weight" in data and len(data["piece_head.weight"]) != len(symbols):
            raise ValueError("The Russian subword alphabet does not match its acoustic head")
        return Vocabulary(symbols, data["piece_merges"].tolist())


def scores(features, weights):
    """Return letter, phone and word-piece CTC log posteriors from the shared encoder."""
    values = ru_letters._encoded_features(features, weights)
    return tuple(ru_letters._readout(values, weights, head) for head in ("head", "phone_head", "piece_head"))


@lru_cache(maxsize=4)
def _trie(lexicon, vocabulary):
    import ru_phone_beam
    return ru_phone_beam.Pronunciations(lexicon, encode_word=vocabulary.word)


def decode(frames, lexicon, vocabulary, width=40):
    """Search word combinations independently using only their acoustic word-piece sequences."""
    import ru_phone_beam
    return ru_phone_beam.decode(frames, _trie(lexicon, vocabulary), width=width, language_weight=.72,
                                word_bonus=1.3, symbols_per_frame=14)
