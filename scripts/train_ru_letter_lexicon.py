"""Estimate smoothed word-transition counts for a Russian character CTC beam."""
import argparse
import bz2
from collections import Counter
import hashlib
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_ru_word_lm import AUTHORS, _rows
import ru_question_language

WORDS = re.compile("[а-яё]+")


def tokens(text):
    return tuple(WORDS.findall(text.casefold().replace("ё", "е")))


def train(text_path, index_path, output):
    with bz2.open(index_path, "rt", encoding="utf8") as src:
        recorded_ids = {row.split("\t", 1)[0] for row in src}
    excluded = {tokens(text) for ident, _, text, *_ in _rows(text_path) if ident in recorded_ids}
    sequences = set()
    for _, language, text, owner, *_ in _rows(text_path):
        if language != "rus" or owner not in AUTHORS or re.search("[a-zA-Z0-9]", text):
            continue
        sentence = tokens(text)
        if 1 < len(sentence) <= 24 and sentence not in excluded:
            sequences.add(sentence)
    frequencies = Counter(word for sequence in sequences for word in sequence)
    priority = {word for w in ru_question_language.vocabulary() for word in tokens(w)}
    selected = {w for w, _ in sorted(frequencies.items(), key=lambda pair: (-pair[1], pair[0]))[:8000]}
    vocabulary = sorted(selected | priority)
    count = len(vocabulary)
    indices = {w: i for i, w in enumerate(vocabulary)}
    pairs = Counter()
    for sequence in sequences:
        encoded = [count, *(indices.get(w, -1) for w in sequence), count]
        pairs.update(a * (count + 1) + b for a, b in zip(encoded, encoded[1:]) if min(a, b) >= 0)
    items = sorted((key, n) for key, n in pairs.items() if n >= 2)
    pair_ids, pair_freq = zip(*items)
    np.savez_compressed(output, words=vocabulary, unigrams=[frequencies[w] for w in vocabulary] + [len(sequences)],
                        pair_ids=np.asarray(pair_ids, dtype="int32"), pair_counts=np.asarray(pair_freq, dtype="int32"),
                        rows=len(sequences), excluded=len(excluded), authors=AUTHORS,
                        source_hash=hashlib.sha256(text_path.read_bytes()).hexdigest(),
                        index_hash=hashlib.sha256(index_path.read_bytes()).hexdigest())
    print(f"{len(sequences)} texts, {len(excluded)} recorded texts excluded, "
          f"{len(vocabulary)} word forms, {len(pair_ids)} transitions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("audio_index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.text, args.audio_index, args.output)
