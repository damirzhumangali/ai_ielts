"""Train a secondary Russian word search for less frequent inflections on local transcripts."""
import argparse
import bz2
from collections import Counter
import csv
import hashlib
import re
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_ru_context_lm import pack, sentences
from scripts.train_ru_letter_lexicon import tokens
from scripts.train_ru_word_lm import _rows


def train(text_path, audio_index, base_model, extra_manifests, output, exclude_hashes=None):
    protected = set(exclude_hashes.read_text().splitlines()) if exclude_hashes else set()
    exclusion_digest = hashlib.sha256(exclude_hashes.read_bytes()).hexdigest() if exclude_hashes else ""
    blocked_texts = set()

    def blocked(words):
        digest = hashlib.sha256(" ".join(words).encode()).hexdigest()
        if digest in protected:
            blocked_texts.add(digest)
            return True
        return False

    with bz2.open(audio_index, "rt", encoding="utf8") as source:
        recorded = {line.split("\t", 1)[0] for line in source}
    excluded = {tokens(text) for ident, _, text, *_ in _rows(text_path) if ident in recorded}
    # Discard every training transcript repeated in a held-out split before
    # learning text frequencies, including duplicates across Common Voice shards.
    extra = set()
    for manifest in extra_manifests:
        with manifest.open(encoding="utf8") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                words = tokens(row["text"])
                raw = re.findall("[а-яa-z0-9]+", row["text"].casefold().replace("ё", "е"))
                if blocked(raw) or blocked(words):
                    excluded.add(words)
                    continue
                if row["split"] == "dev":
                    excluded.add(words)
                elif row["split"] == "train" and 2 <= len(words) <= 28:
                    extra.add(words)
    extra.difference_update(excluded)
    def corpus():
        for words, question in sentences(text_path, excluded):
            if not blocked(words):
                yield words, 3 if question else 1
        for words in sorted(extra):
            yield words, 2
    frequency = Counter()
    for seq, _ in corpus():
        frequency.update(seq)
    with np.load(base_model, allow_pickle=False) as data:
        base_words = data["words"].tolist()
    vocab = set(base_words)
    vocab.update(w for w, n in frequency.items() if n >= 2 and len(w) <= 24)
    # The additional acoustic training transcripts cover read speech and its
    # domain-specific inflections. A word that occurred just once is still useful.
    vocab.update(w for seq in extra for w in seq if len(w) <= 24)
    words = base_words + sorted(vocab.difference(base_words))
    ids = {w: i for i, w in enumerate(words)}
    boundary = len(words)
    size = boundary + 1
    unigram = np.zeros(size, dtype=np.int32)
    pairs, triples = Counter(), Counter()
    n = 0
    for seq, weight in corpus():
        a, b = boundary, boundary
        for c in [*(ids.get(w, -1) for w in seq), boundary]:
            if c >= 0:
                unigram[c] += weight
                if b >= 0:
                    pairs[b * size + c] += weight
                    if a >= 0:
                        triples[(a * size + b) * size + c] += weight
            a, b = b, c
        n += 1
    p, pc = pack(pairs, 2)
    t, tc = pack(triples, 4)
    np.savez_compressed(output, words=words, unigrams=unigram, pair_ids=p, pair_counts=pc,
                        tri_ids=t, tri_counts=tc, records=n, extra_texts=len(extra), excluded=len(excluded), protected_count=len(blocked_texts),
                        exclusion_sha256=exclusion_digest)
    print(f"{len(words)} word forms in {n} normalized texts, {len(extra)} Common Voice texts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("audio_index", type=Path)
    parser.add_argument("manifests", type=Path, nargs="*")
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/ru_context_lm.npz")
    parser.add_argument("--exclude-hashes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.text, args.audio_index, args.base_model, args.manifests, args.output, args.exclude_hashes)
