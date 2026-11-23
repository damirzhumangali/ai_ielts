"""Fit the local word language model for open Russian speech on attributed Tatoeba text."""
import argparse
import bz2
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ru_question_language
from scripts.train_ru_letter_lexicon import tokens
from scripts.train_ru_word_lm import AUTHORS, _rows


def sentences(path, excluded):
    seen = set()
    for _, language, text, owner, *_ in _rows(path):
        if language != "rus" or owner not in AUTHORS or any(c.isdigit() or c.isascii() and c.isalpha() for c in text):
            continue
        words = tokens(text)
        if not 2 <= len(words) <= 24 or words in excluded:
            continue
        fingerprint = hashlib.blake2b(" ".join(words).encode(), digest_size=12).digest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        yield words, text.endswith("?")


def pack(counter, minimum):
    keys = np.fromiter((key for key, value in counter.items() if value >= minimum), dtype=np.int64)
    keys.sort()
    counts = np.fromiter((counter[int(key)] for key in keys), dtype=np.int32)
    return keys, counts


def train(text_path, audio_path, output):
    with bz2.open(audio_path, "rt", encoding="utf8") as stream:
        recorded = {line.split("\t", 1)[0] for line in stream}
    excluded = {tokens(text) for ident, _, text, *_ in _rows(text_path) if ident in recorded}
    freq, questions = Counter(), Counter()
    for words, question in sentences(text_path, excluded):
        freq.update(words)
        if question:
            questions.update(words)
    vocab = set(word for word, _ in freq.most_common(32000))
    vocab.update(word for word, _ in questions.most_common(11000))
    vocab.update(w for word in ru_question_language.vocabulary() for w in tokens(word))
    words = sorted(vocab)
    ids = {w: i for i, w in enumerate(words)}
    boundary = len(words)
    size = boundary + 1
    unigram = np.zeros(size, dtype=np.int32)
    pairs, triples = Counter(), Counter()
    records = 0
    for seq, question in sentences(text_path, excluded):
        # Reweight questions gently. The same tutor also listens to statements.
        weight = 3 if question else 1
        a, b = boundary, boundary
        for c in [*(ids.get(w, -1) for w in seq), boundary]:
            if c >= 0:
                unigram[c] += weight
                if b >= 0:
                    pairs[b * size + c] += weight
                    if a >= 0:
                        triples[(a * size + b) * size + c] += weight
            a, b = b, c
        records += 1
    bi, bc = pack(pairs, 2)
    tri, tc = pack(triples, 4)
    np.savez_compressed(output, words=words, unigrams=unigram, pair_ids=bi, pair_counts=bc,
                        tri_ids=tri, tri_counts=tc, records=records, excluded=len(excluded), authors=AUTHORS,
                        text_hash=hashlib.sha256(text_path.read_bytes()).hexdigest(),
                        audio_hash=hashlib.sha256(audio_path.read_bytes()).hexdigest())
    print(records, len(excluded), len(words), len(bi), len(tri), output.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", type=Path)
    p.add_argument("audio_index", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "models" / "ru_context_lm.npz")
    args = p.parse_args()
    train(args.text, args.audio_index, args.output)
