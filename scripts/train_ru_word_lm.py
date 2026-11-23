"""Fit Russian word transition probabilities from an attributed Tatoeba text subset."""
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
import ru_question_language


# A bounded, explicitly attributed text source. No audio is read.
AUTHORS = ("marafon", "odexed", "nina99nv", "Wezel", "sharptoothed")
TOKEN = re.compile(r"[а-яё]+(?:-[а-яё]+)*")
LESSON_WORD = re.compile(r"^(?:уч[иеё]|науч|слов|перевод|произно|урок|экзамен|професси|язык|английск|книг|любим|школ|работ|путешеств|столиц|спорт)")


def _rows(path):
    with bz2.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) >= 4:
                yield fields


def train(text_path, audio_index, output, size=1100):
    # Suppress *all* transcripts for which Tatoeba has audio (regardless of
    # speaker/license), and text duplicates, before learning counts or vocabulary.
    with bz2.open(audio_index, "rt", encoding="utf-8") as file:
        recorded = {line.split("\t", 1)[0] for line in file}
    excluded = {tuple(TOKEN.findall(text.casefold())) for ident, _, text, *_ in _rows(text_path)
                if ident in recorded}
    candidates = set()
    for _, lang, text, owner, *_ in _rows(text_path):
        if lang != "rus" or owner not in AUTHORS or not text.endswith("?"):
            continue
        # Dropping digits or Latin words would create spurious word transitions.
        if re.search(r"[a-zA-Z0-9]", text):
            continue
        sequence = tuple(TOKEN.findall(text.casefold()))
        if 2 <= len(sequence) <= 14 and sequence not in excluded:
            candidates.add(sequence)
    frequencies = Counter(word for sentence in candidates for word in sentence)
    subject_counts = Counter(word for sentence in candidates if any(LESSON_WORD.match(w) for w in sentence)
                             for word in sentence)
    ranked = sorted(frequencies, key=lambda w: (-frequencies[w], w))
    selected = set(ru_question_language.vocabulary())
    selected.update(sorted(subject_counts, key=lambda w: (-subject_counts[w], w))[:360])
    for word in ranked:
        if len(selected) >= size:
            break
        selected.add(word)
    words = sorted(selected)
    ids = {word:i for i,word in enumerate(words)}
    size = len(words)
    start = np.zeros(size, "i4")
    end = np.zeros(size, "i4")
    counts = np.zeros((size, size), "i4")
    triples = Counter()
    for sentence in candidates:
        if sentence[0] in ids:
            start[ids[sentence[0]]] += 1
        if sentence[-1] in ids:
            end[ids[sentence[-1]]] += 1
        for left, right in zip(sentence, sentence[1:]):
            if left in ids and right in ids:
                counts[ids[left], ids[right]] += 1
        sequence = [size, *(ids.get(word, -1) for word in sentence), size]
        triples.update((a, b, c) for a, b, c in zip(sequence, sequence[1:], sequence[2:])
                       if min(a, b, c) >= 0)
    unigram = np.array([frequencies[w] for w in words], "i4")
    output.parent.mkdir(parents=True, exist_ok=True)
    trigrams = np.array(sorted((*key, count) for key, count in triples.items() if count >= 2), "i4")
    np.savez_compressed(output, words=np.array(words), unigram=unigram, start=start, end=end, counts=counts,
                        trigrams=trigrams,
                        records=len(candidates), authors=np.array(AUTHORS),
                        text_hash=hashlib.sha256(text_path.read_bytes()).hexdigest(),
                        index_hash=hashlib.sha256(audio_index.read_bytes()).hexdigest())
    print(f"{len(candidates)} deduplicated questions, {len(excluded)} audio texts excluded, {len(words)} words, "
          f"{(counts > 0).sum()} word pairs, {output.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("audio_index", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "ru_word_lm.npz")
    args = parser.parse_args()
    train(args.text, args.audio_index, args.output)
