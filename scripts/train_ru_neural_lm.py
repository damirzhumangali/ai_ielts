"""Train a factored word context model on attributed Russian text with no recorded test prompts."""
import argparse
import bz2
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_ru_context_lm import sentences
from scripts.train_ru_letter_lexicon import tokens
from scripts.train_ru_word_lm import _rows


def make_classes(words, counts, pairs, boundary):
    """Induce word classes using recurring neighbors and word endings, without a tagger."""
    frequent = np.argsort(counts)[-65:]
    index = {word: i for i, word in enumerate(frequent)}
    endings = Counter(w[-3:] for w in words).most_common(80)
    end_index = {ending: i for i, (ending, _) in enumerate(endings)}
    size = len(counts)
    features = np.zeros((size, 2 * len(index) + len(endings)), dtype="f")
    for key, count in pairs.items():
        left, right = divmod(key, size)
        if left in index:
            features[right, index[left]] += count
        if right in index:
            features[left, len(index) + index[right]] += count
    contexts = features[:, :2 * len(index)]
    contexts /= np.maximum(contexts.sum(axis=1, keepdims=True), 1)
    np.sqrt(contexts, out=contexts)
    for i, word in enumerate(words):
        if word[-3:] in end_index:
            features[i, 2 * len(index) + end_index[word[-3:]]] = .55
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-6)
    rng = np.random.default_rng(493)
    ranked = np.argsort(-counts)
    free = ranked[128:]
    means = features[rng.choice(free[:12000], 128, replace=False)].copy()
    for _ in range(9):
        labels = np.argmax(features[free] @ means.T, axis=1)
        nxt = np.zeros_like(means)
        np.add.at(nxt, labels, features[free])
        means = nxt / np.maximum(np.linalg.norm(nxt, axis=1, keepdims=True), 1e-6)
    # Reserve a cluster for the most common words. Subdivide other clusters to
    # bound the cost of the conditional softmax, even for productive endings.
    partitions = [ranked[:128]]
    for group in np.unique(labels):
        same = free[labels == group]
        partitions.extend(same[i:i + 128] for i in range(0, len(same), 128))
    slots = np.full((len(partitions), 128), -1, dtype='i4')
    for group, members in enumerate(partitions):
        slots[group, :len(members)] = members
    return slots


def prepare(args):
    with np.load(args.lexicon, allow_pickle=False) as data:
        words = data['words'].tolist()
    ids = {w:i for i,w in enumerate(words)}
    boundary, unknown = len(words), len(words) + 1
    with bz2.open(args.audio_index, 'rt', encoding='utf8') as f:
        recorded = {line.split('\t', 1)[0] for line in f}
    excluded = {tokens(text) for i, _, text, *_ in _rows(args.text) if i in recorded}
    forbidden = set(args.exclude_hashes.read_text().split()) if args.exclude_hashes else set()
    size = unknown + 1
    counts = np.zeros(size, dtype=np.int64)
    pairs = Counter()
    packed = bytearray()
    offsets = [0]
    questions = []
    excluded_hashes = 0
    for sequence, question in sentences(args.text, excluded):
        if forbidden and hashlib.sha256(' '.join(sequence).encode()).hexdigest() in forbidden:
            excluded_hashes += 1
            continue
        encoded = [boundary, *(ids.get(x, unknown) for x in sequence), boundary]
        for w in encoded:
            counts[w] += 1
        pairs.update(a * size + b for a, b in zip(encoded, encoded[1:]))
        packed.extend(np.array(encoded, dtype='<u2').tobytes())
        offsets.append(offsets[-1] + len(encoded))
        questions.append(question)
    slots = make_classes(words, counts, pairs, boundary)
    np.save(args.work/'tokens.npy', np.frombuffer(packed, dtype='<u2'))
    np.savez(args.work/'index.npz', offsets=np.asarray(offsets, dtype='i4'), questions=questions,
             words=words, slots=slots, source_sentences=len(questions), excluded_recorded=len(excluded),
             excluded_hashes=excluded_hashes)
    print(f'{len(questions)} distinct texts, {sum(questions)} questions, {len(packed)//2} tokens, '
          f'{len(slots)} induced word classes, excluded {len(excluded)} recorded texts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', type=Path)
    parser.add_argument('audio_index', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--lexicon', type=Path, default=ROOT/'models/ru_context_lm.npz')
    parser.add_argument('--exclude-hashes', type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    prepare(args)


if __name__ == '__main__':
    main()
