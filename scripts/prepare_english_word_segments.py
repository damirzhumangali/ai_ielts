"""Build word-segment training shards from a JSONL or TSV index of local utterances."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import english_phone_ctc as phones
import english_spelling as spelling
import english_spoken_readback as readback
import english_word_segments as segments
import starter


def records(path):
    suffixes = path.suffixes
    opener = gzip.open if suffixes[-1:] == ['.gz'] else open
    suffix = suffixes[-2] if opener is gzip.open else path.suffix
    with opener(path, 'rt', encoding='utf-8', newline='') as source:
        if suffix == '.tsv':
            yield from csv.DictReader(source, delimiter='\t')
        elif suffix == '.jsonl':
            yield from (json.loads(line) for line in source if line.strip())
        else:
            raise ValueError(f'Use a .tsv or .jsonl manifest, optionally compressed with gzip: {path}')


def forced_bounds(log_probs, words):
    """Find the best CTC path for a known transcript and divide gaps between words."""
    labels, owners = [], []
    for i, word in enumerate(words):
        if i:
            labels.append(1)  # The project's phoneme and letter models both use 1 for a space.
            owners.append(-1)
        labels.extend(word)
        owners.extend([i] * len(word))
    if not labels or len(labels) > len(log_probs) - 2:
        return []
    states = np.zeros(2 * len(labels) + 1, dtype=int)
    states[1::2] = labels
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != 0) & (states[2:] != states[:-2])
    back = np.empty((len(log_probs), len(states)), dtype=np.uint8)
    score = np.full(len(states), -np.inf, dtype=np.float32)
    score[0] = 0
    for t, frame in enumerate(log_probs):
        moves = np.stack((score, np.r_[-np.inf, score[:-1]],
                          np.where(skip, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)))
        back[t] = np.argmax(moves, axis=0)
        score = np.max(moves, axis=0) + frame[states]
    state = len(states) - 1 - int(score[-2] > score[-1])
    if not np.isfinite(score[state]):
        return []
    path = np.empty(len(log_probs), dtype=int)
    for t in range(len(path) - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    word_ids = np.asarray(owners)[np.maximum(0, (path - 1) // 2)]
    word_ids[path % 2 == 0] = -1
    positions = [np.flatnonzero(word_ids == i) for i in range(len(words))]
    if not all(len(p) for p in positions):
        return []
    edges = [max(0, positions[0][0] - 2)]
    edges.extend((left[-1] + 1 + right[0]) // 2 for left, right in zip(positions, positions[1:]))
    edges.append(min(len(path), positions[-1][-1] + 3))
    return list(zip(edges, edges[1:]))


def annotated_bounds(row, words):
    items = row.get('words')
    if not items:
        return None
    if isinstance(items, str):
        items = json.loads(items)
    unit = row.get('time_unit') or 'seconds'
    if unit not in ('seconds', 'frames'):
        raise ValueError('time_unit must be seconds or frames (20 ms)')
    if len(items) != len(words):
        raise ValueError('word times do not match the transcript length')
    result = []
    previous_start = 0
    for word, (label, start, end) in zip(words, items):
        if spelling.normalize(label) != word or not np.isfinite(end) or not previous_start <= start <= end:
            raise ValueError('word times must label the transcript in order and use nonnegative boundaries')
        previous_start = start
        scale = 50 if unit == 'seconds' else 1
        result.append((round(start * scale), round(end * scale)))
    return result


def make_segments(row, manifest_dir):
    words = spelling.normalize(row['text']).split()
    bounds = annotated_bounds(row, words)
    path = manifest_dir / row['path']
    if path.suffix.lower() == '.wav':
        sound = starter.read_wav(path.read_bytes(), max_seconds=60)
        if bounds is None:
            sound = starter.prepare_mic(sound)
            if sound is None:
                return None
        observed = spelling.observations(sound)
    elif path.suffix.lower() == '.npy':
        observed = np.load(path, allow_pickle=False).astype(np.float32)
    else:
        raise ValueError(f'Expected a mono PCM16 WAV or a 70-column observation NPY: {path}')
    if observed.ndim != 2 or observed.shape[1] != 70 or not np.isfinite(observed).all():
        raise ValueError(f'Invalid 20 ms acoustic observations in {path}')
    if not len(observed) or not words:
        return None
    adapted = spelling.log_probabilities(observed, readback.models()[0])
    letters = spelling.log_probabilities(observed, spelling.model())
    if bounds is None:
        codes = [phones.pronunciation_ids(word) for word in words]
        if row['group'] == 'ascend':
            bounds = (forced_bounds(adapted, codes) if all(codes) else
                      forced_bounds(letters, [[spelling.SYMBOLS[c] for c in word] for word in words]))
        elif all(codes):
            bounds = forced_bounds(phones.log_probabilities(observed), codes)
        else:
            return None
    fragments = [(word, a, b) for word, (a, b) in zip(words, bounds)
                 if 2 <= b - a <= 90 and a < len(observed) and b <= len(observed) + 2]
    if not fragments:
        return None
    frames = np.column_stack((observed, np.exp(.45 * adapted), np.exp(.45 * letters))).astype(np.float32)
    pooled = segments.pool(frames, [(a, b) for _, a, b in fragments])
    return pooled.astype(np.float16), [word for word, _, _ in fragments], [b - a for _, a, b in fragments]


def write_shard(path, rows):
    arrays = {k: [] for k in ('x', 'word', 'duration', 'key', 'speaker', 'group', 'split')}
    for source, (pooled, words, durations) in rows:
        arrays['x'].append(pooled)
        arrays['word'].extend(words)
        arrays['duration'].extend(durations)
        for field in ('key', 'speaker', 'group', 'split'):
            arrays[field].extend([source[field]] * len(words))
    arrays['x'] = np.concatenate(arrays['x'])
    arrays['duration'] = np.asarray(arrays['duration'], dtype=np.int16)
    np.savez_compressed(path, **arrays)


def build(manifest, output, selection=None, shard_size=260):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Use an empty or new directory for the output shards')
    if shard_size < 1:
        raise ValueError('shard-size must be positive')
    roles = {r['key']: r for r in records(selection)} if selection else None
    seen = set()
    counts = Counter()
    retained = 0
    pending = []
    shard = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.word-segments-', dir=output.parent) as tmp:
        for row in records(manifest):
            key = str(row['key'])
            if roles is not None:
                if key not in roles:
                    continue
                identity = roles[key]
                digest = sha256(spelling.normalize(row['text']).encode()).hexdigest()
                if (row['speaker'], row['split'], digest) != (identity['speaker'], identity['split'], identity['reference_sha256']):
                    raise ValueError(f'Speaker, split or transcript differs from the release selection for {key}')
            if key in seen or not key or row['split'] not in ('train', 'dev'):
                raise ValueError(f'Duplicate or empty key, or unknown split: {key}')
            seen.add(key)
            try:
                result = make_segments(row, manifest.parent)
            except (KeyError, OSError, ValueError, TypeError) as error:
                raise ValueError(f'{key}: {error}') from error
            if result is None:
                continue
            retained += 1
            counts[(row['group'], row['split'])] += len(result[1])
            pending.append((row, result))
            if len(pending) == shard_size:
                write_shard(Path(tmp) / f'tokens-{shard:04}.npz', pending)
                shard += 1
                pending.clear()
        if pending:
            write_shard(Path(tmp) / f'tokens-{shard:04}.npz', pending)
        if not counts:
            raise ValueError('No alignable word segments in this selection')
        Path(tmp).replace(output)
    print(f'{retained}/{len(seen)} input utterances yielded {sum(counts.values())} word segments.', file=sys.stderr)
    if roles is not None and len(seen) < len(roles):
        print(f'The source index contained {len(seen)} of {len(roles)} keys in the selection.', file=sys.stderr)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='Source JSONL or TSV with key, path, text, speaker, group, split and optional words')
    parser.add_argument('output', type=Path, help='New or empty output directory for tokens-*.npz')
    parser.add_argument('--selection', type=Path, help='Filter and verify against the release manifest with normalized transcript hashes')
    parser.add_argument('--shard-size', type=int, default=260, help='Maximum number of aligned utterances in a shard')
    args = parser.parse_args()
    for (group, split), count in sorted(build(args.manifest, args.output, args.selection, args.shard_size).items()):
        print(f'{group}\t{split}\t{count}')
