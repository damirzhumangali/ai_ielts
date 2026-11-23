"""Fit the bilingual tutor's acoustic language detector using the two original FLEURS training archives."""
import argparse
import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coach_language_id as lid
import starter
from scripts.prepare_ru_fleurs import convert


def examples(archive, target):
    items = []
    rng = np.random.default_rng(223 + target)
    with tarfile.open(archive, 'r|gz') as source, tempfile.TemporaryDirectory() as temp:
        wav = Path(temp) / 'clip.wav'
        try:
            for entry in source:
                name = Path(entry.name).name
                if not entry.isfile() or not name.endswith('.wav') or entry.size > 4_000_000:
                    continue
                data = source.extractfile(entry).read()
                if len(data) != entry.size:
                    break
                convert(data, wav)
                sound = starter.read_wav(wav.read_bytes(), max_seconds=90)
                held = hashlib.sha256(name.encode()).digest()[0] < 40
                # Include genuine short and long stretches of both languages. All
                # excerpts of a source recording stay together across partitions.
                for seconds in (1.1, 2.2, 4.6, 8):
                    size = int(seconds * 16000)
                    start = rng.integers(0, max(1, len(sound) - size + 1))
                    observed = lid.observations(sound[start:start+size])
                    if observed is not None:
                        items.append((lid.features(observed), target, held, name))
        except (EOFError, tarfile.ReadError):
            if not items:
                raise
    return items


def train(en, ru, output):
    rows = examples(en, 0) + examples(ru, 1)
    x = np.stack([r[0] for r in rows]).astype('d')
    y = np.array([r[1] for r in rows])
    held = np.array([r[2] for r in rows])
    center, scale = x[~held].mean(0), np.maximum(x[~held].std(0), .025)
    design = np.column_stack(((x-center)/scale, np.ones(len(x))))
    a, b = design[~held], y[~held]
    weight = np.zeros(a.shape[1])
    reg = np.diag([10.] * (len(weight) - 1) + [.001])
    balance = len(b)/(2*np.bincount(b)[b])
    for _ in range(20):
        p = 1/(1+np.exp(-np.clip(a@weight,-40,40)))
        hessian = (a.T * (balance*p*(1-p))) @ a + reg
        step = np.linalg.solve(hessian, a.T @ (balance*(p-b)) + reg@weight)
        weight -= step
        if np.linalg.norm(step) < 1e-5:
            break
    np.savez_compressed(output, center=center, scale=scale, weight=weight[:-1], intercept=weight[-1])
    for name, target in [('en',0),('ru',1)]:
        mask = held & (y == target)
        predictions = design[mask] @ weight
        covered = np.abs(predictions) >= np.log(19)
        print(name, 'train/dev recordings', *(len({r[3] for r in rows if r[1]==target and r[2]==split}) for split in [False,True]),
              'dev excerpts', int(mask.sum()), 'confident', int(covered.sum()), 'correct among confident', int((((predictions>0)==target)&covered).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['en','ru','output']:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    train(args.en, args.ru, args.output)
