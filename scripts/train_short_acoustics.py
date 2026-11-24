"""Train the short-answer acoustic selector on speaker recordings from the calibration manifest."""
import argparse
import csv
import gzip
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import english_answer_lattice as lattice
import english_short_acoustics as short
import english_spelling as spelling
import question_verifier
import starter
from scripts import train_english_lattice as training
from scripts import train_statement_policy as policy


def source_rows(row, wav_dir, cache_dir, base):
    key = row["audio_id"]
    wav = (wav_dir / (key + ".wav")).read_bytes()
    if hashlib.sha256(wav).hexdigest() != row["wav_sha256"]:
        raise ValueError("Unexpected training recording " + key)
    observed = spelling.observations(starter.prepare_mic(starter.read_wav(wav, max_seconds=40)))
    # Older calibration caches may also contain an oracle candidate and per-word
    # labels. Reconstruct exactly the shortlist available at recognition time.
    aug = cache_dir / (key + ".aug.npz")
    word_file = cache_dir / (key + ".agword.npz")
    if aug.exists() and word_file.exists():
        with np.load(aug, allow_pickle=False) as archive:
            if "old" in archive:
                previous = question_verifier.wording(str(archive["old"]))
                paths = [question_verifier.wording(s) for s in archive["paths"]]
                x = archive["x"].astype(float)
                scores = x @ base["rank"]
                ids = list(dict.fromkeys([*np.argsort(-scores)[:6], paths.index(previous)]))
                with np.load(word_file, allow_pickle=False) as saved:
                    if all(str(i) in saved for i in ids):
                        words = [saved[str(i)][:, :-1] for i in ids]
                        rows = np.stack([lattice.candidate_row(x, scores, w, i, base)
                                         for i, w in zip(ids, words)])
                        return observed, [paths[i] for i in ids], rows, words
    paths, previous, rank, phonetic, chars, spoken, frames, letters, phones = training.raw_features(row, wav_dir)
    candidates, features = lattice.candidate_features(
        paths, previous, rank, phonetic, chars, frames, letters, phones, spoken, base
    )
    shortlist, rows, words = lattice.candidate_rows(
        candidates, features, previous, frames, letters, phones, phonetic, chars, base
    )
    return observed, shortlist, rows, words


def samples(manifest, wav_dir, cache_dir, split):
    base = lattice.weights()
    with gzip.open(manifest, "rt", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["split"] != split:
                continue
            observed, paths, rows, words = source_rows(row, wav_dir, cache_dir, base)
            evidence = short.evidence(observed, paths)
            scores = rows @ base["wrank"]
            prior = lattice.posterior(rows, base, "g")
            errors = training.errors(paths, row["reference"])
            yield paths, words, evidence, scores, prior, errors


def fit(examples):
    rank = policy.rank_weights([(short.rank_features(acoustic, raw), errors)
                                for _, _, acoustic, raw, _, errors in examples])
    features, exact, weights, supported = [], [], [], []
    for paths, words, acoustic, raw, prior, errors in examples:
        scores = short.rank_features(acoustic, raw) @ rank
        best = int(scores.argmax())
        indices = [best, *range(len(paths))]
        features.extend(short.confidence_features(acoustic, scores, prior[i], paths[i], words[i], i)
                        for i in indices)
        exact.extend(errors[indices] == 0)
        weights.extend([1., *([1 / len(paths)] * len(paths))])
        supported.extend(acoustic[errors == 0][:, [0, 5]])
    center, scale, coef = training.standardized(np.stack(features), np.array(exact), np.array(weights), 4.)
    return dict(rank=rank, gcenter=center, gscale=scale, gcoef=coef,
                supported_cost=np.quantile(supported, .99, axis=0), automatic=.60)


def publish(output, model):
    output = Path(output)
    if output.suffix != ".npz":
        output = Path(str(output) + ".npz")
    fd, name = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.")
    candidate = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **model)
        short.read_weights(candidate)
        if output.exists():
            candidate.chmod(output.stat().st_mode & 0o777)
        os.replace(candidate, output)
    finally:
        candidate.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("cache_dir", type=Path, help="optional existing English lattice cache directory")
    parser.add_argument("--manifest", type=Path, default=policy.MANIFEST)
    parser.add_argument("--out", type=Path, default=short.MODEL)
    args = parser.parse_args()
    training_examples = list(samples(args.manifest, args.wav_dir, args.cache_dir, "train"))
    publish(args.out, fit(training_examples))
    print(f"Fitted from {len(training_examples)} training recordings.")
