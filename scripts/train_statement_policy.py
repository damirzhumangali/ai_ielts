"""Fit a whole-answer ranker and an acoustic confidence model for the local IELTS recognizer."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_spelling as spelling
import question_verifier as verifier
import speaking_coach
import starter
import statement_recognition as statements
import talk_recognition


MANIFEST = ROOT / 'data' / 'english_statement_calibration.tsv.gz'


def logistic(x, targets, weights, regularization):
    """Weighted logistic fit, with ridge regularization and an unpenalized final intercept."""
    result = np.zeros(x.shape[1])
    ridge = np.eye(len(result)) * regularization
    ridge[-1, -1] = .01
    for iteration in range(35):
        pred = 1 / (1 + np.exp(-np.clip(x @ result, -40, 40)))
        curvature = (x.T * (weights * pred * (1 - pred))) @ x + ridge
        delta = np.linalg.solve(curvature, x.T @ ((pred - targets) * weights) + ridge @ result)
        result -= delta
        if np.linalg.norm(delta) < 1e-5:
            break
    return result


def rank_weights(training):
    features, labels, weights = [], [], []
    for x, errors in training:
        left, right = np.triu_indices(len(errors), 1)
        gap = errors[left] - errors[right]
        unequal = abs(gap) > .0001
        left, right, gap = left[unequal], right[unequal], gap[unequal]
        if not len(left):
            continue
        weight = np.minimum(1., abs(gap)) * (1.2 - np.minimum(.95, np.minimum(errors[left], errors[right])))
        features.append(x[left] - x[right])
        labels.append(gap < 0)
        weights.append(15 * weight / weight.sum())
    x = np.vstack(features)
    scale = np.maximum(np.std(x, axis=0), .02)
    design = np.column_stack((x / scale, np.zeros(len(x))))
    return logistic(design, np.concatenate(labels), np.concatenate(weights), 2.)[:-1] / scale


def score_letters(letters, paths):
    return spelling.sequence_costs(letters, [' '.join(p) for p in paths])


def cache_recording(row, audio_dir, cache_dir):
    key = row['audio_id']
    wav = (audio_dir / (key + '.wav')).read_bytes()
    if hashlib.sha256(wav).hexdigest() != row['wav_sha256']:
        raise ValueError('Unexpected recording for ' + key)
    sound = starter.prepare_mic(starter.read_wav(wav, max_seconds=40))
    if sound is None:
        raise ValueError('No speech in ' + key)
    state = {'topic':'home', 'move':'opening', 'goal_type':'', 'phase':'interview'}
    examples = (*speaking_coach.speech_examples(state, language='en'), 'Speak Russian.',
                "Let's speak Russian.", 'Switch to Russian.')
    original = talk_recognition.recognize(wav, examples, verify_origin=True)
    old, new, frames = statements.readings(sound, {})
    paths, x = statements.matrices(original, old, new, *frames)
    letters = spelling.log_probabilities(spelling.observations(sound), spelling.model())
    spell = np.minimum(score_letters(letters, paths), 5.)
    np.savez_compressed(cache_dir / (key + '.npz'), x=np.column_stack((x,spell)),
                        paths=[' '.join(p) for p in paths], a=frames[0].astype('f2'),
                        b=frames[1].astype('f2'), c=frames[2].astype('f2'), letters=letters.astype('f2'))


def training_rows(manifest):
    with gzip.open(manifest, 'rt', encoding='utf-8') as stream:
        return [row for row in csv.DictReader(stream, delimiter='\t') if row['split']=='train']


def fit(manifest, audio_dir, cache, output):
    rows = training_rows(manifest)
    cache.mkdir(parents=True, exist_ok=True)
    samples = []
    for row in rows:
        artifact = cache / (row['audio_id']+'.npz')
        if not artifact.exists():
            cache_recording(row, audio_dir, cache)
        with np.load(artifact, allow_pickle=False) as saved:
            paths = [tuple(s.split()) for s in saved['paths'].tolist()]
            x = saved['x'].astype('d')
        ref = verifier.wording(row['reference'])
        errors = np.array([statements._distance(ref, p)/len(ref) for p in paths])
        samples.append((artifact, paths, x, errors))
    weights = rank_weights([(x,err) for _,_,x,err in samples])
    features, exact = [], []
    for artifact, paths, x, errors in samples:
        scores = x @ weights
        best = int(scores.argmax())
        with np.load(artifact, allow_pickle=False) as saved:
            frames = tuple(saved[k].astype('f') for k in ('a','b','c'))
            letters = saved['letters'].astype('f')
        obs, _ = statements.decision_features(paths[best], x, scores, best, frames, letters,
                                              lambda seqs:score_letters(letters,seqs))
        features.append(obs)
        exact.append(errors[best] == 0)
    x = np.stack(features)
    center, scale = x.mean(0), np.maximum(.02, x.std(0))
    design = np.column_stack(((x-center)/scale, np.ones(len(x))))
    gate = logistic(design, np.array(exact), np.ones(len(x)), 7.5)
    np.savez_compressed(output, rank=weights, center=center, scale=scale, gate=gate, auto=.75)
    print(f'Fitted on {len(rows)} utterances. Policy: {output}')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('audio_dir', type=Path, help='16 kHz PCM16 WAVs named by Tatoeba audio ID')
    cli.add_argument('cache_dir', type=Path, help='new feature cache for these exact acoustic models')
    cli.add_argument('--manifest', type=Path, default=MANIFEST)
    cli.add_argument('--output', type=Path, default=ROOT/'models/english_statement_policy.npz')
    args=cli.parse_args()
    fit(args.manifest,args.audio_dir,args.cache_dir,args.output)
