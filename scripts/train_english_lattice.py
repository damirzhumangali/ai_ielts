"""Fit the local English answer lattice, its word posteriors and its complete-answer decision."""

import argparse
import hashlib
from difflib import SequenceMatcher
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import english_answer_lattice as lattice
import english_phone_ctc
import english_spelling
import english_word_evidence
import question_verifier
import ru_letter_beam
import speaking_coach
import starter
import statement_recognition
import talk_recognition
from scripts import train_statement_policy as policy


def raw_features(row, wav_dir):
    wav = (wav_dir / (row["audio_id"] + ".wav")).read_bytes()
    if hashlib.sha256(wav).hexdigest() != row["wav_sha256"]:
        raise ValueError("Unexpected source WAV checksum for " + row["audio_id"])
    sound = starter.prepare_mic(starter.read_wav(wav, max_seconds=40))
    state = {"topic": "home", "move": "opening", "goal_type": "", "phase": "interview"}
    examples = (
        *speaking_coach.speech_examples(state, language="en"),
        "Speak Russian.",
        "Let's speak Russian.",
        "Switch to Russian.",
    )
    original = talk_recognition.recognize(wav, examples, verify_origin=True)
    old, new, frames = statement_recognition.readings(sound, {})
    paths, features = statement_recognition.matrices(original, old, new, *frames)
    observed = english_spelling.observations(sound)
    letters = english_spelling.log_probabilities(observed, english_spelling.model())
    phones = english_phone_ctc.log_probabilities(observed)
    char_cost = english_spelling.sequence_costs(
        letters, [" ".join(p) for p in paths]
    ).clip(0, 5)
    rank = (
        np.column_stack((features, char_cost)) @ statement_recognition.policy()["rank"]
    )
    variants = lattice.phone_searches(sound)
    characters = [
        question_verifier.wording(text)
        for text, _ in ru_letter_beam.decode(
            letters,
            lattice.letter_lexicon(),
            width=72,
            lm_weight=1.3,
            word_bonus=1.7,
            alphabet=english_spelling.ALPHABET,
        )[:12]
    ]
    spoken = [
        question_verifier.wording(text)
        for text in english_phone_ctc.proposals(phones, statement_recognition.MODEL)
    ]
    return (
        paths,
        paths[int(np.argmax(rank))],
        rank,
        variants,
        characters,
        spoken,
        frames,
        letters,
        phones,
    )


def errors(paths, reference):
    ref = question_verifier.wording(reference)
    return np.array(
        [statement_recognition._distance(ref, path) / len(ref) for path in paths]
    )


def fit_rank(rows, cache, tag):
    training = []
    for row in rows:
        with np.load(cache / (row["audio_id"] + tag), allow_pickle=False) as z:
            paths = [question_verifier.wording(text) for text in z["paths"]]
            training.append((z["x"].astype(float), errors(paths, row["reference"])))
    return policy.rank_weights(training)


def prepare(row, wav_dir, cache, stage, model):
    filename = cache / (
        row["audio_id"] + (".lattice.npz", ".aug.npz", ".agword.npz")[stage]
    )
    if filename.is_file():
        return
    paths, previous, rank, variants, characters, spoken, frames, letters, phones = (
        raw_features(row, wav_dir)
    )
    if stage == 0:
        candidates, x, _, _ = lattice.recognition_features(
            paths, previous, rank, variants, characters, frames, letters
        )
    else:
        candidates, x = lattice.candidate_features(
            paths,
            previous,
            rank,
            variants,
            characters,
            frames,
            letters,
            phones,
            spoken,
            model,
        )
    if stage < 2:
        np.savez_compressed(filename, paths=[" ".join(p) for p in candidates], x=x)
        return
    reference = question_verifier.wording(row["reference"])
    order = np.argsort(-(x @ model["rank"]))
    # The ranker sees rival and positive word paths during fitting.
    # Production only sees its six best paths and the earlier complete reading.
    selected = list(
        dict.fromkeys(
            [
                *order[:6],
                candidates.index(previous),
                int(np.argmin(errors(candidates, row["reference"]))),
            ]
        )
    )
    others = [
        previous,
        *[p[0] for p in variants.values()],
        *characters[:1],
        *[candidates[i] for i in order[:4]],
        *[p[1] for p in variants.values() if len(p) > 1],
    ]
    arrays = {}
    for idx in selected:
        path = candidates[idx]
        observations = np.column_stack(
            (
                english_word_evidence.word_matrix(path, frames, letters, others),
                english_word_evidence.evidence(path, phones, letters),
            )
        )
        matches = [
            i
            for a, b, n in SequenceMatcher(
                None, path, reference, autojunk=False
            ).get_matching_blocks()
            for i in range(a, a + n)
        ]
        arrays[str(idx)] = np.column_stack(
            (observations, np.isin(np.arange(len(path)), matches))
        )
    np.savez_compressed(filename, **arrays)


def standardized(x, labels, weights, regularization):
    center = np.average(x, axis=0, weights=weights)
    scale = np.maximum(
        0.02, np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    )
    design = np.column_stack(((x - center) / scale, np.ones(len(x))))
    return center, scale, policy.logistic(design, labels, weights, regularization)


def fit_decisions(rows, cache, model):
    corpus = []
    examples = []
    labels = []
    weights = []
    for row in rows:
        stem = row["audio_id"]
        with np.load(cache / (stem + ".agword.npz")) as z:
            word_rows = {int(k): z[k] for k in z.files}
        with np.load(cache / (stem + ".aug.npz")) as z:
            paths = [question_verifier.wording(text) for text in z["paths"]]
            x = z["x"].astype(float)
        corpus.append((x, errors(paths, row["reference"]), word_rows))
        for words in word_rows.values():
            examples.append(words[:, :-1])
            labels.append(words[:, -1])
            weights.extend([1 / len(word_rows)] * len(words))
    model["wcenter"], model["wscale"], model["wcoef"] = standardized(
        np.vstack(examples), np.concatenate(labels), np.array(weights), 5.0
    )
    hypotheses = []
    for x, target, word_rows in corpus:
        rank = x @ model["rank"]
        vectors = []
        for i, values in word_rows.items():
            local = lattice.summarize_words(values[:, :-1], model)
            cols = [0, 1, 2, 3, -7]
            other = np.delete(x[:, cols], i, axis=0)
            costs = (other.min(0) - x[i, cols]) * 15 if len(other) else np.zeros(5)
            competing = np.delete(rank, i)
            margin = min(4.0, rank[i] - competing.max()) if len(competing) else 0.0
            vectors.append(np.r_[x[i], local, margin, np.clip(costs, -3.0, 3.0)])
        hypotheses.append((np.stack(vectors), target[list(word_rows)]))
    model["wrank"] = policy.rank_weights(hypotheses)
    examples = []
    labels = []
    weights = []
    for x, target in hypotheses:
        best = int(np.argmax(x @ model["wrank"]))
        examples.extend([x[best], *x])
        labels.extend([target[best] == 0, *(target == 0)])
        weights.extend([1, *([1 / len(x)] * len(x))])
    model["gcenter"], model["gscale"], model["gcoef"] = standardized(
        np.stack(examples), np.array(labels), np.array(weights), 15.0
    )


def fit(wav_dir, cache, output):
    rows = policy.training_rows(policy.MANIFEST)
    cache.mkdir(parents=True, exist_ok=True)
    model = {}
    for stage in range(3):
        for row in rows:
            prepare(row, wav_dir, cache, stage, model)
        if stage < 2:
            model[("lattice_rank", "rank")[stage]] = fit_rank(
                rows, cache, (".lattice.npz", ".aug.npz")[stage]
            )
    fit_decisions(rows, cache, model)
    model["automatic"] = np.array(0.55)
    np.savez_compressed(output, **model)
    print(f"{len(rows)} training recordings. Fitted {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("cache_dir", type=Path)
    parser.add_argument("--output", type=Path, default=lattice.MODEL)
    args = parser.parse_args()
    fit(args.wav_dir, args.cache_dir, args.output)
