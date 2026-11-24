"""Replay the short lattice with and without the learned selector on original validation WAVs."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import english_answer_lattice as lattice
import english_phone_ctc
import english_phone_model
import english_short_acoustics as short
import english_spelling as spelling
import english_word_evidence
import multispeaker_acoustic
import question_verifier
import starter
import statement_recognition
import word_dictation as words
from scripts import train_short_acoustics as training


def final_gate(sound, observed, path):
    if not 3 <= len(path) <= 60 or words.asks_question(path):
        return False
    spectrum = starter._spectrum(sound)
    main = words._acoustic_model()
    silence = main["labels"].tolist().index("pau")
    frames = tuple(question_verifier._speech_frames(f, silence) for f in (
        words._acoustic_frames(spectrum, main), multispeaker_acoustic.scores(spectrum),
        english_phone_model.scores(spectrum)))
    letters = spelling.log_probabilities(observed, spelling.model())
    phones = english_phone_ctc.log_probabilities(observed)
    return bool(english_word_evidence.measures(path, frames, letters, phones)[4] >= -.5
                and not lattice.clearer_lexical_reading(path, observed, letters, phones))


def recording(row, wav_dir, cache_dir, base, model):
    observed, paths, rows, word_rows = training.source_rows(row, wav_dir, cache_dir, base)
    raw = rows @ base["wrank"]
    prior = lattice.posterior(rows, base, "g")
    old = int(raw.argmax())
    first = prior[old] >= base["automatic"] and word_rows[old][:, 38].min() >= 0.
    new, second = old, first
    if not first:
        new, _, second = short.choose(observed, paths, raw, prior, word_rows, model)
        second = second and word_rows[new][:, 38].min() >= 0.
    if first or second:
        wav = (wav_dir / (row["audio_id"] + ".wav")).read_bytes()
        sound = starter.prepare_mic(starter.read_wav(wav, max_seconds=40))
        if first:
            first = second = final_gate(sound, observed, paths[old])
        else:
            second = final_gate(sound, observed, paths[new])
    reference = question_verifier.wording(row["reference"])
    return dict(id=row["audio_id"], speaker=row["speaker"], words=len(reference),
                beforeWordErrors=statement_recognition._distance(reference, paths[old]),
                afterWordErrors=statement_recognition._distance(reference, paths[new]),
                beforeFirstPass=bool(first), afterFirstPass=bool(second))


def summarize(recordings, stage):
    errors = [r[stage + "WordErrors"] for r in recordings]
    auto = [r for r in recordings if r[stage + "FirstPass"]]
    return dict(recordings=len(recordings), referenceWords=sum(r["words"] for r in recordings),
                candidateWordErrors=sum(errors), exactCandidates=errors.count(0), accepted=len(auto),
                acceptedExact=sum(r[stage + "WordErrors"] == 0 for r in auto),
                acceptedInexact=sum(r[stage + "WordErrors"] != 0 for r in auto))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wav_dir", type=Path)
    cli.add_argument("cache_dir", type=Path)
    cli.add_argument("--manifest", type=Path, default=training.policy.MANIFEST)
    cli.add_argument("--out", type=Path, default=ROOT / "data/english_short_acoustics_validation.json")
    args = cli.parse_args()
    base, model = lattice.weights(), short.weights()
    with gzip.open(args.manifest, "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    recordings = [recording(row, args.wav_dir, args.cache_dir, base, model) for row in rows
                  if row["split"] == "validation"]
    report = dict(method="Replay of the short lattice on historical validation WAVs, including "
                  "lexical, grammatical and competing-reading checks. Metrics precede dialogue routing.",
                  training=sum(r["split"] == "train" for r in rows),
                  before=summarize(recordings, "before"), after=summarize(recordings, "after"),
                  recordings=recordings)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["before"], report["after"])
