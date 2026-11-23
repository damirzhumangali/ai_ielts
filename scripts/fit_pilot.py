"""Обучить отдельный классификатор целых реплик и сравнить его с базовым распознавателем."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server
import starter
import voice
from scripts import evaluate_speech as evaluation


MODEL = Path("models/voice_learner.npz")
METADATA = Path("models/pilot.json")


@contextmanager
def voice_directory(directory):
    previous = os.environ.get("VOICE_DATA_DIR")
    os.environ["VOICE_DATA_DIR"] = str(directory)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("VOICE_DATA_DIR", None)
        else:
            os.environ["VOICE_DATA_DIR"] = previous


def fingerprint(blob):
    # Compare actual mono samples, including when the WAV headers differ.
    samples = voice._decode(blob)
    return hashlib.sha256(voice._wav(samples)).hexdigest(), not samples.any()


def training_labels(rows):
    result = []
    for row in rows:
        if row["split"] != "train" or row["expected"] is None:
            continue
        text = row.get("transcript", row["expected"])
        allowed = {evaluation.text_key(line): line for line in starter.listening_lines(row["state"])}
        label = allowed.get(evaluation.text_key(text)) if isinstance(text, str) else None
        if not label or evaluation.score(row["state"], row["expected"], label) != "correct":
            raise ValueError(f"{row['audio']}. Нужна проверенная расшифровка transcript из фраз этого шага, "
                             "соответствующая expected.")
        result.append((row, label))
    counts = Counter(label for _, label in result)
    if len(counts) < 2 or min(counts.values(), default=0) < 3:
        detail = ", ".join(f"{label} — {count}" for label, count in sorted(counts.items())) or "нет дублей"
        raise ValueError("В train нужны минимум две разные фразы и не менее трёх отдельных записей "
                         f"каждой. Сейчас {detail}.")
    return result


def compare(rows, folder, candidate, split, protected):
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"Нужны записи отдельной группы {split}.")
    if {row["speaker"] for row in selected} & set(protected["speakers"]):
        raise ValueError(f"Один из дикторов {split} уже участвовал в предыдущей выборке.")
    trained_audio = set(protected["hashes"])
    seen = set()
    trials = []
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for row in selected:
            clip = evaluation.make_clip(row, folder, tmp)
            digest, digital_silence = fingerprint(clip)
            if digest in trained_audio:
                raise ValueError(f"{row.get('audio')}. Аудио {split} уже использовано в предыдущей выборке.")
            if not digital_silence:
                seen.add(digest)
            trial = {"audio": row.get("audio"), "state": row["state"], "speaker": row["speaker"],
                     "condition": row["condition"], "expected": row["expected"]}
            # The empty private directory reproduces the standard installation. Both paths
            # use exactly the same arbitration, uncertainty and context checks as /api/listen.
            for name, directory in (("baseline", tmp / "empty"), ("candidate", candidate)):
                with voice_directory(directory):
                    start = perf_counter()
                    heard = server.recognize_reply(clip, row["state"])
                    latency = (perf_counter() - start) * 1000
                trial[name] = {"heard": heard["text"], "outcome": evaluation.score(row["state"], row["expected"], heard["text"]),
                               "asr_ms": round(latency, 3)}
            trials.append(trial)
    report = {"split": split, "trials": trials}
    for name in ("baseline", "candidate"):
        report[name] = evaluation.summarize([trial[name] for trial in trials])
    return report, {"speakers": sorted({row["speaker"] for row in selected}), "hashes": sorted(seen)}


def fit(manifest, candidate):
    if candidate.exists() or candidate.is_symlink():
        raise ValueError("Выбери новую папку для кандидата. Указанный путь уже существует.")
    rows = evaluation.load_manifest(manifest)
    labeled = training_labels(rows)
    if not any(row["split"] == "dev" for row in rows):
        raise ValueError("Нужна отдельная группа dev, чтобы сравнить кандидата с базовой версией.")
    train_speakers = sorted({row["speaker"] for row, _ in labeled})
    train_hashes = set()
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        with voice_directory(tmp):
            for row, label in labeled:
                clip = evaluation.make_clip(row, manifest.parent, tmp)
                digest, _ = fingerprint(clip)
                if digest in train_hashes:
                    raise ValueError(f"{row['audio']}. Запиши отдельный дубль, этот звук уже был в train.")
                train_hashes.add(digest)
                voice.save_example("learner", label, clip)
            trained = voice.train("learner")
        protected = {"speakers": train_speakers, "hashes": sorted(train_hashes)}
        report, development = compare(rows, manifest.parent, tmp, "dev", protected)
        source = tmp / MODEL
        meta = {"model_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "train": protected, "dev": development, "labels": trained["labels"], "train_files": len(labeled)}
        (tmp / METADATA).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
        # Publish just the trained model. All training copies of WAVs stay temporary.
        # The new exclusive root prevents accidental replacement of any existing studio.
        candidate.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=candidate.parent) as stage:
            ready = Path(stage) / "models"
            shutil.copytree(source.parent, ready)
            candidate.mkdir(mode=0o700)
            try:
                ready.rename(candidate / "models")
            except OSError:
                candidate.rmdir()
                raise
    return report


def evaluate(manifest, candidate, split):
    if not (candidate / METADATA).is_file() or not (candidate / MODEL).is_file():
        raise ValueError("Нужна отдельная папка кандидата, созданная командой fit.")
    meta = json.loads((candidate / METADATA).read_text(encoding="utf8"))
    if hashlib.sha256((candidate / MODEL).read_bytes()).hexdigest() != meta["model_sha256"]:
        raise ValueError("Модель изменилась после обучения кандидата. Используй зафиксированную версию.")
    parts = ("train", "dev") if split == "test" else ("train",)
    protected = {field: [value for part in parts for value in meta[part][field]] for field in ("speakers", "hashes")}
    return compare(evaluation.load_manifest(manifest), manifest.parent, candidate, split, protected)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "fit использует только train для обучения и отдельно сравнивает на dev. "
        "После выбора версии выполни evaluate --split test один раз на отложенных дикторах."))
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (("fit", "Обучить кандидата из train и сравнить на dev"),
                              ("evaluate", "Проверить сохранённого кандидата")):
        command = commands.add_parser(name, help=description)
        command.add_argument("manifest", type=Path)
        command.add_argument("candidate", type=Path)
        command.add_argument("--json", action="store_true", help="Полный парный отчёт в stdout")
        if name == "evaluate":
            command.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    try:
        report = (fit(args.manifest, args.candidate) if args.command == "fit"
                  else evaluate(args.manifest, args.candidate, args.split))
    except (ValueError, OSError, EOFError, wave.Error, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Не удалось выполнить проверку. {exc}\n")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("Выборка", report["split"])
        evaluation.print_summary("Базовый распознаватель", report["baseline"])
        evaluation.print_summary("Кандидат вместе с базовым", report["candidate"])
        if not report["candidate"]["controls"]:
            print("Добавь записи с expected=null, чтобы измерить ложные приёмы.")
        if args.command == "fit":
            print("Кандидат сохранён в", args.candidate)


if __name__ == "__main__":
    main()
