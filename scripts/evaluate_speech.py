"""Evaluate the bundled recognizer on labeled, speaker-separated local recordings."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import math
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dialog
import starter
from lessons import valid_order


SPLITS = ("train", "dev", "test", "diagnostic")
CAFE_ORDERS = {"cafe_order": {}, "cafe_milk": {"drink": "tea"},
               "cafe_milk_last": {"drink": "tea", "place": "here"},
               "cafe_place": {"drink": "tea", "milk": "no"}}
EXAMPLE = """Манифест — массив JSON, пути аудио относительно его папки.
Пример строки для голоса P01 в тишине:
  {"audio":"P01/01.wav","speaker":"P01","split":"test","condition":"quiet",
   "state":"cafe_milk","expected":{"milk":"no"}}
expected: детали заказа (drink=coffee/tea, milk=yes/no, place=here/to_go),
ожидаемый текст или null для тишины/посторонней речи. Допустимы моно
PCM16 WAV (8–48 кГц) и MP3 (mpg123 или ffmpeg). start и stop в секундах
выбирают отрывок до 10 с. Для цифровой тишины можно опустить audio и указать
control="digital_silence". Не включайте одного диктора в разные split.
Латентность измеряется только для локального распознавания, включая первый вызов.
По умолчанию запускается diagnostic. Для новых учеников укажите --split test."""


def text_key(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("’", "'")))


def load_manifest(path):
    rows = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Манифест должен быть непустым массивом JSON.")
    speakers, recordings = {}, set()
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Строка {number}: ожидается объект.")
        for field in ("speaker", "split", "state", "condition"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Строка {number}: нужно поле {field}.")
        speaker, split, state = row["speaker"], row["split"], row["state"]
        if split not in SPLITS or speakers.setdefault(speaker, split) != split:
            raise ValueError(f"Строка {number}: проверь split для {speaker}.")
        if not starter.listening_lines(state):
            raise ValueError(f"Строка {number}: шаг {state} не принимает голосовой ответ.")
        if "expected" not in row:
            raise ValueError(f"Строка {number}: нужно поле expected.")
        expected = row["expected"]
        if isinstance(expected, dict):
            if not expected or state not in CAFE_ORDERS or not valid_order(expected):
                raise ValueError(f"Строка {number}: неверные ожидаемые детали заказа.")
        elif expected is not None and (not isinstance(expected, str) or not text_key(expected)):
            raise ValueError(f"Строка {number}: нужен текст, детали заказа или null.")
        start, stop = row.get("start", 0), row.get("stop")
        times = [start] if stop is None else [start, stop]
        if (any(type(t) not in (int, float) or not math.isfinite(t) for t in times)
                or start < 0 or (stop is not None and stop <= start)):
            raise ValueError(f"Строка {number}: неверные границы аудио.")
        audio = row.get("audio")
        if audio is None and row.get("control") == "digital_silence" and expected is None:
            if start or stop is not None:
                raise ValueError(f"Строка {number}: у цифровой тишины нет границ отрывка.")
        elif not isinstance(audio, str) or not audio.strip():
            raise ValueError(f"Строка {number}: нужен путь к записи.")
        trial = (audio, start, stop, state)
        if trial in recordings:
            raise ValueError(f"Строка {number}: эта запись уже проверяется на этом шаге.")
        recordings.add(trial)
    return rows


def pcm_wav(frames, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(frames)
    return buf.getvalue()


def make_clip(row, folder, tmp):
    if row.get("audio") is None:
        return pcm_wav(bytes(32000), 16000)
    source = (folder / row["audio"]).resolve()
    if not source.is_file():
        raise ValueError(f"Файл не найден: {source}")
    if source.suffix.lower() == ".mp3":
        dest = tmp / "decoded.wav"
        if mpg123 := shutil.which("mpg123"):
            args = [mpg123, "-q", "-m", "-e", "s16", "-r", "16000", "-w", str(dest), str(source)]
        elif ffmpeg := shutil.which("ffmpeg"):
            args = [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(source),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)]
        else:
            raise ValueError("Для MP3 нужен mpg123 или ffmpeg. Можно передать WAV PCM16.")
        subprocess.run(args, check=True)
        source = dest
    with wave.open(str(source), "rb") as clip:
        rate, size = clip.getframerate(), clip.getnframes()
        if (clip.getnchannels() != 1 or clip.getsampwidth() != 2 or not 8000 <= rate <= 48000):
            raise ValueError("Нужен моно WAV PCM16 8–48 кГц.")
        first = round(row.get("start", 0) * rate)
        last = size if row.get("stop") is None else round(row["stop"] * rate)
        if not 0 <= first < last <= size or last - first > 10 * rate:
            raise ValueError("Выбери существующий отрывок записи длительностью до 10 секунд.")
        clip.setpos(first)
        frames = clip.readframes(last - first)
        if len(frames) != 2 * (last - first):
            raise ValueError("Файл WAV оборван.")
        return pcm_wav(frames, rate)


def score(state, expected, heard):
    if expected is None:
        return "false_accept" if heard else "correct_reject"
    if not heard:
        return "rejected"
    if isinstance(expected, str):
        return "correct" if text_key(expected) == text_key(heard) else "wrong"
    prior = CAFE_ORDERS[state]
    reply = dialog.turn(state, heard, prior)
    selected = {key: value for key, value in reply["order"].items() if prior.get(key) != value}
    if selected == expected:
        return "correct"
    for key in ("milk", "place"):
        if key in expected and key in selected and expected[key] != selected[key]:
            return "inversion"
    return "wrong"


def summarize(items):
    counts = Counter(item["outcome"] for item in items)
    answers = sum(counts[k] for k in ("correct", "rejected", "wrong", "inversion"))
    return {
        "answers": answers, "correct": counts["correct"], "rejected": counts["rejected"],
        "wrong": counts["wrong"], "inversions": counts["inversion"],
        "accuracy": round(counts["correct"] / answers, 4) if answers else None,
        "controls": counts["correct_reject"] + counts["false_accept"],
        "false_accepts": counts["false_accept"],
        "median_asr_ms": round(median(item["asr_ms"] for item in items), 2),
    }


def evaluate(rows, split, folder):
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"В манифесте нет записей для split={split}.")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for row in selected:
            try:
                audio = make_clip(row, folder, Path(tmp))
            except (OSError, ValueError, wave.Error, EOFError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"{row.get('audio')}: {exc}") from exc
            candidates = starter.listening_lines(row["state"])
            start = perf_counter()
            response = starter.recognize(audio, candidates)
            elapsed = (perf_counter() - start) * 1000
            results.append({**row, "heard": response["text"], "reason": response.get("reason"),
                            "outcome": score(row["state"], row["expected"], response["text"]),
                            "asr_ms": round(elapsed, 3)})
    report = {"split": split, "overall": summarize(results)}
    for key in ("condition", "speaker"):
        report["by_" + key] = {value: summarize([r for r in results if r[key] == value])
                               for value in sorted({r[key] for r in results})}
    report["trials"] = results
    return report


def print_summary(label, stats):
    details = []
    if stats["answers"]:
        details.extend([f"верно {stats['correct']}/{stats['answers']} ({100 * stats['accuracy']:.0f}%)",
                        f"переспросов {stats['rejected']}", f"инверсий {stats['inversions']}",
                        f"других ошибок {stats['wrong']}"])
    if stats["controls"]:
        details.append(f"ложных приёмов {stats['false_accepts']}/{stats['controls']}")
    details.append(f"медиана распознавания {stats['median_asr_ms']} мс")
    print(label + " — " + ", ".join(details))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLE,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path, nargs="?", default=ROOT / "data/speech_eval.json")
    parser.add_argument("--split", choices=SPLITS, default="diagnostic")
    parser.add_argument("--audio-dir", type=Path, help="Папка аудиофайлов вместо папки манифеста")
    parser.add_argument("--json", action="store_true", help="Вывести полный отчёт JSON в stdout")
    args = parser.parse_args()
    try:
        report = evaluate(load_manifest(args.manifest), args.split, args.audio_dir or args.manifest.parent)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Ошибка проверки: {exc}\n")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print_summary(args.split, report["overall"])
    for key, label in (("by_condition", "Условие"), ("by_speaker", "Источник")):
        for value, stats in report[key].items():
            print_summary(f"{label} {value}", stats)
    for trial in report["trials"]:
        if trial["outcome"] not in ("correct", "correct_reject"):
            print(f"  {trial.get('audio')} [{trial['state']}] {trial['outcome']}: "
                  f"{trial['expected']} → {trial['heard'] or '∅'}")


if __name__ == "__main__":
    main()
