"""Complete single-speaker recordings for one lesson, loaded without voice synthesis."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

import dialog
from lessons import LESSONS
import native_lines
import voice


@dataclass
class Pack:
    speaker: str
    recordings: dict
    transcripts: dict
    mime: str
    built_in: bool = False


def required_lines(lesson):
    if lesson not in LESSONS:
        raise ValueError("Неизвестный урок.")
    return tuple(dict.fromkeys(dialog.spoken_lines(lesson)))


def _path(lesson):
    return voice._paths()[1] / f"voice_pack_{lesson}.npz"


def _speaker(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 100 or not value.isprintable():
        raise ValueError("Укажи имя диктора длиной до 100 символов.")
    return value.strip()


def _check_recording(blob):
    voice._trim(voice._decode(blob))


def prepare(lesson, speaker, folder):
    lines = required_lines(lesson)
    sheet = {"lesson": lesson, "speaker": _speaker(speaker), "lines": [
        {"text": text, "audio": f"{i:02d}.wav"} for i, text in enumerate(lines, 1)
    ]}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    with path.open("x", encoding="utf8") as target:
        json.dump(sheet, target, indent=2, ensure_ascii=False)
        target.write("\n")
    return path


def recording_plan(manifest):
    doc = json.loads(manifest.read_text(encoding="utf8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("lesson"), str):
        raise ValueError("Нужен манифест с полем lesson.")
    lesson = doc["lesson"]
    lines = required_lines(lesson)
    speaker = _speaker(doc.get("speaker"))
    rows = doc.get("lines")
    if not isinstance(rows, list):
        raise ValueError("Нужен список lines с полями text и audio.")
    folder = manifest.parent.resolve()
    paths = {}
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not isinstance(row.get("audio"), str):
            raise ValueError(f"Строка {i}. Нужны поля text и audio.")
        text = row["text"]
        if text not in lines or text in paths:
            raise ValueError(f"Лишняя или повторяющаяся реплика «{text}».")
        relative = Path(row["audio"])
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError("Имена WAV должны быть относительными путями внутри папки манифеста.")
        file = (folder / relative).resolve()
        if not file.is_relative_to(folder) or file == folder or file == manifest.resolve():
            raise ValueError("Укажи путь к записи внутри папки манифеста.")
        if file in paths.values():
            raise ValueError(f"Один файл назначен разным репликам. Проверь {file.name}.")
        paths[text] = file
    missing = [line for line in lines if line not in paths]
    if missing:
        raise ValueError("Нужны записи реплик: " + " / ".join(missing))
    return lesson, speaker, paths


def read_manifest(manifest):
    lesson, speaker, paths = recording_plan(manifest)
    recordings = {}
    for text, file in paths.items():
        try:
            with file.open("rb") as stream:
                blob = stream.read(1_000_001)
            _check_recording(blob)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{file.name} («{text}»). {exc}") from exc
        if blob in recordings.values():
            raise ValueError(f"Одна запись назначена разным репликам. Проверь {file.name}.")
        recordings[text] = blob
    return lesson, Pack(speaker, recordings, {text: text for text in paths}, "audio/wav")


def install(manifest, replace=False):
    lesson, pack = read_manifest(manifest)
    path = _path(lesson)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = required_lines(lesson)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        with staging.open("wb") as handle:
            clips = {f"clip{i}": np.frombuffer(pack.recordings[line], np.uint8) for i, line in enumerate(lines)}
            np.savez(handle, speaker=pack.speaker, lines=lines, **clips)
        if replace:
            os.replace(staging, path)
        else:
            try:
                os.link(staging, path)
            except FileExistsError as exc:
                raise ValueError("Для этого урока уже есть пакет. Для замены укажи --replace.") from exc
    finally:
        staging.unlink(missing_ok=True)
    return lesson, pack.speaker, len(lines)


@lru_cache(maxsize=3)
def _read_archive(path, fingerprint, lines):
    # The installer atomically exchanges one archive. Invalidate on replacement,
    # even if the two packs have exactly the same byte length.
    with path.open("rb") as file:
        with zipfile.ZipFile(file) as archive:
            members = archive.infolist()
            if len(members) != len(lines) + 2 or any(m.file_size > 1_001_000 for m in members):
                raise ValueError("Неверный состав пакета.")
        file.seek(0)
        with np.load(file, allow_pickle=False) as archive:
            if tuple(archive["lines"].tolist()) != lines:
                raise ValueError("Список реплик урока изменился.")
            speaker = _speaker(archive["speaker"].item())
            recordings = {}
            for i, text in enumerate(lines):
                clip = archive[f"clip{i}"]
                if clip.dtype != np.uint8 or clip.ndim != 1:
                    raise ValueError("Неверный формат сохранённой реплики.")
                blob = clip.tobytes()
                _check_recording(blob)
                recordings[text] = blob
            return Pack(speaker, recordings, {text: text for text in lines}, "audio/wav")


def _get(lesson):
    lines = required_lines(lesson)
    path = _path(lesson)
    try:
        stat = path.stat()
    except FileNotFoundError:
        if lesson == "cafe":
            recordings = {text: native_lines.lookup(text) for text in lines}
            if all(clip and clip.speaker == native_lines.SPEAKER for clip in recordings.values()):
                try:
                    blobs = {text: clip.audio() for text, clip in recordings.items()}
                except OSError:
                    return None
                if all(blob[:3] == b"ID3" or blob[:1] == b"\xff" for blob in blobs.values()):
                    return Pack(native_lines.SPEAKER, blobs, {text: r.text for text, r in recordings.items()},
                                "audio/mpeg", built_in=True)
        return None
    except OSError:
        return None
    try:
        return _read_archive(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns), lines)
    except (ValueError, KeyError, OSError, EOFError, TypeError, zipfile.BadZipFile):
        return None


def status(lesson):
    pack = _get(lesson)
    return {"available": pack is not None, "speaker": pack.speaker if pack else None,
            "lineCount": len(pack.recordings) if pack else 0,
            "transcripts": dict(pack.transcripts) if pack else {},
            "builtIn": pack.built_in if pack else False}


def lookup(lesson, text):
    pack = _get(lesson)
    if pack and text in pack.recordings:
        return pack.recordings[text], pack.mime
    return None
