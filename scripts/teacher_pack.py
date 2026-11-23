"""Подготовить и установить записи одного диктора для выбранного урока."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import teacher_pack
import voice
from lessons import LESSONS
from scripts.recording_io import approved_take


def prepare_take(wav):
    take = voice._wav(voice._trim(voice._decode(wav)))
    teacher_pack._check_recording(take)
    return take


def record(manifest, seconds):
    lesson, speaker, paths = teacher_pack.recording_plan(manifest)
    remaining = [(text, path) for text, path in paths.items() if not path.exists()]
    if remaining:
        print(f"Урок «{LESSONS[lesson]['title']}». Диктор {speaker}. Осталось реплик: {len(remaining)}.")
        consent = input("Если ты согласен записать свой голос для озвучки этого локального урока, введи «да»: ")
        if consent.strip().lower() != "да":
            return
        try:
            import pyaudio
        except ImportError as exc:
            raise ValueError("Для записи нужен PyAudio. Можно положить готовые WAV в папку манифеста.") from exc
        device = pyaudio.PyAudio()
        try:
            for i, (text, path) in enumerate(remaining, 1):
                if path.exists():
                    continue
                print(f"\n{i}/{len(remaining)}   {text}")
                wav = approved_take(device, pyaudio.paInt16, seconds, prepare_take)
                if wav is None:
                    return
                if path.resolve() != path:
                    raise ValueError("Путь к файлу изменился во время записи. Открой манифест ещё раз.")
                path.parent.mkdir(parents=True, exist_ok=True)
                # Publish a complete WAV without overwriting a take from another session.
                with tempfile.NamedTemporaryFile(dir=path.parent) as pending:
                    pending.write(wav)
                    pending.flush()
                    try:
                        os.link(pending.name, path)
                    except FileExistsError:
                        print("Для этой реплики уже есть файл. Сохраняю предыдущий дубль.")
        finally:
            device.terminate()
    teacher_pack.read_manifest(manifest)
    print(f"Готово. Проверено реплик: {len(paths)}. Для установки передай этот манифест команде install.")


def main():
    cli = argparse.ArgumentParser(description=__doc__, epilog=(
        "Запиши каждую строку целиком в указанный WAV с согласия диктора. Формат: моно PCM16, 8–48 кГц, "
        "0,18–10 секунд. После установки открой этот урок заново и выбери голос диктора."))
    commands = cli.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Подготовить список реплик и имена файлов")
    prepare.add_argument("lesson", choices=LESSONS)
    prepare.add_argument("folder", type=Path)
    prepare.add_argument("--speaker", required=True, help="Имя для подписи голоса в уроке")
    recording = commands.add_parser("record", help="Записать недостающие реплики с микрофона")
    recording.add_argument("manifest", type=Path)
    recording.add_argument("--seconds", type=int, choices=range(2, 11), default=5, help="Длительность одного дубля")
    validate = commands.add_parser("validate", help="Проверить полноту набора и записи")
    validate.add_argument("manifest", type=Path)
    install = commands.add_parser("install", help="Установить проверенный набор локально")
    install.add_argument("manifest", type=Path)
    install.add_argument("--replace", action="store_true", help="Заменить ранее установленный голос этого урока")
    args = cli.parse_args()
    try:
        if args.command == "prepare":
            path = teacher_pack.prepare(args.lesson, args.speaker, args.folder)
            print(path)
            for i, line in enumerate(teacher_pack.required_lines(args.lesson), 1):
                print(f"  {i:02d}.wav    {line}")
        elif args.command == "record":
            record(args.manifest, args.seconds)
        elif args.command == "validate":
            lesson, pack = teacher_pack.read_manifest(args.manifest)
            print(f"Урок «{LESSONS[lesson]['title']}». {pack.speaker}, проверено реплик: {len(pack.recordings)}.")
        else:
            lesson, speaker, count = teacher_pack.install(args.manifest, args.replace)
            print(f"Урок «{LESSONS[lesson]['title']}». Установлен голос {speaker}, реплик: {count}.")
    except (ValueError, OSError) as exc:
        cli.exit(2, f"Не удалось выполнить команду. {exc}\n")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nЗапись остановлена. Подтверждённые дубли сохранены.")
