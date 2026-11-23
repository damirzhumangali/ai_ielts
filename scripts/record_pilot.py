"""Collect short, labelled microphone recordings for evaluate_speech.py."""
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import tempfile


if __package__:
    from .recording_io import RATE, approved_take, capture
else:
    from recording_io import RATE, approved_take, capture

SPEAKERS = tuple(f"P{n:02}" for n in range(1, 11))
CONDITIONS = ("quiet", "noise")
# Assign people before any recording. Keep their quiet and noisy takes together.
SPLITS = dict(zip(SPEAKERS, ["train"] * 6 + ["dev"] * 2 + ["test"] * 2))
ITEMS = (
    ("cafe_order", "Tea, please.", {"drink": "tea"}),
    ("cafe_order", "Coffee, please.", {"drink": "coffee"}),
    ("cafe_order", "I would like a coffee.", {"drink": "coffee"}),
    ("cafe_order", "I'd like a coffee to go.", {"drink": "coffee", "place": "to_go"}),
    ("cafe_milk", "Yes, please.", {"milk": "yes"}),
    ("cafe_milk", "No, thanks.", {"milk": "no"}),
    ("cafe_milk", "Milk, please.", {"milk": "yes"}),
    ("cafe_milk", "No milk, please.", {"milk": "no"}),
    ("cafe_milk", "Yes, thank you.", {"milk": "yes"}),
    ("cafe_milk", "Without milk, please.", {"milk": "no"}),
    ("cafe_place", "For here, please.", {"place": "here"}),
    ("cafe_place", "To go, please.", {"place": "to_go"}),
    ("cafe_place", "Where is the station?", None),
    ("cafe_milk", "", None),
)


def entries(root):
    for speaker in SPEAKERS:
        for condition in CONDITIONS:
            for number, (state, text, expected) in enumerate(ITEMS, start=1):
                path = Path(speaker, condition, f"{number:02}.wav")
                if (root / path).is_file():
                    yield {"audio": path.as_posix(), "speaker": speaker, "split": SPLITS[speaker],
                           "condition": condition, "state": state, "transcript": text, "expected": expected}


@contextmanager
def locked(path, blocking=True):
    with path.open("a+b") as handle:
        mode = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(handle, mode)
        yield


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temp = Path(pending.name)
        try:
            pending.write(data)
            pending.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_manifest(root):
    with locked(root / ".manifest.lock"):
        rows = list(entries(root))
        atomic_write(root / "manifest.json", json.dumps(rows, ensure_ascii=False, indent=2).encode())


def collect(root, speaker, condition, seconds, audio, fmt):
    dest = root / speaker / condition
    dest.mkdir(parents=True, exist_ok=True)
    with locked(dest / ".session.lock", blocking=False):
        save_manifest(root)  # Also recover after interruption between a take and the index.
        for number, (_, text, _) in enumerate(ITEMS, start=1):
            path = dest / f"{number:02}.wav"
            if path.is_file():
                continue
            print(f"\n{number}/{len(ITEMS)}   " + (text or "Оставайся в тишине."))
            wav = approved_take(audio, fmt, seconds)
            if wav is None:
                return
            atomic_write(path, wav)
            save_manifest(root)


def main():
    parser = argparse.ArgumentParser(description="Записать проверочный набор разговорных фраз на этом Mac.")
    parser.add_argument("speaker", choices=SPEAKERS, help="Один постоянный код на человека.")
    parser.add_argument("condition", choices=CONDITIONS, help="quiet — тишина, noise — бытовой шум.")
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "recordings" / "pilot")
    parser.add_argument("--seconds", type=int, choices=range(2, 9), default=4)
    args = parser.parse_args()
    print(f"{args.speaker} · {SPLITS[args.speaker]} · {args.condition}. Будут сохранены только подтверждённые дубли в {args.dir}.")
    purpose = ("обучения и проверки локального распознавателя" if SPLITS[args.speaker] == "train"
               else "проверки локального распознавания")
    if input(f"Если ты согласен записать голос для {purpose}, введи «да»: ").strip().lower() != "да":
        return
    try:
        import pyaudio
    except ImportError:
        parser.exit(1, "Для записи этим скриптом нужен PyAudio. Готовые файлы можно проверить через evaluate_speech.py.\n")
    device = pyaudio.PyAudio()
    try:
        collect(args.dir, args.speaker, args.condition, args.seconds, device, pyaudio.paInt16)
    except BlockingIOError:
        parser.exit(1, "Этот сеанс записи уже открыт в другом окне.\n")
    except OSError as err:
        parser.exit(1, f"Не удалось записать или сохранить звук. Проверь устройство, разрешение и папку. {err}\n")
    finally:
        device.terminate()
    print("Проверка набора: python3 scripts/evaluate_speech.py", args.dir / "manifest.json",
          "--split", SPLITS[args.speaker])


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nЗапись остановлена. Подтверждённые дубли сохранены.")
