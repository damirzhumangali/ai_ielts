"""Build the tutor's Russian phrase recognizer from locally synthesized training audio."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import russian_voice
import starter


PHRASES = (
    "Слушай, а как стать богатым?", "Как стать богатым?", "Я хочу стать богатым.",
    "Как научиться копить деньги?", "Как заработать деньги?", "Почему это важно?",
    "С чего начать?", "Что мне сделать сегодня?", "Как стать поваром?",
    "Как выучить английский?", "Как мне улучшить английский?", "Как говорить по-английски?",
    "Как улучшить произношение?", "Давай поговорим по-английски.", "Давай по-английски.",
    "Давай по-русски.", "Говори по-русски.", "Давай дальше.", "Продолжай.",
    "Повтори.", "Повтори вопрос.", "Повтори, пожалуйста.", "Скажи медленнее.",
    "Останови разговор.", "Новая тема.", "Давай сменим тему.", "Задай мне вопрос.",
    "Да.", "Нет.", "Не знаю.", "Я не понял.", "Я не поняла.", "Спасибо.",
    "Как сказать привет по-английски?", "Как сказать спасибо по-английски?",
    "Как сказать до свидания по-английски?", "Как сказать я хочу кофе по-английски?",
    "Как сказать мне нравится музыка по-английски?", "Как сказать сколько это стоит по-английски?",
    "Я учусь в школе.", "Я учусь в университете.", "Я изучаю английский.",
    "Я работаю.", "Я живу в Алматы.", "У нас есть парк.", "Мне нравится читать.",
    "Я люблю читать книги.", "Я люблю музыку.", "Мне нравится музыка.",
    "Я играю в футбол с друзьями.", "Это помогает мне отдыхать.", "Я учусь готовить.",
    "Вчера я гулял с сестрой.", "Моё хобби футбол.", "Что такое хобби?",
    "Что ты любишь делать?", "Я хочу свободно говорить по-английски.",
    "Давай поговорим о путешествиях.", "Расскажи про учёбу.", "Мне нужен пример.",
)

UNLISTED = (
    "Не останавливай разговор.", "Давай по-французски.", "Скажи быстро.", "Как стать счастливым?",
    "Я не хочу стать богатым.", "Мне нравится плавать.", "Как варить рис?", "Сколько будет пятью пять?",
    "Я живу в Пекине.", "Я люблю фотографировать.", "Я играю на гитаре.", "Выключи музыку.",
    "Повтори ответ.", "Даже не пытайся.", "Снег.", "Дом.", "Который час в Берлине?",
    "Как найти мой телефон?", "Я уже всё сделал.", "Расскажи о прошлом.", "Я хочу купить книгу.",
    "Мы ездили в город.", "Почему небо голубое?", "Скоро пойдёт дождь.",
)

RESERVE_UNLISTED = (
    "Как стать врачом?", "Я работаю в аптеке.", "Мне не нравится музыка.", "Да нет наверное.",
    "Зачем тебе деньги?", "Мы играем в баскетбол.", "Какая сегодня погода?",
    "Можно задать ещё один вопрос?", "Я живу в Самаре.", "Расскажи про науку.",
    "Есть.", "Позвони завтра.",
)

AUDIT_UNLISTED = (
    "Передай привет бабушке.", "Я не согласен.", "Как учить слова быстрее?",
    "Я хожу туда по субботам.", "Не повторяй вопрос.", "Есть ли жизнь на Марсе?",
    "Мне нравится ходить пешком.", "Как сказать у меня есть велосипед по-английски?",
    "Зимой я катаюсь на лыжах.", "Тут.", "Отличный план.", "Не знаю, почему он ушёл.",
)


def render(job, directory, voice):
    label, rate, text = job
    filename = directory / f"{label}-{rate}.wav"
    subprocess.run(["/usr/bin/say", "-v", voice, "-r", str(rate), "-o", str(filename),
                    "--data-format=LEI16@16000", text], check=True)
    return filename


def recording(job, directory, voice):
    label, rate, text = job
    source = render(job, directory, voice)
    samples = starter.read_wav(source.read_bytes(), max_seconds=15)
    noise = np.random.default_rng(label * 257 + rate).normal(0, np.std(samples) * .04, len(samples))
    clean, noisy = (russian_voice._extract(x) for x in (samples, samples + noise))
    if clean is None or noisy is None:
        raise ValueError(f"No speech for {text!r} at {rate} words per minute.")
    return ((label, *clean), (label, *noisy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=russian_voice.MODEL)
    parser.add_argument("--voice", default="Milena")
    parser.add_argument("--rates", type=int, nargs="+", default=[150, 202])
    parser.add_argument("--evaluate", action="store_true",
                        help="Synthesize a reserved rate including out-of-vocabulary probes and score the model.")
    parser.add_argument("--reserve", action="store_true",
                        help="Use a second probe set at 223 words per minute with quiet room noise.")
    parser.add_argument("--audit", action="store_true",
                        help="Evaluate the frozen thresholds at 190 words per minute with a short echo and quiet noise.")
    parser.add_argument("--audio-directory", type=Path, help="Keep the generated WAVs here.")
    args = parser.parse_args()
    if args.evaluate:
        positives = PHRASES[::3] if args.reserve else PHRASES
        negatives = RESERVE_UNLISTED if args.reserve else UNLISTED
        rate = 223 if args.reserve else 178
        if args.audit:
            positives, negatives, rate = PHRASES[1::5], AUDIT_UNLISTED, 190
        jobs = [(index, rate, text) for index, text in enumerate((*positives, *negatives))]
        totals = Counter()
        with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=3) as executor:
            os.environ["VOICE_DATA_DIR"] = temp
            russian_voice.MODEL = args.output
            destination = args.audio_directory or Path(temp)
            destination.mkdir(parents=True, exist_ok=True)
            for job, wav in zip(jobs, executor.map(lambda job: render(job, destination, args.voice), jobs)):
                index, _, text = job
                source = wav.read_bytes()
                if args.reserve or args.audit:
                    audio = starter.read_wav(source) * .35
                    if args.audit:
                        audio[176:] += .12 * audio[:-176]
                    audio += np.random.default_rng(index).normal(0, .0008, len(audio))
                    raw = io.BytesIO()
                    with wave.open(raw, "wb") as out:
                        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        out.writeframes(np.clip(audio * 32768, -32768, 32767).astype("<i2").tobytes())
                    source = raw.getvalue()
                reply = russian_voice.recognize(source)
                if index < len(positives):
                    grade = "recognized" if reply["text"] == text else "rejected" if not reply["text"] else "mistaken"
                else:
                    grade = "rejected unknown" if not reply["text"] else "false match"
                totals[grade + (" after confirmation" if reply.get("confirm") else "")] += 1
                if grade in {"mistaken", "false match"}:
                    print(text, "->", reply)
        print(dict(totals))
        return
    jobs = [(index, rate, text) for index, text in enumerate(PHRASES) for rate in args.rates]
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=3) as executor:
        destination = args.audio_directory or Path(temp)
        destination.mkdir(parents=True, exist_ok=True)
        batches = executor.map(lambda job: recording(job, destination, args.voice), jobs)
        result = [item for batch in batches for item in batch]
    labels, frames, seconds = zip(*result)
    frames = np.stack(frames)
    np.savez_compressed(args.output, labels=np.array(labels), phrases=np.array(PHRASES),
                        seconds=np.array(seconds), frames=frames, squares=(frames * frames).sum(axis=2),
                        thresholds=np.array([.048, .032, .16]), voice=args.voice, rates=args.rates)
    print(f"Saved {len(frames)} templates covering {len(PHRASES)} phrases to {args.output}")


if __name__ == "__main__":
    main()
