"""Interactive microphone capture and playback shared by the local recorders."""
import io
import wave

RATE = 16000


def capture(audio, fmt, seconds):
    stream = audio.open(format=fmt, channels=1, rate=RATE, input=True, frames_per_buffer=1024)
    try:
        print("Записываю…", flush=True)
        data = bytearray()
        for first in range(0, seconds * RATE, 1024):
            data.extend(stream.read(min(1024, seconds * RATE - first)))
    finally:
        stream.close()
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(data)
    return output.getvalue(), data


def approved_take(audio, fmt, seconds, prepare=None):
    """Return the exact take accepted by the speaker, or None if they finish early."""
    while True:
        if input(f"Enter — запись на {seconds} с, q — закончить: ").strip().lower() == "q":
            return None
        wav, pcm = capture(audio, fmt, seconds)
        if prepare:
            try:
                wav = prepare(wav)
            except ValueError as exc:
                print(exc)
                continue
            with wave.open(io.BytesIO(wav), "rb") as source:
                pcm = source.readframes(source.getnframes())
        while True:
            choice = input("s — сохранить, p — послушать, r — перезаписать, q — выйти: ").strip().lower()
            if choice == "s":
                return wav
            if choice == "q":
                return None
            if choice == "r":
                break
            if choice == "p":
                out = audio.open(format=fmt, channels=1, rate=RATE, output=True)
                try:
                    out.write(bytes(pcm))
                finally:
                    out.close()
