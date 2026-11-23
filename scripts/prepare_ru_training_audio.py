"""Rebuild the Russian acoustic training WAVs from their attributed Tatoeba recordings."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request
import wave


def download(row, directory, ffmpeg):
    audio_id = row["audio_id"]
    if not audio_id.isdigit() or row["path"] != audio_id + ".wav":
        raise ValueError("Unexpected audio identifier in manifest")
    dest = directory / row["path"]
    if dest.exists():
        with wave.open(str(dest)) as stream:
            if stream.getframerate() == 16000 and stream.getnframes() and stream.getnchannels() == 1:
                return
    sentence_id = row["sentence_id"]
    if not sentence_id.isdigit():
        raise ValueError("Unexpected sentence identifier in manifest")
    url = (f"https://audio.tatoeba.org/sentences/rus/{sentence_id}.mp3" if row["single_audio"] == "1"
           else "https://tatoeba.org/en/audio/download/" + audio_id)
    request = urllib.request.Request(url,
                                     headers={"User-Agent":"SpeakingTutor/1.0 (offline acoustic training)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                mp3 = response.read(1_000_001)
            if len(mp3) > 1_000_000:
                raise ValueError("Unexpectedly large Tatoeba recording")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        wav = Path(temp) / "decoded.wav"
        subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", "pipe:0",
                        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
                       input=mp3, check=True, timeout=20)
        os.replace(wav, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "data/ru_training_audio.tsv")
    args = parser.parse_args()
    decoder = shutil.which("ffmpeg")
    if not decoder:
        import imageio_ffmpeg
        decoder = imageio_ffmpeg.get_ffmpeg_exe()
    args.directory.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda row: download(row, args.directory, decoder), rows))
    shutil.copyfile(args.manifest, args.directory / "manifest.tsv")
    print(f"Prepared {len(rows)} recordings in {args.directory}")
