"""Re-create microphone and room variants of the project's transcribed training WAVs."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ru_word_acoustic
import starter
from scripts.prepare_ru_commonvoice import write_tsv


def microphone_variant(samples, rng):
    rate = 16000
    # Resampling the waveform varies both pitch and speaking rate.
    positions = np.arange(0, len(samples) - 1, rng.uniform(.88, 1.12))
    speech = np.interp(positions, np.arange(len(samples)), samples)
    # Direct sound plus attenuated and increasingly late room reflections.
    impulse = np.zeros(rng.integers(500, 1500))
    impulse[0] = 1.
    delays = rng.choice(np.arange(40, len(impulse)), 12, replace=False)
    impulse[delays] = rng.normal(0, .14, len(delays)) * np.exp(-delays / 800)
    length = len(speech) + len(impulse) - 1
    size = 1 << (length - 1).bit_length()
    freqs = np.fft.rfftfreq(size, 1 / rate)
    band = (freqs / np.maximum(freqs + rng.uniform(50, 220), 1.)) / (
        1 + (freqs / rng.uniform(3700, 7400)) ** 6)
    filtered = np.fft.irfft(np.fft.rfft(speech, size) * np.fft.rfft(impulse, size) * band, size)[:length]
    noise = rng.normal(size=len(filtered))
    noise[1:] += .7 * noise[:-1]
    # Low-level noise, sometimes including a pitched background sound.
    if rng.random() < .4:
        clock = np.arange(len(filtered)) / rate
        frequency = rng.uniform(90, 350)
        noise += np.sin(clock * (2 * np.pi * frequency)) * np.cos(clock * rng.uniform(.8, 2.5))
    noise_gain = np.sqrt(np.mean(filtered ** 2) / np.mean(noise ** 2)) * 10 ** (-rng.uniform(12, 29) / 20)
    result = (filtered + noise_gain * noise) * rng.uniform(.55, 1.35)
    return np.clip(result, -1., 1.).astype("f")


def run(manifest, wav_directory, destination):
    destination.mkdir(parents=True, exist_ok=True)
    features = destination / "features"
    features.mkdir(exist_ok=True)
    with manifest.open(encoding="utf-8", newline="") as stream:
        sources = [row for row in csv.DictReader(stream, delimiter="\t") if row["split"] == "train"]
    rows = []
    for source in sources:
        wav = wav_directory / source["path"]
        sample = starter.read_wav(wav.read_bytes(), max_seconds=30)
        digest = hashlib.sha256(("ru-mic-2026-" + wav.name).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        variant = microphone_variant(sample, rng)
        clean = starter.prepare_mic(variant)
        if clean is None:
            continue
        observed = ru_word_acoustic.observations(clean, warp=rng.uniform(.92, 1.08))[0][::2]
        path = features / (wav.stem + ".npy")
        np.save(path, observed.astype("f2"), allow_pickle=False)
        rows.append((str(path.resolve()), source["text"], source["speaker"], "train",
                     f"{len(variant) / 16000:.3f}"))
    write_tsv(destination / "manifest.tsv", rows)
    print(f"Prepared {len(rows)} microphone variants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("wav_directory", type=Path)
    parser.add_argument("destination", type=Path)
    options = parser.parse_args()
    run(options.manifest, options.wav_directory, options.destination)
