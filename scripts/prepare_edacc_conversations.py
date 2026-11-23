"""Rebuild Sam's EdAcc acoustic features from the publisher's development recordings."""

import argparse
from contextlib import closing
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_spelling
import starter


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@lru_cache(maxsize=16)
def lowpass(input_rate):
    indices = np.arange(-32, 33)
    cutoff = 0.465 * 16000 / input_rate
    kernel = 2 * cutoff * np.sinc(2 * cutoff * indices) * np.kaiser(65, 8.0)
    return (kernel / kernel.sum()).astype("float32")


def features(wav, low, step):
    with wave.open(io.BytesIO(wav)) as audio:
        if audio.getsampwidth() != 2 or audio.getcomptype() != "NONE":
            raise ValueError("Expected an uncompressed PCM16 WAV")
        rate = audio.getframerate()
        count = audio.getnframes()
        signal = np.frombuffer(audio.readframes(count), "<i2").astype("float32")
        signal = signal.reshape(-1, audio.getnchannels()).mean(axis=1) / 32768.0
    if rate > 16000:
        signal = np.convolve(signal, lowpass(rate), mode="same")
    if rate != 16000:
        times = np.arange(round(len(signal) * 16000 / rate)) * (rate / 16000)
        signal = np.interp(times, np.arange(len(signal)), signal).astype("float32")
    signal = starter.prepare_mic(signal)
    if signal is None:
        raise ValueError("No speech detected in selected source")
    observation = english_spelling.observations(signal)
    return np.clip(np.rint((observation - low) / step), 0, 255).astype("uint8")


def rebuild(archive, rows, low, step, temp):
    import duckdb

    by_name = {row["source_name"]: row for row in rows}
    if len(by_name) != len(rows):
        raise ValueError("Duplicated source name in manifest")
    blocks = {}
    for row in rows:
        name = row["path"]
        blocks[name] = max(blocks.get(name, 0), row["offset"] + row["length"])
    output = {
        name: np.lib.format.open_memmap(temp / name, mode="w+", dtype="uint8", shape=(size, 70))
        for name, size in blocks.items()
    }
    with closing(duckdb.connect()) as database:
        database.execute("SET threads = 1")
        database.execute("SET memory_limit = '700MB'")
        query = database.execute(
            "SELECT audio.path, speaker, text, audio.bytes FROM read_parquet(?)", [str(archive)]
        )
        while records := query.fetchmany(16):
            for name, speaker, text, wav in records:
                row = by_name.pop(name, None)
                if row is None:
                    continue
                if row["speaker"] != speaker or row["text"] != english_spelling.normalize(text):
                    raise ValueError("Transcript or speaker mismatch for " + name)
                if hashlib.sha256(wav).hexdigest() != row["audio_sha256"]:
                    raise ValueError("Source audio checksum mismatch for " + name)
                packed = features(wav, low, step)
                if hashlib.sha256(packed).hexdigest() != row["features_sha256"]:
                    raise ValueError("Acoustic feature checksum mismatch for " + name)
                start = row["offset"]
                output[row["path"]][start:start + row["length"]] = packed
    if by_name:
        raise ValueError(f"{len(by_name)} selected recordings are missing from {archive}")
    for array in output.values():
        array.flush()


def prepare(args):
    metadata = json.loads((ROOT / "data/english_edacc_sources.json").read_text())
    manifest = ROOT / "data" / metadata["manifest_file"]
    if file_hash(manifest) != metadata["manifest_sha256"]:
        raise ValueError("EdAcc selection manifest checksum mismatch")
    with gzip.open(manifest, "rt") as file:
        rows = [json.loads(line) for line in file]
    scales = {
        key: np.array(values, dtype="float32")
        for key, values in metadata["quantizer"].items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    sources = metadata["source_archives"]
    unknown = set(args.shards or []) - set(sources)
    if unknown:
        raise ValueError(f"Unknown development shard(s): {sorted(unknown)}")
    for shard in args.shards or sorted(sources):
        spec = sources[shard]
        subset = [r for r in rows if r["source_shard"] == shard]
        with tempfile.TemporaryDirectory(dir=args.output) as work:
            temp = Path(work)
            if args.source_dir:
                archive = args.source_dir / f"{shard}.parquet"
            else:
                archive = temp / f"{shard}.parquet"
                with urlopen(spec["url"], timeout=120) as response, archive.open("wb") as file:
                    shutil.copyfileobj(response, file)
            if file_hash(archive) != spec["sha256"]:
                raise ValueError(f"Parquet checksum mismatch for {shard}")
            rebuild(archive, subset, temp=temp, **scales)
            for name, checksum in spec["feature_shards"].items():
                if file_hash(temp / name) != checksum:
                    raise ValueError("Packed feature archive checksum mismatch for " + name)
            for name in spec["feature_shards"]:
                (temp / name).replace(args.output / name)
        print(f"{shard}: verified {len(subset)} recordings", flush=True)
    with tempfile.NamedTemporaryFile(dir=args.output, suffix=".npz", delete=False) as file:
        np.savez(file, **scales)
    Path(file.name).replace(args.output / "scale.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path,
        help="Local directory containing the numbered development parquet files. "
             "The default downloads the requested shards from the publisher.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "corpus/edacc-conversations")
    parser.add_argument("--shards", nargs="+", help="Development archive IDs, for example 0001")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
