"""Recreate conversational English observations from the named original training recordings."""

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import struct
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_spelling
import starter


def decode_audio(data):
    # The AMI parquet mirror stores mono IEEE float WAV; upstream ASCEND clips use PCM16.
    position = 12
    format_info = ()
    samples = None
    while position + 8 <= len(data):
        name = data[position : position + 4]
        length = struct.unpack_from("<I", data, position + 4)[0]
        contents = data[position + 8 : position + 8 + length]
        if name == b"fmt ":
            format_info = struct.unpack_from("<HHIIHH", contents)
        if name == b"data":
            samples = contents
        position += 8 + length + (length % 2)
    if (
        format_info
        and format_info[0] == 3
        and format_info[1:3] == (1, 16000)
        and format_info[5] == 32
        and samples is not None
    ):
        return np.frombuffer(samples, "<f4")
    return starter.read_wav(data, max_seconds=35)


def save(samples, row, dest, *, prepare=True):
    signal = starter.prepare_mic(samples) if prepare else samples
    if signal is None:
        raise ValueError("Empty source audio for " + row["key"])
    output = io.BytesIO()
    np.save(
        output, english_spelling.observations(signal).astype("f2"), allow_pickle=False
    )
    contents = output.getvalue()
    if hashlib.sha256(contents).hexdigest() != row["features_sha256"]:
        raise ValueError(
            "Feature checksum differs for "
            + row["key"]
            + ". Check the source recording and project feature models."
        )
    path = dest / (row["key"] + ".npy")
    path.write_bytes(contents)


def from_parquet(rows, archives, dest):
    import duckdb

    selections = {r["source_name"]: r for r in rows}
    with duckdb.connect() as conn:
        for path in archives:
            cursor = conn.execute(
                "SELECT audio_id, audio.bytes FROM read_parquet(?)", [str(path)]
            )
            while batch := cursor.fetchmany(32):
                for key, audio in batch:
                    if key not in selections:
                        continue
                    row = selections.pop(key)
                    if hashlib.sha256(audio).hexdigest() != row["source_sha256"]:
                        raise ValueError("Wrong AMI recording for " + key)
                    save(decode_audio(audio), row, dest)
    if selections:
        raise ValueError(
            f"{len(selections)} selected AMI clips are missing from the supplied train shards."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--ascend-waves", type=Path, help="Extracted ASCEND train recordings"
    )
    parser.add_argument(
        "--ami-headsets", type=Path, help="Original AMI headset WAV files"
    )
    parser.add_argument(
        "--ami-train-shards",
        nargs="+",
        type=Path,
        help="Parquet train shards 0000 and 0004 from edinburghcstr/ami ihm; needs duckdb",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(
        ROOT / "data/english_conversational_ctc_records.tsv.gz", "rt"
    ) as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if args.ascend_waves:
        files = {p.name: p for p in args.ascend_waves.rglob("*.wav")}
        for row in rows:
            if row["group"] == "ascend":
                save(
                    decode_audio(files[row["source_name"]].read_bytes()),
                    row,
                    args.output,
                )
    if args.ami_headsets:
        files = {p.name: p for p in args.ami_headsets.rglob("*.wav")}
        for row in rows:
            if row["group"] != "ami" or row["parquet_shard"]:
                continue
            with wave.open(str(files[Path(row["source"]).name])) as audio:
                if (
                    audio.getframerate(),
                    audio.getnchannels(),
                    audio.getsampwidth(),
                ) != (16000, 1, 2):
                    raise ValueError("Expected a mono 16 kHz PCM16 headset")
                start = int(row["first_sample"])
                audio.setpos(start)
                raw = audio.readframes(int(row["end_sample"]) - start)
            save(
                np.frombuffer(raw, "<i2").astype("f") / 32768,
                row,
                args.output,
                prepare=row["stage"] != "extended",
            )
    if args.ami_train_shards:
        from_parquet(
            [r for r in rows if r["parquet_shard"]], args.ami_train_shards, args.output
        )


if __name__ == "__main__":
    main()
