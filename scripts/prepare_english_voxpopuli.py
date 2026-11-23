"""Prepare English VoxPopuli gold training clips in bounded disk space.

Uses the publisher's pinned Parquet revision. Only one local row group is
needed at a time. Holdout speakers are allocated before acoustic extraction.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq

from prepare_edacc_conversations import ROOT
import starter
import english_spelling

REVISION = "42f01879c780b4a2e90ec0b4f616c2ece526e4f1"
REPO = "https://huggingface.co/datasets/facebook/voxpopuli/resolve/" + REVISION


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def copy_range(url, first, end, dest, reserve):
    """Read a single inclusive-exclusive block; refuse a full HTTP response."""
    size = end - first
    args = ["curl", "-fsSL", "--range", f"{first}-{end - 1}", "--max-filesize", str(size),
            "--max-time", "240", "--retry", "2", url + f"?range={first}-{end}"]
    pos = dest.tell()
    with subprocess.Popen(args, stdout=subprocess.PIPE) as process:
        try:
            while block := process.stdout.read(1024 * 1024):
                space = os.fstatvfs(dest.fileno())
                if space.f_bavail * space.f_frsize < reserve:
                    raise OSError("Stopped at the reserved disk headroom")
                dest.write(block)
        finally:
            process.stdout.close()
        if process.wait() or dest.tell() - pos != size:
            raise IOError(f"Missing or incomplete range {first}-{end} from {url}")


def mono_signal(blob):
    """VoxPopuli stores its mono 16 kHz audio as IEEE float or signed PCM."""
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("Expected RIFF/WAVE")
    raw = io.BytesIO(blob)
    raw.seek(12)
    while header := raw.read(8):
        kind, size = struct.unpack("<4sI", header)
        body = raw.read(size)
        if kind == b"fmt ":
            encoding, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", body)
        elif kind == b"data":
            if channels != 1 or rate != 16000:
                raise ValueError("Unexpected VoxPopuli audio format")
            if (encoding, bits) == (3, 32):
                return np.frombuffer(body, "<f4")
            if (encoding, bits) == (1, 16):
                return np.frombuffer(body, "<i2").astype("float32") / 32768
            raise ValueError("Unknown waveform encoding")
        if size % 2:
            raw.read(1)
    raise ValueError("No waveform in RIFF file")


def pack(archive, index, output, name, seen, quantizer, expected):
    rows = []
    blocks = []
    offset = 0
    rejected = Counter()
    fields = ["audio_id", "normalized_text", "speaker_id", "is_gold_transcript", "audio"]
    for batch in archive.iter_batches(batch_size=8, row_groups=[index], columns=fields, use_threads=False):
        for item in batch.to_pylist():
            source_id = "vox-en-" + item["audio_id"]
            if expected is not None and source_id not in expected:
                continue
            source, speaker = item["normalized_text"] or "", item["speaker_id"]
            text = english_spelling.normalize(source)
            key = digest(text)
            if not item["is_gold_transcript"] or not speaker or speaker == "None":
                rejected["label_or_speaker"] += 1
                continue
            if not 3 <= len(text.split()) <= 66 or re.search(r"\d|[<>\[\]]", source) or key in seen:
                rejected["text"] += 1
                continue
            split = "validation" if int(digest("sam-vox-speakers/" + speaker), 16) % 19 == 0 else "train"
            wav = item["audio"]["bytes"]
            wav_hash = hashlib.sha256(wav).hexdigest()
            if expected is not None and expected[source_id] != wav_hash:
                raise ValueError(f"Original audio checksum mismatch for {source_id}")
            signal = mono_signal(wav)
            seconds = len(signal) / 16000
            if not 1.2 <= seconds <= 20 or not .65 <= len(text.split()) / seconds <= 5.8:
                rejected["duration"] += 1
                continue
            speech = starter.prepare_mic(signal)
            if speech is None:
                rejected["empty"] += 1
                continue
            low, step = quantizer
            obs = np.clip(np.rint((english_spelling.observations(speech) - low) / step), 0, 255).astype("uint8")
            if not 50 <= len(obs) <= 930:
                rejected["frames"] += 1
                continue
            rows.append(dict(key=source_id, speaker="vox-en-" + speaker, group="voxpopuli",
                             text=text, split=split, frames=len(obs), length=len(obs), offset=offset,
                             path=str((output / (name + ".npy")).resolve()), audio_sha256=wav_hash))
            blocks.append(obs)
            offset += len(obs)
            seen.add(key)
    if expected is not None and set(expected) != {row["key"] for row in rows}:
        raise ValueError(f"Could not reproduce all selected recordings for {name}")
    if not rows:
        raise ValueError(f"No usable training material in {name}: {rejected}")
    np.save(output / (name + ".npy"), np.concatenate(blocks))
    dest = output / (name + ".jsonl")
    with dest.with_suffix(".tmp").open("w") as file:
        for row in rows:
            print(json.dumps(row), file=file)
    dest.with_suffix(".tmp").replace(dest)
    print(name, len(rows), "clips", len({r["speaker"] for r in rows}), "speakers", round(offset / 180000, 2),
          "hours", dict(rejected), flush=True)


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "corpus/ami-conversations/scale.npz", args.out / "scale.npz")
    with np.load(args.out / "scale.npz") as q:
        quantizer = q["low"], q["step"]
    seen = {line.strip() for path in args.exclude for line in path.read_text().splitlines()}
    for manifest in sorted(args.out.glob("*.jsonl")):
        with manifest.open() as file:
            seen.update(digest(json.loads(line)["text"]) for line in file)
    reserve = args.reserve_mib * 1024**2
    metadata = json.loads(args.file_list.read_text())
    entries = metadata["voxpopuli"]["shards"] if isinstance(metadata, dict) else metadata
    sizes = {entry["path"]: entry["size"] for entry in entries}
    expected = {}
    if args.replay_manifest:
        with gzip.open(args.replay_manifest, "rt") as file:
            for row in map(json.loads, file):
                if row["group"] == "voxpopuli":
                    block = Path(row["path"]).stem
                    expected.setdefault(block, {})[row["key"]] = row["audio_sha256"]
    with tempfile.TemporaryDirectory(dir=args.temp) as work:
        archive_path = Path(work) / "group.parquet"
        for shard in args.shards:
            path = f"en/train-{shard:05d}-of-00030.parquet"
            size = sizes[path]
            url = REPO + "/" + path
            with tempfile.TemporaryFile(dir=work) as footer:
                copy_range(url, size - 131072, size, footer, reserve)
                footer.seek(0)
                tail = footer.read()
            if tail[-4:] != b"PAR1" or int.from_bytes(tail[-8:-4], "little") > len(tail) - 8:
                raise ValueError("Unexpected Parquet footer")
            for i in range(args.groups):
                name = f"en-{shard:02d}-{i}"
                if args.replay_manifest and name not in expected:
                    continue
                if (args.out / (name + ".jsonl")).exists():
                    continue
                if args.first and shard == 0 and i == 0:
                    with pq.ParquetFile(args.first) as first:
                        pack(first, 0, args.out, name, seen, quantizer, expected.get(name))
                    continue
                with archive_path.open("wb") as sparse:
                    sparse.write(b"PAR1")
                    sparse.seek(size - len(tail))
                    sparse.write(tail)
                with pq.ParquetFile(archive_path) as archive:
                    if i >= archive.num_row_groups:
                        break
                    group = archive.metadata.row_group(i)
                    ranges = []
                    for j in range(group.num_columns):
                        col = group.column(j)
                        start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                        ranges.append((start, start + col.total_compressed_size))
                begin, end = min(r[0] for r in ranges), max(r[1] for r in ranges)
                if shutil.disk_usage(work).free < end - begin + reserve + 100 * 1024**2:
                    print("Reached available space limit", flush=True)
                    return
                with archive_path.open("r+b") as sparse:
                    sparse.seek(begin)
                    copy_range(url, begin, end, sparse, reserve)
                with pq.ParquetFile(archive_path) as archive:
                    pack(archive, i, args.out, name, seen, quantizer, expected.get(name))
                archive_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file-list", type=Path, default=ROOT / "data/english_new_speech_sources.json",
                        help="Project source card or HF dataset tree JSON with file sizes")
    parser.add_argument("--replay-manifest", type=Path, help="Restrict to previously selected clips and verify their audio hashes")
    parser.add_argument("--shards", nargs="+", type=int, required=True)
    parser.add_argument("--groups", type=int, default=7)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=ROOT / "corpus/voxpopuli-en")
    parser.add_argument("--reserve-mib", type=int, default=850, help="Keep this much disk space free during extraction")
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--first", type=Path, help="Existing first group of train shard 0")
    main(parser.parse_args())
