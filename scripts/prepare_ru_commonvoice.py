"""Prepare local acoustic features from bounded prefixes of Common Voice 21 Russian train shards."""
import argparse
import bz2
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ru_word_acoustic
import starter


REVISION = "9868a070163572c0ebda83ebb96c7f56f8b56e18"
URL = f"https://huggingface.co/datasets/Sh1man/common_voice_21_ru/resolve/{REVISION}/train"
COLUMNS = ("path", "text", "speaker", "split", "seconds")
ID = re.compile(r"common_voice_ru_[0-9]+")
WORDS = re.compile(r"[а-яё]+", re.I)
SLICE_SHA256 = {
    (128, 448): (
        "979a54d4bddbb52b854bca74e107ba86642fbda28c9d45a7c52ccd925e42c9e4",
        "8fafde4fe7a3527d64e6c90d58d9a972200f09bfc956efa1a91abb15f8804959",
        "43a5d968d6b50190417c94eb9315ee1323da1a9d9355290f7b024135a6219127",
    ),
    (752, 370): (
        "09509037837ad9229a8df6a68a4c14b86c535368dba36a3a87636c9b7ec944cb",
        "1f8bbcc785559697179705fd4607c2eb3d7da6958ebdc7532f31ae88a9eb383c",
        "09f4ea39b0e885eb700be628142d8b459b9692bee233f67613157df69e9f79e2",
    ),
    (0, 128): (
        "c3e431ce147e4253fe551259e66d85e2c7409f7023cab387db1a4aef2a7424df",
        "134caaa69b2629a78f4693670d1a63aefe49f7cd8f6cb52272250ffc3f2c2faa",
        "8e3aee4906933750dda2c7fb07830cab1e3ae38153dc0ec3750b5453d6d9aa38",
        "28a958ea030e9f31b3745e0fdb6fc8c0b3d391c4f7d87e0b16baff290628fd15",
    ),
    (576, 176): (
        "7e61d95f764eb0ffad2de2c308d5099986a07bcba74be8aac225225517a03ce3",
        "3dc2801d1cda5600c34de550793d2e5b43e880206a3b90d26d85c7833cae8713",
        "405c1995433fe34c407d92fdea7fcbc54369e48fc0ffedfcb0ecdcde83426c84",
    ),
}


def fetch(folder, shard, mib, offset_mib):
    offset, limit = offset_mib * 1024**2, mib * 1024**2
    suffix = f"{offset_mib}-{mib}" if offset else "prefix"
    dest = folder / f"train-{shard:05}.{suffix}.tar"
    if not dest.exists() or dest.stat().st_size != limit:
        url = f"{URL}/train-{shard:05}.tar?offset={offset}&bytes={limit}"
        partial = dest.with_suffix(".part")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                        "--max-filesize", str(limit), "--range", f"{offset}-{offset+limit-1}", "-o", str(partial), url],
                       check=True)
        if partial.stat().st_size != limit:
            raise IOError(f"Expected {limit} bytes of {url}")
        partial.replace(dest)
    hashes = SLICE_SHA256.get((offset_mib, mib), ())
    if shard < len(hashes):
        with dest.open("rb") as data:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
        if digest != hashes[shard]:
            raise ValueError(f"Unexpected SHA-256 digest of {dest}")
    return dest


def normalized(text):
    return " ".join(WORDS.findall(text.lower().replace("ё", "е")))


def start_of_member(source):
    # Range requests start on a 512-byte tar block but can start inside an MP3.
    # Locate an intact named member with a valid tar header checksum.
    while header := source.read(512):
        try:
            member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        except (tarfile.HeaderError, UnicodeError):
            continue
        if member.isfile() and ID.fullmatch(Path(member.name).stem):
            source.seek(-512, 1)
            return source.tell()
    raise ValueError("No Common Voice tar member found in the requested range")


def records(prefix, max_clips, per_prompt, excluded):
    size = prefix.stat().st_size
    with prefix.open("rb") as source:
        start = start_of_member(source)
        yield from parsed_records(source, size - start, max_clips, per_prompt, excluded)


def parsed_records(source, size, max_clips, per_prompt, excluded):
    repeated = Counter()
    previous = None
    total = 0
    with tarfile.open(fileobj=source, mode="r|") as archive:
        for member in archive:
            # The last tar member can be cut off by the published byte range.
            if member.offset_data + member.size > size:
                break
            name = Path(member.name)
            if not member.isfile() or not ID.fullmatch(name.stem):
                continue
            if name.suffix == ".mp3" and member.size <= 500_000:
                previous = name.stem, archive.extractfile(member).read()
            elif name.suffix == ".json" and previous and previous[0] == name.stem and member.size <= 5000:
                meta = json.loads(archive.extractfile(member).read())
                mp3 = previous[1]
                previous = None
                text = meta["text"]
                normal = normalized(text)
                if (name.stem != meta["id"] or not 2 <= len(normal.split()) <= 26 or normal in excluded
                        or re.search(r"[a-z0-9]", text, re.I) or repeated[normal] >= per_prompt
                        or not 0.7 <= meta["duration"] <= 14):
                    continue
                repeated[normal] += 1
                # A normalized prompt always belongs to one split across all shards.
                split = "dev" if int.from_bytes(hashlib.sha256(normal.encode()).digest()[:4], "big") % 32 == 0 else "train"
                yield name.stem, text, split, mp3
                total += 1
                if total == max_clips:
                    break


def extract(item, directory, decoder):
    key, text, split, mp3 = item
    path = directory / f"{key}.npy"
    raw = subprocess.run(decoder, input=mp3, capture_output=True, timeout=12, check=True).stdout
    signal = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.
    duration = len(signal) / 16000
    if not path.exists():
        clean = starter.prepare_mic(signal)
        if clean is None:
            return None
        features = ru_word_acoustic.observations(clean)[0][::2].astype(np.float16)
        if len(features) < 10 or not np.isfinite(features).all():
            return None
        partial = path.with_suffix(".part.npy")
        np.save(partial, features, allow_pickle=False)
        partial.replace(path)
    return str(path), text, "", split, f"{duration:.3f}"


def write_tsv(path, rows):
    partial = path.with_suffix(".part.tsv")
    with partial.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    partial.replace(path)


def run(args):
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    features = directory / "features"
    features.mkdir(exist_ok=True)
    mpg = shutil.which("mpg123")
    if mpg:
        decoder = [mpg, "-q", "-s", "-m", "-r", "16000", "-e", "s16", "-"]
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        decoder = [ffmpeg, "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    rows = []
    excluded = set()
    for manifest in args.exclude_manifest:
        with manifest.open(encoding="utf-8", newline="") as source:
            excluded.update(normalized(row["text"]) for row in csv.DictReader(source, delimiter="\t"))
    if args.exclude_recorded_tatoeba:
        sentences, recordings = args.exclude_recorded_tatoeba
        with bz2.open(recordings, "rt", encoding="utf-8") as source:
            ids = {line.split("\t", 1)[0] for line in source}
        with bz2.open(sentences, "rt", encoding="utf-8") as source:
            for line in source:
                fields = line.rstrip("\n").split("\t", 3)
                if len(fields) >= 3 and fields[0] in ids:
                    excluded.add(normalized(fields[2]))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for shard in args.shards:
            archive = fetch(directory, shard, args.prefix_mib, args.offset_mib)
            items = records(archive, args.clips_per_shard, args.per_prompt, excluded)
            subset = []
            while batch := list(itertools.islice(items, 128)):
                extracted = pool.map(lambda item: extract(item, features, decoder), batch)
                subset.extend(row for row in extracted if row)
                write_tsv(directory / f"manifest-{shard:05}.tsv", subset)
                print(shard, len(subset), flush=True)
            rows.extend(subset)
    write_tsv(directory / ("manifest.tsv" if args.shards == [0, 1, 2, 3] else
                           "manifest-" + "-".join(map(str, args.shards)) + ".tsv"), rows)
    print(f"{len(rows)} clips, {sum(float(r[-1]) for r in rows)/3600:.2f} hours", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shards", nargs="+", type=int, choices=range(4), default=[0, 1, 2, 3])
    parser.add_argument("--prefix-mib", type=int, default=128)
    parser.add_argument("--offset-mib", type=int, default=0)
    parser.add_argument("--per-prompt", type=int, default=5)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--exclude-recorded-tatoeba", type=Path, nargs=2, metavar=("TEXT_DUMP", "AUDIO_INDEX"))
    parser.add_argument("--clips-per-shard", type=int, default=2250)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.clips_per_shard, args.workers, args.per_prompt, args.prefix_mib) < 1 or args.offset_mib < 0:
        parser.error("Sizes and limits must be positive and the byte offset nonnegative")
    run(args)
