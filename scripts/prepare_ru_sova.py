"""Extract local acoustic features from a bounded sample of SOVA RuDevices training audio."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ru_letters
import ru_word_acoustic
import starter


REVISION = "3d5a8ee75616a47d339c9c9a7f84fc75c0e93d43"
SOURCE = f"https://huggingface.co/datasets/Sh1man/rudevices/resolve/{REVISION}/rudevices_audio_records/train"
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
COLUMNS = ("path", "text", "speaker", "split", "seconds", "id", "shard", "offset_mib")
MIB = 1024 * 1024
RANGES = (
    (0, 0, 128, "ed5d57b52d7186e4e5dec4bb2a6804844bd5886742982df9b5d22c8c56bfeaae"),
    (1, 0, 128, "4f19a3e32cfd53440eec617f808105bf72f687f65e52a338ea2499709f8de71b"),
    (2, 0, 128, "1c2d861c41a7d5eba43342e5c19d3c232b4ab56ff94c5d73b4c1ea2637cd3bab"),
    (3, 0, 128, "0628223258167eb96691b128defdb076f2193fb5fb26e6d2fca6114f24366a4d"),
    (4, 0, 128, "d04c4aeece3ec519835d6ea1f8e5a65b378380959720dbc0543cf4218ed8fd96"),
    (5, 0, 128, "8725f04cd077b53aeb5c59986ce05600fb2355516e47d7e0b51108211924b2df"),
    (0, 384, 128, "1367cffd6c13f4ba9ef6cbaa060e0dfa94a00905bcdcc31ac6ac8f0716681f96"),
    (1, 384, 128, "edde32ec1e1a0186d9a64553f4d168dc55fa7e2aea3835cf89592f661a6da65e"),
    (2, 384, 128, "29c61b7a12d7f8efa65b3232bc09818c771db975118d3c40dd883cd793070f06"),
    (3, 384, 128, "05e00de001fb5346e498394e233256c188efdb1ff23aa5569be6375dc811bf8e"),
    (4, 384, 128, "06c21a6d21f7abfa5c5d236322576ad3e3b562672c82fc00943f0c801bcb8ec3"),
    (5, 384, 128, "4bbd4845fe41573ea0e571aabc2359219a098a6a3cecb659d803231c61e765be"),
    (0, 768, 128, "fc1f277862bf1a7778decf3e09eddfd98b558280f7ce0d35936a6bb6ae8b7b68"),
    (1, 768, 128, "01e88f44adb1003192aec44636cb51440e6b0ded81cc0260bdd50a182ee1c34f"),
    (2, 768, 128, "c9e8420154d9a3721a9baa3e38456e08c817896aef64ebea3407fdb9acbd3137"),
    (3, 768, 128, "8cab9e4bfa59e11abe66fc62ffea290b3cd05da48e825dd0c4f1409d32d825ae"),
    (4, 768, 128, "1e93469391e8e81c2851ccd990627caa1d4acb4ab29ccc1c4928d33ee2a3546b"),
    (5, 768, 128, "8234a0f4974d673f901a0649c0d9014dcd1b045d40ad23dac3c52a3d18af8cf2"),
    (6, 0, 64, "14958279bf247c5173911a16bbea6f158eba4e533b2f9e07244a99b186863b6b"),
)


def entries(path):
    with path.open("rb") as source:
        while header := source.read(512):
            try:
                member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            except (tarfile.HeaderError, UnicodeError):
                continue
            if member.isfile() and UUID.fullmatch(Path(member.name).stem):
                source.seek(-512, io.SEEK_CUR)
                break
        remaining = path.stat().st_size - source.tell()
        cached = None
        with tarfile.open(fileobj=source, mode="r|") as archive:
            while True:
                try:
                    member = archive.next()
                except tarfile.ReadError:
                    break  # A range may end inside the next member header.
                if member is None:
                    break
                name = Path(member.name)
                if not member.isfile() or not UUID.fullmatch(name.stem):
                    continue
                # A byte range can end anywhere inside the last member.
                if member.offset_data + member.size > remaining:
                    break
                try:
                    if name.suffix == ".wav" and 16000 < member.size < 1200000:
                        cached = (name.stem, archive.extractfile(member).read())
                    elif (name.suffix == ".json" and cached and cached[0] == name.stem
                          and member.size <= 4000):
                        record = json.loads(archive.extractfile(member).read())
                        if record["id"] == name.stem:
                            yield cached[0], cached[1], record["text"]
                        cached = None
                except tarfile.ReadError:
                    break


def prepare(directory, excludes, hashes):
    blocked = set()
    for path in excludes:
        with path.open(encoding="utf8", newline="") as source:
            blocked.update(hashlib.sha256(ru_letters.normalize_text(row["text"]).encode()).hexdigest()
                           for row in csv.DictReader(source, delimiter="\t"))
    for path in hashes:
        blocked.update(path.read_text().split())
    features = directory / "features"
    features.mkdir(exist_ok=True, parents=True)
    seen, frequencies, proofs = set(), Counter(), []
    with (directory / "manifest.tsv").open("w", newline="") as table, TemporaryDirectory(dir=directory) as scratch:
        writer = csv.writer(table, delimiter="\t")
        writer.writerow(COLUMNS)
        # Separated ranges spread the budget across the 55,901 training clips.
        for shard, offset, size, expected in RANGES:
            src = f"{SOURCE}/train-{shard:05}.tar?start={offset}&size={size}"
            dest = Path(scratch) / "sample.tar"
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                            "--range", f"{offset * MIB}-{(offset + size) * MIB - 1}",
                            "--max-filesize", str(size * MIB), "-o", str(dest), src], check=True)
            if dest.stat().st_size != size * MIB:
                raise ValueError("Unexpected SOVA archive range size")
            with dest.open("rb") as data:
                digest = hashlib.file_digest(data, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"Unexpected SOVA archive hash for shard {shard} at {offset} MiB")
            proofs.append([shard, offset, size, digest])
            def selected():
                for ident, wav, original in entries(dest):
                    text = ru_letters.normalize_text(original)
                    digest = hashlib.sha256(text.encode()).hexdigest()
                    if (not 2 <= len(text.split()) <= 22 or re.search("[A-Za-z0-9]", original)
                            or ident in seen or frequencies[text] >= 3 or digest in blocked):
                        continue
                    seen.add(ident)
                    frequencies[text] += 1
                    yield ident, wav, original, "dev" if int(digest[:8], 16) % 32 == 0 else "train"
            def convert(item):
                ident, wav, original, split = item
                samples = starter.read_wav(wav, max_seconds=40)
                clean = starter.prepare_mic(samples)
                if clean is None or not .6 < len(samples) / 16000 < 22:
                    return None
                observed = ru_word_acoustic.observations(clean)[0][::2].astype("f2")
                path = features / (ident + ".npy")
                np.save(path, observed, allow_pickle=False)
                return path, original, "", split, round(len(samples) / 16000, 3), ident, shard, offset
            with ThreadPoolExecutor(max_workers=4) as workers:
                items = selected()
                while batch := list(itertools.islice(items, 48)):
                    writer.writerows(row for row in workers.map(convert, batch) if row)
            table.flush()
            (directory / "ranges.json").write_text(json.dumps(proofs, indent=2))
            print(shard, offset, len(seen), len(frequencies), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exclude-texts", type=Path, action="append", default=[])
    parser.add_argument("--exclude-sha256", type=Path, action="append", default=[])
    args = parser.parse_args()
    prepare(args.directory, args.exclude_texts, args.exclude_sha256)
