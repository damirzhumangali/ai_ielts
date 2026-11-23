"""Materialize bounded, unmodified training releases for the tutor's English acoustic models."""

import argparse
import csv
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_ru_fleurs import convert


def extract(prefix, folder, kind):
    folder.mkdir(exist_ok=True, parents=True)
    try:
        with tarfile.open(prefix, mode="r|gz") as source:
            for member in source:
                name = Path(member.name).name
                if not member.isfile() or member.size > 6_000_000:
                    continue
                if kind == "libri":
                    if not re.fullmatch(r"\d+-\d+(?:-\d+\.flac|\.trans\.txt)", name):
                        continue
                elif not re.fullmatch(r"\d+\.wav", name):
                    continue
                dest = folder / name
                if dest.exists():
                    continue
                data = source.extractfile(member).read()
                if len(data) != member.size:
                    break
                if kind == "fleurs":
                    convert(data, dest)
                else:
                    dest.write_bytes(data)
    except (EOFError, tarfile.ReadError):
        # A bounded prefix may end partway through a header or an audio file.
        pass


def write_manifest(directory, ocean=None):
    rows = []
    for trans in sorted((directory / "libri").glob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            ident, _, text = line.partition(" ")
            path = directory / "libri" / (ident + ".flac")
            if path.is_file() and text:
                speaker = ident.partition("-")[0]
                rows.append((str(path), text.lower(), "libri", speaker))
    with (directory / "fleurs-train.tsv").open(encoding="utf-8") as file:
        for row in csv.reader(file, delimiter="\t"):
            path = directory / "fleurs" / row[1]
            if path.is_file() and 5000 < int(row[5]) <= 25 * 16000:
                rows.append((str(path), row[3], "fleurs", ""))
    if ocean:
        from scripts.train_multispeaker import metadata

        texts = metadata(ocean, "text")
        speakers = metadata(ocean, "utt2spk")
        recordings = metadata(ocean, "wav.scp")
        scores = json.loads((ocean / "resource" / "scores.json").read_text())
        ranked = sorted(
            set(speakers.values()), key=lambda k: hashlib.sha256(("acoustic_dev" + k).encode()).digest()
        )
        held = set(ranked[:15])
        for key, text in texts.items():
            if (
                speakers[key] not in held
                and scores[key]["accuracy"] >= 5
                and scores[key]["completeness"] >= 8
            ):
                rows.append((str(ocean / recordings[key]), text.lower(), "ocean", speakers[key]))
    dest = directory / "manifest.tsv"
    with dest.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file, delimiter="\t")
        out.writerow(("path", "text", "group", "speaker"))
        out.writerows(rows)
    dest.with_suffix(".tmp").replace(dest)
    print("recordings:", {g: sum(r[2] == g for r in rows) for g in ("libri", "fleurs")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ocean", type=Path, help="Extracted official speechocean762 directory")
    args = parser.parse_args()
    for name in ("fleurs", "libri"):
        archive = args.directory / (name + "-prefix.gz")
        if archive.exists():
            extract(archive, args.directory / name, name)
    write_manifest(args.directory, args.ocean)
