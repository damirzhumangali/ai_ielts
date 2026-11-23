"""Unpack only the CMU ARCTIC audio, annotations and attribution used for training."""
import argparse
import re
import tarfile
from pathlib import Path


def unpack(archive, destination):
    destination.mkdir(exist_ok=True, parents=True)
    with tarfile.open(archive, "r|*") as source:
        for entry in source:
            path = Path(entry.name)
            if not entry.isfile() or len(path.parts) < 2 or entry.size > 2_000_000:
                continue
            if path.name in {"COPYING", "README"}:
                out = destination / path.name
            elif re.fullmatch(r"arctic_[ab]\d{4}\.(?:lab|wav)", path.name) and path.parent.name in {"lab", "wav"}:
                out = destination / path.parent.name / path.name
            else:
                continue
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(source.extractfile(entry).read())
    for folder in ["wav", "lab"]:
        count = len(list((destination / folder).glob("*")))
        if count < 100:
            raise ValueError(f"{folder}: missing speech or timestamps in {archive}")
        print(destination.name, folder, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    unpack(args.archive, args.destination)
