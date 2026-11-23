"""Fetch a bounded subset of Russian training speech from the pinned FLEURS release."""
import argparse
import csv
import io
from pathlib import Path
import re
import tarfile
import urllib.request
import wave

import numpy as np


REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
ROOT = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/ru_ru"
BYTE_LIMIT = 300 * 1024 * 1024


def convert(data, path):
    # Upstream stores little-endian IEEE float mono at 16 kHz in RIFF/WAVE.
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Unexpected audio container")
    offset, fmt = 12, None
    while offset + 8 <= len(data):
        tag = data[offset:offset+4]
        size = int.from_bytes(data[offset+4:offset+8], "little")
        chunk = data[offset+8:offset+8+size]
        if tag == b"fmt ":
            fmt = (int.from_bytes(chunk[:2],"little"), int.from_bytes(chunk[2:4],"little"),
                   int.from_bytes(chunk[4:8],"little"), int.from_bytes(chunk[14:16],"little"))
        if tag == b"data" and fmt == (3, 1, 16000, 32) and len(chunk) == size:
            samples = np.frombuffer(chunk, dtype="<f4")
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, 16000, 0, "NONE", ""))
                output.writeframes(np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes())
            return
        offset += 8 + size + size % 2
    raise ValueError("Unexpected FLEURS WAV format")


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ROOT + "/train.tsv", timeout=30) as response:
        index = {r[1]:r for r in csv.reader(io.StringIO(response.read().decode()), delimiter="\t")}
    request = urllib.request.Request(ROOT + "/audio/train.tar.gz", headers={"Range":f"bytes=0-{BYTE_LIMIT-1}"})
    rows = []
    with urllib.request.urlopen(request, timeout=120) as stream:
        if stream.status != 206 or int(stream.headers["Content-Length"]) > BYTE_LIMIT:
            raise ValueError("Server did not honor the requested download limit")
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            try:
                for member in archive:
                    name = Path(member.name).name
                    if not member.isfile() or not re.fullmatch(r"\d+\.wav", name) or name not in index:
                        continue
                    row = index[name]
                    if not re.fullmatch(r"[а-яё -]+", row[3]) or not 2 <= len(row[3].split()) <= 24:
                        continue
                    if not 16000 <= int(row[5]) <= 16000 * 15 or member.size > 3_000_000:
                        continue
                    convert(archive.extractfile(member).read(), directory / name)
                    rows.append((name, row[3], "fleurs_" + row[6].lower(), "train", row[0]))
                    if len(rows) == 420:
                        break
            except (EOFError, tarfile.ReadError):
                # The byte range can end inside the final member.
                if not rows:
                    raise
    with (directory / "manifest.tsv").open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file, delimiter="\t")
        out.writerow(("path", "text", "speaker", "split", "sentence_id"))
        out.writerows(rows)
    print(f"Prepared {len(rows)} FLEURS training clips in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
