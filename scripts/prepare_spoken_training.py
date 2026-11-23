"""Extract the release AMI clips from official headset WAVs and join them to the general training features."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import sys
from urllib.parse import urlparse
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_spelling
import starter


def prepare(ami, base, destination):
    with (base / "manifest.tsv").open() as stream:
        available = {Path(row["path"]).stem:row for row in csv.DictReader(stream, delimiter="\t")}
    with gzip.open(ROOT / "data/english_spelling_training.tsv.gz", "rt") as stream:
        release = list(csv.DictReader(stream, delimiter="\t"))
    rows = []
    for record in release:
        row = available[record["key"]]
        if hashlib.sha256(row["text"].encode()).hexdigest() != record["text_sha256"]:
            raise ValueError("Wrong transcript for " + record["key"])
        rows.append(row)
    with gzip.open(ROOT / "data/english_conversation_ctc_sources.tsv.gz", "rt") as stream:
        selections = [r for r in csv.DictReader(stream, delimiter="\t") if r["split"] in {"train", "dev"}]
    destination.mkdir(parents=True, exist_ok=True)
    for row in selections:
        filename = Path(urlparse(row["source"]).path).name
        meeting = filename.partition(".")[0]
        source = ami / meeting / "audio" / filename
        if not source.exists():
            source = ami / filename
        with wave.open(str(source)) as audio:
            if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, 16000, 2):
                raise ValueError("Expected original 16 kHz headset audio " + str(source))
            start = int(row["first_sample"])
            audio.setpos(start)
            pcm = audio.readframes(int(row["after_last_sample"]) - start)
        if hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
            raise ValueError("Wrong AMI audio for " + row["key"])
        sound = starter.prepare_mic(np.frombuffer(pcm, dtype="<i2").astype("f") / 32768)
        target = destination / ("ami-" + row["key"] + ".npy")
        np.save(target, english_spelling.observations(sound).astype("f2"), allow_pickle=False)
        rows.append(dict(path=str(target.resolve()), text=row["transcript"], speaker=row["speaker"], group="ami"))
    with (destination / "manifest.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path","text","group","speaker"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ami_headsets", type=Path)
    parser.add_argument("general_features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.ami_headsets, args.general_features, args.output)
