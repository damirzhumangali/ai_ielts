"""Augment written learner-answer word transitions with licensed, transcribed spontaneous speech."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pronunciation
import english_spelling

RELEASE_MEETINGS = (
    "IS1000a",
    "IS1000b",
    "IS1000c",
    "IS1000d",
    "IS1001a",
    "IS1001b",
    "IS1001c",
    "IS1001d",
    "IS1003a",
    "IS1003b",
    "IS1003c",
    "IS1003d",
    "IS1006a",
    "IS1006b",
    "IS1006c",
    "IS1006d",
    "IS1007a",
    "IS1007b",
    "IS1007c",
    "IS1007d",
    "TS3005a",
    "TS3005b",
    "TS3005c",
    "TS3005d",
    "TS3011a",
    "TS3011b",
    "TS3011c",
    "TS3011d",
)


def turns(archive, meetings):
    with zipfile.ZipFile(archive) as z:
        for n in sorted(z.namelist()):
            if Path(n).parent.name != "words":
                continue
            meeting = Path(n).name.split(".")[0]
            if meeting not in meetings:
                continue
            seq = []
            for w in ET.fromstring(z.read(n)):
                if w.tag != "w":
                    continue
                value = w.text or ""
                if w.get("punc") == "true":
                    if value in (".", "?", "!") and seq:
                        yield seq
                        seq = []
                elif w.get("trunc") != "true":
                    seq.extend(english_spelling.normalize(value).split())
            if seq:
                yield seq


def train(args):
    meetings = set(args.meetings)
    blocked = set()
    for f in args.blocked:
        blocked.update(f.read_text().splitlines())
    with gzip.open(ROOT / "data/english_statement_calibration.tsv.gz", "rt") as f:
        held = {
            " ".join(english_spelling.normalize(r["reference"]).split())
            for r in csv.DictReader(f, delimiter="\t")
        }
    with gzip.open(args.base, "rt") as f:
        base = json.load(f)
    rows = []
    for words in turns(args.archive, meetings):
        if not 2 <= len(words) <= 54:
            continue
        form = " ".join(words)
        if form in held or any(
            hashlib.sha256((salt + form).encode()).hexdigest() in blocked
            for salt in ["sam-ielts-v2-blind/", "sam-ielts-v3-blind/"]
        ):
            continue
        rows.append(words)
    counts = Counter(word for words in rows for word in words)
    vocabulary = list(base["words"])
    index = {w: i for i, w in enumerate(vocabulary)}
    for w, n in counts.most_common():
        if w not in index and n >= 3 and w in pronunciation._dictionary():
            index[w] = len(vocabulary)
            vocabulary.append(w)
    model = {
        "words": vocabulary,
        "format": 1,
        "train_meetings": sorted(meetings),
        "spoken_turns": len(rows),
        "base_weight": 1,
        "spoken_weight": args.weight,
    }
    seqs = [[0, 0, *(index.get(w, -1) for w in words), 0] for words in rows]
    uni = Counter({i: v for i, v in enumerate(base["uni"])})
    for seq in seqs:
        uni.update({i: c * args.weight for i, c in Counter(seq[2:]).items() if i >= 0})
    model["uni"] = [uni[i] for i in range(len(vocabulary))]
    for name, n in [("bi", 2), ("tri", 3), ("four", 4)]:
        c = Counter()
        for seq in seqs:
            for i in range(0 if n > 2 else 1, len(seq) - n + 1):
                part = tuple(seq[i : i + n])
                if min(part) >= 0:
                    c[part] += 1
        combined = {tuple(row[:-1]): row[-1] for row in base[name]}
        for key, value in c.items():
            if value >= (1 if n == 2 else 2):
                combined[key] = combined.get(key, 0) + value * args.weight
        model[name] = [[*key, v] for key, v in sorted(combined.items())]
    args.out.write_bytes(
        gzip.compress(json.dumps(model, separators=(",", ":")).encode(), mtime=0)
    )
    print(
        "meetings",
        len(meetings),
        "turns",
        len(rows),
        "words",
        len(vocabulary),
        "size",
        args.out.stat().st_size,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Original AMI 1.6.2 manual annotation ZIP"
    )
    parser.add_argument("--meetings", nargs="+", default=RELEASE_MEETINGS)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "models/english_spoken_words.json.gz"
    )
    parser.add_argument(
        "--base", type=Path, default=ROOT / "models/english_statement_words.json.gz"
    )
    parser.add_argument("--blocked", type=Path, nargs="*", default=[])
    parser.add_argument("--weight", type=int, default=12)
    train(parser.parse_args())
