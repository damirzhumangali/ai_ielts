"""Select a reproducible mix of short spoken turns and longer read speech for acoustic training."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ru_letters


QUESTION = re.compile(
    r"^(?:(?:ну|а|так|слушай|скажи) )?(?:кто|сколько|где|откуда|куда|зачем|почему|какая|какой|"
    r"какое|какие|можешь|можете|что (?:у|ты|вы)|как (?:ты|вы|можно|мне|нам|это))\b"
)
FIELDS = ("path", "text", "speaker", "split", "seconds")


def select(manifest, output, blocked, *, conversational=False, infer_questions=False, limit=None,
           short_words=10, long_stride=4):
    output.mkdir(exist_ok=True, parents=True)
    with manifest.open(encoding="utf8", newline="") as src, (output / "manifest.tsv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        for i, row in enumerate(csv.DictReader(src, delimiter="\t")):
            if limit is not None and i >= limit:
                break
            text = ru_letters.normalize_text(row["text"])
            if row["split"] not in ("train", "dev") or hashlib.sha256(text.encode()).hexdigest() in blocked:
                continue
            path = (manifest.parent / row["path"]).resolve()
            long_reading = row["split"] == "train" and len(text.split()) > short_words and "?" not in row["text"]
            sample = int.from_bytes(hashlib.sha256(path.name.encode()).digest()[:4], "big")
            if long_reading and not conversational and sample % long_stride:
                continue
            # RuDevices does not mark question punctuation. These cues are used only
            # for training batch sampling. Punctuation is outside the CTC alphabet.
            label = row["text"]
            if infer_questions and "?" not in label and QUESTION.match(text):
                label += "?"
            writer.writerow(dict(path=str(path), text=label, speaker=row.get("speaker", ""),
                                 split=row["split"], seconds=row.get("seconds", "")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--conversational", action="store_true")
    parser.add_argument("--infer-questions", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--short-words", type=int, default=10)
    parser.add_argument("--long-stride", type=int, default=4)
    parser.add_argument("--exclude-sha256", type=Path, action="append", default=[])
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 0) or min(args.short_words, args.long_stride) <= 0:
        parser.error("Clip limit must be nonnegative and sampling parameters must be positive")
    blocked = {digest for path in args.exclude_sha256 for digest in path.read_text().split()}
    select(args.manifest, args.output, blocked, conversational=args.conversational,
           infer_questions=args.infer_questions, limit=args.limit, short_words=args.short_words,
           long_stride=args.long_stride)
