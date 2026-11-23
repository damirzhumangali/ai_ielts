"""Adapt Sam's word n-gram counts to the training conversations in EdAcc."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "experiments/english-spontaneous/grammar.gz",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=ROOT / "data/english_edacc_conversations.jsonl.gz",
    )
    parser.add_argument("--weight", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.baseline, "rt") as src:
        grammar = json.load(src)
    sentences = []
    with gzip.open(args.corpus, "rt") as src:
        for line in src:
            row = json.loads(line)
            if row["split"] == "train":
                sentences.append(re.findall("[a-z]+(?:'[a-z]+)*", row["text"].lower()))
    counts = Counter(word for sent in sentences for word in sent)
    ids = {w: i for i, w in enumerate(grammar["words"])}
    extra = sorted(w for w, n in counts.items() if n >= 2 and w not in ids)
    for w in extra:
        ids[w] = len(grammar["words"])
        grammar["words"].append(w)
        grammar["uni"].append(0)
    inputs = [[0, 0] + [ids.get(w, -1) for w in words] + [0] for words in sentences]
    for ws in inputs:
        for token in ws[2:]:
            if token >= 0:
                grammar["uni"][token] += args.weight
    for order, key in ((2, "bi"), (3, "tri"), (4, "four")):
        delta = Counter()
        for ws in inputs:
            for end in range(max(3, order), len(ws) + 1):
                seq = tuple(ws[end - order : end])
                if -1 not in seq:
                    delta[seq] += args.weight
        for row in grammar[key]:
            row[-1] += delta.pop(tuple(row[:-1]), 0)
        grammar[key].extend([*seq, count] for seq, count in sorted(delta.items()))
    with gzip.open(args.output, "wt", compresslevel=4) as out:
        json.dump(grammar, out, separators=(",", ":"))
    print(
        "Train utterances:",
        len(sentences),
        "dictionary additions:",
        len(extra),
        flush=True,
    )


if __name__ == "__main__":
    main()
