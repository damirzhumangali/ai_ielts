"""Compare localized English fact alternatives using Sam's acoustic classifier."""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_detail_acoustic as detail
from scripts.train_extended_acoustic import observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=ROOT / "data/english_detail_fact_contrasts.jsonl.gz",
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with gzip.open(args.cases, "rt") as f:
        cases = list(map(json.loads, f))
    keys = {case["key"] for case in cases}
    if len(cases) != len(keys):
        raise ValueError("One real recording is allowed per contrast case")
    sources = {}
    for manifest, corpus in (
        ("english_edacc_conversations", "edacc-conversations"),
        ("english_regional_interviews", "regional-interviews"),
    ):
        with gzip.open(ROOT / "data" / (manifest + ".jsonl.gz"), "rt") as f:
            for row in map(json.loads, f):
                if row["split"] == "dev" and row["key"] in keys:
                    row["path"] = str(ROOT / "corpus" / corpus / Path(row["path"]).name)
                    sources[row["key"]] = row
    if set(sources) != keys:
        raise ValueError("Held acoustic features missing")
    _, tokenizer, _, _ = detail.encoder()
    vocab, ids, _ = detail.word_head()
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    for start in range(0, len(cases), 6):
        batch = cases[start : start + 6]
        encoded = detail.encode_batch([observations(sources[c["key"]]) for c in batch])
        for case, (logits, frames) in zip(batch, encoded):
            words = sources[case["key"]]["text"].split()
            position = case["position"]
            actual, changed = words[position], case["foil"]
            if actual != case["heard"]:
                raise ValueError("Transcript and annotation disagree")
            substituted = words.copy()
            substituted[position] = changed
            aligned = [
                detail.align(logits, candidate, tokenizer)
                for candidate in (words, substituted)
            ]
            if not all(aligned):
                raise ValueError("Unable to align both sides of a fact pair")
            bounds = [one[position] for one in aligned]
            # Average over both possible word boundaries. Each alternative sees exactly
            # the same two pieces of the actual recording in the final comparison.
            scores = detail.word_probabilities(detail.vectors(frames, bounds)).mean(
                axis=0
            )
            stats = [
                1,
                int(scores[ids[actual]] > scores[ids[changed]]),
                int(vocab[int(scores.argmax())] == actual),
            ]
            counts[case["type"]] += stats
            counts["total"] += stats
    print(
        json.dumps(
            {
                group: {
                    "trials": int(v[0]),
                    "correct_of_two": int(v[1]),
                    "correct_of_vocabulary": int(v[2]),
                }
                for group, v in sorted(counts.items())
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
