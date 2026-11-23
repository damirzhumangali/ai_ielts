"""Compare direct-send decisions on identified real recordings with and without the rate check."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ru_dialogue_search as dialogue
import ru_letters
import ru_open_decoder
import ru_second_reading
import ru_subwords
import ru_word_acoustic
import starter


@lru_cache(maxsize=1)
def weights(path):
    return ru_letters.load(path), ru_subwords.load(path)


def evaluate(item):
    group, path, reference, acoustic, secondary = item
    if path.suffix == ".wav":
        audio = starter.read_wav(path.read_bytes(), max_seconds=30)
        observed = ru_word_acoustic.analysis(audio)[1][::2]
    else:
        observed = np.load(path).astype("f")
    letters, phones = ru_letters.both_scores(observed, ru_open_decoder.acoustic_model())
    primary = weights(acoustic)
    evidence = dialogue.search(observed, letters, phones, acoustic=primary)
    old = dialogue.decide(replace(evidence, rate_supported=False), "") if evidence else None
    new = dialogue.decide(evidence, "")
    guarded = (ru_second_reading.refine(evidence, "", observed, letters, phones, secondary=secondary, primary=primary)
               if secondary else new)
    exact = bool(evidence and evidence.match.text == reference)
    return (group, exact, bool(old and old["firstPass"]), bool(new and new["firstPass"]),
            bool(guarded and guarded["firstPass"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path, help="Source TSV files with path and text")
    parser.add_argument("--selection", type=Path, default=ROOT / "data" / "ru_rate_development.tsv")
    parser.add_argument("--acoustic", type=Path, default=ROOT / "models" / "ru_letters_dialogue.npz")
    parser.add_argument("--secondary", type=Path, help="Also test the guarded second acoustic encoder")
    parser.add_argument("--exclude-hashes", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.secondary and not args.secondary.is_file():
        parser.error("Could not find the requested second acoustic encoder")
    with args.selection.open() as source:
        selection = {row["recording_id"]: row for row in csv.DictReader(source, delimiter="\t")}
    blocked = set(args.exclude_hashes.read_text().split()) if args.exclude_hashes else set()
    recordings = {}
    for manifest in args.manifests:
        with manifest.open() as source:
            for row in csv.DictReader(source, delimiter="\t"):
                path = manifest.parent / row["path"]
                key = path.stem
                if key not in selection:
                    continue
                reference = ru_letters.normalize_text(row["text"])
                digest = hashlib.sha256(reference.encode()).hexdigest()
                if digest != selection[key]["normalized_sha256"] or digest in blocked:
                    raise ValueError(f"Reference mismatch or excluded recording: {key}")
                recordings[key] = selection[key]["group"], path, reference, args.acoustic, args.secondary
    missing = selection.keys() - recordings.keys()
    if missing:
        raise ValueError(f"Source manifests missing {len(missing)} selected recordings")
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, exact, old, new, guarded in pool.map(evaluate, recordings.values()):
            for name in (group, "all"):
                counter = totals[name]
                counter["recordings"] += 1
                metric = "exact" if exact else "wrong"
                counter["before_" + metric] += old
                counter["with_rates_" + metric] += new
                if args.secondary:
                    counter["with_secondary_" + metric] += guarded
    print(json.dumps(totals, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
