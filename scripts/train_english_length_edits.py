"""Fit Sam's insert/delete verifier on the packaged, speaker-separated calibration audio."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments" / "english-spontaneous"
sys.path[:0] = [str(ROOT), str(ARCHIVE)]

import english_extended_length_edits as edits
from english_extended_units import checkpoint_network, checkpoint_state
from english_extended_word_choice import choices
from net import BPE
from train_english_detail_selection import distance, material
from train_extended_acoustic import observations


MODES = ("insert", "remove")


def error(reference, hypothesis):
    return (distance(reference.split(), hypothesis.split()) +
            .5 * distance(material(reference), material(hypothesis)))


@torch.inference_mode()
def examples(manifest, checkpoint):
    tokenizer = BPE(merges=json.loads((ARCHIVE / "tokenizer.json").read_text())["merges"])
    with np.load(checkpoint, allow_pickle=False) as saved:
        network = checkpoint_network(saved, tokenizer).eval()
        network.load_state_dict(checkpoint_state(network, saved))
        mean, scale = saved["obs_mean"], saved["obs_scale"]
        word_weights, margin = saved["word_choice"], float(saved["choice_margin"])
    with gzip.open(manifest, "rt", encoding="utf8") as source:
        for row in map(json.loads, source):
            row["path"] = str(ROOT / row["path"])
            observed = observations(row).astype("f")
            acoustic = torch.from_numpy((observed - mean) / scale)[None]
            chars, bpe, phones, _, hidden = network(acoustic, torch.tensor([len(observed)]))
            frames = [head[0].log_softmax(-1).numpy()
                      for head in (chars, bpe, phones, network.unit_head(hidden))]
            top = row["alternatives"][:5]
            top.extend([top[0]] * (5 - len(top)))
            anchor = choices(row["reviewed_pred"], [*row["opts"], *row["greedy"], *top],
                             frames, tokenizer, network.units, word_weights, margin)
            options = edits.candidates(anchor, row["opts"], row["greedy"], row["alternatives"],
                                       frames, tokenizer, network.units)
            baseline = error(row["ref"], anchor)
            training = []
            for index, mode, word, features in options:
                updated = " ".join(edits.edited(anchor.split(), index, mode, word))
                training.append((mode, features, baseline - error(row["ref"], updated)))
            fold = int(hashlib.sha256(row["speaker"].encode()).hexdigest()[:8], 16) % 4
            yield fold, anchor, row["ref"], options, training


def fit(rows):
    weights = {}
    for mode in MODES:
        samples = [(features, target) for *_, training in rows
                   for operation, features, target in training if operation == mode]
        if not samples:
            continue
        features, targets = map(np.asarray, zip(*samples))
        ridge = 3. * np.eye(features.shape[1])
        ridge[0, 0] = .01
        weights[mode] = np.linalg.solve(features.T @ features + ridge, features.T @ targets)
    return weights


def calibrate(rows):
    # Each threshold is chosen on predictions from models that excluded the speaker.
    held = []
    for fold in range(4):
        weights = fit([row for row in rows if row[0] != fold])
        held.extend((row, weights) for row in rows if row[0] == fold)
    thresholds = {}
    for mode in MODES:
        scores = []
        for threshold in np.linspace(0., .6, 13):
            gain = wins = losses = 0
            for (_, anchor, ref, options, _), weights in held:
                if mode not in weights:
                    continue
                draft = edits.apply(anchor, options, {mode: weights[mode]}, {mode: threshold})
                if draft != anchor:
                    delta = error(ref, anchor) - error(ref, draft)
                    gain += delta
                    wins += delta > 0
                    losses += delta < 0
            scores.append((gain, threshold, wins, losses))
        gain, threshold, wins, losses = max(scores)
        if gain > 0 and wins > losses:
            thresholds[mode] = threshold
    return thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/english_extended_word_calibration.jsonl.gz")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/english_extended_acoustic.npz")
    parser.add_argument("--output", type=Path, default=edits.MODEL)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = list(examples(args.manifest, args.checkpoint))
    thresholds, weights = calibrate(rows), fit(rows)
    np.savez_compressed(args.output, modes=np.array(list(thresholds)),
                        **{mode: weights[mode] for mode in thresholds},
                        **{"threshold_" + mode: value for mode, value in thresholds.items()})
    print(f"Fitted {len(rows)} recordings. Calibrated thresholds {thresholds}.")


if __name__ == "__main__":
    main()
