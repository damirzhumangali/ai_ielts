"""Measure labeled Russian recordings to refit the local per-word verifier."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ru_dialogue_search as dialogue
import ru_letter_beam as beam
import ru_letters
import ru_open_decoder as decoder
import ru_subwords
import ru_word_acoustic as acoustic
import ru_word_confidence as confidence
import starter


def measured_features(path):
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False).astype("f")
    samples = starter.read_wav(path.read_bytes(), max_seconds=30)
    _, features = acoustic.analysis(samples)
    return None if features is None else features[::2]


def fingerprint(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def evidence(features, reference, group):
    primary, phones = ru_letters.both_scores(features, decoder.acoustic_model())
    other = ru_letters.log_probabilities(features, beam._weights())
    lm = decoder.lexicon()
    views = decoder.acoustic_views(primary, other, lm, phones)
    texts = list(dict.fromkeys(t for view in views for t, _ in view))
    matched = decoder.compare(primary, other, None, texts, lm, phones)
    if matched is None:
        return
    leaders = tuple(view[0][0] if view else "" for view in views)
    targets = list(dict.fromkeys(t for t in (matched.text, *leaders) if t))[:2]
    for i, text in enumerate(targets):
        values = confidence.features(primary, other, phones, text, views, lm)
        if values is not None:
            yield {"x": values, "y": confidence.matching_words(text.split(), reference.split()),
                   "utterance": confidence.utterance_evidence(np.ones(len(values)), matched, leaders)[6:],
                   "top": i == 0, "exact": text == reference, "text": text,
                   "fold": int(fingerprint(reference)[:8], 16) % 6, "group": group}


def polarity(features, reference, weights, vocab):
    words = reference.split()
    negative = words.count("не") == 1
    if words.count("не") > 1 or len(words) < 3:
        return None
    primary, phones, units = ru_subwords.scores(features, weights)
    old, old_phones = ru_letters.both_scores(features, decoder.acoustic_model())
    other = ru_letters.log_probabilities(features, beam._weights())
    frames = (primary, other, phones, old, old_phones, units)
    if negative:
        positive = " ".join(w for w in words if w != "не")
        costs = dialogue._acoustic_costs(*frames, vocab, [positive, reference])
        delta = np.array([.29, .18, .18, .12, .08, .15]) @ (costs[:, 1] - costs[:, 0])
    else:
        if any(w not in dialogue.extended_lexicon().indices for w in words):
            return None
        delta = dialogue._polarity_margin(reference, frames, vocab, decoder.lexicon(), dialogue.extended_lexicon())
    return negative, min(float(delta), 100.)


def collect(manifest, protected_path, weights_path, output):
    protected = set(protected_path.read_text().splitlines()) if protected_path else set()
    excluded, rows, polar = 0, [], []
    groups = {}
    polarity_weights = ru_letters.load(weights_path)
    vocab = ru_subwords.load(weights_path)
    with manifest.open(encoding="utf8") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            ref = ru_letters.normalize_text(row["text"])
            if fingerprint(ref) in protected:
                excluded += 1
                continue
            x = measured_features(manifest.parent / row["path"])
            if x is None or not ref:
                continue
            g = groups.setdefault(row["group"], len(groups))
            if row.get("kind", "confidence") == "polarity":
                metric = polarity(x, ref, polarity_weights, vocab)
                if metric is not None:
                    polar.append((g, *metric))
            else:
                for item in evidence(x, ref, g):
                    if fingerprint(item["text"]) in protected:
                        excluded += 1
                    else:
                        rows.append(item)
    if not rows or not any(neg for _, neg, _ in polar):
        raise ValueError("Supply both word-confidence rows and polarity rows containing actual negation.")
    np.savez_compressed(output,
                        x=np.concatenate([r["x"] for r in rows]),
                        y=np.concatenate([r["y"] for r in rows]),
                        offsets=np.r_[0, np.cumsum([len(r["y"]) for r in rows])],
                        utterance=np.stack([r["utterance"] for r in rows]),
                        groups=[r["group"] for r in rows], group_names=list(groups),
                        top=[r["top"] for r in rows], exact=[r["exact"] for r in rows],
                        folds=[r["fold"] for r in rows], polarity_group=[g for g, _, _ in polar],
                        negative=[neg for _, neg, _ in polar], polarity_delta=[d for _, _, d in polar],
                        excluded_count=excluded,
                        audited_exclusion=hashlib.sha256(protected_path.read_bytes()).hexdigest() if protected_path else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="TSV with path, text, group and kind (confidence or polarity)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-hashes", type=Path)
    parser.add_argument("--polarity-weights", type=Path, default=ROOT / "models/ru_letters_dialogue.npz")
    args = parser.parse_args()
    collect(args.manifest, args.exclude_hashes, args.polarity_weights, args.output)
