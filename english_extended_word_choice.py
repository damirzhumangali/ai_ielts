"""Choose between words proposed by the acoustic readers at their aligned audio frames."""

from collections import Counter
import numpy as np

import english_extended_consensus as consensus
import english_spelling as spelling
import english_phone_ctc as phonetic
import segments
import policy


def candidate_features(anchor, sources, frames, tok, units):
    words = anchor.split()
    if not words or len(words) < 4:
        return
    bounds = segments.align(frames[1], anchor, "bpe", tok)
    if len(bounds) != len(words):
        return
    aligned = [consensus.align(words, source.split())[0] for source in sources]
    for j, (begin, end, original) in enumerate(bounds):
        votes = [row[j] for row in aligned]
        candidates = [w for w, _ in Counter([original, *votes]).most_common()
                      if w and all(ch in spelling.SYMBOLS for ch in w)][:9]
        if len(candidates) < 2:
            continue
        codes = [
            [[spelling.SYMBOLS[ch] for ch in w] for w in candidates],
            [tok.encode_word(w) for w in candidates],
            [phonetic.pronunciation_ids(w) for w in candidates],
        ]
        if units is not None:
            codes.append([units.encode_word(w) for w in candidates])
        local = []
        for f, labels in zip(frames, codes):
            # CTC spikes can precede or follow the BPE word boundary. Retain
            # both a hard boundary and a two-frame margin in the features.
            for lo, hi in [(begin, end), (max(0, begin - 2), min(len(f), end + 2))]:
                vals = spelling.ctc_costs(f[lo:hi], labels)
                vals = np.nan_to_num(vals, nan=7., posinf=7.).clip(0., 7.)
                for k, labels_for_word in enumerate(labels):
                    if not labels_for_word:
                        vals[k] = 7.
                local.append(np.clip(np.min(vals) - vals, -4., 0.))
        probs = np.stack(local, axis=1)
        rows = []
        for i, word in enumerate(candidates):
            hard = np.array([w == word for w in votes])
            soft = np.array([consensus._similarity(w, word) for w in votes])
            info = float(word not in policy.FUNCTION and word not in policy.FILLER)
            rows.append([
                *probs[i], *hard, *soft, float(word == original),
                np.log1p(hard.sum()), np.log1p(len(word)), info,
                np.log1p(end - begin) * info, info * probs[i].mean(),
                hard[:4].sum(), hard[4:8].sum(), hard[8:].sum()
            ])
        yield j, candidates, np.asarray(rows, dtype=np.float32)


def choices(anchor, sources, frames, tok, units, weights, margin=0.0):
    words = anchor.split()
    for j, candidates, matrix in candidate_features(anchor, sources, frames, tok, units):
        score = matrix @ weights
        best = int(score.argmax())
        if score[best] - score[candidates.index(words[j])] >= margin:
            words[j] = candidates[best]
    return " ".join(words)
