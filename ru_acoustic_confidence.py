"""Acoustic verification of a proposed spelling on three independently trained Russian encoders."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_ctc
import ru_letter_beam as beam
import ru_letters
import ru_word_acoustic as acoustic


MODEL = Path(__file__).resolve().parent / "models" / "ru_acoustic_confidence.npz"
_REDUCED = str.maketrans({"о": "а", "я": "а", "и": "е", "ы": "е", "э": "е", "ю": "у",
                           "ь": "", "ъ": "", "й": "", "г": "к", "б": "п", "д": "т",
                           "з": "с", "ж": "ш", "в": "ф", " ": ""})


def _edit(hyp, ref):
    target = ref.translate(_REDUCED)
    return ru_ctc.edit_distance(hyp.translate(_REDUCED), target) / max(1, len(target))


def _view(scores, text):
    aligned = beam.aligned_states(scores, text)
    if aligned is None:
        return None
    letters, chain, nodes = aligned
    best = scores.max(axis=1)
    path = scores[np.arange(len(scores)), chain[nodes]]
    loss = best - path
    edges = [0, *(int(np.median(np.flatnonzero(nodes == 2 * pos + 1)))
                  for pos in np.flatnonzero(letters == beam.SYMBOLS[" "])), len(nodes)]
    edits, costs = [], []
    for word, start, end in zip(text.split(), edges, edges[1:]):
        edits.append(_edit(ru_letters.greedy(scores[start:end]), word))
        costs.append(float(loss[start:end].sum()) / len(word))
    long = [i for i, word in enumerate(text.split()) if len(word) >= 3] or list(range(len(edits)))
    width = min(15, len(loss))
    window = np.convolve(loss, np.ones(width) / width, mode="valid")
    # The weakest plausible word matters even in a long utterance with many easy words.
    return [loss.sum() / len(letters), _edit(ru_letters.greedy(scores), text),
            max(edits[i] for i in long), max(costs[i] for i in long), np.mean(edits), np.mean(costs),
            max(costs), costs[-1], edits[-1], window.max(), np.quantile(window, .75),
            -np.mean(best), len(letters) / len(nodes)]


def vector(letter_scores, phone_scores, text):
    text = ru_letters.normalize_text(text)
    if not text or len(letter_scores) != 3:
        return None
    views = [_view(scores, text) for scores in letter_scores]
    if any(view is None for view in views):
        return None
    phone_ids = [label for w in text.split() for label in acoustic.phones(w)]
    if not phone_ids:
        return None
    phone_features = []
    for scores in phone_scores:
        tokens = scores.argmax(axis=1)
        free = tokens[(tokens != 0) & np.r_[True, tokens[1:] != tokens[:-1]]].tolist()
        cost = beam._path_costs(scores, [phone_ids], sum_paths=True)[0]
        phone_features.append((ru_ctc.edit_distance(free, phone_ids) / len(phone_ids), cost / len(phone_ids)))
    values = np.r_[np.sort(views, axis=0).ravel(), np.sort(phone_features, axis=0).ravel()]
    return np.clip(values, -5., 12.) if np.isfinite(values).all() else None


@lru_cache(maxsize=1)
def _weights():
    with np.load(MODEL, allow_pickle=False) as model:
        return {key: model[key] for key in model.files}


def _logit(features, model, head=""):
    z = np.clip((features - model[head + "mean"]) / model[head + "std"], -6., 6.)
    return float(z @ model[head + "weight"] + model[head + "intercept"])


def supported(features, phone_margins=None):
    if features is None:
        return False
    model = _weights()
    score = _logit(features, model)
    if score >= model["three_threshold"]:
        return True
    if not phone_margins or (phone_margins["polarity"] <= .5 or phone_margins["word"] <= -2.
                             or phone_margins["short insertion"] <= -.5):
        return False
    gaps = [phone_margins[k] for k in ("word", "short insertion", "polarity")]
    verified = np.r_[score, np.tanh(np.array(gaps) / 7.)]
    return _logit(verified, model, "four_") >= model["four_threshold"]
