"""Distinguish Russian and English from the tutor's own acoustic phone distributions."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_letters
import ru_open_decoder
import ru_word_acoustic
import starter


MODEL = Path(__file__).resolve().parent / 'models' / 'coach_language_id.npz'
DEVELOPED_MODEL = MODEL.with_name('coach_developed_language_id.npz')
DEVELOPED_MIN_FRAMES = 180


def observations(samples):
    sound = starter.prepare_mic(samples)
    if sound is None or len(sound) < 9600:
        return None
    # Use up to four seconds from the beginning and middle of a long turn.
    if len(sound) > 128000:
        middle = len(sound) // 2
        sound = np.concatenate((sound[:64000], sound[middle:middle + 64000]))
    return ru_word_acoustic.observations(sound)[0][::2]


def features(observed):
    letters, phones = ru_letters.both_scores(observed, ru_open_decoder.acoustic_model())
    english = observed[:, 29:] ** 2
    active = observed[:, 28] > -3.5
    if active.sum() < 10:
        active = np.ones(len(observed), dtype=bool)
    parts = []
    for posterior in (english, np.exp(letters), np.exp(phones)):
        frames = posterior[active]
        parts.extend((np.sqrt(frames.mean(0)), np.sqrt(np.mean(frames ** 2, axis=0)),
                      np.mean(np.minimum(frames[1:], frames[:-1]), axis=0)))
    return np.concatenate(parts)


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as saved:
        return dict(saved)


def probability(samples):
    observed = observations(samples)
    if observed is None:
        return None
    model = _model()
    z = (features(observed) - model['center']) / model['scale']
    return float(1 / (1 + np.exp(-np.clip(z @ model['weight'] + model['intercept'], -40, 40))))


@lru_cache(maxsize=1)
def _developed_model():
    with np.load(DEVELOPED_MODEL, allow_pickle=False) as saved:
        return dict(saved)


def _quantized_features(observed, low, step):
    # Use the same precision for stored English examples, Russian examples and the microphone.
    packed = np.clip(np.rint((observed - low) / step), 0, 255)
    return features(packed.astype("float32") * step + low)


def _developed_logit(prior, summary, model):
    residual = (summary - model["center"]) / model["scale"] @ model["weight"]
    adjusted = prior + residual + model["intercept"]
    # A switch from Russian to English must clear a margin calibrated on
    # independent development recordings from the training sources.
    if prior >= 0:
        return min(prior, adjusted - model["switch_below"])
    return max(prior, adjusted - model["switch_above"])


def developed_probability(samples):
    """Russian probability for an IELTS response. Short turns keep their original detector."""
    observed = observations(samples)
    if observed is None:
        return None
    base = _model()
    raw = features(observed)
    prior = (raw - base["center"]) / base["scale"] @ base["weight"] + base["intercept"]
    if len(observed) >= DEVELOPED_MIN_FRAMES and DEVELOPED_MODEL.is_file():
        model = _developed_model()
        summary = _quantized_features(observed, model["low"], model["step"])
        prior = _developed_logit(prior, summary, model)
    return float(1 / (1 + np.exp(-np.clip(prior, -40, 40))))


def language(samples):
    p = probability(samples)
    if p is None:
        return None
    if p >= .95:
        return 'ru'
    if p <= .05:
        return 'en'
    return None
