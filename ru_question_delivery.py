"""Recover a question ending from word order and pitch in a spoken Russian turn."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_letters
import starter


MODEL = Path(__file__).resolve().parent / "models" / "ru_question_delivery.npz"


@lru_cache(maxsize=1)
def model():
    with np.load(MODEL, allow_pickle=False) as archive:
        weights = {key: archive[key].astype("f") for key in archive
                   if key not in {"words", "suffixes"}}
        weights["ids"] = {w: i for i, w in enumerate(archive["words"].tolist())}
        weights["endings"] = {w: i + 1 for i, w in enumerate(archive["suffixes"].tolist())}
    return weights


def lexical_logit(words, weights):
    # The training corpus has a boundary and an unknown word as separate symbols.
    size = len(weights["ids"])
    edges = (words + [""] * 4)[:4] + ([""] * 4 + words)[-4:]
    ids = [weights["ids"].get(word, size + int(bool(word))) for word in edges]
    endings = [weights["endings"].get(word[-3:], 0) for word in edges]
    embeddings = np.column_stack((weights["word.weight"][ids], weights["ending.weight"][endings]))
    length = len(words)
    features = np.r_[embeddings.ravel(), min(length, 20) / 20, length <= 3, length >= 7].astype("f")
    hidden = np.tanh(weights["audio_text.weight"] @ features + weights["audio_text.bias"])
    return float(weights["classify.weight"][0] @ hidden + weights["classify.bias"][0])


def voiced_track(raw):
    samples = starter.prepare_mic(raw)
    if samples is None or len(samples) < 1000:
        return None
    samples = np.convolve(samples, np.hanning(9) / 4, mode="same")[::2]
    frames = np.lib.stride_tricks.sliding_window_view(samples, 320)[::80].copy()
    frames -= frames.mean(1, keepdims=True)
    energy = (frames * frames).sum(1)
    spectrum = np.fft.rfft(frames, 1024)
    covariance = np.fft.irfft(spectrum * spectrum.conj(), 1024).real
    cumulative = np.pad(np.cumsum(frames * frames, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(19, 112)
    overlap = np.sqrt(cumulative[:, 320 - lags] * (cumulative[:, -1:] - cumulative[:, lags]))
    correlation = covariance[:, lags] / np.maximum(overlap, 1.e-8)
    # Prefer the first strong local peak to reduce octave errors on bright vowels.
    peaks = ((correlation[:, 1:-1] > correlation[:, :-2]) &
             (correlation[:, 1:-1] >= correlation[:, 2:]) &
             (correlation[:, 1:-1] >= .92 * correlation.max(1, keepdims=True)))
    best = np.where(peaks.any(1), peaks.argmax(1) + 1, correlation.argmax(1))
    period = correlation[np.arange(len(best)), best]
    voiced = np.flatnonzero((period > .65) & (energy > max(1.e-8, .014 * np.percentile(energy, 85))))
    if len(voiced) < 6:
        return None
    timeline = np.arange(voiced[0], voiced[-1] + 1)
    pitch = np.interp(timeline, voiced, np.log2(8000. / lags[best[voiced]]))
    pitch = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(pitch, (2, 2), mode="edge"), 5), axis=1)
    pitch = 12 * (pitch - np.median(pitch))
    loudness = np.log(np.maximum(energy[timeline], 1.e-8))
    return pitch, loudness, voiced - voiced[0]


def pitch_contour(raw):
    track = voiced_track(raw)
    if track is None:
        return None
    pitch, loudness, voiced = track
    features = []
    for curve in (pitch, pitch[-70:], (loudness - np.median(loudness))[-70:]):
        for band in np.array_split(curve, 8):
            features.extend((band.mean(), band.max()) if len(band) else (0., 0.))
    for region in (pitch[-20:], pitch[-40:], pitch[-70:], pitch):
        top = region.argmax()
        features.extend((region[-1] - region[0], region[-1] - region[top], (top + .5) / len(region),
                         np.ptp(region), np.percentile(region, 85)))
    return np.asarray([*features, len(pitch) / 100, len(voiced) / len(pitch)], dtype="f")


def restore(result, samples):
    text = result.get("text", "")
    if not text.endswith("."):
        return result
    words = ru_letters.normalize_text(text).split()
    if not 2 <= len(words) <= 24:
        return result
    weights = model()
    lexical = lexical_logit(words, weights)
    if lexical <= .85:
        return result
    contour = pitch_contour(samples)
    if contour is None:
        return result
    normalized = np.clip((contour - weights["pitch_center"]) / weights["pitch_scale"], -5., 5.)
    acoustic = float(normalized @ weights["pitch_weights"][:-1] + weights["pitch_weights"][-1])
    if acoustic <= -.7 or lexical + .65 * acoustic < 1.7:
        return result
    return {**result, "text": text[:-1] + "?"}
