"""Fit a bounded, phrase-independent timbre transform to paired local recordings.

The starter supplies each sentence's waveform. A few per-speaker parameters shift
its pitch and pace and correct its broad spectral envelope. Fitting writes no files.
"""
from __future__ import annotations

from hashlib import sha256
import io
from itertools import combinations
from pathlib import Path
import re
import wave

import numpy as np

import starter
import starter_tts
import voice

RATE = 16000
BANDS = np.array([90, 150, 230, 330, 450, 600, 790, 1010, 1300, 1650,
                  2080, 2630, 3320, 4170, 5200, 6450, 7900], dtype=float)
PITCH_LIMITS = (.70, 1.38)
DURATION_LIMITS = (.80, 1.30)


class InsufficientProfileData(ValueError):
    """The available recordings cannot support a stable speaker profile."""


def _diverse(labels):
    phrases = []
    for label in labels:
        words = re.findall(r"[a-z]+", label.lower())
        phrases.append(set(words))
    for group in combinations(phrases, 3):
        if any(not p for p in group) or len(set.union(*group)) < 6:
            continue
        if all(len(a & b) / min(len(a), len(b)) < .8 for a, b in combinations(group, 2)):
            return True
    return False


def _pitch_hz(x):
    """Median fundamental frequency of frames with a clear periodic excitation."""
    width = 768
    if len(x) < width:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::160].astype(float)
    frames -= frames.mean(axis=1, keepdims=True)
    energy = np.mean(frames ** 2, axis=1)
    frames = frames[energy > max(1.e-8, np.percentile(energy, 90) * .045)]
    if not len(frames):
        return None
    lags = np.arange(35, 248)  # roughly 65–455 Hz
    power = np.abs(np.fft.rfft(frames, n=2 * width)) ** 2
    corr = np.fft.irfft(power, n=2 * width)[:, lags]
    squares = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
    norm = np.sqrt(squares[:, width - lags] * (squares[:, -1:] - squares[:, lags]))
    corr /= np.maximum(norm, 1.e-12)
    center = corr[:, 1:-1]
    peaks = ((center >= corr[:, :-2]) & (center > corr[:, 2:])
             & (center >= np.maximum(.70, .93 * corr.max(axis=1, keepdims=True))))
    reliable = peaks.any(axis=1)
    if reliable.sum() < 6:
        return None
    periods = lags[1:-1][peaks[reliable].argmax(axis=1)]
    return float(np.median(RATE / periods))


def _color(x):
    """Level-independent, coarse log spectral envelope of active speech frames."""
    width = 512
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (width//2, width//2)), width)[::160]
    power = np.abs(np.fft.rfft(frames * np.hanning(width)))**2
    intensity = power.sum(axis=1)
    power = power[intensity > max(1.e-8, np.percentile(intensity, 90) * .012)]
    if not len(power):
        raise ValueError("В записи слишком мало слышимой речи.")
    hz = np.fft.rfftfreq(width, 1 / RATE)
    edges = np.r_[0., BANDS, 8050.]
    bank = np.maximum(0., np.minimum((hz[:, None] - edges[:-2]) / np.diff(edges)[:-1],
                                     (edges[2:] - hz[:, None]) / np.diff(edges)[1:]))
    bank /= np.maximum(bank.sum(axis=0), 1.e-8)
    values = power @ bank
    # Rebase every frame to ignore microphone distance and silence level.
    db = 10 * np.log10(np.maximum(values / np.maximum(values.max(axis=1, keepdims=True), 1e-12), 1.e-5))
    color = np.mean(db, axis=0)
    return color - np.mean(color[3:12])


def _pitch_resample(x, ratio):
    if abs(ratio - 1.) < .002:
        return x
    if ratio > 1.01:
        # Anti-alias before shifting the upper frequencies above Nyquist.
        n = np.arange(-24, 25)
        kernel = np.sinc(.95 / ratio * n) * np.hanning(len(n))
        x = np.convolve(x, kernel / kernel.sum(), mode="same")
    pos = np.arange(max(1, round(len(x) / ratio))) * ratio
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


def _stretch(x, length):
    """WSOLA. Match each splice locally while retaining the global target pace."""
    if length == len(x):
        return x
    frame, hop, search = 640, 320, 130
    if min(length, len(x)) < frame:
        return np.interp(np.linspace(0, len(x)-1, length), np.arange(len(x)), x)
    padded = np.pad(x, (0, frame + search + 1))
    out = np.zeros(length + frame, dtype=np.float32)
    out[:frame] = padded[:frame]
    mix = .5 - .5 * np.cos(np.linspace(0, np.pi, hop))
    for t in range(hop, length, hop):
        ideal = round(t * len(x) / length)
        lo, hi = max(0, ideal - search), min(len(x), ideal + search)
        old = out[t:t+hop]
        samples = padded[lo:hi + hop]
        # Normalized cross-correlation avoids preferring the louder candidate.
        dots = np.correlate(samples, old, mode="valid")
        acc = np.r_[0., np.cumsum(samples.astype(float)**2)]
        denom = np.sqrt((acc[hop:] - acc[:-hop]) * np.dot(old, old))
        score = dots / np.maximum(denom, 1.e-8)
        score -= .06 * ((np.arange(lo, hi+1) - ideal) / search)**2
        offset = lo + int(np.argmax(score))
        segment = padded[offset:offset+frame]
        out[t:t+hop] = old*(1-mix) + segment[:hop]*mix
        out[t+hop:t+frame] = segment[hop:]
    return out[:length]


def _summarize(blob):
    x = voice._trim(voice._decode(blob))
    pitch = _pitch_hz(x)
    if pitch is None:
        raise ValueError("Не удаётся выделить звучащую речь.")
    normalized = x / max(float(np.max(np.abs(x))), 1.e-6)
    fingerprint = sha256((normalized * 127).round().astype(np.int8).tobytes()).digest()
    return (pitch, len(x), _color(x)), fingerprint


def fit(groups: dict[str, list[Path]]):
    """Return plain numeric NPZ arrays and JSON-safe diagnostics; do not write to disk."""
    help_text = ("Для нового тембра нужны три разные реплики одного диктора. "
                 "Запиши, например, приветствие, вопрос об имени и прощание. "
                 "Произнеси каждую реплику целиком и своим обычным голосом.")
    if not _diverse([text for text, paths in groups.items() if paths]):
        raise InsufficientProfileData(help_text)
    rows, seen, skipped = [], set(), 0
    for label, paths in groups.items():
        try:
            starter.phones(label)
        except ValueError:
            skipped += len(paths)
            continue
        base = voice._trim(_read_source(starter_tts.synthesize(label)))
        source_pitch = _pitch_hz(base)
        if source_pitch is None:
            skipped += len(paths)
            continue
        takes = []
        for path in paths:
            if Path(path).stat().st_size > 1_000_000:
                skipped += 1
                continue
            blob = Path(path).read_bytes()
            try:
                take, key = _summarize(blob)
            except ValueError:
                skipped += 1
                continue
            if key in seen:
                skipped += 1
                continue
            takes.append(take)
            seen.add(key)
        if takes:
            rows.append((label, base, source_pitch, takes))
    if not _diverse([r[0] for r in rows]):
        raise InsufficientProfileData(help_text)
    return _estimate(rows, skipped)


def fit_pairs(pairs):
    """Fit an acoustic profile to parallel PCM utterances with verified matching text.

    The caller supplies pairs from two consistent speakers and verifies textual
    diversity. Repeated source waveforms form one phrase, with one or more takes.
    """
    phrases, seen, skipped = {}, set(), 0
    for source_wav, target_wav in pairs:
        source_key = sha256(source_wav).digest()
        if source_key not in phrases:
            source = voice._trim(voice._decode(source_wav))
            source_pitch = _pitch_hz(source)
            phrases[source_key] = (source_key, source, source_pitch, [])
        if phrases[source_key][2] is None:
            skipped += 1
            continue
        take, target_key = _summarize(target_wav)
        if target_key in seen:
            skipped += 1
            continue
        seen.add(target_key)
        phrases[source_key][3].append(take)
    rows = [row for row in phrases.values() if row[3]]
    if len(rows) < 3:
        raise InsufficientProfileData("Нужны разные озвученные записи как минимум трёх параллельных реплик.")
    return _estimate(rows, skipped)


def _estimate(rows, skipped):
    # Weight each text equally. More repetitions of one sentence cannot dominate
    # pronunciation, pace, or the spectral correction for other sentences.
    log_pitch, log_duration = [], []
    for _, base, base_pitch, takes in rows:
        log_pitch.append(np.median([np.log(f0 / base_pitch) for f0, _, _ in takes]))
        log_duration.append(np.median([np.log(n / len(base)) for _, n, _ in takes]))
    shrink = len(rows) / (len(rows) + 1.)
    pitch = float(np.clip(np.exp(shrink * np.median(log_pitch)), *PITCH_LIMITS))
    duration = float(np.clip(np.exp(shrink * np.median(log_duration)), *DURATION_LIMITS))
    changes = []
    for _, base, _, takes in rows:
        reference = _color(_pitch_resample(base, pitch))
        changes.append(np.median([col - reference for _, _, col in takes], axis=0))
    raw = np.median(changes, axis=0)
    scatter = np.median(np.abs(np.asarray(changes) - raw), axis=0)
    weight = 1. / (1 + (scatter / 4.)**2)
    # Ridge shrinkage and a second-difference penalty stop a sparse phoneme
    # inventory or a single noisy frequency band from carving sharp EQ notches.
    roughness = np.diff(np.eye(len(BANDS)), n=2, axis=0)
    system = np.diag(weight + 1. / len(rows)) + 1.4 * roughness.T @ roughness
    gain = np.clip(np.linalg.solve(system, weight * raw), -7.5, 7.5)
    model = {"vp_version": np.array(1, dtype=np.int16),
             "vp_pitch": np.array(pitch), "vp_duration": np.array(duration),
             "vp_gain_db": gain.astype(np.float32)}
    report = {"train_phrases": len(rows), "train_clips": sum(len(r[3]) for r in rows),
              "skipped_clips": skipped, "pitch_ratio": round(pitch, 3),
              "duration_ratio": round(duration, 3), "band_count": len(BANDS)}
    return model, report


def _read_source(blob):
    # Generated turns may run longer than the microphone's ten-second capture limit.
    if not isinstance(blob, bytes) or not 44 <= len(blob) <= 4_000_000:
        raise ValueError("Ожидается короткая реплика WAV.")
    try:
        with wave.open(io.BytesIO(blob)) as wav:
            if wav.getparams()[:3] != (1, 2, RATE):
                raise ValueError("Нужна исходная озвучка PCM16 mono 16 кГц.")
            n = wav.getnframes()
            if not 16 <= n <= 90 * RATE:
                raise ValueError("Неподдерживаемая длительность озвучки.")
            raw = wav.readframes(n)
            if len(raw) != n * 2:
                raise ValueError("Исходная озвучка оборвалась.")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Не удалось прочитать исходную озвучку.") from exc
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def apply(model, source_wav: bytes) -> bytes:
    """Apply the learned voice profile to a new starter PCM16, 16 kHz mono WAV."""
    try:
        if int(np.asarray(model["vp_version"]).item()) != 1:
            raise ValueError
        pitch = float(np.asarray(model["vp_pitch"]).item())
        duration = float(np.asarray(model["vp_duration"]).item())
        gain = np.asarray(model["vp_gain_db"], dtype=float)
        if (not PITCH_LIMITS[0] <= pitch <= PITCH_LIMITS[1]
                or not DURATION_LIMITS[0] <= duration <= DURATION_LIMITS[1]
                or gain.shape != BANDS.shape or not np.all(np.isfinite(gain)) or np.max(abs(gain)) > 7.51):
            raise ValueError
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Параметры голосового профиля повреждены. Повтори обучение.") from exc
    x = _read_source(source_wav)
    sound = _stretch(_pitch_resample(x, pitch), max(2, round(len(x) * duration)))
    # A smooth, short symmetric FIR changes spectral colour while preserving
    # the source phase, consonant onsets, and the speaker's pitch contour.
    freq = np.fft.rfftfreq(512, 1 / RATE)
    equalizer = 10 ** (np.interp(freq, BANDS, gain) / 20)
    impulse = np.fft.fftshift(np.fft.irfft(equalizer))
    kernel = impulse[192:321] * np.hanning(129)
    filtered = np.convolve(np.pad(sound, (64, 64)), kernel, mode="valid")
    peak = float(np.max(np.abs(filtered)))
    filtered *= min(1., .96 / max(peak, 1.e-7))
    return voice._wav(filtered)
