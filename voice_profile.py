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


def _stretch(x, length, sample_rate=RATE):
    """WSOLA. Match each splice locally while retaining the global target pace."""
    if length == len(x):
        return x
    hop = round(.020 * sample_rate)
    frame, search = 2 * hop, round(130 * sample_rate / RATE)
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


def _preserve_formants(pcm, sample_rate, centers, ratios):
    """Compensate vowel resonances for the upcoming local pitch shift."""
    hop = max(1, round(.011 * sample_rate))
    width = 4 * hop
    window = np.hanning(width) ** .5
    padded = np.pad(pcm, width // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    shifted = np.interp(np.arange(len(frames)) * hop, centers, ratios)
    out, weight = np.zeros(len(padded)), np.zeros(len(padded))
    bins = np.arange(width // 2 + 1)
    keep = max(1, round(sample_rate * .00165))
    for start in range(0, len(frames), 128):
        spectra = np.fft.rfft(frames[start:start + 128] * window)
        # Low quefrencies describe the vocal tract. Leave the individual
        # harmonics in place so the new fundamental remains audible.
        cepstrum = np.fft.irfft(np.log(np.maximum(1.e-8, abs(spectra))))
        cepstrum[:, keep:-keep] = 0
        envelopes = np.fft.rfft(cepstrum).real
        for index, (spectrum, envelope) in enumerate(zip(spectra, envelopes), start):
            difference = np.interp(bins * shifted[index], bins, envelope) - envelope
            restored = np.fft.irfft(spectrum * np.exp(np.clip(difference, -.65, .65)), n=width)
            sl = slice(index * hop, index * hop + width)
            out[sl] += restored * window
            weight[sl] += window * window
    sl = slice(width // 2, width // 2 + len(pcm))
    return out[sl] / np.maximum(weight[sl], 1.e-8)


def settle_ending(pcm, sample_rate, semitones):
    """Ease down the end of an acted line while retaining its vowel resonances."""
    hop = max(1, round(.01 * sample_rate))
    if len(pcm) < 2 * hop:
        return pcm
    frames = pcm[:len(pcm) // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.flatnonzero(rms > max(.0001, np.percentile(rms, 85) * .065))
    if len(active) < 2 or not semitones:
        return pcm
    start, end = active[[0, -1]] * hop
    centers = np.arange(0, len(pcm) + hop, hop)
    bend = np.clip(((centers - start) / (end - start) - .48) / .39, 0., 1.)
    ratios = 2 ** (-semitones * bend ** 2 * (3 - 2 * bend) / 12)
    # Keep the first half, including the difficult consonants, sample-for-sample.
    restored = _preserve_formants(pcm * 32768., sample_rate, centers, ratios) / 32768.
    onset = int(np.ceil(start + .48 * (end - start)))
    restored[:onset] = pcm[:onset]
    source_edges = np.append(centers[centers < len(pcm)], len(pcm))
    midpoint = .5 * (source_edges[1:] + source_edges[:-1])
    output_edges = np.r_[0., np.cumsum(np.diff(source_edges) / np.interp(midpoint, centers, ratios))]
    positions = np.interp(np.arange(round(output_edges[-1])), output_edges, source_edges)
    return np.interp(positions, np.arange(len(pcm)), restored).astype(pcm.dtype)


def _expressive_delivery(pcm, sample_rate, tone):
    """Shape phrase accents while keeping the reference speaker's vowel resonances."""
    hop = max(1, round(.012 * sample_rate))
    edges = np.r_[np.arange(0, len(pcm), hop), len(pcm)]
    rms = np.sqrt(np.add.reduceat(pcm * pcm, edges[:-1]) / np.diff(edges))
    strong = np.percentile(rms, 95)
    active = np.flatnonzero(rms > max(8., strong * .075))
    if not len(active):
        return pcm

    pitch = np.zeros(len(rms))
    # A short closure before a consonant belongs to the same phrase. Reset the
    # pitch contour only when an audible pause separates two groups of words.
    for group in np.split(active, np.flatnonzero(np.diff(active) * hop > .18 * sample_rate) + 1):
        first, last = group[0], group[-1]
        contour = [0., 2.4, 3.8, 1.6, 0., -2.3, -3.25] if tone == "angry" else [0., .5, 1.7, -.5, .3, 2.1, .5]
        pitch[first:last + 1] = np.interp(np.linspace(0, 1, last - first + 1),
                                          [0, .13, .28, .54, .73, .9, 1], contour)
    local_level = np.convolve(np.pad(rms, 7, mode="edge"), np.ones(15) / 15, mode="valid")
    accents = np.clip((rms - local_level) / np.maximum(35., local_level), -.65, 1.)
    # Let the first word emerge before the pitch accent. Shifting the attack
    # itself smears short exclamations and names.
    attack = np.clip(((edges[:-1] - edges[active[0]]) / sample_rate - .14) / .16, 0., 1.)
    ratios = 2 ** (attack * (pitch + accents) / 12)
    pace = ratios.copy()
    # Tighten only the *interior* of a quiet pause. Keep the edges so quiet
    # consonants or the release before a stressed vowel are not cut off.
    quiet = np.flatnonzero(rms < max(8., strong * .022))
    for gap in np.split(quiet, np.flatnonzero(np.diff(quiet) > 1) + 1):
        if len(gap) >= 12 and gap[0] > active[0] and gap[-1] < active[-1]:
            pace[gap[3:-3]] *= 1.75
    output_edges = np.r_[0., np.cumsum(np.diff(edges) / pace)]
    source_at = np.interp(np.arange(max(1, round(output_edges[-1]))), output_edges, edges)
    source_samples = np.arange(len(pcm))
    centers = (edges[:-1] + edges[1:]) * .5
    if tone == "playful":
        # Keep a conversational timbre. The small pitch lift on the punchline
        # needs no added rasp or presence boost.
        light = _preserve_formants(pcm, sample_rate, centers, ratios)
        return np.interp(source_at, source_samples, light).astype(np.float32)
    # Add edge only where speech is strong. Applying the same presence boost
    # and saturation to the incoming room tone makes it audible in pauses.
    speech_mix = np.clip((rms / max(strong, 8.) - .045) / .12, 0., 1.)
    gain = np.interp(source_samples, centers, 10 ** (.19 * accents * speech_mix))
    drive = max(1., 1.8 * strong)
    pressed = .60 * pcm + .40 * drive * np.tanh(1.85 * pcm / drive)
    offsets = np.arange(-32, 33)
    low, high = 2 * 950 / sample_rate, min(.86, 2 * 3400 / sample_rate)
    band = (high * np.sinc(high * offsets) - low * np.sinc(low * offsets)) * np.hanning(len(offsets))
    pressed += .90 * np.convolve(np.pad(pressed, 32, mode="edge"), band, mode="valid")
    pressed = _preserve_formants(pressed, sample_rate, centers, ratios)
    mix = np.interp(source_samples, centers, (.2 + .8 * attack) * speech_mix)
    pressed = pcm + mix * (pressed - pcm)
    cutoff = .96 / max(1., ratios.max())
    taps = np.sinc(cutoff * np.arange(-16, 17)) * np.hanning(33)
    filtered = np.convolve(np.pad(pressed * gain, 16, mode="edge"), taps / taps.sum(), mode="valid")
    return np.interp(source_at, source_samples, filtered).astype(np.float32)


def change_tempo(source_wav: bytes, playback_rate: float = 1., *, tone: str = "neutral") -> bytes:
    """Apply tempo and optional expressive phrasing to mono PCM16 at its native sample rate."""
    expressive = tone in ("angry", "playful")
    if playback_rate == 1. and not expressive:
        return source_wav
    with wave.open(io.BytesIO(source_wav)) as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Для изменения темпа и интонации нужна монофоническая озвучка PCM16.")
        sample_rate = source.getframerate()
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32)
    if not len(pcm):
        return source_wav
    length = len(pcm) / playback_rate
    if expressive:
        # One stretch combines the brisk delivery with the learner's selected
        # playback speed. Retain the source loudness and headroom.
        shaped = _expressive_delivery(pcm, sample_rate, tone)
        pace = 1.035 if tone == "angry" else 1.015
        stretched = _stretch(shaped, max(1, round(length / pace)), sample_rate)
        level = np.sqrt(np.mean(pcm * pcm))
        rendered_level = np.sqrt(np.mean(stretched * stretched))
        peak = np.max(np.abs(stretched))
        if rendered_level > 0:
            stretched *= min(level / rendered_level, .97 * 32767 / peak)
    else:
        stretched = _stretch(pcm, max(1, round(length)), sample_rate)
    output = io.BytesIO()
    with wave.open(output, "wb") as dest:
        dest.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        dest.writeframes(np.clip(stretched, -32768, 32767).round().astype("<i2").tobytes())
    return output.getvalue()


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
