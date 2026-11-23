"""Train a small English diphone unit-selection synthesizer on labeled human speech.

    python3 starter_tts.py /path/to/extracted/cmu_us_slt_arctic
    python3 starter_tts.py corpus/bdl --speaker bdl
No pretrained voice, acoustic features or external speech engines are loaded.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import io
from pathlib import Path
import re
import subprocess
import tempfile
from threading import BoundedSemaphore
import wave

import numpy as np

import pronunciation
import russian_synthesis
import starter

RATE = 16000
MODEL = Path(__file__).resolve().parent / "models" / "starter_tts.npz"
SPEAKER_MODELS = {"slt": MODEL, "bdl": MODEL.with_name("starter_tts_bdl.npz")}
PAD = "_"


def _model_path(speaker, *, connected=False):
    if speaker not in SPEAKER_MODELS:
        raise ValueError("Неизвестный голос диктора.")
    path = SPEAKER_MODELS[speaker]
    return path.with_name(path.stem + "_connected.npz") if connected else path


def available(speaker="slt"):
    return _model_path(speaker).is_file()


def _samples(path):
    with wave.open(str(path)) as w:
        if w.getparams()[:3] != (1, 2, RATE):
            raise ValueError(f"Требуется PCM16 mono 16 kHz: {path.name}")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def _intervals(path, length):
    segments = []
    start = 0
    for line in path.read_text().splitlines():
        if re.match(r"^\s*\d", line):
            seconds, _, symbol = line.split()[:3]
            end = min(round(float(seconds) * RATE), length)
            if end <= start + 3:
                continue
            if segments and symbol == "pau" and segments[-1][0] == "pau":
                segments[-1] = (symbol, segments[-1][1], end)
            else:
                segments.append((symbol, start, end))
            start = end
    return segments


def _cut_and_features(audio, start, end):
    # Join near the same excitation phase on sustained voiced phonemes.
    center = (end + start) // 2
    radius = min(58, int((end - start) * .20))
    lo, hi = max(start, center - radius), min(end, center + radius + 1)
    if hi - lo > 2:
        region = audio[lo:hi]
        center = lo + int(np.argmax(np.diff(region))) + 1
    window = np.zeros(384, dtype=np.float32)
    a, b = max(0, center - 192), min(len(audio), center + 192)
    window[a - center + 192:b - center + 192] = audio[a:b]
    power = np.abs(np.fft.rfft(window * np.hanning(len(window)))) ** 2
    edges = (1, 5, 10, 16, 24, 35, 50, 72, 103, 139, 192)
    bands = np.log(np.array([power[i:j].mean() for i, j in zip(edges, edges[1:])]) + 1e-5)
    bands = np.clip((bands - bands.mean()) / 3, -3, 3)
    energy = np.log(np.sqrt(np.mean(window ** 2)) + 1e-4)
    return center, np.append(bands, energy * .7).astype(np.float32)


def _read_corpus(root, *, holdout=True):
    contexts, utterances, positions, bounds, features, durations, files = [], [], [], [], [], [], []
    for label_path in sorted((root / "lab").glob("arctic_*.lab")):
        if holdout and int(label_path.stem[-4:]) % 8 == 0:
            continue
        wav = root / "wav" / (label_path.stem + ".wav")
        audio = _samples(wav)
        segs = _intervals(label_path, len(audio))
        if len(segs) < 2:
            continue
        cuts, spectral = zip(*[_cut_and_features(audio, a, b) for _, a, b in segs])
        sequence = [PAD] * 3 + [seg[0] for seg in segs] + [PAD] * 3
        for k in range(len(segs) - 1):
            p, a, split = segs[k]
            q, _, b = segs[k+1]
            start, end = cuts[k], cuts[k+1]
            # The corpus contains long reading pauses. Keep a short margin for each.
            if p == "pau":
                start = max(start, split - int(.075 * RATE))
            if q == "pau":
                end = min(end, split + int(.09 * RATE))
            contexts.append(sequence[k:k+8])
            utterances.append(len(files))
            positions.append(k)
            bounds.append((start, end))
            durations.append((split - a, b - split))
            features.append((spectral[k], spectral[k+1]))
        files.append(wav)
    if not files:
        raise ValueError("В каталоге нужны lab/arctic_*.lab и wav/arctic_*.wav.")
    ctx = np.array(contexts)
    dur = np.array(durations, dtype=np.float32)
    distance = np.zeros(len(ctx), dtype=np.float32)
    for col in (0, 1):
        for symbol in np.unique(ctx[:, 3 + col]):
            ids = np.flatnonzero(ctx[:, 3 + col] == symbol)
            distance[ids] += np.abs(np.log(dur[ids, col] / np.median(dur[ids, col])))
    return {"ctx": ctx, "utt": np.array(utterances, dtype=np.int16),
            "pos": np.array(positions, dtype=np.int16), "join": np.asarray(features),
            "badness": np.minimum(distance, 4)}, files, bounds


def _pairs(model):
    pairs = defaultdict(list)
    for i, row in enumerate(model["ctx"]):
        pairs[(str(row[3]), str(row[4]))].append(i)
    return {pair: np.array(indices) for pair, indices in pairs.items()}


def _join_pitch(model):
    """Measure the pitch on either side of a splice from this speaker's original takes."""
    size = len(model["utt"])
    boundaries = np.r_[0, np.flatnonzero((np.diff(model["utt"]) != 0) |
                                         (np.diff(model["pos"]) != 1)) + 1, size]
    voiced_phones = "aa ae ah ao aw ax ay eh er ey ih iy ow oy uh uw l m n ng r v z w y".split()
    voiced = np.isin(model["ctx"][:, 3], voiced_phones)
    pitch = np.zeros((size, 2), dtype=np.float32)
    lags = np.arange(27, 116)   # roughly 70 to 290 Hz at 8 kHz
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        offsets = model["offsets"][begin:end + 1]
        ids = np.flatnonzero(voiced[begin:end])
        if not len(ids):
            continue
        audio = _expand(model["pcm"][offsets[0]:offsets[-1]])
        centers = offsets[ids] - offsets[0]
        indices = np.clip(centers[:, None] + np.arange(-320, 320), 0, len(audio) - 1)
        frames = audio[indices].reshape(-1, 320, 2).mean(axis=2)
        frames -= frames.mean(axis=1, keepdims=True)
        spectrum = np.fft.rfft(frames, n=1024)
        correlation = np.fft.irfft(np.abs(spectrum)**2, n=1024)[:, lags]
        energy = np.column_stack((np.zeros(len(ids)), np.cumsum(frames**2, axis=1)))
        denominator = np.sqrt(np.maximum(1.e-8, energy[:, 320 - lags] * (energy[:, [-1]] - energy[:, lags])))
        scores = correlation / denominator
        middle = scores[:, 1:-1]
        # Prefer the first strong periodic peak over a multiple of its period.
        threshold = np.maximum(.56, .93 * scores.max(axis=1, keepdims=True))
        peaks = (middle >= scores[:, :-2]) & (middle >= scores[:, 2:]) & (middle >= threshold)
        hz = 8000 / lags[1:-1][np.argmax(peaks, axis=1)]
        pitch[begin + ids, 0] = np.where(np.any(peaks, axis=1), 12 * np.log2(hz), 0)
        pitch[begin:end - 1, 1] = pitch[begin + 1:end, 0]
    return pitch


def _select(sequence, model, index, details=None):
    # Search for a low-cost sequence of diphones. Prefer naturally adjacent spans,
    # and at discontinuities prefer similar spectra at the two join points.
    full = [PAD] * 3 + ["pau"] + sequence + ["pau"] + [PAD] * 3
    paths, cost, prev = [], None, None
    for step in range(len(sequence) + 1):
        desired = np.array(full[step:step+8])
        pair = tuple(desired[3:5])
        if pair not in index:
            raise ValueError("В стартовом голосе отсутствует переход " + " ".join(pair))
        ids = index[pair]
        context = model["ctx"][ids]
        local = .40 * model["badness"][ids]
        if "weak_ending" in model and pair[1] == "pau":
            local += 2.2 * model["weak_ending"][ids]
        if details is not None:
            local += .95 * np.sum(model["detail"][ids] != details[step:step + 2], axis=1)
        for col, weight in ((0,.12),(1,.22),(2,.68),(5,.68),(6,.22),(7,.12)):
            local = local + weight * ((context[:, col] != desired[col]) & (desired[col] != PAD))
        best = np.argsort(local, kind="stable")[:60]
        ids, local = ids[best], local[best]
        if prev is None:
            cost, parent = local, np.zeros(len(ids), dtype=int)
        else:
            endpoints = model["join"][prev, 1, None] - model["join"][ids, 0]
            jumps = np.minimum(3., np.mean(np.abs(endpoints), axis=-1))
            continuous = ((model["utt"][prev, None] == model["utt"][ids]) &
                          (model["pos"][prev, None] + 1 == model["pos"][ids]))
            splice_cost = .70 + 1.6*jumps
            if "join_pitch" in model:
                before = model["join_pitch"][prev, 1, None]
                after = model["join_pitch"][ids, 0]
                periodic = (before > 0) & (after > 0)
                one_voiced = (before > 0) != (after > 0)
                semitones = np.where(periodic, np.minimum(8, np.abs(before - after)), 3 * one_voiced)
                splice_cost += .25 * semitones
            transitions = cost[:, None] + np.where(continuous, -.95, splice_cost)
            parent = np.argmin(transitions, axis=0)
            cost = local + transitions[parent, np.arange(len(ids))]
        paths.append((ids, parent))
        prev = ids
    path, k = [], int(np.argmin(cost))
    for ids, parent in reversed(paths):
        path.append(int(ids[k]))
        k = int(parent[k])
    return path[::-1]


def _compress(audio):
    # 8-bit logarithmic encoding, decoded on the local CPU at playback time.
    return np.round(np.sign(audio) * np.log1p(255 * np.abs(audio)) / np.log(256) * 127).astype(np.int8)


def _expand(encoded):
    y = encoded.astype(np.float32) / 127
    return np.sign(y) * np.expm1(np.abs(y) * np.log(256)) / 255


def train(root, speaker="slt", *, connected=False):
    import dialog
    destination = _model_path(speaker, connected=connected)
    model, files, bounds = _read_corpus(root)
    idx = _pairs(model)
    if connected:
        # Keep naturally adjacent spans of this speaker for previously unseen text.
        ids = np.arange(len(model["utt"]))
    else:
        texts = list(dict.fromkeys(dialog.spoken_lines() + starter.LEARNER_LINES))
        keep = set()
        for text in texts:
            keep.update(_select(starter.phones(text), model, idx))
        for candidates in idx.values():
            keep.add(int(candidates[np.argmin(model["badness"][candidates])]))
        ids = np.array(sorted(keep), dtype=int)
    _save_bank(destination, model, files, bounds, ids, phrase_endings=connected)
    _load.cache_clear()
    print(f"Диктор {speaker.upper()}. Корпус: {len(files)} записей. Банк: {len(ids)} единиц, "
          f"{len(idx)} типов дифонов. Модель: {destination.stat().st_size/1e6:.2f} МБ.")


def _save_bank(destination, model, files, bounds, ids, *, phrase_endings=False):
    cached_id, audio, waves, offsets = -1, None, [], [0]
    from voice_profile import _pitch_hz
    vowels = set("aa ae ah ao aw ax ay eh er ey ih iy ow oy uh uw".split())
    weak_ending = np.zeros(len(model["utt"]), dtype="u1")
    for unit in ids:
        source_id = int(model["utt"][unit])
        if source_id != cached_id:
            audio = _samples(files[source_id])
            cached_id = source_id
        start, end = bounds[unit]
        left, right = model["ctx"][unit, 3:5]
        if phrase_endings and right == "pau" and left in vowels:
            # A creaky or aspirated end vowel gives the tutor no periodic
            # signal on which to realise the pitch of a new question.
            window = audio[max(0, start - 3200):end]
            active = np.flatnonzero(np.abs(window) > max(.001, .009 * np.max(np.abs(window))))
            if len(active):
                tail = window[max(0, active[-1] - 3600):active[-1] + 1]
                weak_ending[unit] = _pitch_hz(tail) is None
        sample = _compress(audio[start:end])
        waves.append(sample)
        offsets.append(offsets[-1] + len(sample))
    model = {k: v[ids] for k,v in model.items()}
    if np.any(weak_ending):
        model["weak_ending"] = weak_ending[ids]
    model.update(pcm=np.concatenate(waves), offsets=np.array(offsets, dtype=np.int32),
                 utterance_count=np.array(len(files)))
    if phrase_endings:
        model["join_pitch"] = _join_pitch(model)
    destination.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            np.savez_compressed(out, **model)
            out.close()
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)


@lru_cache(maxsize=2 * len(SPEAKER_MODELS))
def _load(speaker="slt", *, connected=False):
    path = _model_path(speaker, connected=connected)
    if connected and not path.exists():
        path = _model_path(speaker)
    with np.load(path, allow_pickle=False) as f:
        model = {k:f[k] for k in f.files}
    if connected and path == _model_path(speaker, connected=True) and "join_pitch" not in model:
        # Older full banks already contain the original waveform around each cut.
        model["join_pitch"] = _join_pitch(model)
    return model, _pairs(model)


def _bridge_missing_pairs(sequence, pairs):
    # Fresh English sentences can contain a pair the two recorded voices never
    # produced. Join through a pause or a neutral phone recorded on both sides.
    bridged = []
    full = ["pau", *sequence, "pau"]
    joins = tuple(dict.fromkeys(["pau", "ax", "ah", "ih", "iy", "n", "s", *(p for p, _ in pairs)]))
    for left, right in zip(full, full[1:]):
        if (left, right) not in pairs:
            middle = next((p for p in joins if (left, p) in pairs and (p, right) in pairs), None)
            if middle is not None:
                bridged.append(middle)
            else:
                bridge = next(((p, q) for p in joins if (left, p) in pairs for q in joins
                               if (p, q) in pairs and (q, right) in pairs), None)
                if bridge is None:
                    raise ValueError("Для этой фразы не удалось собрать произношение.")
                bridged.extend(bridge)
        bridged.append(right)
    return bridged[:-1]


def synthesize(text, speaker="slt", *, flexible=False):
    sequence = starter.phones(text)
    if not sequence:
        raise ValueError("Для синтеза нужен текст на английском.")
    model, index = _load(speaker, connected=flexible)
    if flexible:
        sequence = _bridge_missing_pairs(sequence, index)
    units = _select(sequence, model, index)
    sound = _render_units(units, model)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        w.writeframes(sound.tobytes())
    return out.getvalue()


def _render_units(units, model):
    pieces, previous = [], None
    for u in units:
        a, b = model["offsets"][u:u+2]
        wavelet = _expand(model["pcm"][a:b])
        if pieces and (model["utt"][previous] != model["utt"][u]
                       or model["pos"][previous] + 1 != model["pos"][u]):
            # A 4 ms transition avoids clicks at a join between different takes.
            overlap = min(64, len(wavelet)//3, len(pieces[-1])//3)
            if overlap:
                mix = np.linspace(0, 1, overlap, dtype=np.float32)
                pieces[-1][-overlap:] = pieces[-1][-overlap:]*(1 - mix) + wavelet[:overlap]*mix
                wavelet = wavelet[overlap:]
        pieces.append(wavelet)
        previous = u
    audio = np.concatenate(pieces)
    audio = np.clip(audio * min(3, .93 / max(np.max(np.abs(audio)), 1e-5)), -1, 1)
    fade = min(100, len(audio)//2)
    if fade:
        audio[:fade] *= np.linspace(0, 1, fade)
        audio[-fade:] *= np.linspace(1, 0, fade)
    return (audio*32767).round().astype("<i2")


# Pitch offsets (semitones) at the start, first stress, middle, and end of a
# phrase, followed by duration, pause, and the Russian reader's words per minute.
_COACH_PROFILES = {
    "neutral": ((0., .35, .05, -.4), 1.08, 1., 174),
    "encouraging": ((-.45, .8, .2, -.65), 1.22, 1.18, 160),
    "playful": ((.6, 1.85, -.45, .6), 1., 1.08, 187),
}
_RUSSIAN_READERS = BoundedSemaphore(2)
_COACH_LIMIT = 300 * RATE


def _coach_runs(text):
    """Keep the original punctuation and distinguish English quotations from Russian."""
    start, previous = 0, None
    for word in re.finditer(r"[^\W\d_]+", text, re.UNICODE):
        language = "ru" if re.match("[А-Яа-яЁё]", word[0]) else "en"
        if previous and language != previous:
            yield previous, text[start:word.start()].strip()
            start = word.start()
        previous = language
    yield previous or "en", text[start:].strip()


@lru_cache(maxsize=1)
def _russian_reader():
    try:
        listing = subprocess.run(["/usr/bin/say", "-v", "?"], capture_output=True,
                                 timeout=5, check=True).stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ValueError("Установленный русский голос macOS недоступен.") from exc
    names = re.findall(r"^(.+?)\s+ru[_-]RU\s", listing, re.M | re.I)
    if not names:
        raise ValueError("На этом Mac не найден установленный русский голос.")
    return next((name for name in names if name.startswith("Milena")), names[0]).strip()


def _russian_coach_clip(text, rate):
    # Bracket commands are part of the system reader's speech markup. Keep the
    # text plain and send it through stdin. No utterance is passed to a shell.
    plain = text.replace("[", " ").replace("]", " ")
    with _RUSSIAN_READERS, tempfile.TemporaryDirectory(prefix="tutor-ru-") as folder:
        path = Path(folder) / "voice.wav"
        try:
            subprocess.run(["/usr/bin/say", "-v", _russian_reader(), "-r", str(rate),
                            "-o", str(path), "--data-format=LEI16@16000", "--file-format=WAVE"],
                           input=plain.encode("utf-8"), stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=20, check=True)
            with wave.open(str(path)) as source:
                count = source.getnframes()
                if source.getparams()[:3] != (1, 2, RATE) or not 160 <= count <= _COACH_LIMIT:
                    raise ValueError("Русский голос macOS не вернул аудиозапись.")
                raw = source.readframes(count)
        except (OSError, EOFError, wave.Error, subprocess.SubprocessError) as exc:
            raise ValueError("Не удалось озвучить русскую часть установленным голосом macOS.") from exc
    samples = np.frombuffer(raw, "<i2")
    if len(samples) != count or np.max(np.abs(samples.astype(np.int32))) < 16:
        raise ValueError("Русский голос macOS не вернул слышимую речь.")
    return samples


def _english_coach_clip(phrase, ending, speaker, contour, duration):
    blob = synthesize(phrase, speaker=speaker, flexible=True)
    with wave.open(io.BytesIO(blob)) as source:
        sound = np.frombuffer(source.readframes(source.getnframes()), "<i2")
    return _coach_prosody(sound, phrase, ending, contour, duration)


def _coach_prosody(sound, phrase, ending, contour, duration):
    from voice_profile import _stretch
    active = np.flatnonzero(np.abs(sound.astype(np.int32)) > 140)
    if len(active):
        margin = RATE // 48
        sound = sound[max(0, active[0] - margin):active[-1] + margin + 1]

    # Smoothly vary the playback speed of the original human diphones. The
    # ending affects only the last half-second, even for a long question.
    samples = np.arange(len(sound))
    fraction = samples / max(1, len(samples) - 1)
    pitch = np.interp(fraction, [0, .25, .58, 1], contour)
    tail_length = min(.48 * RATE, .58 * len(sound))
    tail = np.clip(1 - (len(sound) - 1 - samples) / max(1, tail_length), 0, 1)
    if "?" in ending:
        movement = 1.2 if re.match(r"(who|what|when|where|why|how|which|кто|что|где|почему|как|когда|куда|откуда)\b", phrase, re.I) else 3.2
    elif "!" in ending:
        movement = 1.15
    elif "." in ending:
        movement = -1.7
    else:
        movement = .5
    pitch += movement * tail ** 1.5
    ratios = 2 ** (pitch / 12)
    # Attenuate frequencies that would cross Nyquist during the pitch rise.
    cutoff = .97 / max(1., float(np.max(ratios)))
    taps = cutoff * np.sinc(cutoff * np.arange(-16, 17)) * np.hanning(33)
    filtered = np.convolve(sound, taps / taps.sum(), mode="same")
    timestamps = np.r_[0., np.cumsum(1 / ratios[:-1])]
    result = np.interp(np.arange(int(timestamps[-1]) + 1), timestamps, filtered)
    result = _stretch(result.astype(np.float32), round(len(result) * duration))
    fade = min(80, len(result) // 2)
    if fade:
        ramp = np.linspace(0, 1, fade)
        result[:fade] *= ramp
        result[-fade:] *= ramp[::-1]
    return np.rint(np.clip(result, -32767, 32767)).astype("<i2")


def synthesize_coach(text, tone="neutral", speaker="bdl", *, russian="system"):
    """Return a bilingual PCM16 WAV. English uses the project's own diphone bank."""
    if not isinstance(tone, str) or tone not in _COACH_PROFILES:
        raise ValueError("Неизвестная интонация учителя.")
    if russian not in ("own", "system"):
        raise ValueError("Неизвестный русский голос.")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 3200:
        raise ValueError("Для озвучки нужна реплика длиной от 1 до 3200 символов.")
    contour, duration, pause_scale, russian_rate = _COACH_PROFILES[tone]
    runs = list(_coach_runs(text.strip()))
    if len(runs) > 64:
        raise ValueError("В реплике слишком много переключений языка.")
    out = io.BytesIO()
    total, pause = 0, 0
    with wave.open(out, "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "not compressed"))

        def append(samples, following_pause):
            nonlocal total, pause
            total += pause + len(samples)
            if total > _COACH_LIMIT:
                raise ValueError("Реплика слишком длинная для озвучки.")
            target.writeframesraw(bytes(2 * pause))
            target.writeframesraw(samples.tobytes())
            pause = round(following_pause * pause_scale * RATE)

        for language, run in runs:
            if language == "ru":
                if russian == "system":
                    try:
                        append(_russian_coach_clip(run, russian_rate), .08)
                        continue
                    except ValueError:
                        # An installed voice may return an empty track if it cannot
                        # access its assets. Use our offline voice for the whole turn.
                        russian = "own"
                import ru_teacher_voice
                append(ru_teacher_voice.render(run, tone), .08)
                continue
            spoken = pronunciation.speech_text(run.translate(str.maketrans({"«": '"', "»": '"'})))
            if not spoken:
                raise ValueError("Для этой реплики доступен текстовый ответ.")
            for phrase, ending in re.findall(r"([^.!?,:;]+)([.!?,:;]*)", spoken):
                words = re.findall(r"[a-z]+(?:'[a-z]+)?", phrase, re.I)
                for offset in range(0, len(words), 24):
                    mark = ending if offset + 24 >= len(words) else ""
                    part = " ".join(words[offset:offset + 24])
                    samples = _english_coach_clip(part, mark, speaker, contour, duration)
                    delay = .22 if re.search("[.!?]", mark) else .105 if mark else .045
                    append(samples, delay)
        if total == 0:
            raise ValueError("Для этой реплики доступен текстовый ответ.")
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--speaker", choices=SPEAKER_MODELS, default="slt")
    parser.add_argument("--connected", action="store_true", help="Сохранить все записи дифонов для свободной речи.")
    args = parser.parse_args()
    train(args.corpus, args.speaker, connected=args.connected)
