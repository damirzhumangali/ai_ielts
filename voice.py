"""Train personal speech models offline and play a natural take for recorded lines."""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unicodedata
import wave

import numpy as np

PROJECT = Path(__file__).resolve().parent
RATE = 16_000
FFT = 512
HOP = 160
WINDOW = np.hanning(FFT).astype(np.float32)
MAX_SECONDS = 10
KINDS = ("learner", "teacher")
MIN_PROFILE_PHRASES = 3
_PROFILE_FIELDS = ("vp_version", "vp_pitch", "vp_duration", "vp_gain_db")
_LOCK = threading.RLock()
_TRAIN_LOCK = threading.Lock()


def _paths():
    override = os.environ.get("VOICE_DATA_DIR")
    if override:
        root = Path(override)
        return root / "recordings", root / "models"
    return PROJECT / "recordings", PROJECT / "models"


def _kind(kind):
    if kind not in KINDS:
        raise ValueError("Неизвестный тип записи.")
    return kind


def _clean_label(label):
    if not isinstance(label, str) or any(unicodedata.category(c) == "Cc" for c in label):
        raise ValueError("Укажите текст одной реплики.")
    label = " ".join(unicodedata.normalize("NFC", label).split())
    if not 1 <= len(label) <= 250:
        raise ValueError("Длина реплики должна быть от 1 до 250 символов.")
    return label


def _decode(blob):
    if not isinstance(blob, (bytes, bytearray)) or not 44 <= len(blob) <= 1_000_000:
        raise ValueError("Ожидается короткая запись в формате WAV.")
    try:
        with wave.open(io.BytesIO(blob), "rb") as source:
            rate, count = source.getframerate(), source.getnframes()
            if (source.getnchannels() != 1 or source.getsampwidth() != 2
                    or source.getcomptype() != "NONE" or not 8_000 <= rate <= 48_000):
                raise ValueError("Нужен монофонический PCM WAV, 16 бит, 8–48 кГц.")
            if not int(rate * 0.18) <= count <= rate * MAX_SECONDS:
                raise ValueError("Запись должна длиться от 0,18 до 10 секунд.")
            raw = source.readframes(count)
    except (wave.Error, EOFError, OSError) as error:
        raise ValueError("Не удалось прочитать WAV.") from error
    if len(raw) != count * 2:
        raise ValueError("Запись оборвалась до конца файла.")
    sound = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    if rate != RATE:
        sound = np.interp(np.arange(round(count * RATE / rate)) * rate / RATE,
                          np.arange(count), sound).astype(np.float32)
    sound -= sound.mean()
    return sound


def _trim(sound):
    # Measure speech activity in 10 ms blocks and retain edge consonants.
    blocks = np.pad(sound, (0, (-len(sound)) % HOP)).reshape(-1, HOP)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    if rms.max() < 0.002:
        raise ValueError("Слишком тихая запись. Поднесите микрофон ближе.")
    active = np.flatnonzero(rms >= max(0.001, rms.max() * 0.04))
    if len(active) < 8:
        raise ValueError("Слишком мало звука. Произнесите фразу целиком.")
    first, last = max(0, active[0] - 4), min(len(blocks), active[-1] + 6)
    return sound[first * HOP:last * HOP]


def _wav(sound):
    return _pcm_wav((np.clip(sound, -1, 1) * 32767).round().astype("<i2"))


def _pcm_wav(pcm):
    handle = io.BytesIO()
    with wave.open(handle, "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        target.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return handle.getvalue()


def _model_path(kind):
    return _paths()[1] / f"voice_{_kind(kind)}.npz"


def _write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
        try:
            write(fp)
            fp.flush()
            fp.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _groups(kind):
    root = _paths()[0] / _kind(kind)
    groups = {}
    for meta in sorted(root.glob("*/label.txt")):
        files = sorted(meta.parent.glob("*.wav"), key=lambda p: (p.stat().st_mtime_ns, p.name))
        if files:
            groups[meta.read_text(encoding="utf-8")] = files
    return groups


def save_example(kind, label, wav_bytes):
    """Store one distinct take. Labels never become user-controlled paths."""
    kind, label = _kind(kind), _clean_label(label)
    sound = _decode(wav_bytes)
    _trim(sound)  # Validate the recording but keep the original margins for training.
    blob = _wav(sound)
    with _LOCK:
        folder = _paths()[0] / kind / hashlib.sha256(label.encode()).hexdigest()
        meta = folder / "label.txt"
        sample = folder / (hashlib.sha256(blob).hexdigest() + ".wav")
        if sample.exists():
            raise ValueError("Такая запись уже есть. Запишите новый дубль.")
        if not meta.exists():
            if len(_groups(kind)) >= 64:
                raise ValueError("Достигнут лимит в 64 реплики для этого прототипа.")
            _write_atomic(meta, lambda f: f.write(label.encode("utf-8")))
        if len(list(folder.glob("*.wav"))) >= 24:
            raise ValueError("Для этой реплики уже сохранены 24 дубля.")
        _write_atomic(sample, lambda f: f.write(blob))
        return {"kind": kind, "label": label, "count": len(list(folder.glob("*.wav")))}


def _read_model(kind):
    path = _model_path(kind)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def status():
    result = {}
    with _LOCK:
        for kind in KINDS:
            groups = _groups(kind)
            path = _model_path(kind)
            labels, report = [], {}
            if path.exists():
                with np.load(path, allow_pickle=False) as model:
                    labels = model["labels"].tolist()
                    report = json.loads(str(model["report"].item()))
            result[kind] = {"trained": bool(labels), "labels": labels,
                            "counts": {label: len(files) for label, files in groups.items()},
                            "report": report}
    return result


def _frames(sound):
    # Center each frame, so overlap/add can recover both ends of a recording.
    padded = np.pad(sound, (FFT // 2, FFT // 2))
    return np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]


def _spectrum(sound):
    return np.fft.rfft(_frames(sound) * WINDOW, axis=1)


def _filters():
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    edge = 700 * (10 ** (np.linspace(mel(70), mel(7600), 28) / 2595) - 1)
    hz = np.fft.rfftfreq(FFT, 1 / RATE)
    bank = []
    for l, mid, r in zip(edge, edge[1:], edge[2:]):
        filt = np.maximum(0, np.minimum((hz - l) / (mid - l), (r - hz) / (r - mid)))
        bank.append(filt / max(filt.sum(), 1e-8))
    return np.array(bank, dtype=np.float32).T


MEL_BANK = _filters()


def _acoustic_frames(sound):
    sound = sound / max(float(np.max(np.abs(sound))), 1e-5)
    # Pre-emphasis keeps quiet consonants informative alongside loud vowels.
    signal = np.r_[sound[:1], sound[1:] - .96 * sound[:-1]]
    power = np.abs(_spectrum(signal)) ** 2
    bands = np.log(np.maximum(power @ MEL_BANK, .00003))
    shape = bands - bands.mean(axis=1, keepdims=True)
    energy = np.log(np.maximum(power.mean(axis=1), .00003))
    contour = (energy - np.median(energy))[:, None]
    return np.column_stack((shape * .55, shape * .22 + contour * .45)).astype(np.float32)


def _vector(bands, rng=None):
    # Ordered time bins preserve the difference between different word orders.
    grid = np.linspace(0, len(bands) - 1, 21)
    if rng is not None:
        grid[1:-1] += rng.uniform(-0.35, 0.35, len(grid) - 2) * (grid[1] - grid[0])
    averaged = []
    for start, end in zip(grid, grid[1:]):
        lo = min(len(bands) - 1, round(start))
        hi = min(len(bands), max(lo + 1, round(end)))
        averaged.append(bands[lo:hi].mean(axis=0))
    matrix = np.asarray(averaged)
    if rng is not None:
        matrix = matrix * rng.uniform(0.88, 1.12) + rng.normal(0, .07, matrix.shape)
    flat = matrix.flatten()
    return (flat / max(np.linalg.norm(flat), 1e-5)).astype(np.float32)


def _softmax(logits):
    scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


def _fit_classifier(groups):
    labels = sorted(label for label, files in groups.items() if len(files) >= 3)
    if len(labels) < 2:
        raise ValueError("Для распознавания запишите минимум две разные фразы по три дубля.")
    rng = np.random.default_rng(530)
    vectors, classes, references, ref_classes, holdout = [], [], [], [], []
    for k, label in enumerate(labels):
        *fit_files, test_file = groups[label]
        for file in fit_files:
            bands = _acoustic_frames(_trim(_decode(file.read_bytes())))
            references.append(_vector(bands))
            ref_classes.append(k)
            for _ in range(6):
                vectors.append(_vector(bands, rng))
                classes.append(k)
        holdout.append(_vector(_acoustic_frames(_trim(_decode(test_file.read_bytes())))))

    # A softmax classifier with random initial weights, trained with mini-batch SGD.
    x = np.stack(vectors)
    center = x.mean(axis=0)
    scale = 1 / max(float(np.sqrt(np.mean((x - center) ** 2))), 1e-4)
    x = (x - center) * scale
    target = np.eye(len(labels), dtype=np.float32)[classes]
    weights = rng.normal(0, .012, (x.shape[1], len(labels))).astype(np.float32)
    bias = np.zeros(len(labels), dtype=np.float32)
    for step in range(180):
        indices = rng.choice(len(x), min(len(x), 80), replace=False)
        batch = x[indices]
        residual = (_softmax(batch @ weights + bias) - target[indices]) / len(indices)
        weights -= .045 * (batch.T @ residual + .003 * weights)
        bias -= .045 * residual.sum(axis=0)

    refs, ref_y = np.asarray(references), np.asarray(ref_classes)
    bounds = []
    for k in range(len(labels)):
        within = refs[ref_y == k]
        distances = 1 - within @ within.T
        np.fill_diagonal(distances, np.inf)
        # Radius is estimated only on training repeats. Never fit to the held-out take.
        bounds.append(np.clip(np.max(distances.min(axis=1)) * 1.22 + .01, .09, .44))
    model = {"labels": np.asarray(labels), "center": center, "scale": np.array(scale),
             "weights": weights, "bias": bias, "refs": refs, "ref_y": ref_y,
             "bounds": np.asarray(bounds)}
    hits = sum(_predict(model, sample)["text"] == label for sample, label in zip(holdout, labels))
    report = {"held_out": len(labels), "correct": hits, "train_clips": len(ref_classes),
              "unready_labels": sorted(set(groups) - set(labels))}
    return model, report


def _predict(model, sample):
    x = (sample - model["center"]) * model["scale"]
    scores = _softmax(x @ model["weights"] + model["bias"])
    k = int(scores.argmax())
    distance = 1 - model["refs"] @ sample
    nearest = max(0., float(distance[model["ref_y"] == k].min()))
    other = max(0., float(distance[model["ref_y"] != k].min()))
    confidence = float(scores[k])
    accepted = (confidence >= .82 and nearest <= model["bounds"][k]
                and nearest < other * .80)
    return {"text": str(model["labels"][k]) if accepted else "",
            "confidence": round(confidence, 4) if accepted else 0.0}


def recognize(wav_bytes):
    sound = _decode(wav_bytes)
    try:
        sound = _trim(sound)
    except ValueError:
        return {"text": "", "confidence": 0.0}
    model = _read_model("learner")
    if model is None:
        return {"text": "", "confidence": 0.0}
    return _predict(model, _vector(_acoustic_frames(sound)))


def _fit_teacher(groups):
    if not groups:
        raise ValueError("Для голоса преподавателя запишите хотя бы одну его реплику.")
    labels = sorted(groups)
    model = {"labels": np.asarray(labels)}
    for i, label in enumerate(labels):
        takes = []
        for file in groups[label]:
            raw = _decode(file.read_bytes())
            sound = _trim(raw)
            frame_rms = np.sqrt(np.mean(np.pad(raw, (0, -len(raw) % HOP)).reshape(-1, HOP)**2, axis=1))
            floor, level = np.percentile(frame_rms, [10, 90])
            clipping = np.mean(np.abs(sound) >= .985)
            takes.append((sound, clipping, floor / max(level, .001)))
        # Prefer clean audio, with an ordinary duration among this phrase's repeats.
        median = np.median([len(sound) for sound, _, _ in takes])
        representative, _, _ = min(takes, key=lambda t: (
            t[1] > .01, abs(np.log(len(t[0]) / median)) + .4 * t[2] + t[1]))
        model[f"take_{i}"] = (np.clip(representative, -1, 1) * 32767).round().astype("<i2")
    return model, {"train_clips": sum(map(len, groups.values())), "phrases": len(labels)}


def _profile_phrase_count(model):
    fields = {*_PROFILE_FIELDS, "vp_phrase_count"}
    present = fields.intersection(model.files if hasattr(model, "files") else model)
    if not present:  # A legacy phrase-only model.
        return 0
    if present != fields or int(model["vp_phrase_count"].item()) < MIN_PROFILE_PHRASES:
        raise ValueError("Файл профиля голоса неполон. Обучите его заново по сохранённым записям.")
    return int(model["vp_phrase_count"].item())


def profile_status():
    """Active profile count is independent of the number of collected/new phrases."""
    with _LOCK:
        recorded = len(_groups("teacher"))
        path = _model_path("teacher")
        count = 0
        if path.is_file():
            with np.load(path, allow_pickle=False) as model:
                count = _profile_phrase_count(model)
    return {"ready": bool(count), "recordedPhrases": recorded,
            "minimumPhrases": MIN_PROFILE_PHRASES, "trainedPhrases": count}


def _fit_profile(groups, model, report):
    import voice_profile

    try:
        profile, metrics = voice_profile.fit(groups)
    except voice_profile.InsufficientProfileData as exc:
        count = 0
        message = f"Для урока подготовлены записанные реплики ({len(groups)}). {exc}"
        path = _model_path("teacher")
        # A temporary shortage of usable examples must not erase a working profile.
        if path.is_file():
            with np.load(path, allow_pickle=False) as previous:
                count = _profile_phrase_count(previous)
                if count:
                    model.update({key: previous[key] for key in _PROFILE_FIELDS})
                    model["vp_phrase_count"] = previous["vp_phrase_count"]
                    message += " Сохранён предыдущий обученный профиль."
    else:
        count = int(metrics["train_phrases"])
        if count < MIN_PROFILE_PHRASES:
            raise ValueError("Недостаточно фраз для сохранения обученного профиля.")
        model.update({key: profile[key] for key in _PROFILE_FIELDS})
        model["vp_phrase_count"] = np.array(count, dtype=np.int32)
        message = f"Профиль голоса обучен по {count} разным репликам."
    report.update(profileReady=bool(count), profilePhrases=count, profileMessage=message)


def synthesize_profile(text):
    """Speak a supported phrase with the active profile, even if a take also exists."""
    text = _clean_label(text)
    path = _model_path("teacher")
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as model:
        if not _profile_phrase_count(model):
            return None
        profile = {key: model[key] for key in _PROFILE_FIELDS}
    import starter_tts
    import voice_profile
    return voice_profile.apply(profile, starter_tts.synthesize(text))


def train(kind):
    kind = _kind(kind)
    with _TRAIN_LOCK:
        with _LOCK:
            groups = _groups(kind)
        model, report = _fit_classifier(groups) if kind == "learner" else _fit_teacher(groups)
        if kind == "teacher":
            _fit_profile(groups, model, report)
        model["report"] = np.array(json.dumps(report))
        _write_atomic(_model_path(kind), lambda fp: np.savez_compressed(fp, **model))
        return {"kind": kind, "labels": model["labels"].tolist(), **report}


def _invert_magnitude(magnitude):
    """Griffin–Lim reconstruction from the estimated linear-frequency magnitudes."""
    rng = np.random.default_rng(204)
    frames = len(magnitude)
    full_length = (frames - 1) * HOP + FFT
    weights = np.zeros(full_length)
    for offset in range(0, frames * HOP, HOP):
        weights[offset:offset + FFT] += WINDOW ** 2
    weights = np.maximum(weights, 1e-7)
    phase = np.exp(2j * np.pi * rng.uniform(size=magnitude.shape))
    for step in range(33):
        chunks = np.fft.irfft(magnitude * phase, n=FFT, axis=1) * WINDOW
        audio = np.zeros(full_length)
        for offset, chunk in zip(range(0, frames * HOP, HOP), chunks):
            audio[offset:offset + FFT] += chunk
        audio /= weights
        if step < 32:
            estimate = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP] * WINDOW, axis=1)
            phase = estimate / np.maximum(np.abs(estimate), 1e-9)
    audio = audio[FFT // 2:-FFT // 2]
    fade = min(100, len(audio) // 2)
    audio[:fade] *= np.linspace(0, 1, fade)
    audio[-fade:] *= np.linspace(1, 0, fade)
    return .90 * audio / max(float(np.max(np.abs(audio))), 1e-6)


def synthesize(text):
    """Return a recorded take, an older model's reconstruction, or None for unseen lines."""
    text = _clean_label(text)
    path = _model_path("teacher")
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as model:
        labels = model["labels"].tolist()
        if text not in labels:
            return None
        i = labels.index(text)
        if f"take_{i}" in model.files:
            return _pcm_wav(model[f"take_{i}"])
        log_magnitude = model[f"time_{i}"] @ model[f"decoder_{i}"]
    return _wav(_invert_magnitude(np.expm1(np.clip(log_magnitude, 0, 10))))
