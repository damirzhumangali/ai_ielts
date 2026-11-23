"""Russian microphone recognition, including a speaker's explicitly enrolled phrases."""
from functools import lru_cache
from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np

import ru_ctc
import ru_letter_beam
import ru_open_decoder
import ru_lesson_consensus
import ru_letters
import ru_question_delivery
import ru_question_language
import ru_stable_question
import ru_word_acoustic
import ru_word_lm
import starter


MODEL = Path(__file__).resolve().parent / "models" / "russian_voice.npz"
FRAMES = 48
BAND = 7
MAX_PHRASES = 64
MAX_SAMPLES = 3


def _extract(samples):
    """Preserve the phonetic sequence while reducing speaker gain and microphone coloration."""
    samples = starter.prepare_mic(samples)
    if samples is None:
        return None
    chunks = np.pad(samples, (0, -len(samples) % 160)).reshape(-1, 160)
    rms = np.sqrt(np.mean(chunks * chunks, axis=1))
    active = np.flatnonzero(rms > max(.0002, .045 * np.percentile(rms, 95)))
    if len(active) < 10:
        return None
    samples = samples[max(0, active[0] - 4) * 160:(active[-1] + 5) * 160]
    if len(samples) < 2600:
        return None
    spectrum = starter._spectrum(samples)
    filters, dct = starter._filterbank()
    powers = spectrum @ filters
    # The synthetic source contains digital silence. A relative floor avoids
    # treating the microphone noise floor as an identifying speech feature.
    floor = max(1.e-8, np.percentile(powers, 99.5) * 1.5e-4)
    banks = np.log(np.maximum(powers, floor))
    cepstra = (banks @ dct[:, :12]) / np.sqrt(filters.shape[1] / 2)
    loudness = np.log(np.maximum(spectrum.sum(axis=1), 1.e-8))
    speech = loudness > np.percentile(loudness, 85) - 5
    centered = cepstra - np.median(cepstra[speech], axis=0)
    centered /= np.array([6, 4.5, 4, 3.7, 3.4, 3, 2.8, 2.6, 2.4, 2.2, 2, 2])
    centered = np.column_stack((centered, np.maximum(loudness - np.percentile(loudness, 85), -8) / 3))
    # A narrow average preserves consonants on long phrases and stabilizes short ones.
    width = max(1, round(len(centered) / FRAMES))
    padded = np.pad(centered, ((width // 2, width - width // 2 - 1), (0, 0)), mode="edge")
    blurred = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0).mean(axis=-1)
    positions = np.linspace(0, len(blurred) - 1, FRAMES)
    low = positions.astype(int)
    fraction = (positions - low)[:, None]
    high = np.minimum(low + 1, len(blurred) - 1)
    frames = blurred[low] * (1 - fraction) + blurred[high] * fraction
    return np.clip(frames, -4, 4).astype(np.float32), len(samples) / 16000


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def phrases():
    return tuple(_model()["phrases"].tolist())


def _phrase(text):
    if not isinstance(text, str) or len(text) > 120:
        raise ValueError("Введи русскую фразу длиной до 120 символов.")
    text = re.sub(" +", " ", unicodedata.normalize("NFC", text).strip())
    if not re.fullmatch(r"[А-Яа-яЁёA-Za-z0-9 ,.'’!?«»—-]+", text) or not re.search("[А-Яа-яЁё]", text):
        raise ValueError("Введи текст произнесённой русской фразы в одну строку.")
    return _transcript_key(text), text


def _transcript_key(text):
    return " ".join(re.findall("[а-яa-z0-9]+", text.casefold().replace("ё", "е")))


def _personal_path():
    root = Path(os.environ.get("VOICE_DATA_DIR") or Path(__file__).resolve().parent)
    return root / "recordings" / "russian" / "phrases.sqlite3"


def enrolled_phrases():
    path = _personal_path()
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as db:
        if not _has_samples_table(db):
            return []
        return [row[0] for row in db.execute("SELECT text FROM samples GROUP BY phrase ORDER BY phrase")]


def enroll(text, wav):
    """Remember up to three distinct recordings per key, without retaining raw audio."""
    key, text = _phrase(text)
    if not isinstance(wav, (bytes, bytearray, memoryview)):
        raise ValueError("Нужна запись WAV PCM16.")
    sound = starter.read_wav(wav, max_seconds=8)
    pair = _extract(sound)
    if pair is None:
        raise ValueError("В записи не слышно речи. Произнеси фразу ещё раз.")
    frames, seconds = pair
    from voice_profile import _pitch_hz
    if _pitch_hz(sound) is None or np.median(np.std(frames, axis=0)) < .14:
        raise ValueError("Не удалось выделить голос. Запиши фразу ещё раз.")
    features = frames.astype("<f4").tobytes()
    fingerprint = sha256(features).hexdigest()
    path = _personal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS samples (phrase TEXT, text TEXT, fingerprint TEXT UNIQUE, "
                   "frames BLOB NOT NULL, seconds REAL NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        dup = db.execute("SELECT phrase FROM samples WHERE fingerprint = ?", (fingerprint,)).fetchone()
        count, existing_text = db.execute("SELECT count(*), min(text) FROM samples WHERE phrase = ?", (key,)).fetchone()
        if dup:
            if dup[0] == key:
                return {"text": existing_text, "samples": count}
            raise ValueError("Этой записи уже присвоена другая фраза.")
        if count >= MAX_SAMPLES:
            raise ValueError("Для этой фразы уже сохранены три записи.")
        if not count and db.execute("SELECT count(DISTINCT phrase) FROM samples").fetchone()[0] >= MAX_PHRASES:
            raise ValueError("Сохранено 64 фразы. Удали одну, чтобы добавить новую.")
        db.execute("INSERT INTO samples VALUES (?, ?, ?, ?, ?)",
                   (key, existing_text or text, fingerprint, features, seconds))
    return {"text": existing_text or text, "samples": count + 1}


def forget(text):
    key, _ = _phrase(text)
    path = _personal_path()
    if not path.exists():
        return False
    with closing(sqlite3.connect(path)) as db, db:
        if not _has_samples_table(db):
            return False
        return bool(db.execute("DELETE FROM samples WHERE phrase = ?", (key,)).rowcount)


def _has_samples_table(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='samples'").fetchone() is not None


def _personal():
    path = _personal_path()
    if not path.exists():
        return None
    with closing(sqlite3.connect(path)) as db:
        if not _has_samples_table(db):
            return None
        rows = db.execute("SELECT text, frames, seconds FROM samples ORDER BY phrase, rowid").fetchall()
    if not rows:
        return None
    names, blobs, seconds = zip(*rows)
    phrases, labels = np.unique(names, return_inverse=True)
    frames = np.stack([np.frombuffer(blob, "<f4").reshape(FRAMES, -1) for blob in blobs])
    return {"phrases": phrases, "labels": labels, "frames": frames, "squares": (frames * frames).sum(axis=2),
            "seconds": np.array(seconds)}


def _template_scores(frames, seconds, model):
    templates = model["frames"]
    norms = (frames * frames).sum(axis=1)
    squared = model["squares"][:, :, None] + norms[None, None, :] - 2 * (templates @ frames.T)
    cost = np.maximum(squared / frames.shape[1], 0)
    count, length, _ = cost.shape
    distance = np.full((count, length + 1, length + 1), np.inf, dtype=np.float32)
    distance[:, 0, 0] = 0
    # Evaluate whole diagonals at once. Diagonal steps cover one frame in each recording.
    for total in range(2, 2 * length + 1):
        left = np.arange(max(1, total - length, (total - BAND + 1) // 2),
                         min(length, total - 1, (total + BAND) // 2) + 1)
        right = total - left
        local = cost[:, left - 1, right - 1]
        single = np.minimum(distance[:, left - 1, right], distance[:, left, right - 1])
        distance[:, left, right] = np.minimum(distance[:, left - 1, right - 1] + 2 * local,
                                              single + local + .08)
    duration = np.abs(np.log(seconds / model["seconds"]))
    return distance[:, -1, -1] / (2 * length) + .7 * np.maximum(duration - .25, 0)


def _scores(frames, seconds, model):
    template_score = _template_scores(frames, seconds, model)
    score = np.full(len(model["phrases"]), np.inf)
    np.minimum.at(score, model["labels"], template_score)
    return score


def _template_result(pair):
    model = _model()
    costs = _scores(*pair, model)
    # A personal pronunciation and a bundled one can refer to the same phrase.
    options = {_phrase(str(name))[0]: (float(cost), str(name), False, False)
               for name, cost in zip(model["phrases"], costs)}
    personal = _personal()
    if personal is not None:
        sample_costs = _template_scores(*pair, personal)
        for label, name in enumerate(personal["phrases"]):
            key, name = _phrase(str(name))
            matches = np.sort(sample_costs[personal["labels"] == label])
            cost = matches[0]
            if key not in options or cost < options[key][0]:
                confirm = len(matches) < 2 or matches[1] > .10
                options[key] = (float(cost), name, confirm, True)
    (best, text, needs_confirmation, personal_hit), second = sorted(options.values())[:2]
    runner_up = second[0]
    margin = (runner_up - best) / max(runner_up, .001)
    limit, auto_limit, min_margin = model["thresholds"]
    if personal_hit:
        limit = .28
        min_margin = .16
    if best > limit or margin < min_margin:
        return {"text": "", "confidence": 0., "reason": "unknown"}
    confidence = np.clip(1 - .55 * best / limit + .20 * min(margin, .6), .01, .99)
    return {"text": text, "confidence": round(float(confidence), 3),
            "source": "personal" if personal_hit else "phrase",
            "confirm": bool(needs_confirmation or best > auto_limit or margin < .18)}


def recognize(wav, *, checking=False):
    """Use full-utterance evidence for familiar phrases and word evidence for new ones."""
    if not isinstance(wav, (bytes, bytearray, memoryview)):
        raise ValueError("Нужна запись WAV PCM16.")
    samples = starter.read_wav(wav, max_seconds=18)
    pair = _extract(samples)
    if pair is None:
        return {"text":"", "confidence":0., "reason":"silence"}
    familiar = _template_result(pair)
    if familiar.get("source") == "personal":
        return familiar
    if familiar.get("text") and not familiar["confirm"] and familiar["confidence"] >= .94:
        return familiar
    if checking:
        return familiar

    frames, observed = ru_word_acoustic.analysis(samples)
    phones = ru_ctc.scores(observed)
    known = _word_result(frames, phones, familiar)
    if known.get("text") and (known.get("firstPass") or
            (not known.get("confirm") and known["confidence"] >= .94)):
        return known
    letters = ru_letter_beam.propose(observed, phones)
    if letters and letters.get("firstPass") and not known.get("text"):
        return ru_question_delivery.restore(letters, samples)
    earlier = known
    if letters:
        if known.get("text") and _transcript_key(known["text"]) != _transcript_key(letters["text"]):
            earlier = {**letters, "confirm": True, "firstPass": False}
        else:
            earlier = letters
    if earlier.get("firstPass") or observed is None or phones is None:
        return earlier

    primary, phone_view = ru_letters.both_scores(observed[::2], ru_open_decoder.acoustic_model())
    lesson = ru_lesson_consensus.propose(observed, phones, context_letters=primary, context_phones=phone_view)
    if lesson:
        return lesson
    stable = ru_stable_question.propose(observed, primary, phone_view, ru_open_decoder.acoustic_model())
    if stable:
        return stable
    fresh = ru_open_decoder.propose(observed, phones, earlier, primary, phone_view)
    result = _merge_open_result(earlier, fresh)
    return ru_question_delivery.restore(result, samples) if fresh else result


def _merge_open_result(earlier, candidate):
    """A disputed automatic send needs the open model's additional word-level verification."""
    if candidate is None:
        return earlier
    fresh = candidate.copy()
    verified = fresh.pop("verifiedWords", False) and fresh.get("firstPass") and not fresh.get("confirm")
    if (earlier.get("text") and _transcript_key(earlier["text"]) != _transcript_key(fresh["text"])
            and not verified):
        return {**fresh, "confirm": True, "firstPass": False}
    return fresh


def _word_result(frames, phones, familiar):
    grammar = ru_word_acoustic.recognize_from_scores(frames)
    temporal = ru_ctc.propose(phones, frames)
    candidates = [item for item in (grammar, temporal, familiar) if item and item.get("text")]
    if grammar.get("text") and temporal and _transcript_key(grammar["text"]) == _transcript_key(temporal["text"]):
        first = bool(grammar.get("firstPass") or temporal.get("firstPass"))
        return {**grammar, "source":"ru-consensus", "confidence":.96 if first else .85,
                "confirm":not first, "firstPass":first}
    broad = ru_word_lm.propose(frames, ctc_frames=phones)
    if broad:
        candidates.append(broad)
    if not candidates:
        return familiar
    best = _select_words(candidates)
    if best.get("firstPass") and best.get("source") in ("ru-word-acoustic", "ru-word-lm"):
        words = ru_question_language.acoustic_words(best["text"])
        # Short unconstrained questions have little context to distinguish
        # similar-sounding statements. Check them against the other network
        # with its question grammar switched off.
        limit = .18 if best["source"] == "ru-word-lm" and len(words) <= 2 else .55
        if ru_ctc.free_phone_disagreement(phones, words) > limit:
            return {**best, "confirm":True, "firstPass":False}
    return best


def _select_words(candidates):
    """A conflict between independent reconstructions should trigger a read-back."""
    ranked = sorted(candidates, key=lambda item:(bool(item.get("firstPass")), item["confidence"]), reverse=True)
    best = ranked[0]
    if any(_transcript_key(item["text"]) != _transcript_key(best["text"]) for item in ranked[1:]):
        return {**best, "confirm":True, "firstPass":False}
    return best
