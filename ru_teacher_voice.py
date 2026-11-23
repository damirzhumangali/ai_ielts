"""Local Russian unit selection over aligned recordings of a single speaker."""
from functools import lru_cache
from pathlib import Path
import re
import wave

import numpy as np

import ru_word_acoustic
import russian_synthesis
import starter_tts

MODEL = Path(__file__).resolve().parent / "models" / "ru_teacher_voice.npz"
_CLIPS = {"привет!": 466968, "спасибо!": 374869, "ты готов?": 882070, "как тебя зовут?": 370366}


@lru_cache(maxsize=len(_CLIPS))
def _whole_recording(sentence_id):
    path = MODEL.parent.parent / "data" / "ru_teacher_lines" / f"{sentence_id}.wav"
    if not path.is_file():
        return None
    with wave.open(str(path)) as src:
        return np.frombuffer(src.readframes(src.getnframes()), "<i2")


def word_phones(word):
    if word == "в":
        return [("в", 0)]
    phones = russian_synthesis._phones(ru_word_acoustic._ACCENTS.get(word, word))
    return [(p.sound, int(p.soft) + 2 * int(p.stress)) for p in phones]


@lru_cache(maxsize=1)
def _bank():
    with np.load(MODEL, allow_pickle=False) as archive:
        model = {name: archive[name] for name in archive.files}
    return model, starter_tts._pairs(model)


def render(text, tone):
    if not MODEL.is_file():
        return russian_synthesis.render(text, tone)
    text = re.sub(r"\d+", russian_synthesis._number, text.lower())
    pieces = []
    contour, duration, pause_scale, _ = starter_tts._COACH_PROFILES[tone]
    for clause, mark in re.findall(r"([^.!?,:;…]+)([.!?,:;…]*)", text):
        pause = .21 if re.search(r"[.!?…]", mark) else .09
        silence = np.zeros(round(starter_tts.RATE * pause * pause_scale), "<i2")
        sentence_id = _CLIPS.get(clause.strip() + mark)
        recorded = _whole_recording(sentence_id) if sentence_id else None
        if recorded is not None:
            # The same speaker recorded the unit bank and these complete takes.
            pieces.extend((recorded, silence))
            continue
        words = re.findall(r"[а-яё\u0301]+", clause)
        phones = [p for word in words for p in word_phones(word)]
        if not phones:
            continue
        model, index = _bank()
        symbols = [p[0] for p in phones]
        bridged = starter_tts._bridge_missing_pairs(symbols, index)
        detail = [0]
        pos = 0
        for symbol in bridged:
            if pos < len(phones) and phones[pos][0] == symbol:
                detail.append(phones[pos][1])
                pos += 1
            else:
                detail.append(0)
        detail.append(0)
        units = starter_tts._select(bridged, model, index, np.asarray(detail))
        sound = starter_tts._render_units(units, model)
        # Human units retain their local stress. Use the same phrase contour
        # and duration control as English for the assembled sentence.
        sound = starter_tts._coach_prosody(sound, " ".join(words), mark, contour, duration)
        pieces.extend((sound, silence))
    if not pieces:
        return russian_synthesis.render(text, tone)
    return np.concatenate(pieces[:-1])
