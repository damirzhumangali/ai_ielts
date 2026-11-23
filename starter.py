"""Small English lesson vocabulary, acoustic features and constrained speech decoder."""
from __future__ import annotations

import io
import json
import re
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

import dialog
import pronunciation
import travel_lessons
BASE = Path(__file__).resolve().parent
MODEL = BASE / "models/starter_asr.npz"
# Extra frequency hypotheses compete only with considerably stronger evidence.
WARP_MAX_COST = 1.25
WARP_MIN_GAP = .30
WARP_MIN_IMPROVEMENT = .40
INTRO_ERRORS = ["My name Alex.", "I from Almaty."]
NAME_ANSWERS = ["My name is Alex.", "My name is Sam.", "I'm Alex.", "I'm Sam."]
CITY_ANSWERS = ["I am from Almaty.", "I'm from London.", "I'm from Almaty."]
INTRO_LINES = [
    *NAME_ANSWERS, *CITY_ANSWERS,
    "What is your name?", "Where are you from?", "And you?",
    "Could you repeat that?", "Can you repeat?", "Goodbye!",
    *INTRO_ERRORS,
]
PRACTICE_ERRORS = [*INTRO_ERRORS, *dialog.CAFE_PRACTICE_ERRORS]
CAFE_VARIANTS = {
    "cafe_order": ["I'd like tea, please.", "I'd like a coffee to go."],
    "cafe_milk": ["Yes, please.", "No, thanks.", "Yes, thank you.", "No, thank you.", "Without milk, please."],
    "cafe_place": ["To go, thanks."],
}
FRIEND_CITY_LINES = ["My friend is from London.", "She is from London.",
                     "He is from Almaty.", "She is from Almaty."]
AFFIRMATIONS = ("Yes, that's right.", "That's right.", "Yes.")
CONFIRM_COMMANDS = (*AFFIRMATIONS, "Try again.", "No.", "Stop listening.")
CONFIRM_QUESTION = "Is that right?"


def lesson_lines(lesson):
    if lesson in travel_lessons.COURSES:
        return travel_lessons.learner_lines(lesson)
    if lesson == "intro":
        return list(INTRO_LINES)
    if lesson == "cafe":
        variants = [line for lines in CAFE_VARIANTS.values() for line in lines]
        return [*dialog.CAFE_LEARNER_LINES, "Coffee, please.", *dialog.CAFE_PRACTICE_ERRORS,
                "Goodbye!", *variants]
    raise ValueError("Неизвестный урок.")


def candidate_lines(state):
    if state == "voice_confirm":
        return list(CONFIRM_COMMANDS)
    if state == "review_friend_city":
        return list(FRIEND_CITY_LINES)
    if state in travel_lessons.STATES:
        return travel_lessons.examples(state)
    if state in {"done", "cafe_done"}:
        return []
    if state in dialog.CAFE_STATES:
        lines = dialog.cafe_examples(state)
        step = "cafe_milk" if state == "cafe_milk_last" else state
        lines.extend(CAFE_VARIANTS[step])
        if state == "cafe_order":
            lines.append("Coffee, please.")
            lines.extend(dialog.CAFE_PRACTICE_ERRORS)
        elif state == "cafe_place":
            lines.extend(["Milk, please.", "No milk, please.", "Without milk, please."])
        return [*lines, "Goodbye!"]
    interruptions = ["What is your name?", "Where are you from?", "And you?",
                     "Could you repeat that?", "Can you repeat?", "Goodbye!"]
    intro = {
        "name": [*NAME_ANSWERS, INTRO_ERRORS[0]],
        "city": [*CITY_ANSWERS, INTRO_ERRORS[1]],
        "question": [],
    }
    if state not in intro:
        raise ValueError("Неизвестный этап урока.")
    return [*intro[state], *interruptions]


def listening_lines(state):
    lines = candidate_lines(state)
    if state in {"directions_check", "directions_check_bank"}:
        # A clearly spoken opposite turn is useful teaching feedback.
        return list(dict.fromkeys([*lines, "Turn right.", "Turn left.",
                                   "Right at the station.", "Left at the bank."]))
    if state in {"name", "city", "question"}:
        # Let the tutor explain a well-recognized answer to the preceding question.
        # The examples offered on screen still focus on the current question.
        return list(dict.fromkeys([*lines, *NAME_ANSWERS, *CITY_ANSWERS]))
    return lines


ORIGINAL_LINES = list(dict.fromkeys([*INTRO_LINES, *lesson_lines("cafe")]))
ADDITIONAL_LESSONS = [lesson_lines(course) for course in travel_lessons.COURSES] + [FRIEND_CITY_LINES]
LEARNER_LINES = list(dict.fromkeys(ORIGINAL_LINES + [
    line for lines in ADDITIONAL_LESSONS for line in lines
]))


def acoustic_vocabulary(candidates):
    # Preserve the calibrated competition in the original lessons. A new lesson
    # competes against its other steps as well, including the opposite turn.
    if candidates is None:
        return LEARNER_LINES
    if tuple(candidates) == CONFIRM_COMMANDS:
        # The teacher's question sounds close to the affirmative command.
        return [*LEARNER_LINES, CONFIRM_QUESTION, *CONFIRM_COMMANDS, "Nine.", "Go."]
    extra = set(candidates).difference(ORIGINAL_LINES)
    if not extra:
        return ORIGINAL_LINES
    vocabulary = ORIGINAL_LINES.copy()
    for lines in ADDITIONAL_LESSONS:
        if extra.intersection(lines):
            vocabulary.extend(lines)
    return list(dict.fromkeys(vocabulary))


LEXICON = {
    "hi":"hh ay", "what's":"w ah t s", "what":"w ah t", "your":"y ao r",
    "name":"n ey m", "nice":"n ay s", "to":"t ax", "meet":"m iy t", "you":"y uw",
    "where":"w eh r", "are":"aa r", "from":"f r ah m", "now":"n aw", "ask":"ae s k",
    "me":"m iy", "my":"m ay", "or":"ao r", "i'm":"ay m", "i":"ay",
    "am":"ae m", "talking":"t ao k ih ng", "with":"w ih th", "goodbye":"g uh d b ay",
    "is":"ih z", "sam":"s ae m", "london":"l ah n d ax n", "try":"t r ay",
    "saying":"s ey ih ng", "alex":"ae l ih k s", "almaty":"aa l m aa t iy",
    "and":"ae n d", "could":"k uh d", "can":"k ae n", "repeat":"r ih p iy t", "that":"dh ae t",
    "hello":"hh ax l ow", "would":"w uh d", "i'd":"ay d", "like":"l ay k",
    "a":"ax", "coffee":"k ao f iy", "drink":"d r ih ng k", "milk":"m ih l k",
    "for":"f ao r", "here":"hh ih r", "go":"g ow", "thank":"th ae ng k",
    "order":"ao r d er", "will":"w ih l", "be":"b iy", "ready":"r eh d iy",
    "soon":"s uw n", "tea":"t iy", "please":"p l iy z", "no":"n ow",
    "problem":"p r aa b l ax m", "want":"w aa n t",
    "yes":"y eh s", "thanks":"th ae ng k s", "without":"w ih th aw t",
    "again":"ax g eh n", "at":"ae t", "bag":"b ae g", "bank":"b ae ng k", "day":"d ey",
    "do":"d uw", "dollars":"d aa l er z", "five":"f ay v", "friend":"f r eh n d",
    "hat":"hh ae t", "have":"hh ae v", "he":"hh iy", "help":"hh eh l p",
    "how":"hh aw", "i'll":"ay l", "it":"ih t", "key":"k iy", "left":"l eh f t",
    "many":"m eh n iy", "much":"m ah ch", "need":"n iy d", "night":"n ay t",
    "nights":"n ay t s", "on":"aa n", "one":"w ah n", "reservation":"r eh z er v ey sh ax n",
    "right":"r ay t", "room":"r uw m", "she":"sh iy", "station":"s t ey sh ax n",
    "stay":"s t ey", "take":"t ey k", "ten":"t eh n", "that's":"dh ae t s",
    "the":"dh ax", "this":"dh ih s", "turn":"t er n", "two":"t uw", "under":"ah n d er",
    "way":"w ey", "we":"w iy", "welcome":"w eh l k ax m", "which":"w ih ch",
}


def phones(text):
    result = []
    for token in re.findall(r"[a-z]+(?:'[a-z]+)?|[.!?,:;]", text.lower().replace("’", "'")):
        if token in LEXICON:
            result.extend(LEXICON[token].split())
        elif token.isalpha() or "'" in token:
            result.extend(pronunciation.pronunciation(token))
        elif result and result[-1] != "pau":
            result.append("pau")
    return result[:-1] if result and result[-1] == "pau" else result


def read_wav(data, max_seconds=10):
    try:
        with wave.open(io.BytesIO(data), "rb") as f:
            rate, frames = f.getframerate(), f.getnframes()
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or not 8000 <= rate <= 48000 or not 0 < frames <= max_seconds*rate:
                raise ValueError(f"Нужен моно WAV PCM16, до {max_seconds} секунд.")
            raw = f.readframes(frames)
            if len(raw) != frames * 2:
                raise ValueError("Неполная запись WAV.")
            x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("Не удалось прочитать WAV.") from exc
    if rate != 16000:
        x = np.interp(np.arange(0, len(x), rate/16000), np.arange(len(x)), x).astype(np.float32)
    return x


@lru_cache(maxsize=1)
def _filterbank():
    bins = np.linspace(0, 8000, 257)
    edges = 700 * (np.exp(np.linspace(np.log1p(60/700), np.log1p(7600/700), 30)) - 1)
    filters = np.maximum(0, np.minimum((bins[:, None]-edges[:-2]) / np.diff(edges)[:-1],
                                       (edges[2:]-bins[:, None]) / np.diff(edges)[1:]))
    dct = np.cos(np.pi * (np.arange(28)[:, None]+.5) * np.arange(1, 14) / 28)
    return filters.astype('f'), dct.astype('f')


@lru_cache(maxsize=4)
def _warped_filters(factor):
    filters, _ = _filterbank()
    # Warp the spectral envelope around 4 kHz while retaining DC and Nyquist.
    # Scatter interpolation weights onto the original FFT bins once per bank.
    bins = np.arange(len(filters))
    middle, last = len(filters) // 2, len(filters) - 1
    source = np.interp(bins, [0, middle, last], [0, middle * factor, last])
    left = np.minimum(source.astype(int), last - 1)
    weight = (source - left)[:, None]
    warped = np.zeros_like(filters)
    np.add.at(warped, left, filters * (1 - weight))
    np.add.at(warped, left + 1, filters * weight)
    return warped


def _spectrum(x):
    emphasized = np.r_[x[:1], x[1:] - .96*x[:-1]]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(emphasized, (200, 200)), 400)[::160]
    return abs(np.fft.rfft(frames*np.hanning(400), n=512))**2


def _features_from_spectrum(spectrum, warp=1.0):
    filters, dct = _filterbank()
    if warp != 1.0:
        filters = _warped_filters(warp)
    mel = np.log(np.maximum(spectrum @ filters, 1.e-8))
    energy = np.log(np.maximum(spectrum.sum(1), 1.e-8))
    cepstra = np.column_stack([mel @ dct, energy-np.percentile(energy, 85)])
    padded = np.pad(cepstra, ((4, 4), (0, 0)), mode="edge")
    return np.concatenate([padded[o:o+len(cepstra)] for o in [0, 2, 4, 6, 8]], axis=1).astype('f')


def features(x):
    return _features_from_spectrum(_spectrum(x))


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def available():
    return all(path.is_file() for path in (MODEL, BASE/"models/starter_tts.npz",
                                           BASE/"models/starter_gate.json"))


def synthesize(text):
    from starter_tts import synthesize as say
    return say(text)


def acoustic_scores(x, m):
    return _score_features(features(x), m)


def _score_features(frames, m):
    z = np.clip((frames-m["mean"])/m["scale"], -7, 7)
    logits = np.maximum(0, z @ m["w1"] + m["b1"]) @ m["w2"] + m["b2"]
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def _sequence_scores(scores, layout, lengths, sil):
    # A vowel or consonant must account for at least two 10 ms frames. With
    # one frame, a short unrelated word could "explain" a whole cafe sentence.
    best = np.full(layout.shape, -1.e5)
    best[:, 0] = scores[0, layout[:, 0]]
    advance = np.empty_like(best)
    for frame in scores[1:]:
        advance[:, 0] = -1.e5
        advance[:, 1:] = best[:, :-1] + .55
        best = np.maximum(np.maximum(best, advance) + frame[layout], best + frame[sil] - .22)
    return (best[np.arange(len(lengths)), lengths - 1] - .55 * (lengths - 1)) / len(scores)


def path_score(scores, ids, sil):
    path = np.repeat(ids, 2)
    return float(_sequence_scores(scores, path[None, :], np.array([len(path)]), sil)[0])


@lru_cache(maxsize=24)
def _layouts(candidates, labels):
    index = {p: i for i, p in enumerate(labels)}
    alternatives = {
        "Where are you from?": "w eh r er y ax f r ah m".split(),
        "And you?": "ax n y uw".split(),
        "I would like a coffee.": phones("I'd like a coffee."),
    }
    names, sequences = [], []
    for text in candidates:
        base = phones(text)
        options = [base]
        if "pau" in base:
            options.append([p for p in base if p != "pau"])
        if text in alternatives:
            options.append(alternatives[text])
        for option in options:
            names.append(text)
            sequences.append(np.repeat([index[p] for p in option], 2))
    lengths = np.array([len(seq) for seq in sequences])
    layout = np.full((len(sequences), max(lengths)), index["pau"])
    for i, seq in enumerate(sequences):
        layout[i, :len(seq)] = seq
    return names, layout, lengths, index["pau"]


def rank(scores, candidates, labels):
    names, layout, lengths, sil = _layouts(tuple(candidates), tuple(labels))
    best = {}
    for phrase, value in zip(names, _sequence_scores(scores, layout, lengths, sil)):
        best[phrase] = max(best.get(phrase, -1.e5), float(value))
    return sorted(((value, phrase) for phrase, value in best.items()), reverse=True)


# The cashier asks this question aloud. Its beginning is also a learner choice.
TEACHER_ONLY_LINES = ("For here or to go?",)


def _phrase_match(scores, labels, vocabulary):
    sil = labels.index("pau")
    active = np.flatnonzero(np.argmax(scores, axis=1) != sil)
    if len(active) < 8:
        return None
    scores = scores[max(0, active[0]-2):active[-1]+3]
    ranked = rank(scores, [*vocabulary, *TEACHER_ONLY_LINES], labels)
    first = ranked[0]
    same_answer = next((group for group in (("I am from Almaty.", "I'm from Almaty."), AFFIRMATIONS)
                        if first[1] in group), ())
    second = next(item for item in ranked[1:] if item[1] not in same_answer)
    gap = first[0] - second[0]
    relative = scores.max(1).mean() - first[0]
    return first[1], float(relative), float(gap)


def match_audio(x, vocabulary=None):
    if len(x) < 1800 or np.max(np.abs(x)) < .006 or not MODEL.exists():
        return None
    model = _model()
    labels = model["labels"].tolist()
    spectrum = _spectrum(x)

    def match(warp):
        frames = _features_from_spectrum(spectrum, warp)
        return _phrase_match(_score_features(frames, model), labels,
                             LEARNER_LINES if vocabulary is None else vocabulary)

    original = match(1.)
    if original is None or (original[1] <= WARP_MAX_COST and original[2] >= WARP_MIN_GAP):
        return original
    # A speaker-normalized reading must improve on the original *and* win against
    # every phrase at both adjacent frequency scales. Each view must pass the
    # stricter recovery gates, measured on short held-out validation excerpts.
    cost_limit = min(WARP_MAX_COST, original[1] - WARP_MIN_IMPROVEMENT)
    recovered = []
    for edge, inner in ((.85, .90), (1.15, 1.10)):
        matches = []
        for warp in (edge, inner):
            result = match(warp)
            if result is None or result[1] > cost_limit or result[2] < WARP_MIN_GAP:
                break
            matches.append(result)
        if len(matches) == 2 and matches[0][0] == matches[1][0]:
            recovered.append((matches[0][0], max(m[1] for m in matches),
                              min(m[2] for m in matches)))
    if len(recovered) == 1:
        return recovered[0]
    return original


def _reduce_edge_noise(x, background):
    # Estimate room noise only from margins that were outside the speaking turn.
    size, hop = 320, 160
    win = np.sqrt(np.hanning(size))
    windows = np.lib.stride_tricks.sliding_window_view
    noise = np.abs(np.fft.rfft(windows(background, size)[::hop] * win)) ** 2
    baseline = np.median(noise, axis=0) / np.log(2)
    padded = np.pad(x, (hop, hop + (-len(x) % hop)))
    spectrum = np.fft.rfft(windows(padded, size)[::hop] * win)
    gain = np.maximum(.035, 1 - 1.5 * baseline / np.maximum(np.abs(spectrum)**2, 1.e-12))
    frames = np.fft.irfft(spectrum * gain) * win
    restored = np.zeros_like(padded)
    for i, frame in enumerate(frames):
        restored[i * hop:i * hop + size] += frame
    return restored[hop:hop + len(x)]


def prepare_mic(x):
    """Trim long edge pauses and raise quiet speech to usable recording levels."""
    if len(x) < 1800:
        return None
    x = x - np.median(x)
    hop = 160  # 10 ms at the decoder's input rate
    blocks = np.pad(x, (0, -len(x) % hop)).reshape(-1, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    # Use sustained energy. A single click or a constant DC offset is not speech.
    top = np.sort(rms)[-8:]
    level = float(np.median(top))
    if level < .00025:
        return None
    floor = float(np.percentile(rms, 15))
    if level < 1.65 * floor:
        return None
    active = np.flatnonzero(rms >= max(level * .035, min(2.4 * floor, level * .20), .00010))
    if len(active) < 8:
        return None
    # Retain edge consonants and leave normal tightly cut utterances alone.
    left = max(0, int(active[0]) - 12) * hop if active[0] > 25 else 0
    right = min(len(x), (int(active[-1]) + 13) * hop) if len(rms) - active[-1] > 25 else len(x)
    margins = np.concatenate([x[:left], x[right:]])
    x = x[left:right]
    if len(margins) >= 4000 and floor > .00015:
        x = _reduce_edge_noise(x, margins)
    # Apply gain only to quiet recordings. Ordinary levels keep the training scale.
    if level < .035:
        x = x * min(200., .07 / level)
    return x


def recognize(data, candidates=None, *, vocabulary=None, max_cost=None):
    x = prepare_mic(read_wav(data))
    if x is None:
        return {"text":"", "confidence":0.0, "reason":"silence"}
    match = match_audio(x, acoustic_vocabulary(candidates) if vocabulary is None else vocabulary)
    result = recognition_result(match, candidates, max_cost)
    if (not result["text"] and candidates is not None and tuple(candidates) == CONFIRM_COMMANDS
            and len(x) <= 24000):
        import word_dictation
        return word_dictation.short_confirmation(x, acoustic_vocabulary(candidates)) or result
    return result


def recognition_result(match, candidates, max_cost=None):
    """Apply the lesson gates to an already ranked recording."""
    missed = {"text":"", "confidence":0.0, "reason":"unrecognized"}
    if match is None:
        return missed
    text, relative, gap = match
    if text in TEACHER_ONLY_LINES:
        return {**missed, "reason":"teacher_echo"}
    # Filter after scoring the wider vocabulary, so a recording from another
    # step is not forced into the nearest allowed answer.
    if candidates is not None and text not in candidates:
        return missed
    settings = json.loads((BASE / "models/starter_gate.json").read_text())
    cost_limit = settings["max_cost"] if max_cost is None else min(max_cost, settings["max_cost"])
    margin = settings["min_margin"]
    if text in ("Yes.", "No.") and candidates is not None and tuple(candidates) == CONFIRM_COMMANDS:
        margin = max(margin, .53)
    if relative > cost_limit or gap < margin:
        # A near miss is a transcript proposal only. It is never auto-submitted.
        if (cost_limit < relative <= cost_limit * 1.10
                and gap >= max(.18, 3 * settings["min_margin"])):
            missed["suggestion"] = text
        return missed
    # A ranking indicator only; no claim of probability calibration.
    return {"text":text, "confidence":round(float(np.clip(.5+.6*gap, .5, .98)), 3)}
