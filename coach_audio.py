"""Local microphone analysis for the bilingual IELTS tutor."""
import io
import wave

import numpy as np

import english_word_segments
import english_spelling
import english_answer_support
import english_detail_acoustic
import english_extended_speech
import english_passage
from ielts_practice import ANSWER_LIMIT
import coach_language_id
import learned_dialogue
import russian_voice
import speaking_coach
import starter
import talk_recognition
import word_dictation


RATE = 16000
FRAME = 320
LONG_SECONDS = 123
SHORT_SECONDS = 93


def activity(samples):
    """Return intervals in samples. Ignore leading/trailing room sound and isolated clicks."""
    padded = np.pad(samples, (0, -len(samples) % FRAME))
    blocks = padded.reshape(-1, FRAME)
    centered = blocks - blocks.mean(1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * np.hanning(FRAME), axis=1)) ** 2
    # Energy in the voice band. A room fan or mains hum can be louder than quiet speech.
    level = np.sqrt(np.sum(power[:, 3:76], axis=1)) / FRAME
    floor = np.percentile(level, 12)
    # A learner may say only a few words in a two-minute recording. Use the
    # median of the loudest 160 ms so that silence cannot hide that reply.
    sustained = min(8, len(level))
    peak = np.median(np.partition(level, -sustained)[-sustained:])
    if peak < .00012 or peak < 1.55 * floor:
        return []
    threshold = max(.00012, peak * .033, min(2.7 * floor, .55 * peak))
    voiced = (level > threshold)
    # A single impulse or electrical pop is insufficient evidence of a syllable.
    active = np.flatnonzero(np.convolve(voiced.astype(int), np.ones(5, int), "full")[2:2+len(voiced)] >= 3)
    if not len(active):
        return []
    islands = np.split(active, np.flatnonzero(np.diff(active) > 11) + 1)
    return [(int(part[0]) * FRAME, min(len(samples), int(part[-1] + 1) * FRAME))
            for part in islands if (part[-1] - part[0] + 1) * FRAME >= RATE * .12]


def timing(samples, intervals):
    gaps = [(begin - end) / RATE for (_, end), (begin, _) in zip(intervals, intervals[1:])]
    span = (intervals[-1][1] - intervals[0][0]) / RATE if intervals else 0.
    return {"durationSeconds": round(len(samples) / RATE, 2), "spanSeconds": round(span, 2),
            "speakingSeconds": round(sum(end - start for start, end in intervals) / RATE, 2),
            "longPauses": sum(gap >= 1. for gap in gaps), "longestPauseSeconds": round(max(gaps, default=0.), 2),
            "speechDetected": bool(intervals)}


def wave_bytes(samples):
    encoded = io.BytesIO()
    with wave.open(encoded, "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes())
    return encoded.getvalue()


def phrases(intervals):
    """Cut at real pauses. A long continuous stretch stays intact and can be reviewed as audio."""
    groups = []
    for start, end in intervals:
        if groups and start - groups[-1][1] < .48 * RATE and end - groups[-1][0] < 12 * RATE:
            groups[-1] = (groups[-1][0], end)
        else:
            groups.append((start, end))
    return groups


def _english(wav, examples, checking, *, verify_origin=False):
    if checking:
        return starter.recognize(wav, candidates=starter.CONFIRM_COMMANDS)
    return talk_recognition.recognize(wav, examples, learned_dialogue.recent_questions(24),
                                      verify_origin=verify_origin, practice_answer=True)


def _ready(result):
    return bool(result.get("text") and not result.get("confirm")
                and (result.get("firstPass") is True or result.get("confidence", 0) >= .94))


def _one(wav, language, examples, checking, bilingual, samples=None, *, verify_origin=False):
    def hear(lang):
        result = (russian_voice.recognize(wav, checking=checking) if lang == "ru"
                  else _english(wav, examples, checking, verify_origin=verify_origin))
        return {**result, "heardLanguage": lang} if result.get("text") else result

    detected = coach_language_id.language(samples) if bilingual and not checking and samples is not None else None
    first_lang = detected or language
    first = hear(first_lang)
    # When the recording clearly identifies its language, a coincidental match
    # in the other language should never become the learner's answer.
    if detected or not bilingual or first.get("reason") == "silence" or _ready(first):
        return first
    second = hear("ru" if language == "en" else "en")
    if _ready(second):
        return second
    if first.get("text") or not second.get("text"):
        return first
    # Uncertain words in a second language always need the learner's confirmation.
    return {**second, "confirm": True, "firstPass": False}


def _continuous_answer(samples, language, bilingual, *, minimum=4.5):
    """Read the whole spoken answer, including windows after a mid-answer pause."""
    if len(samples) < minimum * RATE or (language != "en" and not bilingual):
        return None
    sound = starter.prepare_mic(samples)
    if sound is None or len(sound) < minimum * RATE:
        return None
    if bilingual:
        probability_ru = coach_language_id.developed_probability(sound)
        if (probability_ru is None or probability_ru >= .5
                or (language != "en" and probability_ru > .05)):
            return None
    if english_extended_speech.MODEL.is_file():
        items = []
        decoded = False
        previous_error = False
        spans = activity(sound) if len(sound) > english_passage.MAX else ()
        voiced = english_passage.speech_with_pauses(sound, spans) if spans else sound
        if voiced is not sound:
            sound, spans = voiced, activity(voiced)
        for begin, end, overlap in english_passage.windows(sound, spans):
            observed = english_spelling.observations(sound[begin:end])
            try:
                raw = english_extended_speech.recognize(observed)
            except (OSError, RuntimeError) as error:
                # A missing window must remain visible in the editable recording.
                # A second consecutive failure can indicate an unavailable worker.
                items.append(({}, overlap))
                if isinstance(error, FileNotFoundError) or previous_error:
                    break
                previous_error = True
                continue
            decoded = True
            previous_error = False
            result = english_answer_support.readings_support(raw, len(observed))
            result = english_detail_acoustic.refine(observed, result)
            result = english_extended_speech.finish_word_choice(result, len(observed))
            public = {key: value for key, value in result.items()
                      if key not in ("readings", "greedy", "alternatives", "detailEvidence", "acousticDetails")}
            if len(sound) > english_passage.MAX:
                aligned = raw.get("detailEvidence", {}).get("paths", {}).get(result.get("text"))
                if aligned:
                    origin = begin / FRAME
                    public["_wordSpans"] = [(origin + a, origin + b) for a, b, *_ in aligned]
            items.append((public, overlap))
        if decoded:
            result = items[0][0] if len(items) == 1 else english_passage.combine(items)
            text = result.get("text", "")
            if text and text.islower() and text[-1].isalpha() and not result.get("detailOnly"):
                display = word_dictation._display(text.split())
                result["text"] = display[:-1] + ("?" if speaking_coach.is_question(text) else ".")
            return {**result, "heardLanguage": "en"}
    import english_conversational_ctc
    if not english_conversational_ctc.MODEL.is_file() or len(sound) > 16 * RATE:
        return None
    observed = english_spelling.observations(sound)
    empty = {"text": "", "confidence": 0., "reason": "unrecognized"}
    result = english_conversational_ctc.review(sound, empty, observed=observed, return_draft=True)
    return {**result, "heardLanguage": "en"}


def _passage(samples, intervals, language, examples, bilingual, *, statements_only=False):
    results = []
    for start, end in phrases(intervals):
        if end - start > 16 * RATE:
            return None
        clip = samples[max(0, start - 1600):min(len(samples), end + 1600)]
        result = _continuous_answer(clip, language, bilingual)
        if result is None:
            result = _one(wave_bytes(clip), language, examples, False, bilingual, clip)
        # Never build feedback from a fragment with silently missing or guessed words.
        if not _ready(result):
            return None
        if statements_only and (result.get("firstPass") is not True or result.get("heardLanguage") != "en"
                                or len(result["text"].split()) < 2 or "?" in result["text"]
                                or result["text"].lower().startswith(("remember this answer", "stop listening"))):
            return None
        results.append(result)
    if not results:
        return None
    text = " ".join(r["text"] for r in results)
    if len(text) > 4000:
        return None
    return {"text": text, "confidence": min(r["confidence"] for r in results), "firstPass": True,
            "confirm": False, "heardLanguage": results[0]["heardLanguage"], "source": "local-passage"}


def _grounded_detail(result, samples, state):
    if (not state or state.get("phase") not in ("interview", "discussion") or state.get("goal_type")
            or result.get("partialExcerpt") or result.get("heardLanguage") == "ru" or len(samples) > 16 * RATE):
        return result
    prepared = starter.prepare_mic(samples)
    if prepared is None or len(prepared) < RATE * .45:
        return result
    detail = english_word_segments.grounded_word(english_spelling.observations(prepared))
    if not detail:
        return result
    return {**result, "source": "acoustic-topic", "heardLanguage": "en",
            "text": result.get("text") or detail, "confirm": True, "firstPass": False,
            "excerpt": detail, "partialExcerpt": True, "groundedTopic": True,
            "detailOnly": not bool(result.get("text"))}


def listen(wav, language, state, *, checking=False, bilingual=False):
    samples = starter.read_wav(wav, max_seconds=10 if checking else SHORT_SECONDS)
    examples = ((*speaking_coach.speech_examples(state, language="en"), "Speak Russian.",
                 "Let's speak Russian.", "Switch to Russian.") if language == "en" or bilingual else ())
    answering = bool(not checking and state and state.get("phase") in ("interview", "discussion")
                     and not state.get("goal_type"))
    answer_limit = ANSWER_LIMIT if answering else 400
    if answering:
        continuous = _continuous_answer(samples, language, bilingual)
        if continuous is not None:
            return continuous if _ready(continuous) else _grounded_detail(continuous, samples, state)
    if len(samples) <= 18 * RATE:
        verify_origin = bool(not checking and state and state.get("phase") == "interview"
                             and state.get("topic") == "home" and state.get("move") == "opening"
                             and not state.get("goal_type"))
        result = _one(wav, language, examples, checking, bilingual, samples, verify_origin=verify_origin)
        if (checking or _ready(result) or language != "en" or result.get("heardLanguage") == "ru"
                or result.get("reason") == "silence"):
            return result
        if answering and not result.get("partialExcerpt") and len(samples) < 6 * RATE:
            extended = _continuous_answer(samples, language, bilingual, minimum=1.4)
            if extended and (extended.get("text") or extended.get("partialExcerpt")):
                return extended if _ready(extended) else _grounded_detail(extended, samples, state)
        # A pause to think can separate two complete clauses. Only join their
        # texts if every clause, including the one after the pause, is verified.
        if len(samples) < 4 * RATE:
            return _grounded_detail(result, samples, state)
        spans = activity(samples)
        groups = phrases(spans)
        if 2 <= len(groups) <= 4 and any(b - a >= .7 * RATE for (_, a), (b, _) in zip(groups, groups[1:])):
            separate = _passage(samples, spans, "en", examples, False, statements_only=True)
            if separate and len(separate["text"]) <= answer_limit:
                return separate
        return _grounded_detail(result, samples, state)
    spans = activity(samples)
    result = _passage(samples, spans, language, examples, bilingual)
    if result and len(result["text"]) <= answer_limit:
        return result
    return {"text": "", "confidence": 0., "reason": "review_recording" if spans else "silence"}


def long_turn(wav):
    samples = starter.read_wav(wav, max_seconds=LONG_SECONDS)
    spans = activity(samples)
    # Part 2 is an English individual long turn. Only a complete locally supported
    # reading is used for content feedback; timing remains available independently.
    result = _continuous_answer(samples, "en", False) if spans else None
    if result is None and spans:
        result = _passage(samples, spans, "en", (), False)
    complete = bool(result and _ready(result) and not result.get("partialExcerpt"))
    report = {**timing(samples, spans), "transcript": result["text"] if complete else "",
              "transcriptComplete": complete}
    if not complete and result:
        draft = result.get("draft") or (result.get("text") if not result.get("detailOnly") else "")
        if draft:
            report["draft"] = draft
    return report
