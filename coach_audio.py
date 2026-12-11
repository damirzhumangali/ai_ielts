"""Local microphone analysis for the bilingual IELTS tutor."""
import io
import re
import threading
import wave

import numpy as np

import english_word_segments
import english_spelling
import english_answer_support
import english_detail_acoustic
import english_extended_speech
import english_phone_ctc
import english_passage
from ielts_practice import ANSWER_LIMIT
import coach_language_id
import coach_listening
import coach_pronunciation
import learned_dialogue
import russian_voice
import speaking_coach
import starter
import statement_recognition
import talk_recognition
import word_dictation


RATE = 16000
FRAME = 320
LONG_SECONDS = 123
SHORT_SECONDS = 93
_short_warmup_lock = threading.Lock()
_short_warmup_started = False


def _load_short_answer_languages():
    # Start with the graphs used earliest during a short answer. The statement
    # and phone decoders share their forward word probabilities.
    for path, reverse in ((word_dictation.MODEL, False), (word_dictation.MODEL, True),
                          (statement_recognition.MODEL, False), (statement_recognition.MODEL, True),
                          (english_phone_ctc.GRAMMAR, False)):
        if path.is_file():
            try:
                word_dictation.language_model(path, reverse)
            except (ValueError, OSError):
                continue


def warmup_short_answers():
    """Prepare local English dictionaries once while the learner hears the opening."""
    global _short_warmup_started
    with _short_warmup_lock:
        if not _short_warmup_started:
            threading.Thread(target=_load_short_answer_languages, name="ielts-word-models", daemon=True).start()
            _short_warmup_started = True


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
    if detected:
        return {**first, "heardLanguage": detected}
    if not bilingual or first.get("reason") == "silence" or _ready(first):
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
                                or result.get("partialExcerpt") or result.get("detailOnly")
                                or len(result["text"].split()) < 2 or speaking_coach.is_question(result["text"])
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


def _conflicting_details(first, second, *, compounds=False):
    """Do not use a resegmented answer when its polarity, people or quantities disagree."""
    a, b = (english_answer_support.tokens(text) for text in (first, second))
    if not a or not b:
        return False
    for words, other in ((a, b), (b, a)):
        if compounds:
            # One acoustic lexicon may spell a compound as two words.
            joined = []
            for word in words:
                if joined and joined[-1] + word in other:
                    joined[-1] += word
                else:
                    joined.append(word)
            words = joined
        matches, _ = english_answer_support.align(words, other)
        for word, matched in zip(words, matches):
            if not matched and (word.isdigit() or english_detail_acoustic.kind(word) in ("negation", "number", "person", "time")):
                return True
    return False


def _tempo_verified(samples, examples, short, extended):
    """Recheck borderline pronunciations without recording another learner turn."""
    if samples is None or len(samples) > 5 * RATE or _conflicting_details(short, extended, compounds=True):
        return False
    from english_conversational_ctc import edit
    boundary = english_phone_ctc.SYMBOLS["|"]
    paths = [[p for p in english_phone_ctc.encode(text) or () if p != boundary]
             for text in (short, extended)]
    if not all(paths) or edit(*paths) > .1 * max(map(len, paths)):
        return False
    prepared = starter.prepare_mic(samples)
    if prepared is None or len(prepared) > 4 * RATE:
        return False
    words = english_answer_support.tokens(short)
    # Keep room sound and the edges for the normal microphone preprocessing
    # in each trial. Applying noise reduction twice changes weak consonants.
    positions = np.arange(len(samples))
    for speed in (.96, 1.06):
        variant = np.interp(np.arange(0, len(samples) - 1, speed), positions, samples)
        trial = _english(wave_bytes(variant), examples, False)
        if (trial.get("source") not in ("english-statement", "english-word-lattice", "english-conversational-ctc")
                or trial.get("firstPass") is not True or not _ready(trial) or trial.get("partialExcerpt")
                or english_answer_support.tokens(trial["text"]) != words):
            return False
    return True


def _reconcile_english(short, extended, samples=None, examples=()):
    """Compare full readings from different acoustic networks on the same utterance."""
    if (_ready(extended) or extended.get("source") != "extendedEnglish"
            or short.get("source") not in ("english-statement", "english-word-lattice")
            or any(item.get("heardLanguage") != "en" or item.get("partialExcerpt") or item.get("detailOnly")
                   for item in (short, extended))):
        return extended
    words = english_answer_support.tokens(short.get("text", ""))
    other = english_answer_support.tokens(extended.get("text", ""))
    if not words or not other or speaking_coach.is_question(short["text"]):
        return extended
    probability = short.get("confidence", 0)
    weak = extended.get("uncertainWords")
    if (words == other and len(short["text"].split()) >= 5 and probability >= .5 and weak is not None
            and len(weak) <= len(words) / 5):
        return {**short, "source": "english-cross-decoder", "confirm": False, "firstPass": True}
    if probability >= .15 and len(words) >= 3 and _tempo_verified(samples, examples, short["text"], extended["text"]):
        return {**short, "source": "english-pronunciation-consensus", "confirm": False, "firstPass": True}
    # A useful editable draft can still fall short of the first-pass threshold.
    # A more tentative second reading used to discard the entire first draft.
    if probability >= .25 and extended.get("confidence", 0) < .25:
        return {**short, "confirm": True, "firstPass": False}
    return extended


def _whisper_prompt(state, language):
    if not isinstance(state, dict):
        return ""
    clean = lambda value, limit: " ".join(str(value or "").split())[:limit]
    strip_roles = lambda value: re.sub(r"\b(?:User|Sam|Сэм)\s*:\s*", "", str(value or "")).replace(" | ", ". ")
    allow = lambda text: bool(text) and (language != "en" or not re.search(r"[а-яёәғқңөұүһі]", text, re.I))
    if language == "en":
        parts = ["IELTS Speaking English learner. Clear natural English sentences."]
    elif language == "kk":
        parts = ["Сәлем, қалың қалай, жақсы, рахмет, түсіндірші, ағылшынша, неге, қайда, бүгін. Қазақша және ағылшынша сөйлесу."]
    else:
        parts = ["IELTS Speaking bilingual English-Russian tutor."]
    lesson = clean(state.get("lessonPrompt"), 220)
    if allow(lesson):
        parts.append(lesson)
    topic = clean(state.get("topic"), 40)
    if allow(topic) and topic.lower() not in lesson.lower():
        parts.append(f"Topic: {topic}.")
    question = clean(state.get("question"), 140)
    if allow(question) and question.lower() not in lesson.lower():
        parts.append(f"Question: {question}")
    recent = clean(strip_roles(state.get("speechPrompt")), 260)
    if recent and language == "en":
        recent = " ".join(w for w in recent.split() if not re.search(r"[а-яёәғқңөұүһі]", w, re.I))[:200]
    if recent:
        parts.append(f"Context: {recent}")
    return " ".join(parts)[:420]


def _whisper_reading(samples, spans, language, bilingual, recognizer, *, prompt=""):
    if not spans:
        return {"text": "", "confidence": 0., "reason": "silence"}
    # Keep quiet consonants around the first and last detected speech. The
    # internal pauses are part of the learner's reply and stay in the audio.
    clip = samples[max(0, spans[0][0] - RATE // 5):spans[-1][1] + RATE // 5]
    # Some interview microphones deliver speech tens of dB below full scale.
    # Apply one gain to the entire take so word endings and pauses stay intact.
    level = float(np.percentile(np.abs(clip), 95))
    if 0 < level < .05:
        gain = min(12., .09 / level, .96 / np.max(np.abs(clip)))
        if gain > 1:
            clip = clip * gain
    if len(clip) < RATE + RATE // 10:
        clip = np.pad(clip, (0, RATE + RATE // 10 - len(clip)))
    encoded = wave_bytes(clip)
    if prompt:
        try:
            return recognizer(encoded, language, bilingual=bilingual, prompt=prompt)
        except TypeError:
            pass
    return recognizer(encoded, language, bilingual=bilingual)


def listen(wav, language, state, *, checking=False, bilingual=False, recognizer=None):
    samples = starter.read_wav(wav, max_seconds=10 if checking else SHORT_SECONDS)
    result = None
    spans = None
    if recognizer is not None and not checking:
        spans = activity(samples)
        prompt = (
            _whisper_prompt(state, language)
            if language == "kk" or (isinstance(state, dict) and any(state.get(k) for k in ("question", "lessonPrompt", "speechPrompt", "topic")))
            else ""
        )
        result = _whisper_reading(samples, spans, language, bilingual, recognizer, prompt=prompt)
        if result and len(result["text"]) > ANSWER_LIMIT:
            result = {**result, "text": "", "draft": result["text"], "firstPass": False,
                      "confirm": True, "reason": "review_recording"}
    if result is None:
        result = _listen(wav, samples, language, state, checking, bilingual)
    if not checking:
        cues = coach_listening.voice_cues(wav, samples, result)
        if cues:
            result = {**result, "voiceCues": cues}
        pron_text = ((result.get("text") or result.get("draft") or "").strip()
                     if recognizer is not None else (result.get("text") or ""))
        eligible_pron = bool(
            pron_text
            and not result.get("partialExcerpt")
            and not result.get("detailOnly")
            and (
                (recognizer is not None and result.get("reason") not in ("silence", "unrecognized")
                 and re.search(r"[A-Za-z]", pron_text))
                or (not result.get("confirm") and not result.get("reason")
                    and result.get("heardLanguage", language) == "en")
            )
        )
        if eligible_pron:
            spans = activity(samples) if spans is None else spans
            pron_report = coach_pronunciation.assess_utterance(
                samples,
                pron_text,
                intervals=spans,
                whisper_words=result.get("wordScores"),
                question=(state or {}).get("question", "") if isinstance(state, dict) else "",
            )
            if pron_report:
                result = {**result, "pronunciationReport": pron_report}
    return result


def _listen(wav, samples, language, state, checking, bilingual):
    examples = ((*speaking_coach.speech_examples(state, language="en"), "Speak Russian.",
                 "Let's speak Russian.", "Switch to Russian.") if language == "en" or bilingual else ())
    answering = bool(not checking and state and state.get("phase") in ("interview", "discussion")
                     and not state.get("goal_type"))
    answer_limit = ANSWER_LIMIT if answering else 400
    continuous = _continuous_answer(samples, language, bilingual) if answering else None
    if continuous is not None and (_ready(continuous) or len(samples) > 18 * RATE):
        return continuous if _ready(continuous) else _grounded_detail(continuous, samples, state)
    if len(samples) <= 18 * RATE:
        result = continuous
        heard_whole_first = continuous is not None
        if result is None:
            verify_origin = bool(not checking and state and state.get("phase") == "interview"
                                 and state.get("topic") == "home" and state.get("move") == "opening"
                                 and not state.get("goal_type"))
            result = _one(wav, language, examples, checking, bilingual, samples, verify_origin=verify_origin)
            heard_language = result.get("heardLanguage", language)
            if checking or _ready(result) or heard_language != "en" or result.get("reason") == "silence":
                return result
            if answering and not result.get("partialExcerpt") and len(samples) < 6 * RATE:
                extended = _continuous_answer(samples, heard_language, bilingual, minimum=1.4)
                if extended and (extended.get("text") or extended.get("partialExcerpt")):
                    continuous = extended
                    result = _reconcile_english(result, extended, samples, examples)
                    if _ready(result):
                        return result
        # A pause to think can separate two complete clauses. Only join their
        # texts if every clause, including the one after the pause, is verified.
        if len(samples) < 4 * RATE:
            return _grounded_detail(result, samples, state)
        spans = activity(samples)
        groups = phrases(spans)
        if 2 <= len(groups) <= 4 and any(b - a >= .7 * RATE for (_, a), (b, _) in zip(groups, groups[1:])):
            separate = _passage(samples, spans, "en", examples, bilingual, statements_only=True)
            draft = result.get("draft") or result.get("text", "")
            if (separate and len(separate["text"]) <= answer_limit
                    and (continuous is None or not _conflicting_details(draft, separate["text"]))):
                return separate
        elif (heard_whole_first and continuous.get("source") == "extendedEnglish"
              and continuous.get("heardLanguage") == "en" and not continuous.get("partialExcerpt")
              and 4.5 * RATE <= len(samples) <= 7 * RATE):
            short = {**_english(wav, examples, False), "heardLanguage": "en"}
            result = _reconcile_english(short, continuous, samples, examples)
            if _ready(result):
                return result
        return _grounded_detail(result, samples, state)
    spans = activity(samples)
    result = _passage(samples, spans, language, examples, bilingual)
    if result and len(result["text"]) <= answer_limit:
        return result
    return {"text": "", "confidence": 0., "reason": "review_recording" if spans else "silence"}


def long_turn(wav, *, recognizer=None):
    samples = starter.read_wav(wav, max_seconds=LONG_SECONDS)
    spans = activity(samples)
    # Part 2 is an English individual long turn. Only a complete locally supported
    # reading is used for content feedback; timing remains available independently.
    result = _whisper_reading(samples, spans, "en", False, recognizer) if recognizer and spans else None
    if result is None and spans:
        result = _continuous_answer(samples, "en", False)
    if result is None and spans:
        result = _passage(samples, spans, "en", (), False)
    complete = bool(result and _ready(result) and not result.get("partialExcerpt") and len(result["text"]) <= 4000)
    report = {**timing(samples, spans), "transcript": result["text"] if complete else "",
              "transcriptComplete": complete}
    if not complete and result:
        draft = result.get("draft") or (result.get("text") if not result.get("detailOnly") else "")
        if draft:
            report["draft"] = draft
    return report


def assess_drill(wav, target_phrase, *, recognizer=None):
    """Evaluate a short spoken pronunciation practice attempt against `target_phrase`."""
    clean_target = " ".join((target_phrase or "").split())
    if not clean_target:
        raise ValueError("Укажи фразу для тренировки произношения.")
    samples = starter.read_wav(wav, max_seconds=15)
    spans = activity(samples)
    if not spans:
        return {"target": clean_target, "recognizedText": "", "reason": "silence"}
    reading = _whisper_reading(samples, spans, "en", False, recognizer) if recognizer is not None else None
    report = coach_pronunciation.assess_utterance(
        samples,
        clean_target,
        intervals=spans,
        whisper_words=(reading or {}).get("wordScores"),
    )
    return {
        "target": clean_target,
        "recognizedText": (reading or {}).get("text") or "",
        "pronunciationReport": report,
    }
