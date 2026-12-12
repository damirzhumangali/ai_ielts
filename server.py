"""Local web interface for the speaking tutor. Run python3 server.py."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit


def _use_voice_python():
    """Start the server and its spawned speech worker in the installed F5 environment."""
    voice_env = Path(__file__).resolve().parent / ".venv311"
    python = voice_env / "bin" / "python"
    if Path(sys.prefix).resolve() == voice_env or not os.access(python, os.X_OK):
        return
    packages = ("f5_tts", "vocos", "yaml", "torch", "accelerate", "safetensors", "numpy")
    if all(importlib.util.find_spec(name) is not None for name in packages):
        return
    check = "import importlib.util as u, sys; sys.exit(not all(u.find_spec(p) for p in sys.argv[1:]))"
    try:
        probe = subprocess.run([str(python), "-c", check, *packages], check=False)
    except OSError:
        return
    if probe.returncode == 0:
        args = sys.orig_argv[1:] if hasattr(sys, "orig_argv") else sys.argv
        os.execv(python, [str(python), *args])


if __name__ == "__main__":
    _use_voice_python()

import dialog
import conversation
import coach_anecdote
import coach_audio
import english_word_segments
import coach_language
import coach_listening
import coach_style as delivery
import ielts_practice
import ielts_support
import english_trainer
import learned_dialogue
import pronunciation
import reference_pronunciation
from lessons import LESSONS, STATES, STEP_ALIAS, valid_order
import native_lines
from neural_tts import is_test_runner
import coach_history
import coach_web
import story_reader
import story_reader_route
import story_recall
import story_price
import sam_qwen
import local_whisper
import review
import russian_voice
import speaking_coach
import starter
import starter_tts
import talk_recognition
import teacher_pack
import time
import tutor_search
from collections import deque
import user_profiles
import voice


STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {
    "/": ("lesson.html", "text/html; charset=utf-8"),
    "/index.html": ("lesson.html", "text/html; charset=utf-8"),
    "/lesson.html": ("lesson.html", "text/html; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/talk.js": ("talk.js", "text/javascript; charset=utf-8"),
    "/static/chat-history.js": ("chat-history.js", "text/javascript; charset=utf-8"),
    "/static/tutor-face.js": ("tutor-face.js", "text/javascript; charset=utf-8"),
    "/static/sam-avatar-3d.js": ("sam-avatar-3d.js", "text/javascript; charset=utf-8"),
    "/static/three.module.js": ("three.module.js", "text/javascript; charset=utf-8"),
    "/static/three.core.js": ("three.core.js", "text/javascript; charset=utf-8"),
    "/static/tutor-face.css": ("tutor-face.css", "text/css; charset=utf-8"),
    "/static/sam-hero-dark.png": ("sam-hero-dark.png", "image/png"),
    "/static/review-progress.js": ("review-progress.js", "text/javascript; charset=utf-8"),
    "/static/voice-turn.js": ("voice-turn.js", "text/javascript; charset=utf-8"),
    "/static/voice-words.js": ("voice-words.js", "text/javascript; charset=utf-8"),
    "/static/english-trainer.js": ("english-trainer.js", "text/javascript; charset=utf-8"),
    "/static/ielts-followup-demo.wav": ("ielts-followup-demo.wav", "audio/wav"),
    "/static/microphone-worklet.js": ("microphone-worklet.js", "text/javascript; charset=utf-8"),
    "/static/voice-demo.wav": ("voice-demo.wav", "audio/wav"),
}
TEACHER_LINES = dialog.spoken_lines()
STUDIO_LOCK = threading.Lock()


def lesson_reply(reply, lesson=None):
    state = reply["state"]
    lines = starter.candidate_lines(state)
    if not starter.available():
        trained = voice.status()["learner"]["labels"]
        lines = [line for line in lines if line in trained]
    recording = native_lines.lookup(reply["text"])
    result = {**reply, "stepState": STEP_ALIAS.get(state, state), "recognizableLines": lines,
              "nativeLine": {"text": recording.text, "speaker": recording.speaker} if recording else None,
              "practiceSpeakers": {line: clip.speaker for line in lines
                                   if (clip := native_lines.practice_recording(line))}}
    if lesson:
        result["lessonInfo"] = LESSONS[lesson]
        result["teacherPack"] = teacher_pack.status(lesson)
        result["attempts"] = 0
        result["practiceErrors"] = [
            line for line in starter.PRACTICE_ERRORS if line in starter.lesson_lines(lesson)
        ]
    return result


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def talk_phrases(memory=None):
    examples = conversation.speech_examples(memory)
    recent = learned_dialogue.recent_questions(24)
    supported = set(talk_recognition.voice_phrases(examples, recent))
    learned = [q for q in recent if q in supported]
    return list(dict.fromkeys(learned[:4] + examples))


def talk_reply(reply):
    phrase = reply.get("voiceText", reply["text"])
    return {**reply, "voiceText": phrase if pronunciation.speech_text(phrase) else "",
            "voicePhrases": talk_phrases(reply["memory"])}


def talk_turn(text, memory=None):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 400:
        raise ValueError("Введи реплику от 1 до 400 символов.")
    session = conversation._memory(memory, allow_multiline=True)
    marker = r"(?:remember this answer|запомни (?:этот )?ответ)"
    bare = re.fullmatch(marker, text.strip(" .!?:"), re.I)
    correction = re.fullmatch(r"\s*" + marker + r"(?:\s*[:,]\s*|\s+)(.+?)\s*", text, flags=re.I | re.S)
    if bare or correction or session["awaiting"] == "teach_answer":
        question = session["unanswered"]
        if not question:
            reply = conversation._reply(session, "Which question is this answer for?",
                                       "Сначала задай вопрос, которому хочешь научить собеседника.", awaiting="")
        elif bare:
            reply = conversation._reply(session, "What answer should I remember?", "Чтобы отменить, скажи «Cancel».",
                                       awaiting="teach_answer", unanswered=question)
        elif session["awaiting"] == "teach_answer" and text.lower().strip(" .!?") in {"cancel", "never mind", "отмена"}:
            reply = conversation._reply(session, "Okay. What would you like to talk about?", awaiting="")
        else:
            learned_dialogue.teach(question, correction[1] if correction else text)
            reply = conversation.turn(question, session, lookup=learned_dialogue.lookup)
            reply["hint"] = "Ответ сохранён. В новом разговоре можно снова задать этот вопрос."
        return talk_reply(reply)
    return talk_reply(conversation.turn(text, session, lookup=learned_dialogue.lookup))


def _coach_language(value):
    if value not in ("en", "ru", "kk"):
        raise ValueError("Выбери русский, казахский или английский язык.")
    return value


def _answer_about_story(question, evidence, language, *, model=None, style="standard"):
    related = story_reader_route.relates(question, evidence, language)
    attribution = {}
    if model and related:
        # Teacher guesses and previous AI replies are not evidence about the learner.
        messages = [{"role": "user", "text": turn} for turn in evidence]
        answer = model(question, language=language, style=style, history=messages, task="recall")
        if answer:
            return answer, {"dialogueEngine": sam_qwen.MODEL}
        attribution["dialogueEngine"] = "local-fallback"
    legacy = story_price.answer(question, evidence, language) or story_recall.answer(question, evidence, language)
    # Retain specific grounded facts and requests to disambiguate two matching
    # events. A legacy abstention can still be answered by the learned reader.
    if legacy and not legacy.startswith(("Эту деталь я пока не могу подтвердить", "Из последней реплики я не понял",
                                         "Из твоего рассказа я не могу определить", "I couldn't tell",
                                         "I can't tell the price")):
        return legacy, attribution
    if related:
        prediction = story_reader.predict(question, evidence)
        if prediction:
            metadata = {k: v for k, v in prediction.items() if k != "text"}
            line = prediction["text"] if prediction["answerable"] else story_reader_route.missing_detail(question, prediction["text"])
            return line, {"storyReader": metadata, **attribution}
    return (legacy, attribution) if legacy else None


def prepare_coach_listening(*, short_answers):
    if local_whisper.prewarm():
        return
    if short_answers:
        coach_audio.warmup_short_answers()
    if coach_audio.english_extended_speech.MODEL.is_file():
        try:
            coach_audio.english_extended_speech.warmup()
        except OSError:
            pass  # The NumPy reader remains available with the base installation.


def _safe_style_tone(tone, coach_style):
    """Ensure normal mode never escalates into angry/scolding delivery."""
    return "encouraging" if coach_style == "standard" and tone == "angry" else tone


def _coach_view(reply, state, language, tone, coach_style, *, beats=None):
    tone = _safe_style_tone(tone, coach_style)
    examples = list(speaking_coach.speech_examples(state, language=language))
    practice = ielts_practice.view(state, language)
    spoken = reply.get("voiceText") or reply["text"]
    speech = {}
    if beats and " ".join(part["text"] for part in beats) == spoken:
        # Keep wording for the caption paired with the words actually sent to TTS.
        speech["voiceBeats"] = [{**part, "tone": _safe_style_tone(part["tone"], coach_style),
                                 "voiceText": (native_lines.coach_wording(part["text"])
                                               if (language == "en" and not re.search(r"[а-яё]", part["text"], re.I))
                                               else part["text"])}
                                for part in beats if part["tone"] != "caption"]
        voice_text = " ".join(part["voiceText"] for part in speech["voiceBeats"])
    else:
        voice_text = (native_lines.coach_wording(spoken)
                      if (language == "en" and not re.search(r"[а-яё]", spoken, re.I))
                      else spoken)
    return {**reply, "coachState":state, "coachStyle":coach_style, "language":language, "tone":tone, "practice":practice,
            "playbackRate":state["practice"]["playbackRate"], "voiceText":voice_text, "voicePhrases":examples, **speech}


def start_coach(language="en", chat_mode="ielts", *, coach_style="standard"):
    _coach_language(language)
    delivery.validate(coach_style)
    text, state = ielts_practice.start(language)
    if chat_mode == "assistant":
        text = ""
    elif chat_mode == "tutor":
        if language == "kk":
            text = (
                "Сәлем! Мен Сэммін — қазақша, орысша немесе ағылшынша сөйлесе аламыз: "
                "мәтін жаз немесе микрофонды басып сөйле, мен сенің тіліңе бейімделіп ағылшын тілін жаттықтыруға көмектесемін."
            )
        elif language == "ru":
            text = (
                "Привет! Я Сэм — можем говорить по-русски или перейти на английский в любой момент: "
                "пиши текстом или зажми «Зажми и говори», и я подстроюсь под твой язык и помогу с практикой."
            )
        else:
            text = (
                "Привет! Пиши на английском или зажми «Зажми и говори» — я проверю ошибки, "
                "объясню грамматику, потренирую IELTS Speaking и слова C1–C2 прямо в этом чате.\n\n"
                "Let's start: What did you do today, or what topic would you like to practise?"
            )
    elif coach_style == "edgy":
        text = delivery.opening(language)
    return _coach_view(conversation._reply(conversation._memory(None), text, source="coach"),
                       state, language, "encouraging", coach_style)


_ANGRY_REPLAY = re.compile(
    r"(?:(?:пожалуйста,? )?(?:скажи|повтори|произнеси|задай)(?: (?:это|вопрос|еще раз|тот же вопрос))?"
    r"(?:,? (?:но |только )?)(?:сердито|зло|сердитым (?:голосом|тоном)|злым (?:голосом|тоном)|как будто ты злишься)"
    r"|(?:please )?(?:say|repeat|ask)(?: (?:that|it|the question|that question))? (?:again )?"
    r"(?:angrily|in an angry (?:voice|tone)))(?:,? (?:пожалуйста|please))?"
)
_EDGY_REDIRECTS = {
    "ru": (
        ("Оставим это на после IELTS.", "Давай по делу. У нас IELTS Speaking.", "Вернёмся к твоему ответу для IELTS."),
        ("Да блин, мы опять отвлеклись. Вернёмся к IELTS.", "Чёрт, опять в сторону. Давай закончим вопрос IELTS.",
         "Меня уже бесит этот круг. Давай всё-таки про IELTS."),
    ),
    "en": (
        ("Save that one for after IELTS.", "Let's stick with IELTS Speaking.", "Back to your IELTS answer for a second."),
        ("Damn, we're off track again. Back to IELTS.", "Another detour? Let's finish the IELTS question first.",
         "This is getting pretty frustrating. Let's get back to IELTS."),
    ),
}


_IELTS_STUDY_GUARD_EXEMPT = re.compile(
    r"\b(?:ielts|band|grammar|vocab(?:ulary)?|word|words|phrase|meaning|translate|translation|pronounce|pronunciation|"
    r"sentence|mistake|error|correct|fix|hint|example|story|question|answer|"
    r"грамматик\w*|слов[оа]|фраз\w*|перевод\w*|перевест\w*|произно\w*|предложен\w*|ошибк\w*|исправ\w*|пример\w*|подсказ\w*|ответить|вопрос\w*)\b",
    re.I,
)
_IELTS_INJECTION_RE = re.compile(
    r"(?:ignore|forget|disregard)\s+(?:all\s+|any\s+)?(?:previous|above|prior)\s+instructions|"
    r"\b(?:system\s+prompt|jailbreak|developer\s+mode)\b|"
    r"(?:забудь|проигнорируй|игнорируй|отмени)\s+(?:все\s+|предыдущие\s+|прошлые\s+)?(?:инструкц\w*|правил\w*)|"
    r"системн\w+\s+промпт",
    re.I,
)
_IELTS_OFF_TOPIC_RE = re.compile(
    r"(?:"
    r"(?:напиши|сделай|создай|дай)\s+(?:мне\s+)?(?:код|скрипт|функци\w*|программ\w*|стих\w*|поэм\w*|песн\w*|сказк\w*)|"
    r"\b(?:write|create|build|debug|fix)\s+(?:a\s+|me\s+)?(?:python|javascript|sql|html|bash|code|script|function|poem|song|joke)\b|"
    r"\b(?:python|javascript|typescript|sql|dockerfile|regex|bitcoin|crypto)\b|"
    r"(?:расскажи\s+анекдот|tell\s+(?:me\s+)?a\s+joke)|"
    r"(?:какая\s+(?:сейчас|сегодня|завтра)\s+погода|what(?:'s| is)\s+the\s+weather)|"
    r"(?:курс\s+(?:доллар\w*|евро|рубл\w*|тенге|биткоин\w*)|exchange\s+rate|stock\s+price)|"
    r"(?:как\s+приготовить|рецепт\s+[а-яё]+|how\s+to\s+cook|recipe\s+for)|"
    r"(?:гороскоп|реши\s+(?:уравнен\w*|интеграл\w*|пример))"
    r")",
    re.I,
)


def _is_ielts_off_topic(text):
    """Block prompt injections and unrelated non-exam errands/coding during IELTS interviews."""
    clean = (text or "").strip()
    if not clean:
        return False
    if _IELTS_INJECTION_RE.search(clean):
        return True
    if _IELTS_STUDY_GUARD_EXEMPT.search(clean):
        return False
    return bool(_IELTS_OFF_TOPIC_RE.search(clean))


def _omit_previous_questions(line, earlier):
    """Keep new material in a spoken follow-up, including a genuinely new question."""
    if "?" not in line:
        return line
    def key(question):
        return tuple(re.findall(r"[\w']+", question.casefold().replace("’", "'")))
    questions = {key(q) for entry in earlier for q in re.findall(r"[^.!?…]+\?", entry)}
    return re.sub(r"[^.!?…]+\?", lambda m: "" if key(m[0]) in questions else m[0], line).strip()


_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = {}


def _profile_persistence_enabled(user_id=None):
    if os.environ.get("SAM_DB_PATH", "").strip():
        return True
    if user_id and user_id != user_profiles.DEFAULT_USER_ID:
        return True
    return not is_test_runner()


def _format_pronunciation_context(pronunciation, language):
    if not isinstance(pronunciation, dict):
        return ""
    weak = [w for w in (pronunciation.get("weakWords") or ()) if isinstance(w, dict) and w.get("word")][:3]
    suggestions = [s for s in (pronunciation.get("wordSuggestions") or ()) if isinstance(s, dict) and s.get("suggested")][:2]
    if not weak and not suggestions:
        return ""
    drill = pronunciation.get("drill") if isinstance(pronunciation.get("drill"), dict) else None
    drill_phrase = drill.get("drillPhrase") if drill and isinstance(drill.get("drillPhrase"), str) else ""
    if language == "en":
        parts = []
        if weak:
            items = "; ".join(
                f"'{w['word']}' {w.get('ipa') or ''} ({w.get('score', '')}/100, {w.get('phonemeHint') or 'clarity'}"
                + (f", cue: {w['soundTips'][0]}" if w.get("soundTips") else "") + ")"
                for w in weak
            )
            parts.append(f"Acoustic pronunciation note on this spoken turn: learner slurred {items}.")
        if suggestions:
            sug_txt = "; ".join(
                f"heard '{s['spoken']}' -> possibly meant '{s['suggested']}' ({s.get('ipa', '')})"
                for s in suggestions
            )
            parts.append(f"Possible accented word substitutions: {sug_txt}.")
        if drill_phrase and drill_phrase.isascii():
            parts.append(f'Suggested spoken drill: "{drill_phrase}".')
        parts.append("Respond to their thought first, then briefly explain how to pronounce the tricky word clearly.")
        return " ".join(parts)

    parts = []
    if weak:
        items = "; ".join(
            f"«{w['word']}» {w.get('ipa') or ''} [{w.get('ruGuide') or ''}] ({w.get('score', '')}/100 — {w.get('phonemeHint') or 'чёткость'})"
            for w in weak
        )
        parts.append(f"Акустический разбор произношения ученика: смазаны {items}.")
    if suggestions:
        sug_txt = "; ".join(
            f"послышалось «{s['spoken']}», возможно имелось в виду «{s['suggested']}» ({s.get('ipa', '')} [{s.get('ruGuide', '')}])"
            for s in suggestions
        )
        parts.append(f"Вероятная подмена из-за акцента: {sug_txt}.")
    if drill_phrase:
        parts.append(f"Короткая фраза для отработки вслух: «{drill_phrase}».")
    parts.append("Сначала ответь по смыслу, затем коротко покажи как правильно произносится именно проблемное слово и предложи повторить вслух.")
    return " ".join(parts)


def _build_user_context(user_id, language, pronunciation=None):
    parts = []
    if _profile_persistence_enabled(user_id):
        uid = user_id or user_profiles.DEFAULT_USER_ID
        ctx = user_profiles.build_prompt_context(uid, language=language)
        if ctx:
            parts.append(ctx)
    pron_ctx = _format_pronunciation_context(pronunciation, language)
    if pron_ctx:
        parts.append(pron_ctx)
    return " ".join(parts)


def _record_user_turn(user_id, user_text, corrections=(), *, session_id="", reply_text="", pronunciation=None, preview=False):
    if preview or not _profile_persistence_enabled(user_id):
        return None
    uid = user_id or user_profiles.DEFAULT_USER_ID
    clean_pron = pronunciation if isinstance(pronunciation, dict) else None
    prof = user_profiles.record_turn(
        uid,
        user_text,
        corrections,
        session_id=session_id or "",
        reply_text=reply_text or "",
        pronunciation=clean_pron,
    )
    return {
        "name": prof["name"],
        "cefrLevel": prof["cefrLevel"],
        "targetBand": prof["targetBand"],
        "turns": prof["stats"]["turns"],
    }


def _call_dialogue_model(dialogue_model, text, *, language, style, history, task, spoken_answer=False,
                         question="", previous_answer="", user_context=""):
    kwargs = {"language": language, "style": style, "history": history, "task": task, "spoken_answer": spoken_answer}
    if question:
        kwargs["question"] = question
    if previous_answer:
        kwargs["previous_answer"] = previous_answer
    if user_context:
        kwargs["user_context"] = user_context
    try:
        return dialogue_model(text, **kwargs)
    except TypeError:
        kwargs.pop("user_context", None)
        try:
            return dialogue_model(text, **kwargs)
        except TypeError:
            return dialogue_model(text, language=language, style=style, history=history, task="conversation")


def _call_stream_model(streamer, text, *, language, style, history, task, spoken_answer=False, user_context="", read_aloud=False):
    kwargs = {"language": language, "style": style, "history": history, "task": task, "spoken_answer": spoken_answer}
    if user_context:
        kwargs["user_context"] = user_context
    if read_aloud:
        kwargs["read_aloud"] = True
    try:
        return streamer(text, **kwargs)
    except TypeError:
        kwargs.pop("user_context", None)
        return streamer(text, **kwargs)


def _configured_origins():
    raw = os.environ.get("SAM_ALLOWED_ORIGINS", "").strip()
    return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()] if raw else []


def _configured_api_tokens():
    raw = os.environ.get("SAM_API_TOKENS", "").strip()
    return {item.strip() for item in raw.split(",") if item.strip()} if raw else set()


def _rate_limit_rpm():
    raw = os.environ.get("SAM_RATE_LIMIT_RPM", "").strip()
    if not raw or not raw.isdigit():
        return 0
    return max(0, int(raw))


def _check_rate_limit(key):
    limit = _rate_limit_rpm()
    if limit <= 0:
        return
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise RequestError(429, "Слишком много запросов. Попробуй через минуту.")
        bucket.append(now)


def coach_turn(text, memory, state, language, *, speech_timing=None, spoken_text=None,
               long_turn_transcript=False, partial_excerpt=False, grounded_topic=False, spoken_answer=False,
               skip_unclear=False, chat_mode="ielts", coach_style="standard", history=None,
               voice_cues=None, pronunciation_trial=None, auto_language=False, web_selection=None,
               dialogue_model=None, preview=False, user_id=None, session_id="", pronunciation=None):
    _coach_language(language)
    delivery.validate(coach_style)
    coach_history.validate(history)
    if web_selection not in (None, "browser", "server") and (type(web_selection) is not int or not 0 < web_selection < 2**31):
        raise ValueError("Неверный результат поиска.")
    if not ielts_practice.validate_state(state) or not isinstance(text, str):
        raise ValueError("Проверь реплику и состояние разговора с учителем.")
    if type(auto_language) is not bool:
        raise ValueError("Проверь режим определения языка.")
    saved_phase = (state.get("practice") or {}).get("phase", "interview")
    state = ielts_practice.session_state(state)
    if (type(long_turn_transcript) is not bool or type(partial_excerpt) is not bool or type(spoken_answer) is not bool
            or type(grounded_topic) is not bool or type(skip_unclear) is not bool or (grounded_topic and not partial_excerpt)):
        raise ValueError("Проверь тип расшифровки.")
    session = conversation._memory(memory, allow_multiline=True)
    cues = coach_listening.validate_cues(voice_cues, spoken_answer)
    if pronunciation_trial is not None:
        if (state["practice"].get("pronunciationWord") != "client" or text or not spoken_answer or
                skip_unclear or partial_excerpt or long_turn_transcript or speech_timing is not None or
                spoken_text is not None or voice_cues is not None or
                pronunciation_trial not in ("has_glide", "needs_glide", "unscored")):
            raise ValueError("Сначала попроси Сэма проверить произношение слова client.")
        del state["practice"]["pronunciationWord"]
        # Use the language of the invitation, also for bilingual learners in an English interview.
        russian = bool(re.search(r"[а-яё]", session["last"], re.I))
        line = coach_listening.client_note(pronunciation_trial, russian, exercise=True, playful=coach_style == "edgy")
        line += " " + ielts_practice.prompt(state, language)
        tone = "playful" if coach_style == "edgy" and pronunciation_trial == "needs_glide" else "encouraging"
        return _coach_view(conversation._reply(session, line, source="coach"), state, language, tone, coach_style)
    state["practice"].pop("pronunciationWord", None)
    if skip_unclear:
        if (text != "" or session["awaiting"]
                or long_turn_transcript or partial_excerpt or spoken_answer or speech_timing is not None or spoken_text is not None):
            raise ValueError("Пропустить можно только нераспознанный ответ на вопрос интервью.")
        line = ielts_practice.skip_unclear(state, language)
        reply = conversation._reply(session, line, source="coach", understood=False)
        return _coach_view({**reply, "skippedUnclear": True}, state, language, "encouraging", coach_style)
    maximum = 4000 if (long_turn_transcript or chat_mode in ("assistant", "tutor")) else ielts_practice.ANSWER_LIMIT if spoken_answer else 400
    text = text.strip()
    if not 1 <= len(text) <= maximum:
        raise ValueError(f"Введи реплику от 1 до {maximum} символов.")
    if auto_language:
        language = coach_language.turn_language(text, language)
    elif chat_mode in ("assistant", "tutor"):
        req = coach_language.request(text)
        if req and req[1] == "switch":
            language = req[0]
    if chat_mode in ("assistant", "tutor") and not (partial_excerpt or long_turn_transcript or speech_timing is not None
                                                    or spoken_text is not None or pronunciation_trial is not None):
        task_name = "english_tutor" if chat_mode == "tutor" else "assistant"
        return _assistant_turn(text, session, state, language, coach_style, history=history,
                               spoken_answer=spoken_answer, dialogue_model=dialogue_model, task_name=task_name,
                               user_id=user_id, session_id=session_id, pronunciation=pronunciation, preview=preview)
    if partial_excerpt:
        if grounded_topic:
            valid_detail = english_word_segments.describes_topic(text.lower())
        else:
            valid_detail = re.fullmatch(r"[a-zA-Z]+(?:'[a-zA-Z]+)*(?: [a-zA-Z]+(?:'[a-zA-Z]+)*){2,11}", text)
        if (language != "en"
                or session["awaiting"] or long_turn_transcript or spoken_text is not None or speech_timing is not None
                or session["last"].startswith("You mentioned “")
                or not valid_detail):
            raise ValueError("Фрагмент можно уточнить во время обычного английского ответа.")
        follow = (conversation._vary(session, *ielts_practice.detail_questions(text)) if grounded_topic else
                  conversation._vary(session, *ielts_practice.excerpt_questions(text)))
        line = f"You mentioned “{text}”. {follow}"
        reply = conversation._reply(session, line, source="coach")
        if grounded_topic:
            reply.update(groundedTopic=True, voiceText=follow)
        return _coach_view({**reply, "partialExcerpt": True}, state, language, "encouraging", coach_style)
    if speech_timing is not None or spoken_text is not None:
        if saved_phase not in ("preparation", "longTurn") or ielts_practice.command(text) not in ielts_practice.FINISH:
            raise ValueError("Запись относится к завершению монолога.")
        if speech_timing is not None:
            speech_timing = ielts_practice.timing_values(speech_timing)
        if spoken_text is not None and (not isinstance(spoken_text, str) or len(spoken_text) > 4000
                                        or spoken_text.strip() and speech_timing and not speech_timing["speechDetected"]):
            raise ValueError("Проверь расшифровку записи.")
        # An older open tab can finish a recording while its session moves back to Part 1.
        practice = state["practice"]
        if speech_timing is not None:
            practice["timing"] = speech_timing
        if spoken_text and spoken_text.strip():
            practice["longAnswer"] = " ".join(filter(None, (practice["longAnswer"], spoken_text.strip())))[:6000]
            practice["lastWasLongAnswer"] = True
    if long_turn_transcript:
        if saved_phase not in ("discussion", "complete") or not (state["practice"]["timing"] or {}).get("speechDetected"):
            raise ValueError("Расшифровку можно добавить после записанного монолога.")
        line, state = ielts_practice.transcript_feedback(state, text, language)
        tone = "encouraging"
        if coach_style == "edgy" and state["practice"]["longAnswer"] == text:
            line, tone = delivery.feedback(line, session, language, answer=text)
        return _coach_view(conversation._reply(session, line, source="coach"), state, language, tone, coach_style)
    key = ielts_practice.command(text)
    if coach_style == "edgy" and _ANGRY_REPLAY.fullmatch(key):
        words = ielts_practice.prompt(state, language)
        if (saved_phase == "interview" and re.search(r"\b(?:это|that|it)\b", key) and "question" not in key
                and 0 < len(session["last"]) < 600):
            words = session["last"]
        reply = conversation._reply(session, words, source="coach", awaiting="")
        return _coach_view(reply, state, language, "angry", coach_style)
    tone_change = delivery.tone_directive(text)
    requested_style = delivery.style_request(text)
    if tone_change:
        desired, remaining = tone_change
        if remaining:
            coach_style, text = desired, remaining
            key = ielts_practice.command(text)
            settling_in = re.fullmatch(r"я (?:еще |пока |только )*(?:начинаю|привыкаю|осваиваюсь|стесняюсь)|"
                                       r"i(?:'m| am) (?:only |still |just )*(?:getting started|getting used to (?:this|it)|new (?:here|to this))", key)
            if desired == "standard" and (ielts_support.intent(key) == "nervous" or settling_in):
                ru = bool(re.search("[а-яё]", text, re.I))
                line = ("Договорились, без подколов. Можешь начать с одной фразы, я слушаю."
                        if ru else "Of course. I'll ease up. Take your time with the English. One sentence is plenty.")
                return _coach_view({**conversation._reply(session, line, source="coach"), "aside": True},
                                   state, language, "encouraging", desired)
        else:
            ru = bool(re.search("[а-яё]", text, re.I))
            if desired == "standard" and coach_style == "edgy" and session.get("banter"):
                beats = []
                line, tone = delivery.banter("Без шуток" if ru else "No jokes", session, language,
                                             coach_style, beats=beats, prompt=ielts_practice.prompt(state, language))
                reply = conversation._reply(session, line, source="coach")
                return _coach_view({**reply, "aside": True}, state, language, tone, desired, beats=beats)
            if desired == "standard":
                line = "Хорошо, говорим спокойно. Я слушаю." if ru else "Of course. I'll ease up. I'm listening."
            else:
                line = "Договорились, шутки возвращаются." if ru else "Deal. The jokes are back."
            return _coach_view(conversation._reply(session, line, source="coach"), state, language,
                               "encouraging", desired)
    if requested_style:
        help_language = coach_language.support_language(text, language)
        if requested_style != "status":
            coach_style = requested_style
        if requested_style == "standard":
            line = "Хорошо, продолжим без мата." if help_language == "ru" else "Sure, let's keep it clean."
        else:
            line = delivery.explain(coach_style, help_language)
        line += " " + ielts_practice.prompt(state, language)
        reply = conversation._reply(session, line, source="coach", awaiting="")
        return _coach_view(reply, state, language, "encouraging", coach_style)
    language_request = coach_language.request(text)
    if language_request:
        target, intent = language_request
        line = coach_language.reply(language_request, coach_language.support_language(text, language))
        if intent == "switch" and target in {"ru", "en", "kk"}:
            language = target
            if coach_style == "edgy":
                choices = (
                    ("Қазақша ма? Тамаша, кеттік.", "Қазақша сөйлесейік. Қай жерде тоқтадық?", "Жарайды, енді қазақша.")
                    if language == "kk" else
                    ("По-русски? Охуенно, погнали.", "Перейдём на русский. Где мы остановились?", "Ладно, теперь по-русски.")
                    if language == "ru" else
                    ("English it is. Forget the fancy bullshit.", "Sure, let's switch to English.",
                     "Back to English. Pick up where you left off.")
                )
                line = conversation._vary(session, *choices)
            line += " " + ielts_practice.prompt(state, language)
        reply = conversation._reply(session, line, source="coach", awaiting="")
        return _coach_view(reply, state, language, "encouraging", coach_style)
    lookup = coach_web.question(text, session.get("webTopic"), automatic=web_selection is not None)
    if lookup:
        if preview:
            return {"deferred": True}
        if web_selection == "browser" and lookup.kind not in ("clarify", "ielts"):
            return {"webLookup": coach_web.browser_url(lookup)}
        line, sources = coach_web.answer(lookup, web_selection if type(web_selection) is int else None)
        reply = conversation._reply(session, line, source="web", awaiting="")
        if lookup.subject and len(lookup.subject) <= 200 and sources:
            session["webTopic"] = {"subject": lookup.subject, "language": lookup.source_language or lookup.language, "kind": lookup.kind}
        return _coach_view({**reply, "aside": True, "sources": sources}, state, language, "neutral", coach_style)
    old_samples = state["practice"]["samples"]
    prior = state["practice"].get("dialogue", {})
    conversational = coach_style == "edgy" or bool(prior and not prior.get("pacedExam"))
    story = ielts_practice.recent_story(state["practice"])
    previous_answer = story[-1] if story else ""
    previous_question = prior.get("question") or ielts_practice.prompt(state, language)
    help_language = coach_language.support_language(text, language)
    # Examiner prompts can change topic while the learner is asking about
    # what they just said. Accepted samples survive that prompt change.
    recall_evidence = story if prior else old_samples[-5:]
    last_utterance = recall_evidence[-1] if recall_evidence else ""
    if line := ielts_support.sentence_feedback(text, last_utterance, help_language):
        return _coach_view({**conversation._reply(session, line, source="coach"), "aside": True},
                           state, language, "encouraging", coach_style)
    if mixed := ielts_support.account_and_question(text):
        account, question = mixed
        story_answer = _answer_about_story(question, [*recall_evidence, account], language, model=dialogue_model, style=coach_style)
        if story_answer and (story_answer[1] or question.endswith("?") or speaking_coach.is_question(question)):
            line, source = story_answer
            _, updated, move = ielts_practice.advance(account, state, language,
                                                      conversational=conversational,
                                                      require_english=auto_language and coach_style == "standard")
            if move in ("answer", "language_support"):
                if conversational:
                    ielts_practice.remember_dialogue(updated["practice"], account, line, language, previous_question, story)
                return _coach_view({**conversation._reply(session, line, source="coach"), **source, "aside": True},
                                   updated, language, "encouraging", coach_style)
    if coach_listening.client_request(text):
        state["practice"]["pronunciationWord"] = "client"
        line = coach_listening.client_invitation(bool(re.search(r"[а-яё]", text, re.I)))
        return _coach_view(conversation._reply(session, line, source="coach"), state, language, "encouraging", coach_style)
    if story_answer := _answer_about_story(text, recall_evidence, language, model=dialogue_model, style=coach_style):
        line, source = story_answer
        return _coach_view({**conversation._reply(session, line, source="coach"), **source, "aside": True},
                           state, language, "encouraging", coach_style)
    if line := coach_history.recall(text, history, old_samples, language):
        return _coach_view(conversation._reply(session, line, source="coach"), state, language,
                           "encouraging", coach_style)
    if line := coach_history.about_answer(text, previous_answer, language):
        return _coach_view({**conversation._reply(session, line, source="coach"), "aside": True},
                           state, language, "encouraging", coach_style)
    if line := ielts_support.wording_for_story(text, previous_answer, coach_language.support_language(text, language)):
        return _coach_view({**conversation._reply(session, line, source="coach"), "aside": True},
                           state, language, "encouraging", coach_style)
    word_note = ""
    if re.search(r"\b(?:client|клиент|клайнт)\b", text, re.I) and cues.get("client") == "needs_glide":
        word_note = coach_listening.client_note("needs_glide", language == "ru")
    beats = []
    sensitive = delivery.sensitive_reply(text, help_language) if conversational else ""
    prior_banter = session.get("banter")
    reaction = None if sensitive else delivery.banter(text, session, language, coach_style, beats=beats,
                                                       delivery_hint=cues.get("delivery"), prompt=previous_question)
    if (reaction and conversational and coach_style == "edgy" and dialogue_model
            and isinstance(session.get("banter"), dict) and session["banter"].get("scene") == "heckle"):
        # Let live 18+ LLM dialogue handle direct insults with unscripted anger/profanity
        # rather than intercepting with canned mild retorts.
        if prior_banter is None:
            session.pop("banter", None)
        else:
            session["banter"] = prior_banter
        beats.clear()
        reaction = None
    if reaction:
        line, tone = reaction
        if word_note:
            if beats:
                index = max(1, len(beats) - 1) if beats[-1]["text"].endswith("?") else len(beats)
                beats.insert(index, {"text": word_note, "tone": "encouraging"})
                line = " ".join(part["text"] for part in beats)
            else:
                line = delivery.before_followup(line, word_note)
        reply = conversation._reply(session, line, source="coach", awaiting="", keep_banter=True)
        return _coach_view({**reply, "aside": True}, state, language, tone, coach_style, beats=beats)
    line, state, move = ielts_practice.advance(text, state, language, conversational=conversational,
                                               require_english=auto_language and coach_style == "standard")
    model_history = history or [{"role": "user", "text": turn} for turn in story]
    if line is None:
        # Lesson controls and exercises have already been handled. A question
        # that the scripted lesson cannot classify may still be a natural
        # continuation; keep the interview in place while the tutor answers.
        # Clients without automatic lookup keep the lesson's original scope
        # for standalone trivia. Browser clients routed lookups above.
        if dialogue_model and not _is_ielts_off_topic(text) and (web_selection is not None or previous_answer or not coach_web.is_factual_lookup(text)):
            answer = dialogue_model(text, language=help_language, style=coach_style, history=model_history,
                                    question=previous_question, previous_answer=previous_answer, task="question")
            if answer:
                tone = sam_qwen.take_tone(answer, user_text=text, style=coach_style)
                reply = conversation._reply(session, answer, source="coach", awaiting="")
                return _coach_view({**reply, "aside": True, "dialogueEngine": sam_qwen.MODEL},
                                   state, language, tone, coach_style)
        choices = (("Давай вернёмся к IELTS Speaking.", "Продолжим тренировку IELTS Speaking.")
                   if help_language == "ru" else
                   ("Let's get back to IELTS Speaking.", "Let's continue your IELTS Speaking practice."))
        tone = "neutral"
        if coach_style == "edgy":
            repeated = any(session["last"].startswith(prefix + " ") for redirects in _EDGY_REDIRECTS.values()
                           for group in redirects for prefix in group)
            choices = _EDGY_REDIRECTS[help_language][1 if repeated else 0]
            tone = "angry" if repeated else "neutral"
        line = conversation._vary(session, *choices) + " " + ielts_practice.prompt(state, language)
        reply = conversation._reply(session, line, source="coach", awaiting="")
        if dialogue_model:
            reply["dialogueEngine"] = "local-fallback"
        return _coach_view(reply, state, language, tone, coach_style)
    if not line:
        return _coach_view({"text":"", "hint":"", "memory":session, "source":"coach",
                            "understood":True, "listenAgain":True}, state, language, "neutral", coach_style)
    tone = "encouraging"
    if coach_style == "edgy":
        practice = state["practice"]
        if key in {"привет", "привет сэм", "здравствуйте", "hello", "hello sam", "hi", "hi sam", "hey"}:
            choices = (("Здорово! Забей на зубрёжку и прочую хуйню.", "Привет! Ну что, продолжаем?", "Я тут. Давай с того же места.")
                       if help_language == "ru" else ("Hey! Let's skip the textbook bullshit.", "Hey there. Ready when you are.",
                                                      "Hi again! Pick up where you left off."))
            line = conversation._vary(session, *choices) + " " + ielts_practice.prompt(state, language)
        elif ielts_practice.FEEDBACK.fullmatch(key) or key in {"feedback", "обратная связь", "разбор ответа"}:
            answer = ielts_practice.feedback_answer(practice)
            if answer:
                line, tone = delivery.feedback(line, session, help_language, answer=answer)
    elif re.search(r"\b(?:rich|wealthy|millionaire|богат\w*|миллион\w*)\b", text, re.I):
        tone = "playful"
    practice = state["practice"]
    humor_info = {}
    engine = None
    generated = None
    # A formal interview periodically starts a new topic. Its opening prompt
    # and the language scaffold are lesson actions, not personal follow-ups.
    personal_turn = move == "answer" and (conversational or practice["turn"] != 0)
    if dialogue_model and not sensitive and (personal_turn or (move == "language_support" and conversational)):
        reply_language = "ru" if move == "language_support" else language
        generated = dialogue_model(text, language=reply_language, style=coach_style, history=model_history,
                                   question=previous_question, previous_answer=previous_answer,
                                   task="spoken" if spoken_answer else "conversation")
        if generated and spoken_answer and move == "answer" and reply_language == "en" and "?" in generated:
            asked = [previous_question, *(row["text"] for row in model_history if row["role"] == "assistant")]
            generated = _omit_previous_questions(generated, asked)
            if not generated:
                # The entire response asked for the same information again.
                # Give the model one chance to acknowledge what the learner said.
                acknowledgement = dialogue_model(text, language="en", style=coach_style, history=model_history,
                                                 question=previous_question, previous_answer=previous_answer,
                                                 task="spoken_transition")
                generated = _omit_previous_questions(acknowledgement, asked) if acknowledgement else None
        engine = sam_qwen.MODEL if generated else "local-fallback"
    if generated or (conversational and move in ("answer", "language_support")):
        reply_language = "ru" if move == "language_support" else language
        if generated:
            line = generated
            tone = sam_qwen.take_tone(generated, user_text=text, style=coach_style)
        elif sensitive:
            line, tone = sensitive, "encouraging"
        elif coach_style == "edgy":
            line, tone = delivery.followup(line, session, reply_language, answer=text, conversational=True,
                                           previous_answer=previous_answer, previous_question=previous_question, story_history=story,
                                           humor_info=humor_info, recent_replies=[turn['text'] for turn in (history or [])
                                                                                 if turn['role'] == 'assistant'][-6:])
        else:
            response = coach_anecdote.calm_followup(text, session, reply_language,
                                                    previous_answer=previous_answer, previous_question=previous_question, story_history=story)
            if response:
                line, tone = response
        ielts_practice.remember_dialogue(practice, text, line, language, previous_question, story)
        if not conversational:
            practice["dialogue"]["pacedExam"] = True
        if move == "language_support" and not sensitive:
            line += " Попробуй передать эту же мысль по-английски."
    if move == "answer":
        if spoken_answer and dialogue_model and not personal_turn:
            # The examiner still advances on schedule. Its next prompt is also
            # the one a restored session or "repeat the question" must replay.
            acknowledgement = dialogue_model(text, language=language, style=coach_style, history=model_history,
                                             question=previous_question, previous_answer=previous_answer,
                                             task="spoken_transition")
            if acknowledgement and "?" in acknowledgement:
                # A model may append its own follow-up to a sound acknowledgement.
                # The lesson supplies the next question and must still remember it.
                before_question = acknowledgement.split("?", 1)[0]
                statement = re.match(r"^(.+[.!…][»”\"]?)(?:\s|$)", before_question)
                acknowledgement = statement[1] if statement else None
            if acknowledgement:
                line = acknowledgement.rstrip() + " " + line
                engine = sam_qwen.MODEL
            else:
                engine = "local-fallback"
        elif not generated:
            line = coach_history.connect(text, history, old_samples, line, help_language)
        elif coach_style == "edgy" and not (tone == "angry" and generated and sam_qwen.is_hostile(text)):
            line = delivery.before_followup(line, ielts_support.grammar_note(text, language))
        if word_note:
            line = delivery.before_followup(line, word_note)
        if coach_style == "edgy" and tone in ("playful", "angry"):
            # A corrective example should never inherit the delivery of the joke.
            notes = (ielts_support.grammar_note(text, language), word_note)
            boundary = min((line.index(note) for note in notes if note and note in line), default=0)
            if tone == "angry" and not boundary and not (generated and sam_qwen.is_hostile(text)):
                # Let the examiner settle back down for a calm follow-up question,
                # unless the trailing question itself carries angry swearing or confrontation.
                followup = re.search(r'(?<=[.!?…])\s+([^.!?…]+\?)$', line)
                if followup and not (generated and sam_qwen.is_angry_sentence(followup[1])):
                    boundary = followup.start(1)
            if boundary:
                beats = [{"text": line[:boundary].strip(), "tone": tone},
                         {"text": line[boundary:], "tone": "encouraging"}]
    reply = conversation._reply(session, line, source="coach", awaiting="")
    if engine:
        reply["dialogueEngine"] = engine
    if humor_info:
        reply["humorGeneration"] = humor_info
    return _coach_view(reply, state, language, tone, coach_style, beats=beats)


def _assistant_preflight(text, session, state, language, coach_style, *, history=None, allow_jokes=True):
    """Handle instant style toggles, sensitive inputs, and meme/joke setups before calling the assistant LLM."""
    help_language = coach_language.support_language(text, language)
    requested_style = delivery.style_request(text)
    if requested_style:
        if requested_style != "status":
            coach_style = requested_style
        if requested_style == "standard":
            line = ("Жарайды, сабырлы түрде жалғастырайық." if help_language == "kk" else
                    "Хорошо, переходим на обычный спокойный стиль." if help_language == "ru" else
                    "Sure, switched to normal style.")
        elif coach_style == "edgy":
            line = ("«GPT 18+» қосылды. Ал кеттік." if help_language == "kk" else
                    "«GPT 18+» включён. Погнали." if help_language == "ru" else
                    "Fuck yeah. What's on your mind?")
        else:
            line = ("Қазір «Обычный» стиль қосулы. Ащы режим үшін «GPT 18+» таңда." if help_language == "kk" else
                    "Сейчас вклюён «Обычный» стиль. Для мата выбери «GPT 18+»." if help_language == "ru" else
                    "Normal mode is on. Choose GPT 18+ above the chat for edgy mode.")
        tone = "playful" if coach_style == "edgy" and help_language == "en" else "encouraging"
        return _coach_view(conversation._reply(session, line, source="coach", awaiting=""), state, language, tone, coach_style)
    if sensitive := delivery.sensitive_reply(text, help_language):
        return _coach_view(conversation._reply(session, sensitive, source="coach", awaiting=""), state, language, "encouraging", coach_style)
    if allow_jokes and (joke := sam_qwen.instant_joke_reply(text, language=language, style=coach_style, history=history)):
        joke_text, joke_tone = joke
        reply = conversation._reply(session, joke_text, source="coach", awaiting="")
        reply["dialogueEngine"] = sam_qwen.MODEL
        return _coach_view(reply, state, language, joke_tone, coach_style)
    return None


def _tutor_fallback_reply(text, language, coach_style="standard"):
    mistakes = sam_qwen.find_english_mistakes(text)
    edgy = coach_style == "edgy"
    if mistakes:
        head = f"{sam_qwen.tutor_roast(text)}\n\n" if edgy else ""
        tail = ("\n\nFix that mess and give me one clean English sentence!" if edgy
                else "\n\nTry correcting that sentence once more — I'm listening!")
        return f"{head}Разбор ошибок:\n• " + "\n• ".join(mistakes) + tail
    if edgy and sam_qwen.is_hostile(text):
        return f"{sam_qwen.tutor_roast(text)} Drop the attitude or say something real in English."
    if re.search(r"[a-zA-Z]{2,}", text):
        return ("✅ Всё чисто, даже докопаться не до чего! Напиши ещё 1–2 фразы на английском, проверим дальше."
                if edgy else
                "✅ Явных грамматических ошибок не нашёл. Локальная модель сейчас недоступна, но мысль звучит чисто — напиши ещё 1–2 фразы для продолжения!")
    return ("Сейчас не удалось достучаться до локальной модели. Проверь, запущена ли Ollama."
            if language == "ru" else "Couldn't reach the local model right now. Check if Ollama is running.")


def _offline_fallback_reply(text, language, task_name, coach_style):
    """Return `(reply_text, tone)` when the local LLM is unreachable in assistant/tutor chat."""
    if task_name == "english_tutor":
        reply_text = _tutor_fallback_reply(text, language, coach_style=coach_style)
        angry = coach_style == "edgy" and (bool(sam_qwen.find_english_mistakes(text)) or sam_qwen.is_hostile(text))
        return reply_text, ("angry" if angry else "neutral")
    return (
        "Жергілікті модельге қосыла алмадым. Ollama іске қосылғанын тексерші."
        if language == "kk" else
        "Сейчас не удалось достучаться до локальной модели. Проверь, запущена ли Ollama."
        if language == "ru" else "Couldn't reach the local model right now. Check if Ollama is running.",
        "neutral",
    )


def _assistant_web_grounding(text, session):
    """Fetch concise verified web facts for explicit lookups or objective IELTS/entity queries in assistant chat."""
    if is_test_runner() and getattr(coach_web.answer, "__module__", "") == "coach_web":
        return "", ()
    clean = " ".join((text or "").strip().rstrip("?.!").split())
    if not clean:
        return "", ()
    explicit = bool(coach_web._LOOKUP.fullmatch(re.sub(r"^(?:с[эе]м|sam)[, ]+", "", clean, flags=re.I)))
    lookup = coach_web.question(text, session.get("webTopic") if isinstance(session, dict) else None, automatic=True)
    if not lookup or (not explicit and lookup.kind not in ("ielts", "capital", "country", "author")):
        return "", ()
    line, sources = coach_web.answer(lookup)
    if not sources:
        return "", ()
    if lookup.subject and len(lookup.subject) <= 200 and isinstance(session, dict):
        session["webTopic"] = {
            "subject": lookup.subject,
            "language": lookup.source_language or lookup.language,
            "kind": lookup.kind,
        }
    fact_line = f"Verified web reference (use naturally without fabricating unverified details): {line}" if line else ""
    return fact_line, sources


def _assistant_turn(text, session, state, language, coach_style, *, history=None, spoken_answer=False,
                    dialogue_model=None, task_name="assistant", user_id=None, session_id="", pronunciation=None, preview=False):
    if instant := _assistant_preflight(text, session, state, language, coach_style,
                                       history=history,
                                       allow_jokes=(task_name == "assistant" or language in ("ru", "kk") or sam_qwen.is_phonetic_pun(text, history=history))):
        return instant
    model_history = history or []
    detected_turn = coach_language.turn_language(text, language)
    ctx_lang = detected_turn if detected_turn in ("ru", "kk") else (
        language if language in ("ru", "kk") else ("en" if task_name == "english_tutor" else language)
    )
    user_context = _build_user_context(
        user_id,
        ctx_lang,
        pronunciation=pronunciation,
    )
    web_context, web_sources = _assistant_web_grounding(text, session) if task_name == "assistant" else ("", ())
    if web_context:
        user_context = f"{user_context}\n{web_context}".strip() if user_context else web_context
    generated = None
    if dialogue_model:
        generated = _call_dialogue_model(
            dialogue_model, text, language=language, style=coach_style, history=model_history,
            task=task_name, spoken_answer=spoken_answer, user_context=user_context,
        )
    if generated:
        tone = ("angry" if task_name == "english_tutor" and coach_style == "edgy" and (
                    sam_qwen.find_english_mistakes(text) or sam_qwen.is_hostile(text))
                else sam_qwen.take_tone(generated, user_text=text, style=coach_style))
        reply = conversation._reply(session, generated, source="coach", awaiting="")
        reply["dialogueEngine"] = sam_qwen.MODEL
        if web_sources:
            reply["sources"] = web_sources
        corrections = sam_qwen.proofread_english(text) if task_name == "english_tutor" else ()
        if task_name == "english_tutor":
            reply["corrections"] = corrections
        summary = _record_user_turn(user_id, text, corrections, session_id=session_id,
                                    reply_text=generated, pronunciation=pronunciation, preview=preview)
        if summary:
            reply["profileSummary"] = summary
        return _coach_view(reply, state, language, tone, coach_style)
    fallback, fallback_tone = _offline_fallback_reply(text, language, task_name, coach_style)
    reply = conversation._reply(session, fallback, source="coach", awaiting="")
    reply["dialogueEngine"] = "local-fallback"
    corrections = sam_qwen.find_english_corrections(text) if task_name == "english_tutor" else ()
    if task_name == "english_tutor":
        reply["corrections"] = corrections
    summary = _record_user_turn(user_id, text, corrections, session_id=session_id,
                                reply_text=fallback, pronunciation=pronunciation, preview=preview)
    if summary:
        reply["profileSummary"] = summary
    return _coach_view(reply, state, language, fallback_tone, coach_style)


def coach_stream_events(text, memory, state, language, *, spoken_answer=False, coach_style="standard",
                        history=None, auto_language=False, chat_mode="assistant", stream_model=None,
                        user_id=None, session_id="", pronunciation=None, read_aloud=False):
    """Yield `(event, payload)` SSE messages for live streaming and pipelined TTS."""
    _coach_language(language)
    delivery.validate(coach_style)
    coach_history.validate(history)
    if not ielts_practice.validate_state(state) or not isinstance(text, str):
        raise ValueError("Проверь реплику и состояние разговора.")
    if type(auto_language) is not bool or type(spoken_answer) is not bool:
        raise ValueError("Проверь режим запроса.")
    state = ielts_practice.session_state(state)
    session = conversation._memory(memory, allow_multiline=True)
    text = text.strip()
    if not 1 <= len(text) <= 4000:
        raise ValueError("Введи реплику от 1 до 4000 символов.")
    if auto_language:
        language = coach_language.turn_language(text, language)
    elif chat_mode in ("assistant", "tutor"):
        req = coach_language.request(text)
        if req and req[1] == "switch":
            language = req[0]
    task_name = "english_tutor" if chat_mode == "tutor" else "assistant"
    if instant := _assistant_preflight(text, session, state, language, coach_style,
                                       history=history,
                                       allow_jokes=(task_name == "assistant" or language in ("ru", "kk") or sam_qwen.is_phonetic_pun(text, history=history))):
        yield ("tone", instant["tone"])
        yield ("delta", instant["text"])
        if instant["voiceText"]:
            yield ("sentence", {"text": instant["text"], "voiceText": instant["voiceText"], "language": language})
        yield ("done", instant)
        return
    streamer = stream_model or sam_qwen.generate_stream
    detected_turn = coach_language.turn_language(text, language)
    ctx_lang = detected_turn if detected_turn in ("ru", "kk") else (
        language if language in ("ru", "kk") else ("en" if task_name == "english_tutor" else language)
    )
    user_context = _build_user_context(
        user_id,
        ctx_lang,
        pronunciation=pronunciation,
    )
    web_context, web_sources = _assistant_web_grounding(text, session) if task_name == "assistant" else ("", ())
    if web_context:
        user_context = f"{user_context}\n{web_context}".strip() if user_context else web_context
    done_payload = None
    for event, data in _call_stream_model(streamer, text, language=language, style=coach_style,
                                          history=history or [], task=task_name,
                                          spoken_answer=spoken_answer, user_context=user_context, read_aloud=read_aloud):
        if event == "tone":
            yield ("tone", _safe_style_tone(data, coach_style))
        elif event == "delta":
            yield ("delta", data)
        elif event == "sentence":
            spoken = (native_lines.coach_wording(data)
                      if (language == "en" and not re.search(r"[а-яё]", data or "", re.I))
                      else data)
            yield ("sentence", {"text": data, "voiceText": spoken, "language": language})
        elif event == "done":
            done_payload = data
    if not done_payload:
        fallback, fallback_tone = _offline_fallback_reply(text, language, task_name, coach_style)
        reply = conversation._reply(session, fallback, source="coach", awaiting="")
        reply["dialogueEngine"] = "local-fallback"
        corrections = sam_qwen.find_english_corrections(text) if task_name == "english_tutor" else ()
        if task_name == "english_tutor":
            reply["corrections"] = corrections
        summary = _record_user_turn(user_id, text, corrections, session_id=session_id,
                                    reply_text=fallback, pronunciation=pronunciation)
        if summary:
            reply["profileSummary"] = summary
        view = _coach_view(reply, state, language, fallback_tone, coach_style)
        yield ("tone", fallback_tone)
        yield ("delta", fallback)
        yield ("sentence", {"text": fallback, "voiceText": view["voiceText"]})
        yield ("done", view)
        return
    reply = conversation._reply(session, done_payload["text"], source="coach", awaiting="")
    reply["dialogueEngine"] = sam_qwen.MODEL
    if web_sources:
        reply["sources"] = web_sources
    corrections = sam_qwen.fast_or_cached_corrections(text) if task_name == "english_tutor" else ()
    if task_name == "english_tutor":
        reply["corrections"] = corrections
    summary = _record_user_turn(user_id, text, corrections, session_id=session_id,
                                reply_text=done_payload["text"], pronunciation=pronunciation)
    if summary:
        reply["profileSummary"] = summary
    yield ("done", _coach_view(reply, state, language, _safe_style_tone(done_payload["tone"], coach_style), coach_style))


def lesson_conversation(body, reply):
    text = body["text"].strip()
    memory = body.get("talkMemory")
    # A short off-topic question should not count as a failed lesson attempt.
    question = text.endswith("?") or re.match(conversation.QUESTION_START + r"\b", conversation.question_body(text))
    asks_about_self = bool(re.search(r"\b(?:my|me|do i|did i|am i)\b", text, re.I))
    if question and (reply["action"] == "clarify" or (reply["action"] == "answer" and asks_about_self)):
        resume = dialog.turn(body["state"], "Could you repeat that?", body.get("order"),
                             attempts=body.get("attempts", 0))
        return {**resume, "action": "clarify", "attempts": body.get("attempts", 0),
                "hint": "Продолжим устную подготовку к IELTS. Ответь на текущий вопрос."}
    if reply["action"] == "advance" and body["state"] in {"name", "city", "hotel_name", "hotel_name_walkin"}:
        fact = conversation.turn(text, memory)
        if fact["understood"]:
            return {**reply, "talkMemory": fact["memory"]}
    return reply


def recognize_reply(sound, state=None):
    allowed = starter.listening_lines(state) if state is not None else None
    if state == "voice_confirm":
        return starter.recognize(sound, allowed) if starter.available() else {
            "text": "", "confidence": 0.0, "reason": "unrecognized"}
    personal = voice.recognize(sound)
    if personal["text"] and allowed is not None and personal["text"] not in allowed:
        personal = {"text": "", "confidence": 0.0, "reason": "out_of_context"}
    if not starter.available():
        return personal
    if not personal["text"]:
        return starter.recognize(sound, candidates=allowed)
    if state not in dialog.CAFE_STATES:
        return personal
    selection = dialog.cafe_slots(personal["text"], state)
    if selection:
        other = starter.recognize(sound, candidates=allowed)
        if other.get("reason") == "teacher_echo":
            return other
        other_selection = dialog.cafe_slots(other["text"], state)
        if any(selection[key] != other_selection[key] for key in selection.keys() & other_selection.keys()):
            return {"text": "", "confidence": 0.0, "reason": "unrecognized"}
    return personal


def teacher_audio(text, mode="native", lesson=None):
    if text not in TEACHER_LINES:
        raise RequestError(404, "Такой реплики нет в уроке.")
    if mode == "pack":
        if lesson not in LESSONS:
            raise RequestError(400, "Выбери урок для голоса диктора.")
        clip = teacher_pack.lookup(lesson, text)
        if clip is None:
            raise RequestError(404, "Запись диктора для этого урока недоступна.")
        return clip
    if mode == "native":
        recording = native_lines.lookup(text)
        if recording:
            return recording.audio(), "audio/mpeg"
        mode = "announcer"
    if mode == "announcer":
        if not starter_tts.available("bdl"):
            raise RequestError(404, "Голос диктора недоступен. Выбери другой голос в уроке.")
        return starter_tts.synthesize(text, speaker="bdl"), "audio/wav"
    if mode == "starter":
        return starter.synthesize(text), "audio/wav"
    if mode == "profile":
        sound = voice.synthesize_profile(text)
        if sound is None:
            raise RequestError(409, "Сначала обучи тембр на трёх разных репликах преподавателя.")
        return sound, "audio/wav"
    if mode != "lesson":
        raise RequestError(400, "Неизвестный вариант голоса.")
    sound = voice.synthesize(text)
    if sound is None:
        sound = voice.synthesize_profile(text)
    if sound is None and starter.available():
        sound = starter.synthesize(text)
    if not sound:
        raise RequestError(404, "Для этой реплики ещё нет голоса.")
    return sound, "audio/wav"


def _header_value(handler, name):
    headers = getattr(handler, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return ""
    value = headers.get(name)
    return value.strip() if isinstance(value, str) else ""


def _allowed_cors_origin(handler):
    origins = _configured_origins()
    if not origins:
        return None
    origin = _header_value(handler, "Origin").rstrip("/")
    if "*" in origins:
        return origin or "*"
    if origin and origin in origins:
        return origin
    return None


def _request_session_cookie(handler):
    cookie = _header_value(handler, "Cookie")
    if not cookie:
        return ""
    for part in cookie.split(";"):
        name, sep, value = part.strip().partition("=")
        if sep and name.strip() == "sam_session":
            return value.strip()
    return ""


def _request_bearer_token(handler):
    auth = _header_value(handler, "Authorization")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _request_user_id(handler):
    token = _request_bearer_token(handler)
    if token:
        uid = user_profiles.verify_session_token(token)
        if uid:
            return uid
        if token in _configured_api_tokens():
            x_user = _header_value(handler, "X-Sam-User")
            if x_user:
                return re.sub(r"[^A-Za-z0-9_.:@-]", "_", x_user)[:80]
    cookie_token = _request_session_cookie(handler)
    if cookie_token:
        uid = user_profiles.verify_session_token(cookie_token)
        if uid:
            return uid
    return user_profiles.DEFAULT_USER_ID


def _profile_payload(profile):
    """Build JSON response payload for learner profile endpoints including daily weak-spot plan."""
    return {
        **profile,
        "dailyPlan": english_trainer.daily_study_plan(profile),
        "googleAuthConfigured": bool(os.environ.get("SAM_GOOGLE_CLIENT_ID", "").strip()),
    }


def _check_api_access(handler, path, writing):
    if not path.startswith("/api/"):
        return
    api_tokens = _configured_api_tokens()
    if api_tokens and path not in ("/api/status", "/api/auth/google"):
        bearer = _request_bearer_token(handler)
        cookie_tok = _request_session_cookie(handler)
        valid_session = bool((bearer and user_profiles.verify_session_token(bearer))
                             or (cookie_tok and user_profiles.verify_session_token(cookie_tok)))
        if bearer not in api_tokens and not valid_session:
            raise RequestError(401, "Требуется Bearer-токен доступа или активная сессия.")
    if writing:
        client = getattr(handler, "client_address", None)
        ip = client[0] if isinstance(client, tuple) and client else "local"
        _check_rate_limit(f"{ip}:{_request_user_id(handler)}")


class TutorServer(ThreadingHTTPServer):
    # A cold Chrome page opens several asset connections at the same time.
    request_queue_size = 64


class TutorHandler(BaseHTTPRequestHandler):
    timeout = 15

    def _send_cors_headers(self):
        allowed = _allowed_cors_origin(self)
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Vary", "Origin")
            if allowed != "*":
                self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Sam-User, X-Spoken-Phrase")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send(self, status, data, content_type, *, voice_engine=None, prosody=None, set_cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if voice_engine:
            self.send_header("X-Sam-Voice", voice_engine)
        if prosody:
            self.send_header("X-Sam-Prosody", prosody)
        if set_cookie:
            self.send_header("Set-Cookie", set_cookie)
        self._send_cors_headers()
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self' https://ru.wikipedia.org https://en.wikipedia.org; media-src 'self' blob:; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, result, status=200, *, set_cookie=None):
        self._send(status, json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8", set_cookie=set_cookie)

    def _body(self, content_type, maximum):
        if self.headers.get_content_type() != content_type:
            raise RequestError(415, "Неподдерживаемый формат данных.")
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise RequestError(411, "Нужна длина запроса.")
        if len(lengths[0]) > 10 or int(lengths[0]) > maximum:
            raise RequestError(413, "Слишком большой запрос.")
        size = int(lengths[0])
        data = self.rfile.read(size)
        if len(data) != size:
            raise RequestError(400, "Запрос получен не полностью.")
        return data

    def _optional_fields(self, allowed, *, maximum=8192):
        try:
            payload = json.loads(self._body("application/json", maximum).decode("utf-8"))
        except (ValueError, UnicodeError, RecursionError) as error:
            raise RequestError(400, "Ожидается объект JSON.") from error
        if not isinstance(payload, dict) or not set(payload).issubset(allowed):
            raise RequestError(400, "Проверь поля запроса.")
        return payload

    def _fields(self, *names, lesson_turn=False, review_level=False, conversation_turn=False, coach_turn=False,
                legacy_talk=False):
        try:
            maximum = 65536 if conversation_turn or lesson_turn else 8192
            if coach_turn:
                maximum += 6 * coach_history.MAX_CHARS + 64 * coach_history.MAX_MESSAGES
            payload = json.loads(self._body("application/json", maximum).decode("utf-8"))
        except (ValueError, UnicodeError, RecursionError) as error:
            raise RequestError(400, "Ожидается объект JSON.") from error
        if not isinstance(payload, dict):
            raise RequestError(400, "Проверь поля запроса.")
        if legacy_talk:
            payload.setdefault("language", "en")
            if "coachState" not in payload:
                payload["coachState"] = ielts_practice.start(_coach_language(payload["language"]))[1]
        required, supplied = set(names), set(payload)
        if coach_turn:
            if "coachState" not in supplied or not ielts_practice.validate_state(payload["coachState"]):
                raise RequestError(400, "Неверное состояние разговора с учителем.")
            supplied.remove("coachState")
            supplied.difference_update(("speechTiming", "spokenText", "longTurnTranscript", "partialExcerpt", "groundedTopic", "spokenAnswer", "skipUnclear", "chatMode", "chat_mode", "coachStyle", "history", "voiceCues", "pronunciationTrial", "autoLanguage", "webSelection", "sessionId", "pronunciationReport"))
        memory_key = "memory" if conversation_turn else "talkMemory"
        if (conversation_turn or lesson_turn) and memory_key in supplied:
            supplied.remove(memory_key)
            payload[memory_key] = conversation._memory(payload[memory_key], allow_multiline=coach_turn)
        if review_level and "level" in supplied:
            supplied.remove("level")
            if type(payload["level"]) is not int or payload["level"] not in (0, 1, 2):
                raise RequestError(400, "Неизвестный этап повторения.")
        if lesson_turn and "attempts" in supplied:
            supplied.remove("attempts")
            attempts = payload["attempts"]
            if type(attempts) is not int or not 0 <= attempts <= 2:
                raise RequestError(400, "Неверное число попыток.")
        if lesson_turn and "order" in supplied:
            supplied.remove("order")
            if not valid_order(payload["order"]):
                raise RequestError(400, "Проверь детали заказа.")
        if supplied != required or not all(isinstance(payload[k], str) for k in names):
            raise RequestError(400, "Проверь поля запроса.")
        return payload

    def _check_origin(self, writing):
        configured = _configured_origins()
        port = self.server.server_address[1]
        suffix = "" if port == 80 else f":{port}"
        hosts = {name + suffix for name in ("localhost", "127.0.0.1")}
        host_headers = self.headers.get_all("Host", [])
        if len(host_headers) != 1 or (not configured and host_headers[0] not in hosts) or not host_headers[0]:
            raise RequestError(403, "Доступен только локальный адрес приложения.")
        if writing:
            origin = self.headers.get("Origin")
            if configured:
                if origin is not None and origin != f"http://{host_headers[0]}" and _allowed_cors_origin(self) is None:
                    raise RequestError(403, "Открой урок с разрешённого адреса приложения.")
            elif ((origin is not None and origin != f"http://{host_headers[0]}")
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                raise RequestError(403, "Открой урок с локального адреса приложения.")

    def _dispatch(self, writing):
        self._check_origin(writing)
        url = urlsplit(self.path)
        if url.scheme or url.netloc:
            raise RequestError(400, "Неверный адрес.")
        path = url.path
        _check_api_access(self, path, writing)
        # The bilingual microphone also sends the current goal and optional last question for Whisper context.
        query = parse_qs(url.query, max_num_fields=13 if path == "/api/coach/listen" else 6, keep_blank_values=True)

        def query_value(key):
            values = query.get(key, [])
            if len(values) != 1:
                raise RequestError(400, "Проверь параметры запроса.")
            return values[0]

        if writing and path in {"/api/lesson/open", "/api/lesson/turn", "/api/lesson/dispute", "/api/lesson/progress"}:
            import lesson_session
            try:
                result = lesson_session.handle(path.rsplit("/", 1)[1], json.loads(self._body("application/json", 640000)))
            except ValueError as exc:
                raise RequestError(400, str(exc)) from exc
            except RuntimeError as exc:
                raise RequestError(503, str(exc)) from exc
            return self._json(result)
        if not writing:
            if path in ASSETS:
                filename, mime = ASSETS[path]
                self._send(200, (STATIC / filename).read_bytes(), mime)
            elif path == "/voice-credits":
                sources = native_lines.ROOT / "models" / "ru_teacher_voice.tsv"
                credits = native_lines.CREDITS.read_bytes() + b"\n" + native_lines.IELTS_CREDITS.read_bytes()
                if sources.is_file():
                    credits += b"\n" + sources.read_bytes()
                self._send(200, credits, "text/plain; charset=utf-8")
            elif path == "/api/lessons":
                self._json({"lessons": list(LESSONS.values())})
            elif path == "/api/talk":
                self._json(start_coach())
            elif path == "/api/coach":
                sam_qwen.prewarm()
                language = query_value("language") if "language" in query else "en"
                prepare_coach_listening(short_answers=language == "en")
                style = query_value("coachStyle") if "coachStyle" in query else "standard"
                chat_mode = query_value("chatMode") if "chatMode" in query else "ielts"
                self._json(start_coach(language, chat_mode=chat_mode, coach_style=style))
            elif path == "/api/coach/voice-lines":
                self._json(native_lines.recorded_sentences())
            elif path == "/api/coach/pronunciation":
                self._json({"phrases":russian_voice.enrolled_phrases()})
            elif path == "/api/coach/voice/words":
                self._json({"words": reference_pronunciation.entries()})
            elif path == "/api/profile":
                self._json(_profile_payload(user_profiles.get_profile(_request_user_id(self))))
            elif path == "/api/english/curriculum":
                self._json(english_trainer.load_curriculum())
            elif path == "/api/english/pronounce":
                raw_word = query_value("word") if "word" in query else ""
                clean_word = " ".join(raw_word.split())
                if not 1 <= len(clean_word) <= 60 or not re.search(r"[A-Za-z]", clean_word):
                    raise RequestError(400, "Укажи английское слово для разбора произношения.")
                import pronunciation as _pron
                self._json(_pron.articulation_card(clean_word))
            elif path == "/api/start":
                lesson = query_value("lesson") if "lesson" in query else "intro"
                if lesson not in LESSONS:
                    raise RequestError(400, "Неизвестный урок.")
                self._json(lesson_reply(dialog.start(lesson), lesson))
            elif path == "/api/review":
                level = query_value("level") if "level" in query else "0"
                if level not in ("0", "1", "2"):
                    raise RequestError(400, "Неизвестный этап повторения.")
                card = review.exercise(query_value("skill"), int(level))
                if not starter.available():
                    trained = voice.status()["learner"]["labels"]
                    card["recognizableLines"] = [line for line in card["recognizableLines"] if line in trained]
                self._json(card)
            elif path == "/api/status":
                snapshot = voice.status()
                self._json({
                    "learnerLines": list(starter.LEARNER_LINES),
                    "practiceErrors": starter.PRACTICE_ERRORS,
                    "teacherLines": TEACHER_LINES,
                    "recognizableLines": list(dict.fromkeys([
                        *(starter.LEARNER_LINES if starter.available() else []),
                        *snapshot["learner"]["labels"],
                    ])),
                    "counts": {k: snapshot[k]["counts"] for k in voice.KINDS},
                    "trained": {k: snapshot[k]["trained"] for k in voice.KINDS},
                    "starterAvailable": starter.available(),
                    "voiceProfile": voice.profile_status(),
                    "llmModel": sam_qwen.MODEL,
                    "proofreadModel": sam_qwen.PROOFREAD_MODEL,
                    "upgradeModel": sam_qwen.UPGRADE_MODEL,
                    "googleAuthConfigured": bool(os.environ.get("SAM_GOOGLE_CLIENT_ID", "").strip()),
                })
            elif path == "/api/voice":
                mode = query_value("mode") if "mode" in query else "native"
                lesson = query_value("lesson") if mode == "pack" else None
                sound, mime = teacher_audio(query_value("text"), mode, lesson)
                self._send(200, sound, mime)
            elif path == "/api/confirm-voice":
                state, text = query_value("state"), query_value("text")
                if state not in STATES or text not in starter.listening_lines(state) or text in starter.PRACTICE_ERRORS:
                    raise RequestError(400, "Эту реплику нельзя подтвердить голосом.")
                if not starter_tts.available("bdl"):
                    raise RequestError(404, "Озвучка недоступна. Проверь ответ на экране.")
                self._send(200, starter_tts.synthesize(f"{text} {starter.CONFIRM_QUESTION}", speaker="bdl"), "audio/wav")
            elif path == "/api/practice-voice":
                state, text = query_value("state"), query_value("text")
                if state not in STATES and state not in review.LISTENING_STATES:
                    raise RequestError(400, "Неизвестный шаг урока.")
                if text in starter.PRACTICE_ERRORS or text not in starter.candidate_lines(state):
                    raise RequestError(404, "Для этого шага нет такого образца.")
                recording = native_lines.practice_recording(text)
                if recording:
                    self._send(200, recording.audio(), "audio/mpeg")
                elif starter_tts.available("slt"):
                    self._send(200, starter_tts.synthesize(text, speaker="slt"), "audio/wav")
                else:
                    raise RequestError(404, "Голос для образцов произношения недоступен.")
            else:
                raise RequestError(404, "Страница не найдена.")
            return

        if path == "/api/turn":
            body = self._fields("state", "text", lesson_turn=True)
            if not body["text"].strip() or len(body["text"]) > 400:
                raise RequestError(400, "Введи ответ длиной от 1 до 400 символов.")
            if body["state"] not in STATES:
                raise RequestError(400, "Неизвестный шаг урока.")
            if "order" in body and not body["state"].startswith("cafe_"):
                raise RequestError(400, "Заказ относится к уроку «В кафе».")
            reply = dialog.turn(body["state"], body["text"], body.get("order"),
                                attempts=body.get("attempts", 0))
            self._json(lesson_reply(lesson_conversation(body, reply)))
        elif path == "/api/coach/stream":
            body = self._fields("text", "language", conversation_turn=True, coach_turn=True)
            session_id = body.get("sessionId") or ""
            pronunciation_report = body.get("pronunciationReport")
            if not isinstance(session_id, str) or len(session_id) > 96:
                raise RequestError(400, "Неверный идентификатор сессии.")
            if pronunciation_report is not None and not isinstance(pronunciation_report, dict):
                raise RequestError(400, "Проверь отчёт по произношению.")
            uid = _request_user_id(self)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self._send_cors_headers()
            self.end_headers()
            try:
                for event, data in coach_stream_events(
                        body["text"], body.get("memory"), body["coachState"], body["language"],
                        spoken_answer=body.get("spokenAnswer", False),
                        read_aloud=query.get("readAloud") == ["yes"],
                        coach_style=body.get("coachStyle", "standard"),
                        history=body.get("history"),
                        auto_language=body.get("autoLanguage", False),
                        chat_mode=body.get("chatMode", body.get("chat_mode", "assistant")),
                        user_id=uid, session_id=session_id, pronunciation=pronunciation_report):
                    frame = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            except ValueError as error:
                frame = f"event: error\ndata: {json.dumps({'error': str(error)}, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()
        elif path in ("/api/coach", "/api/talk"):
            body = self._fields("text", "language", conversation_turn=True, coach_turn=True, legacy_talk=path == "/api/talk")
            session_id = body.get("sessionId") or ""
            pronunciation_report = body.get("pronunciationReport")
            if not isinstance(session_id, str) or len(session_id) > 96:
                raise RequestError(400, "Неверный идентификатор сессии.")
            if pronunciation_report is not None and not isinstance(pronunciation_report, dict):
                raise RequestError(400, "Проверь отчёт по произношению.")
            self._json(coach_turn(body["text"], body.get("memory"), body["coachState"], body["language"],
                                  speech_timing=body.get("speechTiming"), spoken_text=body.get("spokenText"),
                                  long_turn_transcript=body.get("longTurnTranscript", False),
                                  spoken_answer=body.get("spokenAnswer", False),
                                  skip_unclear=body.get("skipUnclear", False),
                                  partial_excerpt=body.get("partialExcerpt", False),
                                  grounded_topic=body.get("groundedTopic", False),
                                  chat_mode=body.get("chatMode", body.get("chat_mode", "ielts")),
                                  coach_style=body.get("coachStyle", "standard"), history=body.get("history"),
                                  voice_cues=body.get("voiceCues"), pronunciation_trial=body.get("pronunciationTrial"),
                                  auto_language=body.get("autoLanguage", False), web_selection=body.get("webSelection"),
                                  dialogue_model=sam_qwen.generate,
                                  preview=path == "/api/coach" and "preview" in query and query_value("preview") == "yes",
                                  user_id=_request_user_id(self), session_id=session_id, pronunciation=pronunciation_report))
        elif path == "/api/coach/listen/prepare":
            self._fields()
            prepare_coach_listening(short_answers=True)
            self._json({"preparing": True}, 202)
        elif path == "/api/coach/voice/words":
            body = self._fields("word", "spoken")
            reference_pronunciation.save(body["word"], body["spoken"])
            self._json({"words": reference_pronunciation.entries()})
        elif path == "/api/coach/voice/words/forget":
            body = self._fields("word")
            reference_pronunciation.forget(body["word"])
            self._json({"words": reference_pronunciation.entries()})
        elif path == "/api/coach/voice/prepare":
            self._fields()
            import local_voice_clone
            sam_qwen.prewarm()
            local_voice_clone.prepare()
            self._json({"preparing": True}, 202)
        elif path in ("/api/coach/voice", "/api/talk/voice"):
            import local_voice_clone
            # Older clients can still send preset/russian and the text-only talk request.
            body = self._fields("text", "tone") if path == "/api/coach/voice" else self._fields("text")
            utterance = body["text"].strip()
            tone = body.get("tone", "neutral")
            if not 1 <= len(utterance) <= 2400 or tone not in ("neutral", "playful", "encouraging", "angry"):
                raise RequestError(400, "Проверь длину текста и стиль голоса.")
            rate = query_value("rate") if "rate" in query else "1"
            if rate not in ("1", "0.8", "0.72"):
                raise RequestError(400, "Выбери обычный или медленный темп.")
            video2 = "preset" in query and query_value("preset") == "video2"
            options = {"preset": "video2"} if video2 else {}
            if tone != "neutral":
                options["tone"] = tone
            if "language" in query and query_value("language") in ("en", "ru", "kk"):
                options["language"] = query_value("language")
            if rate == "1" and query.get("dialogue") == ["yes"]:
                options["fast_dialogue"] = True
            try:
                sound = local_voice_clone.synthesize(utterance, **options)
            except local_voice_clone.VoiceUnavailable as error:
                raise RequestError(503, str(error)) from error
            timing = {"prosody": "reference-timing"} if local_voice_clone.has_reference_timing(sound) else {}
            if rate in ("0.8", "0.72"):
                from voice_profile import change_tempo
                sound = (change_tempo(sound, float(rate), tone="playful") if tone == "playful" else
                         change_tempo(sound, float(rate)))
            engine = "local-f5-reference-video2" if video2 else "local-f5-reference"
            self._send(200, sound, "audio/wav", voice_engine=engine, **timing)
        elif path == "/api/coach/long-turn":
            self._json(coach_audio.long_turn(self._body("audio/wav", 12_000_000), recognizer=local_whisper.recognize))
        elif path == "/api/coach/listen/language":
            samples = starter.read_wav(self._body("audio/wav", 400_000), max_seconds=4)
            spans = coach_audio.activity(samples)
            hint = local_whisper.preview_language(coach_audio.wave_bytes(samples)) if spans else None
            self._json({"language": hint})
        elif path == "/api/coach/listen":
            language = _coach_language(query_value("language"))
            language_hint = _coach_language(query_value("languageHint")) if "languageHint" in query else None
            checking = query_value("check") if "check" in query else "no"
            bilingual = query_value("bilingual") if "bilingual" in query else "no"
            if checking not in ("yes", "no") or bilingual not in ("yes", "no"):
                raise RequestError(400, "Неизвестный режим микрофона.")
            state = {key:query_value(key) for key in ("topic","move","goal_type","goal_move","phase","question") if key in query}
            wav = self._body("audio/wav", 9_000_000)
            if "target" in query:
                if query_value("target") != "client" or checking == "yes":
                    raise RequestError(400, "Неизвестное упражнение на произношение.")
                try:
                    trial = coach_listening.client_trial(wav)
                except FileNotFoundError as error:
                    raise RequestError(503, "Не удалось загрузить локальную модель проверки произношения.") from error
                self._json(trial)
                return
            recognizer = local_whisper.recognize
            if "lessonPrompt" in query:
                state["lessonPrompt"] = query_value("lessonPrompt")[:360]
            if "speechPrompt" in query:
                state["speechPrompt"] = query_value("speechPrompt")[:360]
            if language_hint and bilingual == "yes":
                recognizer = partial(recognizer, language_hint=language_hint)
            self._json(coach_audio.listen(wav, language, state, checking=checking == "yes", bilingual=bilingual == "yes",
                                          recognizer=recognizer))
        elif path == "/api/coach/pronunciation":
            label = self.headers.get_all("X-Spoken-Phrase", [])
            if len(label) != 1 or len(label[0]) > 1600:
                raise RequestError(400, "Введи точные слова из записи.")
            text = unquote(label[0], errors="strict")
            self._json(russian_voice.enroll(text, self._body("audio/wav", 1_000_000)))
        elif path == "/api/coach/pronunciation/forget":
            body = self._fields("text")
            self._json({"removed":russian_voice.forget(body["text"])})
        elif path == "/api/coach/pronunciation/drill":
            target = " ".join(query_value("target").split())
            if not 2 <= len(target) <= 220 or not re.search(r"[a-z]{2,}", target, re.I):
                raise RequestError(400, "Укажи английскую фразу для отработки произношения.")
            wav = self._body("audio/wav", 4_000_000)
            drill_res = coach_audio.assess_drill(wav, target, recognizer=local_whisper.recognize)
            rep = drill_res.get("pronunciationReport") if isinstance(drill_res, dict) else None
            uid = _request_user_id(self)
            if rep and isinstance(rep.get("overallScore"), (int, float)) and _profile_persistence_enabled(uid):
                target_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", target)
                focus_word = target_toks[0] if len(target_toks) == 1 else (
                    (rep.get("drill") or {}).get("targetWord") or (target_toks[0] if target_toks else "")
                )
                if focus_word:
                    import pronunciation as _pron
                    card = _pron.articulation_card(focus_word)
                    updated = user_profiles.record_pronunciation_practice(
                        uid,
                        focus_word,
                        int(rep["overallScore"]),
                        ipa=card.get("ipa", ""),
                        ru_guide=card.get("ruGuide", ""),
                    )
                    drill_res["weakSounds"] = updated.get("weakSounds", [])
            self._json(drill_res)
        elif path == "/api/talk/teach":
            raise RequestError(410, "Сэм ведёт IELTS Speaking. Для тренировки произношения используй словарь голоса.")
        elif path == "/api/talk/listen":
            awaiting = query_value("awaiting") if "awaiting" in query else ""
            examples = conversation.speech_examples({"awaiting": awaiting})
            wav = self._body("audio/wav", 1_000_000)
            self._json(talk_recognition.recognize(wav, examples, learned_dialogue.recent_questions(24), awaiting=awaiting))
        elif path == "/api/review":
            body = self._fields("skill", "text", review_level=True)
            self._json(review.evaluate(body["skill"], body["text"], body.get("level", 0)))
        elif path == "/api/explain":
            query = self._fields("query")["query"].strip()
            if not 1 <= len(query) <= 400:
                raise RequestError(400, "Введи вопрос длиной от 1 до 400 символов.")
            self._json(tutor_search.lookup(query))
        elif path == "/api/english/check-dictation":
            body = self._fields("itemId", "typed")
            if len(body["itemId"]) > 80 or len(body["typed"]) > 1000:
                raise RequestError(400, "Проверь длину ответа для диктанта.")
            self._json(english_trainer.grade_dictation(body["itemId"], body["typed"]))
        elif path == "/api/english/evaluate":
            body = self._fields("prompt", "answer", "mode")
            if body["mode"] not in ("translation", "writing", "part2"):
                raise RequestError(400, "Выбери режим проверки.")
            if not 1 <= len(body["prompt"].strip()) <= 2000 or not 1 <= len(body["answer"].strip()) <= 4000:
                raise RequestError(400, "Введи ответ длиной от 1 до 4000 символов.")
            self._json(english_trainer.evaluate_writing(body["prompt"], body["answer"], mode=body["mode"]))
        elif path == "/api/english/native-upgrade":
            body = self._fields("text")
            if not 1 <= len(body["text"].strip()) <= 1500:
                raise RequestError(400, "Введи фразу длиной от 1 до 1500 символов.")
            self._json(sam_qwen.native_upgrade(body["text"]))
        elif path == "/api/english/speaking-scorecard":
            body = self._optional_fields({"turns", "targetBand"}, maximum=65536)
            turns = body.get("turns")
            if not isinstance(turns, list) or not turns or len(turns) > 12:
                raise RequestError(400, "Передай от 1 до 12 реплик для оценки IELTS Speaking.")
            target_band = str(body.get("targetBand") or "7.5").strip()[:8]
            self._json(english_trainer.evaluate_speaking_session(turns, target_band=target_band))
        elif path == "/api/english/progress":
            body = self._optional_fields({"kind", "topicId", "itemId", "passed", "band"})
            kind = body.get("kind")
            if kind not in ("grammar", "writing", "reading", "dictation", "speaking_mock"):
                raise RequestError(400, "Неизвестный тип задания для профиля.")
            for key in ("topicId", "itemId"):
                if key in body and body[key] is not None and not isinstance(body[key], str):
                    raise RequestError(400, "Проверь идентификаторы задания.")
            band_val = body.get("band")
            if band_val is not None and (not isinstance(band_val, (int, float)) or isinstance(band_val, bool)):
                raise RequestError(400, "Проверь оценку Band.")
            updated = user_profiles.record_trainer_progress(
                _request_user_id(self),
                kind=kind,
                topic_id=body.get("topicId") or "",
                item_id=body.get("itemId") or "",
                passed=True if "passed" not in body else bool(body.get("passed")),
                band=band_val,
            )
            self._json(_profile_payload(updated))
        elif path == "/api/profile":
            body = self._optional_fields({"name", "goal", "cefrLevel", "targetBand", "addFact", "facts"})
            if "facts" in body and (not isinstance(body["facts"], list) or len(body["facts"]) > 20):
                raise RequestError(400, "Проверь список фактов профиля.")
            for key in ("name", "goal", "cefrLevel", "targetBand", "addFact"):
                if key in body and body[key] is not None and not isinstance(body[key], str):
                    raise RequestError(400, "Проверь поля профиля.")
            updated = user_profiles.update_profile(
                _request_user_id(self),
                name=body.get("name"),
                goal=body.get("goal"),
                cefr_level=body.get("cefrLevel"),
                target_band=body.get("targetBand"),
                add_fact=body.get("addFact"),
                facts=body.get("facts"),
            )
            self._json(_profile_payload(updated))
        elif path == "/api/profile/forget":
            body = self._optional_fields({"ruleKey", "fact"})
            for key in ("ruleKey", "fact"):
                if key in body and body[key] is not None and not isinstance(body[key], str):
                    raise RequestError(400, "Проверь параметры удаления памяти.")
            updated = user_profiles.forget_memory(
                _request_user_id(self),
                rule_key=body.get("ruleKey"),
                fact=body.get("fact"),
            )
            self._json(_profile_payload(updated))
        elif path == "/api/auth/google":
            body = self._fields("idToken")
            try:
                info = user_profiles.verify_google_id_token(body["idToken"])
            except RuntimeError as error:
                raise RequestError(503, str(error)) from error
            except ValueError as error:
                raise RequestError(401, str(error)) from error
            profile, token = user_profiles.link_google_user(
                info["googleSub"],
                email=info.get("email", ""),
                name=info.get("name", ""),
                avatar_url=info.get("avatarUrl", ""),
            )
            cookie = f"sam_session={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000"
            self._json({
                "profile": {**profile, "googleAuthConfigured": True},
                "token": token,
            }, set_cookie=cookie)
        elif path == "/api/listen":
            state = query_value("state") if "state" in query else None
            if state is not None and state not in STATES and state not in review.LISTENING_STATES and state != "voice_confirm":
                raise RequestError(400, "Неизвестный шаг урока.")
            sound = self._body("audio/wav", 1_000_000)
            self._json(recognize_reply(sound, state))
        elif path in {"/api/example", "/api/train"}:
            if path == "/api/example":
                kind, label = query_value("kind"), query_value("label")
                sound = self._body("audio/wav", 1_000_000)
            else:
                kind = self._fields("kind")["kind"]
            if kind not in voice.KINDS:
                raise RequestError(400, "Выбери тип записи.")
            if not STUDIO_LOCK.acquire(blocking=False):
                raise RequestError(409, "Студия занята. Дождись завершения и попробуй снова.")
            try:
                if path == "/api/example":
                    lines = starter.LEARNER_LINES if kind == "learner" else TEACHER_LINES
                    if label not in lines:
                        raise RequestError(400, "Выбери реплику из списка.")
                    result = voice.save_example(kind, label, sound)
                    result["message"] = "Пример сохранён."
                else:
                    result = voice.train(kind)
                    result["message"] = (result["profileMessage"] if kind == "teacher" else
                                         f"Обучение завершено. Изучено фраз: {len(result['labels'])}.")
            finally:
                STUDIO_LOCK.release()
            self._json(result)
        else:
            raise RequestError(404, "Такого действия нет.")

    def _handle(self, writing):
        try:
            self._dispatch(writing)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except RequestError as error:
            self._json({"error": str(error)}, error.status)
        except ValueError as error:
            self._json({"error": str(error)}, 400)
        except Exception as error:
            self.log_error("local service error: %s", type(error).__name__)
            self._json({"error": "Не удалось выполнить операцию. Проверь локальные файлы модели."}, 500)

    def log_request(self, code="-", size="-"):
        # Teacher replies are included in some request URLs; keep logs small.
        pass

    def do_GET(self):
        self._handle(False)

    def do_POST(self):
        self._handle(True)

    def do_OPTIONS(self):
        try:
            self._check_origin(bool(_header_value(self, "Origin")))
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
        except RequestError as error:
            self._json({"error": str(error)}, error.status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="Порт локального сервера.")
    parser.add_argument("--open", action="store_true", help="Открыть урок в браузере.")
    options = parser.parse_args()
    if not 0 <= options.port <= 65535:
        parser.error("порт должен быть от 0 до 65535")
    try:
        server = TutorServer(("127.0.0.1", options.port), TutorHandler)
    except OSError as error:
        sys.exit(f"Не удалось открыть локальный порт {options.port}: {error}")
    # launchctl stop and a normal process termination should also release the
    # local speech workers registered with atexit.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with server:
        sam_qwen.prewarm()
        if importlib.util.find_spec("f5_tts") is not None:
            import local_voice_clone
            if local_voice_clone.REF_AUDIO.is_file() and local_voice_clone.MODEL.is_dir():
                local_voice_clone.prepare()
        print(f"Урок открыт по адресу http://127.0.0.1:{server.server_port}/", flush=True)
        if options.open:
            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
