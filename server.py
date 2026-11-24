"""Local web interface for the speaking tutor. Run python3 server.py."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import dialog
import conversation
import coach_audio
import english_word_segments
import coach_language
import coach_style as delivery
import ielts_practice
import learned_dialogue
import pronunciation
import reference_pronunciation
from lessons import LESSONS, STATES, STEP_ALIAS, valid_order
import native_lines
import neural_tts
import real_ai_engine
import review
import russian_voice
import speaking_coach
import starter
import starter_tts
import talk_recognition
import teacher_pack
import tutor_search
import voice


STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/talk.js": ("talk.js", "text/javascript; charset=utf-8"),
    "/static/tutor-face.js": ("tutor-face.js", "text/javascript; charset=utf-8"),
    "/static/tutor-face.css": ("tutor-face.css", "text/css; charset=utf-8"),
    "/static/review-progress.js": ("review-progress.js", "text/javascript; charset=utf-8"),
    "/static/voice-turn.js": ("voice-turn.js", "text/javascript; charset=utf-8"),
    "/static/voice-words.js": ("voice-words.js", "text/javascript; charset=utf-8"),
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
    session = conversation._memory(memory)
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
    turn_res = conversation.turn(text, session, lookup=learned_dialogue.lookup)
    if not turn_res.get("understood") and real_ai_engine.is_live_mode():
        lang = "ru" if re.search(r"[а-яё]", text, re.I) else "en"
        ai_ans = real_ai_engine.call_llm(
            "You are Sam, an AI speaking tutor. Answer the user's question clearly, warmly, and concisely in " + ("Russian" if lang == "ru" else "English") + ". 1-3 sentences maximum.",
            text
        )
        if ai_ans:
            turn_res = conversation._reply(session, ai_ans, source="coach", understood=True)
    return talk_reply(turn_res)


def _coach_language(value):
    if value not in ("en", "ru"):
        raise ValueError("Выбери русский или английский язык.")
    return value


def prepare_coach_listening(*, short_answers):
    if short_answers:
        coach_audio.warmup_short_answers()
    if coach_audio.english_extended_speech.MODEL.is_file():
        try:
            coach_audio.english_extended_speech.warmup()
        except OSError:
            pass  # The NumPy reader remains available with the base installation.


def _coach_view(reply, state, language, tone, coach_style):
    examples = list(speaking_coach.speech_examples(state, language=language))
    practice = ielts_practice.view(state, language)
    if practice["phase"] == "preparation" and reply["text"] == ielts_practice.prompt(state, language):
        reply = {**reply, "displayText": ("У тебя минута на заметки." if language == "ru" else
                                          "You have a minute to make notes.")}
    spoken = reply.get("voiceText") or reply["text"]
    return {**reply, "coachState":state, "coachStyle":coach_style, "language":language, "tone":tone, "practice":practice,
            "playbackRate":state["practice"]["playbackRate"],
            "voiceText":native_lines.coach_wording(spoken) if language == "en" else spoken, "voicePhrases":examples}


def start_coach(language="en", chat_mode="ielts", *, coach_style="standard"):
    _coach_language(language)
    delivery.validate(coach_style)
    text, state = ielts_practice.start(language)
    if coach_style == "edgy":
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


def coach_turn(text, memory, state, language, *, speech_timing=None, spoken_text=None,
               long_turn_transcript=False, partial_excerpt=False, grounded_topic=False, spoken_answer=False,
               skip_unclear=False, chat_mode="ielts", coach_style="standard"):
    _coach_language(language)
    delivery.validate(coach_style)
    if not ielts_practice.validate_state(state) or not isinstance(text, str):
        raise ValueError("Проверь реплику и состояние разговора с учителем.")
    state = ielts_practice.session_state(state)
    phase = state["practice"]["phase"]
    if (type(long_turn_transcript) is not bool or type(partial_excerpt) is not bool or type(spoken_answer) is not bool
            or type(grounded_topic) is not bool or type(skip_unclear) is not bool or (grounded_topic and not partial_excerpt)):
        raise ValueError("Проверь тип расшифровки.")
    session = conversation._memory(memory)
    if skip_unclear:
        if (text != "" or phase not in ("interview", "discussion") or state["goal"] or session["awaiting"]
                or long_turn_transcript or partial_excerpt or spoken_answer or speech_timing is not None or spoken_text is not None):
            raise ValueError("Пропустить можно только нераспознанный ответ на вопрос интервью или дискуссии.")
        line = ielts_practice.skip_unclear(state, language)
        reply = conversation._reply(session, line, source="coach", understood=False)
        return _coach_view({**reply, "skippedUnclear": True}, state, language, "encouraging", coach_style)
    maximum = (4000 if phase in ("preparation", "longTurn") or long_turn_transcript else
               ielts_practice.ANSWER_LIMIT if spoken_answer and phase in ("interview", "discussion") and not state["goal"] else 400)
    text = text.strip()
    if not 1 <= len(text) <= maximum:
        raise ValueError(f"Введи реплику от 1 до {maximum} символов.")
    if partial_excerpt:
        if grounded_topic:
            valid_detail = english_word_segments.describes_topic(text.lower())
        else:
            valid_detail = re.fullmatch(r"[a-zA-Z]+(?:'[a-zA-Z]+)*(?: [a-zA-Z]+(?:'[a-zA-Z]+)*){2,11}", text)
        if (phase not in ("interview", "discussion") or language != "en" or state["goal"]
                or session["awaiting"] or long_turn_transcript or spoken_text is not None or speech_timing is not None
                or session["last"].startswith("You mentioned “")
                or not valid_detail):
            raise ValueError("Фрагмент можно уточнить во время обычного английского ответа.")
        follow = (conversation._vary(session, *ielts_practice.detail_questions(text, phase)) if grounded_topic else
                  conversation._vary(session, *ielts_practice.excerpt_questions(text, phase)))
        line = f"You mentioned “{text}”. {follow}"
        reply = conversation._reply(session, line, source="coach")
        if grounded_topic:
            reply.update(groundedTopic=True, voiceText=follow)
        return _coach_view({**reply, "partialExcerpt": True}, state, language, "encouraging", coach_style)
    if speech_timing is not None or spoken_text is not None:
        if phase not in ("preparation", "longTurn") or ielts_practice.command(text) not in ielts_practice.FINISH:
            raise ValueError("Запись относится к завершению монолога.")
        if speech_timing is not None:
            speech_timing = ielts_practice.timing_values(speech_timing)
        if spoken_text is not None and (not isinstance(spoken_text, str) or len(spoken_text) > 4000
                                        or spoken_text.strip() and speech_timing and not speech_timing["speechDetected"]):
            raise ValueError("Проверь расшифровку записи.")
    if long_turn_transcript:
        if phase not in ("discussion", "complete") or not (state["practice"]["timing"] or {}).get("speechDetected"):
            raise ValueError("Расшифровку можно добавить после записанного монолога.")
        line, state = ielts_practice.transcript_feedback(state, text, language)
        tone = "encouraging"
        if coach_style == "edgy" and state["practice"]["longAnswer"] == text:
            line, tone = delivery.feedback(line, session, language, answer=text)
        return _coach_view(conversation._reply(session, line, source="coach"), state, language, tone, coach_style)
    key = ielts_practice.command(text)
    if coach_style == "edgy" and _ANGRY_REPLAY.fullmatch(key):
        words = ielts_practice.prompt(state, language)
        if re.search(r"\b(?:это|that|it)\b", key) and "question" not in key and 0 < len(session["last"]) < 600:
            words = session["last"]
        reply = conversation._reply(session, words, source="coach", awaiting="")
        return _coach_view(reply, state, language, "angry", coach_style)
    requested_style = delivery.style_request(text)
    if requested_style:
        help_language = "ru" if re.search(r"[а-яё]", text, re.I) else language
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
        line = coach_language.reply(language_request, "ru" if re.search(r"[а-яё]", text, re.I) else language)
        if intent == "switch" and target in {"ru", "en"}:
            language = target
            if coach_style == "edgy":
                choices = (("По-русски? Охуенно, погнали.", "Перейдём на русский. Где мы остановились?", "Ладно, теперь по-русски.")
                           if language == "ru" else ("English it is. Forget the fancy bullshit.", "Sure, let's switch to English.",
                                                    "Back to English. Pick up where you left off."))
                line = conversation._vary(session, *choices)
            line += " " + ielts_practice.prompt(state, language)
        reply = conversation._reply(session, line, source="coach", awaiting="")
        return _coach_view(reply, state, language, "encouraging", coach_style)
    old_samples = state["practice"]["samples"]
    line, state = ielts_practice.turn(text, state, language, timing=speech_timing, spoken_text=spoken_text)
    help_language = "ru" if re.search(r"[а-яё]", text, re.I) else language
    if line is None:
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
        return _coach_view(reply, state, language, tone, coach_style)
    if not line:
        return _coach_view({"text":"", "hint":"", "memory":session, "source":"coach",
                            "understood":True, "listenAgain":True}, state, language, "neutral", coach_style)
    tone = "encouraging"
    display = None
    if coach_style == "edgy":
        practice = state["practice"]
        if key in {"привет", "привет сэм", "здравствуйте", "hello", "hello sam", "hi", "hi sam", "hey"}:
            choices = (("Здорово! Забей на зубрёжку и прочую хуйню.", "Привет! Ну что, продолжаем?", "Я тут. Давай с того же места.")
                       if help_language == "ru" else ("Hey! Let's skip the textbook bullshit.", "Hey there. Ready when you are.",
                                                      "Hi again! Pick up where you left off."))
            line = conversation._vary(session, *choices) + " " + ielts_practice.prompt(state, language)
        elif old_samples != practice["samples"] and practice["samples"] and practice["samples"][-1] == text:
            if practice["phase"] == "complete":
                line, tone = delivery.feedback(line, session, language, answer=text)
            elif practice["phase"] == "preparation":
                # Keep the card and its one-minute instruction, even on a sensitive answer.
                card = line
                styled, tone = delivery.followup(card, session, language, answer=text)
                reaction = styled.replace(card, "", 1).strip()
                line = " ".join(filter(None, (reaction, card)))
                timing = "У тебя минута на заметки." if language == "ru" else "You have a minute to make notes."
                display = " ".join(filter(None, (reaction, timing)))
            else:
                line, tone = delivery.followup(line, session, language, answer=text)
        elif (key in ielts_practice.FINISH and phase in ("preparation", "longTurn") and practice["phase"] == "discussion"
              or ielts_practice.FEEDBACK.fullmatch(key) or key in {"feedback", "обратная связь", "разбор ответа"}):
            answer = ielts_practice.feedback_answer(practice, long_only=practice["phase"] == "longTurn")
            if answer:
                line, tone = delivery.feedback(line, session, help_language, answer=answer)
    elif re.search(r"\b(?:rich|wealthy|millionaire|богат\w*|миллион\w*)\b", text, re.I):
        tone = "playful"
    reply = conversation._reply(session, line, source="coach", awaiting="")
    if display:
        reply["displayText"] = display
    return _coach_view(reply, state, language, tone, coach_style)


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


class TutorServer(ThreadingHTTPServer):
    # A cold Chrome page opens several asset connections at the same time.
    request_queue_size = 64


class TutorHandler(BaseHTTPRequestHandler):
    timeout = 15

    def _send(self, status, data, content_type, *, voice_engine=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if voice_engine:
            self.send_header("X-Sam-Voice", voice_engine)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, result, status=200):
        self._send(status, json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")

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

    def _fields(self, *names, lesson_turn=False, review_level=False, conversation_turn=False, coach_turn=False,
                legacy_talk=False):
        try:
            maximum = 65536 if conversation_turn or lesson_turn else 8192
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
            supplied.difference_update(("speechTiming", "spokenText", "longTurnTranscript", "partialExcerpt", "groundedTopic", "spokenAnswer", "skipUnclear", "chatMode", "chat_mode", "coachStyle"))
        memory_key = "memory" if conversation_turn else "talkMemory"
        if (conversation_turn or lesson_turn) and memory_key in supplied:
            supplied.remove(memory_key)
            payload[memory_key] = conversation._memory(payload[memory_key])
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
        port = self.server.server_address[1]
        suffix = "" if port == 80 else f":{port}"
        hosts = {name + suffix for name in ("localhost", "127.0.0.1")}
        host_headers = self.headers.get_all("Host", [])
        if len(host_headers) != 1 or host_headers[0] not in hosts:
            raise RequestError(403, "Доступен только локальный адрес приложения.")
        if writing:
            origin = self.headers.get("Origin")
            if ((origin is not None and origin != f"http://{host_headers[0]}")
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                raise RequestError(403, "Открой урок с локального адреса приложения.")

    def _dispatch(self, writing):
        self._check_origin(writing)
        url = urlsplit(self.path)
        if url.scheme or url.netloc:
            raise RequestError(400, "Неверный адрес.")
        path = url.path
        query = parse_qs(url.query, max_num_fields=6, keep_blank_values=True)

        def query_value(key):
            values = query.get(key, [])
            if len(values) != 1:
                raise RequestError(400, "Проверь параметры запроса.")
            return values[0]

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
                language = query_value("language") if "language" in query else "en"
                prepare_coach_listening(short_answers=language == "en")
                style = query_value("coachStyle") if "coachStyle" in query else "standard"
                self._json(start_coach(language, coach_style=style))
            elif path == "/api/coach/voice-lines":
                self._json(native_lines.recorded_sentences())
            elif path == "/api/coach/pronunciation":
                self._json({"phrases":russian_voice.enrolled_phrases()})
            elif path == "/api/coach/voice/words":
                self._json({"words": reference_pronunciation.entries()})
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
        elif path in ("/api/coach", "/api/talk"):
            body = self._fields("text", "language", conversation_turn=True, coach_turn=True, legacy_talk=path == "/api/talk")
            self._json(coach_turn(body["text"], body.get("memory"), body["coachState"], body["language"],
                                  speech_timing=body.get("speechTiming"), spoken_text=body.get("spokenText"),
                                  long_turn_transcript=body.get("longTurnTranscript", False),
                                  spoken_answer=body.get("spokenAnswer", False),
                                  skip_unclear=body.get("skipUnclear", False),
                                  partial_excerpt=body.get("partialExcerpt", False),
                                  grounded_topic=body.get("groundedTopic", False),
                                  chat_mode=body.get("chatMode", body.get("chat_mode", "ielts")),
                                  coach_style=body.get("coachStyle", "standard")))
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
            local_voice_clone.prepare()
            self._json({"preparing": True}, 202)
        elif path == "/api/coach/voice":
            body = self._fields("text", "tone")
            preset = query_value("preset") if "preset" in query else (query_value("russian") if "russian" in query else "unified")
            tone = body["tone"]
            if not isinstance(body["text"], str) or not 1 <= len(body["text"].strip()) <= 2400 or tone not in ("neutral", "playful", "encouraging", "angry"):
                raise RequestError(400, "Проверь длину текста и стиль голоса.")
            if preset == "nurlan":
                import local_voice_clone
                rate = query_value("rate") if "rate" in query else "1"
                if rate not in ("1", "0.8"):
                    raise RequestError(400, "Выбери обычный или медленный темп.")
                try:
                    sound = (local_voice_clone.synthesize(body["text"], tone="angry") if tone == "angry" else
                             local_voice_clone.synthesize(body["text"]))
                except local_voice_clone.VoiceUnavailable as error:
                    raise RequestError(503, str(error)) from error
                if rate == "0.8":
                    from voice_profile import change_tempo
                    sound = change_tempo(sound, float(rate))
                self._send(200, sound, "audio/wav", voice_engine="local-f5-reference")
                return
            recording = native_lines.exact_recording(body["text"]) if tone != "angry" else None
            if recording:
                self._send(200, recording.audio(), "audio/mpeg")
            else:
                if preset != "classic" and preset not in ("own", "system"):
                    import elevenlabs_tts
                    if elevenlabs_tts.get_api_key():
                        cloned_sound = elevenlabs_tts.synthesize(body["text"], tone=tone)
                        if cloned_sound:
                            self._send(200, cloned_sound, "audio/mpeg")
                            return

                    sound = neural_tts.synthesize(body["text"], tone=body["tone"], preset=preset)
                    if sound:
                        self._send(200, sound, "audio/mpeg")
                        return
                engine = "system" if preset == "system" else "own"
                sound = starter_tts.synthesize_coach(body["text"], tone="neutral" if tone == "angry" else tone, russian=engine)
                if tone == "angry":
                    from voice_profile import change_tempo
                    sound = change_tempo(sound, tone=tone)
                self._send(200, sound, "audio/wav")
        elif path == "/api/coach/long-turn":
            self._json(coach_audio.long_turn(self._body("audio/wav", 12_000_000)))
        elif path == "/api/coach/listen":
            language = _coach_language(query_value("language"))
            checking = query_value("check") if "check" in query else "no"
            bilingual = query_value("bilingual") if "bilingual" in query else "no"
            if checking not in ("yes", "no") or bilingual not in ("yes", "no"):
                raise RequestError(400, "Неизвестный режим микрофона.")
            state = {key:query_value(key) for key in ("topic","move","goal_type","goal_move","phase") if key in query}
            wav = self._body("audio/wav", 9_000_000)
            self._json(coach_audio.listen(wav, language, state, checking=checking == "yes", bilingual=bilingual == "yes"))
        elif path == "/api/coach/pronunciation":
            label = self.headers.get_all("X-Spoken-Phrase", [])
            if len(label) != 1 or len(label[0]) > 1600:
                raise RequestError(400, "Введи точные слова из записи.")
            text = unquote(label[0], errors="strict")
            self._json(russian_voice.enroll(text, self._body("audio/wav", 1_000_000)))
        elif path == "/api/coach/pronunciation/forget":
            body = self._fields("text")
            self._json({"removed":russian_voice.forget(body["text"])})
        elif path == "/api/talk/teach":
            raise RequestError(410, "Сэм ведёт IELTS Speaking. Для тренировки произношения используй словарь голоса.")
        elif path == "/api/talk/voice":
            text = self._fields("text")["text"].strip()
            if not 1 <= len(text) <= 2400:
                raise RequestError(400, "Слишком длинная или пустая реплика для озвучки.")
            sound = neural_tts.synthesize(text)
            if sound:
                self._send(200, sound, "audio/mpeg")
                return
            spoken = pronunciation.speech_text(text)
            if not spoken or len(spoken) > 3200:
                raise RequestError(400, "Для этой реплики доступен текстовый ответ.")
            self._send(200, starter_tts.synthesize(spoken, speaker="bdl", flexible=True), "audio/wav")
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
    with server:
        print(f"Урок открыт по адресу http://127.0.0.1:{server.server_port}/", flush=True)
        if options.open:
            # Start the installed default voice while the browser itself opens.
            # The worker is reused by the page and by subsequent typed replies.
            if importlib.util.find_spec("f5_tts") is not None:
                import local_voice_clone
                if local_voice_clone.REF_AUDIO.is_file() and local_voice_clone.MODEL.is_dir():
                    local_voice_clone.prepare()
            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
