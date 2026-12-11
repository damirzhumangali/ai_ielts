"""Public demo API. Only text generation, transcription and synthesis are exposed."""
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import http.client
import io
import json
import re
import sys
import threading
import time
import wave
from urllib.parse import parse_qs, urlsplit, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lesson_session
import coach_language
import coach_audio
import local_whisper
import native_lines
import sam_qwen
import starter
from server import start_coach

CHAT_SLOTS = threading.BoundedSemaphore(3)
VOICE_SLOTS = threading.BoundedSemaphore(6)
AUDIO_SLOTS = threading.BoundedSemaphore(4)
slots = CHAT_SLOTS
LIMITS = {
    "/chat": 640000,
    "/chat/stream": 640000,
    "/voice": 6000,
    "/listen": 1440044,
    "/language": 1440044,
    "/pronunciation/drill": 4000000,
    "/room": 640000,
    "/prepare": 2048,
    "/voice/prepare": 2048,
    "/native-upgrade": 12000,
}


for action in ("open", "turn", "dispute", "progress"):
    LIMITS["/lesson/" + action] = 640000


def _route_slot(route):
    if route == "/voice":
        return VOICE_SLOTS
    if route in ("/listen", "/language", "/prepare", "/voice/prepare", "/lesson/progress", "/pronunciation/drill"):
        return AUDIO_SLOTS
    return CHAT_SLOTS


_warm_lock = threading.Lock()
_voice_prepared_at = float("-inf")


def prepare_voice():
    global _voice_prepared_at
    with _warm_lock:
        if time.monotonic() - _voice_prepared_at < 300:
            return
        conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=5)
        try:
            conn.request("POST", "/api/coach/voice/prepare", b"{}", {"Content-Type": "application/json"})
            response = conn.getresponse()
            response.read()
            if response.status not in (200, 202):
                raise RuntimeError("voice preparation")
            _voice_prepared_at = time.monotonic()
        finally:
            conn.close()


def _voice_text(text, language):
    clean = sam_qwen._strip_markdown_for_speech(text)
    if language == "en" and not re.search(r"[а-яё]", clean, re.I):
        return native_lines.coach_wording(clean)
    return clean


def _safe_tone(tone, style):
    resolved = tone if tone in ("neutral", "encouraging", "angry", "playful") else "encouraging"
    return "encouraging" if style == "standard" and resolved == "angry" else resolved


def _parse_chat_request(body):
    text = body["text"].strip()
    history = body.get("history", [])
    if not isinstance(history, list) or len(history) > 512:
        raise ValueError()
    context = []
    remaining = 5000
    for item in reversed(history[-24:]):
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise ValueError()
        previous = item.get("text", item.get("content"))
        if not isinstance(previous, str):
            raise ValueError()
        if not remaining:
            break
        previous = previous[:min(remaining, 2000)]
        remaining -= len(previous)
        context.append({"role": item["role"], "text": previous})
    context.reverse()
    raw_lang = body.get("language")
    hint = raw_lang if raw_lang in ("en", "ru", "kk") else "ru"
    if body.get("autoLanguage") is False:
        req = coach_language.request(text)
        language = req[0] if (req and req[1] == "switch") else hint
    else:
        language = coach_language.turn_language(text, hint)
    edgy = body.get("edgy") is True or body.get("coachStyle") == "edgy"
    style = "edgy" if edgy else "standard"
    task_name = "english_tutor" if body.get("chatMode") == "tutor" else "assistant"
    spoken_answer = bool(body.get("spokenAnswer"))
    return text, language, style, task_name, context, spoken_answer


def _build_chat_reply(route, text, answer, tone, language, style, task_name):
    mode = "tutor" if task_name == "english_tutor" else "assistant"
    reply = start_coach(language, mode, coach_style=style) if route in ("/room", "/chat/stream") else {}
    reply.update(
        text=answer,
        tone=_safe_tone(tone, style),
        coachStyle=style,
        language=language,
        voiceText=_voice_text(answer, language),
        dialogueEngine=sam_qwen.MODEL,
    )
    if task_name == "english_tutor":
        reply["corrections"] = sam_qwen.proofread_english(text)
    return reply


class Handler(BaseHTTPRequestHandler):
    timeout = 90

    def send_sse(self, event, data):
        frame = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(frame)
        self.wfile.flush()

    def reply(self, code, data, mime="application/json", *, reference_timing=False):
        if mime == "application/json":
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        if reference_timing:
            self.send_header("X-Sam-Prosody", "reference-timing")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        target = urlsplit(self.path)
        if target.path == "/health":
            return self.reply(200, {"online": True})
        if target.path == "/room":
            params = parse_qs(target.query)
            raw_lang = params.get("language", ["ru"])[0]
            language = raw_lang if raw_lang in ("en", "ru", "kk") else "ru"
            style = "edgy" if params.get("coachStyle") == ["edgy"] else "standard"
            return self.reply(200, start_coach(language, "assistant", coach_style=style))
        self.send_error(404)

    def do_POST(self):
        target = urlsplit(self.path)
        route = target.path
        if route not in LIMITS:
            return self.send_error(404)
        slot = _route_slot(route)
        if not slot.acquire(blocking=False):
            return self.reply(429, {"error": "Сэм сейчас занят. Попробуй через несколько секунд."})
        headers_sent = False
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMITS[route]:
                return self.send_error(413)
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.send_error(400)
            if route.startswith("/lesson/"):
                return self.reply(200, lesson_session.handle(route.rsplit("/", 1)[1], json.loads(raw)))
            if route == "/voice/prepare":
                prepare_voice()
                return self.reply(202, {"preparing": True})
            if route == "/prepare":
                sam_qwen.prewarm()
                return self.reply(200, {"preparing": True})
            if route == "/pronunciation/drill":
                params = parse_qs(target.query)
                phrase = " ".join((params.get("target", [""])[0]).split())
                if not 2 <= len(phrase) <= 220 or not re.search(r"[a-z]{2,}", phrase, re.I):
                    raise ValueError()
                return self.reply(200, coach_audio.assess_drill(raw, phrase, recognizer=local_whisper.recognize))
            if route in ("/listen", "/language"):
                with wave.open(io.BytesIO(raw)) as wav:
                    if wav.getparams()[:3] != (1, 2, 16000) or not 2000 <= wav.getnframes() <= 720000:
                        raise ValueError()
                if route == "/language":
                    if not coach_audio.activity(starter.read_wav(raw, max_seconds=45)):
                        return self.reply(200, {"language": None})
                    return self.reply(200, {"language": local_whisper.preview_language(raw)})
                params = parse_qs(target.query)
                raw_lang = params.get("language", ["ru"])[0]
                language = raw_lang if raw_lang in ("en", "ru", "kk") else "ru"
                checking = params.get("check") == ["yes"]
                prompt_state = {
                    key: params.get(key, [""])[0][:360]
                    for key in ("topic", "question", "lessonPrompt", "speechPrompt")
                    if params.get(key, [""])[0]
                }
                recognizer = local_whisper.recognize
                hint = params.get("languageHint", [""])[0]
                if hint in ("en", "ru", "kk") and not checking:
                    recognizer = partial(recognizer, language_hint=hint)
                return self.reply(
                    200,
                    coach_audio.listen(raw, language, prompt_state, checking=checking, bilingual=True, recognizer=recognizer) or {"text": ""},
                )
            body = json.loads(raw)
            if not isinstance(body, dict) or not isinstance(body.get("text"), str):
                raise ValueError()
            text = body["text"].strip()
            if not 0 < len(text) <= (2400 if route == "/voice" else 4000):
                raise ValueError()
            if route == "/native-upgrade":
                return self.reply(200, sam_qwen.native_upgrade(text))
            if route == "/voice":
                tone = body.get("tone", "neutral")
                if tone not in ("neutral", "encouraging", "angry", "playful"):
                    raise ValueError()
                conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=90)
                try:
                    params = parse_qs(target.query)
                    raw_rate = params.get("rate", ["1"])[0]
                    voice = {
                        "dialogue": "yes",
                        "preset": "video2" if params.get("preset") == ["video2"] else "nurlan",
                        "rate": raw_rate if raw_rate in ("1", "0.8", "0.72") else "1",
                    }
                    raw_voice_lang = params.get("language", [""])[0]
                    if raw_voice_lang in ("en", "ru", "kk"):
                        voice["language"] = raw_voice_lang
                    conn.request("POST", "/api/coach/voice?" + urlencode(voice), json.dumps({"text": text, "tone": tone}), {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    audio = response.read()
                    if response.status != 200 or not audio.startswith(b"RIFF"):
                        raise RuntimeError("voice")
                    return self.reply(200, audio, "audio/wav", reference_timing=response.getheader("X-Sam-Prosody") == "reference-timing")
                finally:
                    conn.close()
            text, language, style, task_name, history_rows, spoken_answer = _parse_chat_request(body)
            if route == "/chat/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                headers_sent = True
                self.close_connection = True
                self.send_sse("language", language)
                emitted_delta = False
                emitted_done = False
                for event, data in sam_qwen.generate_stream(
                    text,
                    language=language,
                    style=style,
                    history=history_rows,
                    task=task_name,
                    spoken_answer=spoken_answer,
                    read_aloud=spoken_answer or parse_qs(target.query).get("readAloud") == ["yes"],
                ):
                    if event == "delta":
                        emitted_delta = True
                        self.send_sse("delta", data)
                    elif event == "tone":
                        self.send_sse("tone", _safe_tone(data, style))
                    elif event == "sentence":
                        self.send_sse("sentence", {"text": data, "voiceText": _voice_text(data, language)})
                    elif event == "done":
                        emitted_done = True
                        if isinstance(data, dict) and data.get("text"):
                            answer = data["text"]
                            tone = data.get("tone") or sam_qwen.take_tone(answer, user_text=text, style=style)
                        else:
                            answer = sam_qwen.generate(
                                text,
                                language=language,
                                style=style,
                                history=history_rows,
                                task=task_name,
                                spoken_answer=spoken_answer,
                            )
                            if not answer or not answer.strip():
                                self.send_sse("error", {"error": "Сэм сейчас недоступен. Попробуй ещё раз чуть позже."})
                                return
                            tone = sam_qwen.take_tone(answer, user_text=text, style=style)
                            if not emitted_delta:
                                self.send_sse("tone", _safe_tone(tone, style))
                                self.send_sse("delta", answer)
                                self.send_sse("sentence", {"text": answer, "voiceText": _voice_text(answer, language)})
                        self.send_sse("done", _build_chat_reply(route, text, answer, tone, language, style, task_name))
                        return
                if not emitted_done:
                    self.send_sse("error", {"error": "Сэм сейчас недоступен. Попробуй ещё раз чуть позже."})
                return
            answer = sam_qwen.generate(
                text,
                language=language,
                style=style,
                history=history_rows,
                task=task_name,
                spoken_answer=spoken_answer,
            )
            if not answer or not answer.strip():
                raise RuntimeError("chat")
            tone = sam_qwen.take_tone(answer, user_text=text, style=style)
            self.reply(200, _build_chat_reply(route, text, answer, tone, language, style, task_name))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, EOFError, wave.Error):
            if not headers_sent:
                self.reply(400, {"error": "Проверь текст или запись и попробуй ещё раз."})
        except Exception:
            if headers_sent:
                try:
                    self.send_sse("error", {"error": "Сэм сейчас недоступен. Попробуй ещё раз чуть позже."})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            else:
                self.reply(503, {"error": "Сэм сейчас недоступен. Попробуй ещё раз чуть позже."})
        finally:
            slot.release()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8877), Handler).serve_forever()
