"""Persistent bilingual whisper.cpp recognition on this computer."""
import atexit
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time

import coach_language_id
import starter


MODEL = Path(__file__).resolve().parent / "models" / "whisper" / "ggml-small-q5_1.bin"
TURBO_MODEL = MODEL.with_name("ggml-large-v3-turbo-q5_0.bin")
SOURCE = "local-whisper-small"
_LANGUAGES = {"english": "en", "russian": "ru", "en": "en", "ru": "ru"}
_LOCK = threading.Lock()
_services = {}
_retry_after = {}


class _WhisperServer:
    def __init__(self, binary, model):
        # A private URL distinguishes this specific child from other local
        # services, including a process which wins the ephemeral-port race.
        self.prefix = "/sam-" + secrets.token_hex(20)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.public = tempfile.TemporaryDirectory(prefix="sam-whisper-empty-")
        try:
            self.process = subprocess.Popen(
                [binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port),
                 "--request-path", self.prefix, "--public", self.public.name, "-t", "6",
                 "--no-fallback", "--no-language-probabilities", "--best-of", "1", "--beam-size", "1"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError:
            self.public.cleanup()
            raise
        self.ready = False

    def request(self, method, path, timeout, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, self.prefix + path, body=body, headers=headers or {})
            response = conn.getresponse()
            if response.status != 200:
                raise OSError(f"Local whisper.cpp returned {response.status}")
            return json.loads(response.read(2_000_000))
        finally:
            conn.close()

    def await_ready(self):
        if self.ready:
            return
        deadline = time.monotonic() + 12
        while self.process.poll() is None and time.monotonic() < deadline:
            try:
                status = self.request("GET", "/health", .3)
                if isinstance(status, dict) and status.get("status") == "ok":
                    self.ready = True
                    return
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(.06)
        raise OSError("Local whisper.cpp did not start")

    def transcribe(self, wav, language):
        self.await_ready()
        boundary = "SamWav" + secrets.token_hex(16)
        fields = {"language": language, "response_format": "verbose_json"}
        chunks = [
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n').encode()
            for key, value in fields.items()
        ]
        chunks += [(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="answer.wav"\r\n'
                    'Content-Type: audio/wav\r\n\r\n').encode(), wav, f"\r\n--{boundary}--\r\n".encode()]
        return self.request("POST", "/inference", max(10, len(wav) / 32_000),
                            b"".join(chunks), {"Content-Type": "multipart/form-data; boundary=" + boundary})

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.public.cleanup()


def _get_service(model):
    service = _services.get(model)
    if service is not None and service.process.poll() is None:
        return service
    _close(model)
    if time.monotonic() < _retry_after.get(model, 0) or not model.is_file():
        return None
    binary = shutil.which("whisper-server") or "/opt/homebrew/bin/whisper-server"
    if not os.access(binary, os.X_OK):
        return None
    _services[model] = _WhisperServer(binary, model)
    return _services[model]


def _close(model):
    service = _services.pop(model, None)
    if service is not None:
        service.close()


@atexit.register
def _close_all():
    for model in list(_services):
        _close(model)


def prewarm():
    """Start loading weights while Sam speaks. Actual requests wait for readiness."""
    if not _LOCK.acquire(blocking=False):
        return True
    try:
        # Loading the second encoder on the learner's first difficult answer
        # used to add seconds. Both child processes load their weights asynchronously.
        available = False
        for model in (MODEL, TURBO_MODEL):
            try:
                available |= _get_service(model) is not None
            except OSError:
                continue
        return available
    finally:
        _LOCK.release()


def _extract_whisper_words(segments):
    """Aggregate BPE token probabilities into per-word confidence items."""
    raw_groups = []
    for segment in segments:
        words = segment.get("words") if isinstance(segment, dict) else None
        if not isinstance(words, list):
            continue
        cur = None
        for entry in words:
            if not isinstance(entry, dict) or not isinstance(entry.get("word"), str):
                continue
            piece = entry["word"]
            try:
                prob = float(entry.get("probability", 1.0))
                start_t = float(entry.get("start", 0.0))
                end_t = float(entry.get("end", start_t))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(prob):
                continue
            prob = max(0.0, min(1.0, prob))
            starts_new = cur is None or piece[:1].isspace()
            if starts_new and re.fullmatch(r"\s*[.,!?;:\"”»)]+\s*", piece):
                continue
            if starts_new:
                if cur is not None:
                    raw_groups.append(cur)
                cur = {"raw": piece, "probs": [prob], "start": start_t, "end": end_t}
            else:
                cur["raw"] += piece
                cur["probs"].append(prob)
                cur["end"] = max(cur["end"], end_t)
        if cur is not None:
            raw_groups.append(cur)

    word_scores = []
    for group in raw_groups:
        tokens = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", group["raw"].replace("’", "'"))
        conf = round(min(group["probs"]), 3)
        for tok in tokens:
            word_scores.append({
                "word": tok,
                "confidence": conf,
                "start": round(group["start"], 3),
                "end": round(group["end"], 3),
            })
    return word_scores


def _reading(body, source=SOURCE):
    if not isinstance(body, dict) or not isinstance(body.get("segments"), list):
        raise ValueError("Malformed local transcription")
    language = _LANGUAGES.get(body.get("language"))
    parts = []
    scores = []
    uncertain = False
    for segment in body["segments"]:
        text = " ".join(segment["text"].split())
        if not text or not any(c.isalpha() or c.isdigit() for c in text):
            continue
        if re.fullmatch(r"\s*(?:\[[^\]]*\]|\([^()]*\)|♪+)\s*", text):
            continue
        logprob = float(segment["avg_logprob"])
        no_speech = float(segment.get("no_speech_prob", 0))
        if not math.isfinite(logprob) or not math.isfinite(no_speech):
            raise ValueError("Invalid local acoustic score")
        scores.append(math.exp(min(0., logprob)))
        uncertain |= logprob < -1.0 or (no_speech > .65 and logprob < -.40)
        parts.append(text)
    line = " ".join(parts)
    words = re.findall(r"[\w’']+", line.lower())
    # Decoder loops sometimes survive VAD when a recording contains music.
    if len(words) >= 12 and len(set(words)) <= len(words) / 4:
        uncertain = True
    if not line or language not in ("en", "ru"):
        return {"text": "", "confidence": 0., "source": source, "reason": "unrecognized"}
    result = {"text": line, "confidence": round(min(scores), 3), "firstPass": not uncertain,
              "confirm": uncertain, "heardLanguage": language, "source": source}
    if language == "en":
        word_scores = _extract_whisper_words(body["segments"])
        if word_scores:
            result["wordScores"] = word_scores
    return result


def _decode(model, wav, language, *, bilingual):
    try:
        service = _get_service(model)
        if service is None:
            return None
        body = service.transcribe(wav, "auto" if bilingual else language)
        if bilingual and isinstance(body, dict) and body.get("segments") and body.get("language") not in _LANGUAGES:
            joined = " ".join(seg.get("text", "") for seg in body["segments"] if isinstance(seg, dict))
            retry_lang = "ru" if re.search(r"[а-яё]", joined, re.I) else language
            body = service.transcribe(wav, retry_lang)
        return _reading(body, SOURCE if model == MODEL else "local-whisper-turbo")
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        _close(model)
        _retry_after[model] = time.monotonic() + 15
        return None


def preview_language(wav):
    """Identify the language while the mic is open. Never queue behind a full turn."""
    if not _LOCK.acquire(blocking=False):
        return None
    try:
        service = _get_service(MODEL)
        if service is not None:
            heard = _reading(service.transcribe(wav, "auto"))
            if heard.get("firstPass") and heard["confidence"] >= .55 and len(heard["text"].split()) >= 2:
                return heard["heardLanguage"]
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        pass
    finally:
        _LOCK.release()
    return None


def _long_english_turn(wav, language, bilingual, language_hint):
    # Our recorder sends mono 16 kHz PCM16. Preserve the light decoder for
    # short clips, including lesson controls and one-word answers.
    if len(wav) < 44 + 4 * 32_000 or language_hint == "ru" or (language != "en" and language_hint != "en"):
        return False
    if not bilingual:
        return True
    try:
        samples = starter.read_wav(wav, max_seconds=125)
        russian = coach_language_id.developed_probability(samples)
    except (ValueError, OSError):
        return False
    # An English preview comes from Whisper on this take. The acoustic
    # classifier still checks the *whole* turn, including a change of language.
    return russian is not None and russian <= (.6 if language_hint == "en" else .1)


def recognize(wav, language, *, bilingual, language_hint=None):
    """Read a developed English turn once when the local acoustic evidence is clear."""
    with _LOCK:
        accurate = None
        direct_english = _long_english_turn(wav, language, bilingual, language_hint)
        if direct_english:
            accurate = _decode(TURBO_MODEL, wav, "en", bilingual=False)
            if accurate and accurate.get("firstPass") and accurate["confidence"] >= .70:
                return accurate
        # If the language hint or transcript is uncertain, let Whisper detect
        # the language freely. This also handles a Russian answer in an English lesson.
        first = _decode(MODEL, wav, language, bilingual=bilingual)
        if first and first.get("firstPass") and first["confidence"] >= .86:
            return first
        heard_language = first and first.get("heardLanguage")
        reuse_english = direct_english and (heard_language == "en" or not bilingual)
        second = accurate if reuse_english else _decode(
            TURBO_MODEL, wav, heard_language or language, bilingual=bilingual and not heard_language)
        if not first or not first.get("text"):
            return second or accurate or first
        if second and second.get("firstPass"):
            # A much shorter reading can lose a clause even if its few words
            # are clear. Preserve the longer reading for review in that case.
            if len(second["text"].split()) * 2 >= len(first["text"].split()):
                return second
        return first
