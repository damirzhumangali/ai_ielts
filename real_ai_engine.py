"""Real AI Engine for IELTS Speaking Coach.
Integrates Gemini LLM via agy CLI to provide genuine conversational understanding
and deep IELTS feedback.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from typing import Any, Dict, Optional

AGY_BIN = os.environ.get("ANTIGRAVITY_AGENTAPI_EXE", "/Users/damirfile/.gemini/bin/agy")
MODEL = "gemini-3.8-flash-low"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
TIMEOUT_SECONDS = 15

# Cache for fast responses and deduplication
_CACHE: Dict[str, str] = {}


def is_available() -> bool:
    """Return True if agy CLI or Ollama is available on this system."""
    return is_ollama_available() or os.path.exists(AGY_BIN) or shutil.which("agy") is not None


def is_ollama_available() -> bool:
    """Check if local Ollama daemon is active and responding."""
    try:
        import urllib.request
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_live_mode() -> bool:
    """Return True if real AI should run (available and not in unittest mode)."""
    import sys
    if not is_available():
        return False
    # If unittests are executing, preserve deterministic fast mock paths
    if "unittest" in sys.modules:
        return False
    return True


def call_ollama(system_prompt: str, user_prompt: str, timeout: int = 15) -> Optional[str]:
    """Call local Ollama /api/chat endpoint."""
    import urllib.request
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": 450
        }
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                body = json.loads(resp.read().decode("utf-8"))
                text = body.get("message", {}).get("content", "").strip()
                if text:
                    text = re.sub(r"^(?:Examiner Sam|Sam|Сэм):\s*", "", text, flags=re.I).strip()
                    text = " ".join(text.split())
                    if len(text) > 2000:
                        text = text[:1997] + "..."
                    return text
    except Exception:
        pass
    return None


def call_llm(system_prompt: str, user_prompt: str, timeout: int = TIMEOUT_SECONDS) -> Optional[str]:
    """Call the LLM (Ollama if running, else Gemini via agy) and return the generated text."""
    cache_key = f"{system_prompt[:60]}::{user_prompt}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    # Tier 1: Local Ollama (100% offline, unlimited, zero-cost, private)
    if is_ollama_available():
        res = call_ollama(system_prompt, user_prompt, timeout=timeout)
        if res:
            if len(_CACHE) > 200:
                _CACHE.clear()
            _CACHE[cache_key] = res
            return res

    # Tier 2: Cloud Gemini via local agy CLI
    bin_path = AGY_BIN if os.path.exists(AGY_BIN) else "agy"
    full_prompt = f"{system_prompt}\n\nCandidate/User: {user_prompt}\n\nExaminer Sam:"
    cmd = [
        bin_path,
        "--model", MODEL,
        "--disable-slash-commands",
        "--print", full_prompt
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0:
            text = res.stdout.strip()
            # Clean up potential leading prefix
            text = re.sub(r"^(?:Examiner Sam|Sam|Сэм):\s*", "", text, flags=re.I).strip()
            # Ensure single-line clean printable text for tutor memory and speech
            text = " ".join(text.split())
            if len(text) > 2000:
                text = text[:1997] + "..."
            if text:
                if len(_CACHE) > 200:
                    _CACHE.clear()
                _CACHE[cache_key] = text
                return text
    except Exception:
        pass
    return None


def generate_examiner_reply(
    user_text: str,
    phase: str,
    topic: str,
    turn_idx: int,
    history: list[str],
    language: str = "en"
) -> Optional[str]:
    """Generate an authentic, context-aware IELTS examiner response."""
    if not is_available():
        return None

    lang_instruction = (
        "Respond in Russian." if language == "ru"
        else "Respond in natural English as an IELTS examiner."
    )

    history_str = " -> ".join(history[-3:]) if history else "Beginning of test"

    import rag_retriever
    collocs = rag_retriever.get_retriever().retrieve_collocations(user_text, top_k=2)
    vocab_hint = ", ".join(c["phrase"] for c in collocs) if collocs else ""
    vocab_clause = f"\nRelevant topic vocabulary/collocations: {vocab_hint}" if vocab_hint else ""

    system_prompt = f"""You are Sam, a friendly, professional IELTS Speaking examiner.
Current exam stage: IELTS {phase.upper()} (turn {turn_idx + 1} of 3).
Topic: {topic}.
Recent exchange history: {history_str}.{vocab_clause}

Instructions:
1. Actively listen and understand what the candidate actually said in their message.
2. If the candidate greets you, introduces their name (e.g. 'my name is Damir'), or asks a question, acknowledge it warmly and by name.
3. If they give an answer, make a brief natural transition (1 sentence reacting to what they shared), then ask a relevant, realistic IELTS question for this topic and phase.
4. Keep your answer concise: 1 to 3 sentences maximum so the student gets to speak.
5. {lang_instruction}"""

    return call_llm(system_prompt, user_text, timeout=12)


def generate_deep_feedback(
    candidate_answer: str,
    phase: str = "longTurn",
    cue_card: Optional[str] = None,
    timing_stats: Optional[Dict[str, Any]] = None,
    language: str = "ru"
) -> Optional[str]:
    """Generate comprehensive, expert IELTS Band feedback."""
    if not is_available():
        return None

    stats_desc = ""
    if timing_stats:
        wpm = timing_stats.get("wpm")
        duration = timing_stats.get("duration")
        pauses = timing_stats.get("pauses")
        stats_desc = f"\nAcoustic metrics: Duration ~{duration}s, Speech rate ~{wpm} words/min, longest pause ~{pauses}s."

    prompt_lang = "Russian (с английскими примерами исправлений)" if language == "ru" else "English"

    import rag_retriever
    rag_block = rag_retriever.get_retriever().format_prompt_block(
        candidate_answer,
        hint_topic=cue_card,
        target_band="band_7"
    )

    system_prompt = f"""You are Sam, a senior IELTS speaking examiner and coach.
Analyze the candidate's speech and provide real, high-value, constructive IELTS feedback in {prompt_lang}.
Exam part: {phase}. Cue card/Topic: {cue_card or 'General'}.{stats_desc}
{rag_block}

Instructions:
1. Ground your advice in the official Cambridge criteria above.
2. In section 2, teach the candidate 1-2 of the retrieved Band 7-8 collocations directly relevant to their topic, showing how to replace their basic wording.
3. Provide a structured, engaging review (4-6 sentences):
   - **Meaning & Fluency**: Did the candidate clearly answer the prompt? Comment on clarity and coherence.
   - **Grammar & Lexical Resource**: Highlight 1-2 specific errors the candidate made with exact quotes and give Band 7-8 upgraded alternatives (incorporating the retrieved collocations).
   - **Estimated Band Score & Next Steps**: Give an estimated Band Score (e.g., Band 5.5) and 1 high-impact tip to raise it to the next band.

Be encouraging, direct, and practical. Address the student directly as Coach Sam."""

    return call_llm(system_prompt, candidate_answer, timeout=15)
