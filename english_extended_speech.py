"""Persistent, process-isolated inference for Sam's English response recognizer."""

import atexit
import importlib.util
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "scripts" / "english_extended_worker.py"
MODEL = ROOT / "models" / "english_extended_acoustic.npz"
_lock = threading.Lock()
_process = None
_TIMEOUT = 45.0
_MAX_REPLY = 1024 * 1024


def _close(terminate=False):
    global _process
    process, _process = _process, None
    if process is None:
        return
    try:
        if terminate and process.poll() is None:
            process.kill()
        process.stdin.close()
    finally:
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


atexit.register(_close)


def _start():
    global _process
    if _process is not None and _process.poll() is None:
        return _process
    _close()
    python = ROOT / ".venv" / "bin" / "python"
    if not os.access(python, os.X_OK):
        if importlib.util.find_spec("torch") is None:
            raise FileNotFoundError("English acoustic inference requires a local Python with torch")
        python = sys.executable
    _process = subprocess.Popen(
        [python, "-u", str(WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=ROOT,
        bufsize=0,
    )
    os.set_blocking(_process.stdin.fileno(), False)
    os.set_blocking(_process.stdout.fileno(), False)
    return _process


def warmup():
    """Load the local worker while the chat is playing its opening prompt."""
    with _lock:
        _start()


def _exchange(process, packet):
    deadline = time.monotonic() + _TIMEOUT
    reader, writer = process.stdout.fileno(), process.stdin.fileno()
    view = memoryview(packet)
    while view:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([], [writer], [], remaining)[1]:
            raise TimeoutError("English acoustic decoder stopped reading its input")
        try:
            written = os.write(writer, view)
        except BlockingIOError:
            continue
        if not written:
            raise BrokenPipeError("English acoustic decoder closed its input")
        view = view[written:]

    line = bytearray()
    while len(line) < _MAX_REPLY:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([reader], [], [], remaining)[0]:
            raise TimeoutError("English acoustic decoder did not finish its response")
        try:
            chunk = os.read(reader, min(65536, _MAX_REPLY - len(line)))
        except BlockingIOError:
            continue
        if not chunk:
            raise BrokenPipeError("English acoustic decoder exited during its response")
        line.extend(chunk)
        if b"\n" in chunk:
            break
    else:
        raise ConnectionError("Oversized English acoustic decoder response")
    try:
        result = json.loads(line)
    except (UnicodeDecodeError, ValueError) as error:
        raise ConnectionError("Malformed English acoustic decoder response") from error
    if not isinstance(result, dict):
        raise ConnectionError("Malformed English acoustic decoder result")
    if "error" in result:
        raise RuntimeError(str(result["error"]))
    if not isinstance(result.get("text"), str):
        raise ConnectionError("English acoustic decoder returned an invalid transcript")
    return result


def recognize(observed):
    """Return a measured first pass and the independent acoustic readings for one span."""
    frames = np.asarray(observed, dtype="<f4", order="C")
    if frames.ndim != 2 or frames.shape[1] != 70 or not 1 <= len(frames) <= 1008:
        raise ValueError("Expected 1–1008 frames of Sam's 70 acoustic measurements")
    if not np.isfinite(frames).all():
        raise ValueError("Non-finite acoustic measurements")
    packet = struct.pack("<I", len(frames)) + frames.tobytes()
    with _lock:
        for attempt in range(2):
            process = _start()
            try:
                return _exchange(process, packet)
            except TimeoutError:
                _close(terminate=True)
                raise
            except ConnectionError:
                _close(terminate=True)
                if attempt:
                    raise

def finish_word_choice(result, frames):
    """Apply a frame-aligned correction only to the draft it was scored against."""
    if "acousticWordRevision" not in result:
        return result
    revised = dict(result)
    correction = revised.pop("acousticWordRevision")
    if (revised.get("firstPass") or revised.get("text") != correction["anchor"]
            or correction["text"] == revised["text"]):
        return revised
    import english_answer_support

    revised.update(text=correction["text"], firstPass=False, confirm=True, confidence=0.0)
    revised.pop("uncertainWords", None)
    return english_answer_support.readings_support(revised, frames)
