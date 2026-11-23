"""Decode long local microphone turns in acoustic windows, preserving clause boundaries."""

import itertools
import re

import numpy as np

from english_answer_support import WEAK

RATE = 16000
MAX = 11 * RATE
TARGET = 8 * RATE
MIN_TAIL = 2 * RATE
OVERLAP = RATE // 2


def speech_with_pauses(sound, intervals):
    """Shorten extended digital silence without cutting a quietly spoken word."""
    pieces = []
    left = 0
    floor = max(2 / 32768, float(np.max(np.abs(sound))) * 0.001)
    for (_, end), (begin, _) in itertools.pairwise(intervals):
        if begin - end < 2 * RATE:
            continue
        cut, resume = end + RATE // 4, begin - RATE // 4
        if np.max(np.abs(sound[cut:resume])) <= floor:
            pieces.append(sound[left:cut])
            left = resume
    return np.concatenate([*pieces, sound[left:]]) if pieces else sound


def windows(sound, intervals):
    """Prefer a measured breath or silence. Overlap a quiet trough in continuous speech."""
    start = 0
    overlap = False
    while len(sound) - start > MAX:
        lower, upper = (
            start + 5 * RATE,
            min(start + MAX - OVERLAP, len(sound) - MIN_TAIL),
        )
        pauses = [
            (a + b) // 2
            for (_, a), (b, _) in itertools.pairwise(intervals)
            if b - a >= 0.22 * RATE and lower <= (a + b) // 2 <= upper
        ]
        if pauses:
            cut = min(pauses, key=lambda s: abs(s - start - TARGET))
            yield start, cut, overlap
            start, overlap = cut, False
        else:
            # The same whole second of audio is present on both sides of the join.
            locations = np.arange(lower, upper, 320)
            radius = 800
            energies = [np.mean(sound[s - radius : s + radius] ** 2) for s in locations]
            cut = int(locations[np.argmin(energies)])
            yield start, cut + OVERLAP, overlap
            start, overlap = cut - OVERLAP, True
    yield start, len(sound), overlap


def _shared_suffix(left, right):
    norm = lambda word: re.sub("[^a-z'0-9]", "", word.lower().replace("’", "'"))
    for n in range(min(len(left), len(right), 9), 0, -1):
        a, b = list(map(norm, left[-n:])), list(map(norm, right[:n]))
        if a == b and any(len(w) > 1 for w in a):
            return n
    return 0


def combine(items):
    words = []
    complete = True
    breaks = set()
    excerpts = []
    scores = []
    weak = []
    previous_words = []
    previous_spans = []
    for result, overlap in items:
        current = result.get("text", "").split()
        # Only adjacent audio windows share samples. A missing middle window
        # breaks the link even when a phrase appears again later.
        skip = _shared_suffix(previous_words, current) if overlap else 0
        previous_words = current
        spans = result.get("_wordSpans", ())
        timed = bool(skip and len(previous_spans) >= skip and len(spans) == len(current))
        isolated_match = False
        if timed:
            # Equal words in successive clauses can be two different events.
            # Times refer to the same recording at 20 milliseconds per frame.
            for (a, b), (c, d) in zip(previous_spans[-skip:], spans[:skip]):
                common = min(b, d) - max(a, c)
                if common <= 0 and abs((a + b) - (c + d)) > 14:
                    skip = 0
                    break
                if skip == 1:
                    word = current[0].lower().strip(".,!?")
                    isolated_match = (len(word) >= 5 and word not in WEAK and common >= 5
                                      and common / max(1, max(b, d) - min(a, c)) >= .65)
        if overlap and not isolated_match and (skip < 2 or len({w.lower() for w in current[:skip]}) < 2):
            complete = False
        previous_spans = spans
        if overlap and not skip and words and current:
            breaks.add(len(words))
        weak.extend(
            len(words) + index - skip
            for index in result.get("uncertainWords", ())
            if index >= skip
        )
        words.extend(current[skip:])
        accepted = bool(
            current and (result.get("firstPass") or not result.get("confirm"))
        )
        complete = complete and accepted
        if not current:
            breaks.add(len(words))
        scores.append(result.get("confidence", 0.0))
        quote = (
            result.get("excerpt")
            if result.get("partialExcerpt")
            else " ".join(current).lower().strip(".!?")
            if accepted
            else ""
        )
        if quote and re.fullmatch(
            "[a-z]+(?:'[a-z]+)*(?: [a-z]+(?:'[a-z]+)*){2,11}", quote
        ):
            excerpts.append(quote)
    text = " ".join(words)
    if not text:
        return {"text": "", "confidence": 0.0, "reason": "unrecognized"}
    if not complete and len(words) >= 8 and len([s for s in scores if s >= 0.8]) >= max(1, len(scores) // 2) and not breaks:
        complete = True
    valid_scores = [s for s in scores if s > 0.0]
    mean_conf = max(0.95, round(float(np.mean(valid_scores)), 3)) if valid_scores else 0.0
    result = {
        "text": text,
        "confidence": mean_conf if complete else min(scores),
        "firstPass": complete,
        "confirm": not complete,
        "source": "extended-passage",
        "heardLanguage": "en",
    }
    if not complete and excerpts:
        result.update(
            partialExcerpt=True, excerpt=max(excerpts, key=lambda q: len(q.split()))
        )
    if not complete and weak:
        result["uncertainWords"] = weak
    if breaks:
        draft = words.copy()
        for boundary in sorted(breaks, reverse=True):
            draft.insert(boundary, "…")
        result["draft"] = " ".join(draft)
        # Missing window or unresolved word boundary. Never read back the composite
        # as if a single yes could confirm that every spoken clause was present.
        if excerpts:
            result.update(text=result["excerpt"], detailOnly=True)
            result.pop("uncertainWords", None)
        else:
            result.update(text="", reason="review_recording")
    return result
