"""Decode local conversation topics, composable personal replies and explicitly taught questions."""
from functools import lru_cache
import json
from pathlib import Path
import re

import dialog
import hometown_recognition
import statement_recognition
import learned_dialogue
import native_lines
import pronunciation
import question_verifier
import starter
import word_dictation


_CITIES = ("Almaty", "Astana", "London", "Paris", "Berlin", "New York", "Tokyo", "Madrid")
_INTERESTS = ("music", "reading", "cooking", "football", "basketball", "hiking", "swimming", "chess")
_NAMES = ("Alex", "Damir", "Sam", "Maya", "Anna", "Emma", "Alice", "John")
_SHORT_ANSWERS = {
    "name": _NAMES, "home": _CITIES, "origin": _CITIES, "interest": _INTERESTS,
    "color": "black blue brown gold gray green orange pink purple red silver white yellow".split(),
    "sport": "basketball cycling football hockey running swimming tennis volleyball".split(),
    "food": "apples bread cheese chicken coffee fish pasta pizza rice salad soup tea".split(),
}


@lru_cache(maxsize=1)
def _general():
    data = json.loads((Path(__file__).parent / "data" / "conversation_intents.json").read_text())
    questions = [text for examples in data["train"].values() for text in examples if text.isascii()]
    phrases = [*questions, "What's your name?", "Stop listening.", "Remember this answer.",
               *(f"My name is {name}." for name in _NAMES)]
    for city in _CITIES:
        phrases.extend([f"I am from {city}.", f"I live in {city}.", f"I don't live in {city}."])
        for interest in _INTERESTS:
            for home in ("live", "don't live"):
                for preference in ("like", "don't like"):
                    phrases.append(f"I {home} in {city} and I {preference} {interest}.")
    for interest in _INTERESTS:
        phrases.extend([f"I like {interest}.", f"I don't like {interest}.", f"My hobby is {interest}."])
    return phrases


def _learned_variants(question):
    yield question
    text = question.strip().rstrip("!.?")
    if not text:
        return
    lower_first = text[0].lower() + text[1:]
    variants = ["Excuse me, " + lower_first + "?"]
    hours = re.fullmatch(r"(when|what time) does (.+) (open|close)", text, re.I)
    place = re.fullmatch(r"where(?: is|'s) (.+)", text, re.I)
    meaning = re.fullmatch(r"what does (.+) mean", text, re.I)
    route = re.fullmatch(r"how (?:can|do) I get to (.+)", text, re.I)
    if hours:
        embedded = f"{hours[1].lower()} {hours[2]} {hours[3].lower()}s"
    elif place:
        embedded = f"where {place[1]} is"
    elif meaning:
        embedded = f"the meaning of {meaning[1]}"
    elif route:
        embedded = f"how to get to {route[1]}"
    else:
        embedded = lower_first
    variants.append(f"Could you tell me {embedded}?")
    # A microphone variant should lead to precisely the same taught example.
    signature = learned_dialogue.question_key(question)
    for phrase in variants:
        if learned_dialogue.question_key(phrase) == signature:
            yield phrase


def _contrasts(text):
    pairs = {"can": "can't", "do": "don't", "does": "doesn't", "did": "didn't",
             "is": "isn't", "are": "aren't", "will": "won't", "could": "couldn't"}
    start, sep, tail = text.partition(" ")
    opposites = {**pairs, **{neg: pos for pos, neg in pairs.items()}}
    if sep and start.lower() in opposites and not text.lower().startswith("could you tell me "):
        yield opposites[start.lower()].capitalize() + " " + tail
    for original, opposite in (("open", "close"), ("opens", "closes"), ("close", "open"), ("closes", "opens")):
        if re.search(r"\b" + original + r"\b", text, re.I):
            yield re.sub(r"\b" + original + r"\b", opposite, text, flags=re.I)
    for match in re.finditer(r"\b[0-9]{1,3}\b", text):
        number = int(match[0])
        for other in (number - 1, number + 1):
            yield text[:match.start()] + str(other) + text[match.end():]
    for match in re.finditer(r"\b(?:" + "|".join(_NAMES) + r")\b", text, re.I):
        for name in _NAMES:
            if name.casefold() != match[0].casefold():
                yield text[:match.start()] + name + text[match.end():]


@lru_cache(maxsize=1024)
def _spoken(text):
    if not isinstance(text, str) or len(text) > 160:
        return None
    line = pronunciation.speech_text(text)
    if not line or re.search(r"[^a-zA-Z\s.,!?:;'\-\"]", line):
        return None
    try:
        sounds = tuple(p for p in starter.phones(line) if p != "pau")
    except ValueError:
        return None
    if not 2 <= len(sounds) <= 72:
        return None
    return line, sounds


@lru_cache(maxsize=12)
def _catalog(examples, learned_questions):
    # The student may teach a numbered question. Rank its spoken form but
    # return the original wording so the text lookup can retrieve that answer.
    forms = [variant for q in learned_questions for variant in _learned_variants(q)]
    recognized = {}
    sequences = set()
    teacher_clips = [clip.text for prompt in dialog.spoken_lines() if (clip := native_lines.lookup(prompt))]
    lesson_questions = [line for line in [*starter.LEARNER_LINES, *teacher_clips] if line.endswith("?")]
    for original in [*learned_questions, *examples, *forms, *_general(), *lesson_questions]:
        spelling = _spoken(original)
        if spelling and spelling[1] not in sequences:
            line, sounds = spelling
            recognized[line] = original
            sequences.add(sounds)
    vocabulary = list(recognized)
    negatives = (rival for variant in forms for rival in _contrasts(variant))
    for control in [*starter.LEARNER_LINES, *teacher_clips, *negatives]:
        spelling = _spoken(control)
        if spelling and spelling[1] not in sequences:
            vocabulary.append(spelling[0])
            sequences.add(spelling[1])
    return recognized, tuple(vocabulary)


def voice_phrases(examples=(), learned_questions=()):
    recognized, _ = _catalog(tuple(examples), tuple(learned_questions))
    return list(recognized.values())


def recognize(wav, examples=(), learned_questions=(), *, awaiting="", verify_origin=False, practice_answer=False):
    examples = (*examples, *(word[:1].upper() + word[1:] + "." for word in _SHORT_ANSWERS.get(awaiting, ())))
    if awaiting == "teach_answer":
        examples = (*examples, "Cancel.")
    recognized, vocabulary = _catalog(tuple(examples), tuple(learned_questions))
    sound = starter.prepare_mic(starter.read_wav(wav, max_seconds=18))
    if sound is None:
        return {"text": "", "confidence": 0., "reason": "silence"}
    evidence = {}
    result = _recognize_prepared(sound, recognized, vocabulary, awaiting, evidence)
    if (not result["text"] and not practice_answer) or any(
        learned_dialogue.question_key(result["text"]) == learned_dialogue.question_key(q) for q in learned_questions
    ):
        return result
    reviewed = question_verifier.review(sound, result, evidence) if result["text"] else result
    # A fallback caused by disagreement on both acoustic models is a tentative
    # transcription. Read it back even if a separate heuristic likes the text.
    if evidence.get("multispeakerFallback") == question_verifier.wording(reviewed["text"]):
        reviewed = {**reviewed, "confirm": True}
        reviewed.pop("firstPass", None)
    if verify_origin:
        reviewed = hometown_recognition.review(sound, reviewed, evidence)
    if practice_answer:
        reviewed = statement_recognition.review(sound, reviewed, evidence)
        import english_conversational_ctc
        reviewed = english_conversational_ctc.review(sound, reviewed, observed=evidence.get("englishObservations"))
    return reviewed


def _recognize_prepared(sound, recognized, vocabulary, awaiting, evidence):
    match = starter.match_audio(sound, vocabulary)
    result = starter.recognition_result(match, recognized, max_cost=1.5)
    if match and match[1] <= 1.5 and match[0] not in recognized:
        # A clearly audible teacher prompt or a near-opposite of a taught
        # question must never retrieve the stored answer.
        return result
    if (match and match[0] in recognized and match[0] in starter.TEACHER_ONLY_LINES
            and match[1] <= 1.25 and match[2] >= .18):
        # The microphone is muted while the tutor speaks. A student may use
        # precisely the same wording later as an independent question.
        return {"text": recognized[match[0]], "confidence": .80, "confirm": True}
    if result["text"] and match[1] <= .75:
        original = recognized[result["text"]]
        if awaiting and len(original.split()) == 1:
            return {**result, "text": original, "confirm": True}
        return {**result, "text": original}
    short_reply = awaiting in {"name", "home", "origin", "sport", "color", "interest", "food", "mood",
                               "age", "practice_word", "travel_destination", "pet_age", "teach_answer"}
    competing = match[0] if result["text"] and match[1] <= 1.25 else None
    proposal = word_dictation.decode(sound, allow_single=short_reply, competing_phrase=competing,
                                     catalog=None if competing else (recognized, vocabulary), evidence=evidence)
    if proposal["text"]:
        return proposal
    if result["text"]:
        return {**result, "text": recognized[result["text"]], "confirm": match[1] > 1.25 or result["confidence"] < .8}
    return {"text": "", "confidence": 0., "reason": result["reason"]}
