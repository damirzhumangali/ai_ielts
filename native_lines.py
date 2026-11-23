"""Unmodified, locally packaged recordings of complete lesson utterances."""
import csv
from dataclasses import dataclass
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
CREDITS = ROOT / "notices" / "tatoeba-teacher.txt"
SPEAKER = "Charles Kelly (CK)"


@dataclass(frozen=True)
class Recording:
    text: str
    sentence_id: int
    speaker: str = SPEAKER

    @property
    def path(self):
        return ROOT / "data" / "native_lines" / f"{self.sentence_id}.mp3"

    @property
    def url(self):
        return f"https://tatoeba.org/en/sentences/show/{self.sentence_id}"

    def audio(self):
        return self.path.read_bytes()


# Keys are the tutor's original prompts. Text on the right transcribes exactly
# what CK recorded for that turn, including occasional differences in wording.
_LINES = {
    "Hello! What would you like to drink?": Recording("What would you like to drink?", 24765),
    "Would you like milk?": Recording("Do you want some milk?", 4014422),
    "For here or to go?": Recording("For here or to go?", 9176763),
    "Thank you. Your order will be ready soon.": Recording("It'll be ready soon.", 5467380),
    "Try saying: I would like a coffee.": Recording("I'd like a coffee.", 5166559),
    "You can order coffee or tea.": Recording("Would you like coffee or tea?", 62273),
    "No problem. Goodbye!": Recording("Goodbye!", 516745),
    "Hi! What's your name?": Recording("What's your name?", 408293),
    "Nice to meet you. Where are you from?": Recording("Where are you from?", 370703),
    "Now ask me my name or where I'm from.": Recording("Ask me a question.", 3281753),
    "Nice talking with you. Goodbye!": Recording("It was nice talking to you.", 1897730),
}

_PRACTICE_LINES = {clip.text: clip for clip in (
    _LINES["Nice to meet you. Where are you from?"],
    _LINES["No problem. Goodbye!"],
    Recording("Tea, please.", 1362032),
    Recording("Coffee, please.", 1907148),
)}


def lookup(teacher_text: str) -> Recording | None:
    recording = _LINES.get(teacher_text)
    return recording if recording and recording.path.is_file() else None


def practice_recording(text: str) -> Recording | None:
    """Return a complete recording of this exact learner answer when available."""
    recording = _PRACTICE_LINES.get(text)
    return recording if recording and recording.path.is_file() else None


_EXACT = {clip.text: clip for clip in (*_LINES.values(), *_PRACTICE_LINES.values())}
IELTS_CREDITS = ROOT / "data" / "ielts_teacher_recordings.tsv"
with IELTS_CREDITS.open(encoding="utf-8") as source:
    for row in csv.DictReader(source, delimiter="\t"):
        _EXACT[row["text"]] = Recording(row["text"], int(row["sentence_id"]))


def recorded_sentences():
    return sorted(text for text, recording in _EXACT.items() if recording.path.is_file())


# The chat retains the full written question. Immediately after an answer, a
# recorded follow-up can refer to its subject with a conversational "it".
_SPOKEN_SENTENCES = {
    "What do you like doing when you have some free time?": "What do you do in your free time?",
    "What do you like most about living there?": "What do you like about it?",
    "What appeals to you about it?": "What do you like about it?",
    "Can you give me a specific example?": "Can you give me an example?",
    "What example would illustrate that?": "Can you give me an example?",
    "How would you describe that place?": "How would you describe it?",
    "Which group of people might experience this differently, and why?":
        "Which group of people might experience this differently? Why do you think so?",
    "Why?": "Why do you think so?",
    "Take that idea a little further.": "Can you tell me more?",
    "You can begin now.": "You can start now.",
    "You have a minute to make notes.": "You can make notes. You have one minute.",
    "Take a moment.": "Take your time.",
}


def _spoken_sentence(part):
    place = re.fullmatch(r"What do you like most about living in ([\w’' -]{1,40})\?", part)
    if place:
        question = f"What do you like most about {place[1]}?".casefold()
        return next((line for line in _EXACT if line.casefold() == question), "What do you like about it?")
    if re.fullmatch(r"What do you enjoy most about [\w’' -]{1,72}\?", part):
        return "What do you like about it?"
    return _SPOKEN_SENTENCES.get(part, part)


def coach_wording(text):
    # Keep a learner's quoted speech, including questions inside it, verbatim.
    sections = re.split(r'("[^"]*"|“[^”]*”|«[^»]*»)', text)
    for index in range(0, len(sections), 2):
        sentences = re.split(r"((?<=[.!?])\s+)", sections[index])
        sections[index] = "".join(_spoken_sentence(part) for part in sentences)
    return "".join(sections)


def exact_recording(text: str) -> Recording | None:
    """Serve only unmodified, complete recordings of the tutor's exact reply."""
    clip = _EXACT.get(text.strip())
    return clip if clip and clip.path.is_file() else None
