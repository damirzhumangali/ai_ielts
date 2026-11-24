"""Spoken forms for the local bilingual reference voice."""
from contextlib import closing
from functools import lru_cache
import os
from pathlib import Path
import re
import sqlite3
import unicodedata


_GPT = r"(?:(?:chat|чат)[ -]?)?(?:gpt|гпт)"
_WORDS = re.compile(r"[a-z]+|[а-яё]+", re.I)
_BOUNDARY = re.compile(r"[.!?;\n]")
_SPACE = r"[ \t\u00a0\u202f]+"
_TOKEN = r"[^\W_]+(?:[-'][^\W_]+)*"
_CONNECTORS = str.maketrans({"’": "'", "‐": "-", "‑": "-"})


def _term_text(value):
    return re.sub(_SPACE, " ", unicodedata.normalize("NFC", value).translate(_CONNECTORS)).strip()


def _database():
    root = Path(os.environ.get("VOICE_DATA_DIR") or Path(__file__).resolve().parent)
    return root / "recordings" / "teacher" / "pronunciation.sqlite3"


def _word(value):
    word = _term_text(value)
    if not (1 <= len(word) <= 120 and any(c.isalpha() for c in word)
            and re.fullmatch(rf"{_TOKEN}(?: {_TOKEN}){{0,4}}", word)):
        raise ValueError("Введи от одного до пяти слов в одной фразе (до 120 символов).")
    return word


def entries():
    path = _database()
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'words' AND type = 'table'").fetchone():
            return {}
        return dict(db.execute("SELECT word, spoken FROM words ORDER BY key"))


def save(word, spoken):
    word = _word(word)
    spoken = unicodedata.normalize("NFC", spoken.strip())
    syllable = r"(?:[^\W\d_]\u0301?)+"
    if not 1 <= len(spoken) <= 120 or not re.fullmatch(rf"{syllable}(?:[ '’-]{syllable})*", spoken):
        raise ValueError("Напиши звучание буквами. Можно разделить слоги пробелом или дефисом.")
    path = _database()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS words (key TEXT PRIMARY KEY, word TEXT NOT NULL, spoken TEXT NOT NULL)")
        db.execute("INSERT OR REPLACE INTO words VALUES (?, ?, ?)", (word.casefold(), word, spoken))


def forget(word):
    key = _word(word).casefold()
    path = _database()
    if path.is_file():
        with closing(sqlite3.connect(path)) as db, db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'words' AND type = 'table'").fetchone():
                db.execute("DELETE FROM words WHERE key = ?", (key,))


@lru_cache(maxsize=8)
def _matcher(words):
    default = rf"(?<!\w){_GPT}(?!\w)"
    # Give F5 the long English /uː/ in this phrasal verb. The look-ahead
    # leaves "up" available for the learner's own pronunciation rules.
    joiner = "[-‐‑'’]"
    grew = rf"(?<!\w)(?<!\w{joiner})(?P<grew>grew)(?={_SPACE}up(?!\w)(?!{joiner}\w))"
    default = f"{grew}|{default}"
    if not words:
        return re.compile(default, re.I)
    patterns = []
    for phrase in sorted(words, key=len, reverse=True):
        tokens = [re.escape(token).replace("'", "['’]").replace(r"\-", "[-‐‑]") for token in phrase.split(" ")]
        patterns.append(_SPACE.join(tokens))
    # A quote may surround a term. A connector inside a contraction or
    # compound belongs to the word, so "up" must not match in "follow-up".
    personal = rf"(?<!\w)(?<!\w{joiner})(?P<personal>{'|'.join(patterns)})(?!\w)(?!{joiner}\w)"
    return re.compile(f"{personal}|{default}", re.I)


def spoken_text(text, corrections=None):
    """Apply personal readings or built-in pronunciations once, with word boundaries."""
    forms = {_term_text(word).casefold(): spoken for word, spoken in (corrections or {}).items()}

    def expand(match):
        name = match.group()
        if match.lastgroup == "personal":
            return forms.get(_term_text(name).casefold(), name)
        if match.lastgroup == "grew":
            return "groo"
        before = _BOUNDARY.split(text[max(0, match.start() - 80):match.start()])[-1]
        after = _BOUNDARY.split(text[match.end():match.end() + 80])[0]
        neighbors = _WORDS.findall(before)[-3:] + _WORDS.findall(after)[:3]
        russian = sum(not word.isascii() for word in neighbors)
        english = len(neighbors) - russian
        use_russian = russian > english or (russian == english and not name.isascii())
        with_chat = name.casefold().startswith(("chat", "чат"))
        if use_russian:
            return "чат джи пи ти" if with_chat else "джи пи ти"
        return "Chat gee pee tee" if with_chat else "gee pee tee"

    return _matcher(tuple(forms)).sub(expand, text)
