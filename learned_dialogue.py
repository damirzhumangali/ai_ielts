"""Persist explicitly taught responses and resolve narrowly equivalent questions locally."""
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import unicodedata

from question_language import question_body


def _database():
    if directory := os.environ.get("CHAT_DATA_DIR"):
        return Path(directory) / "examples.sqlite3"
    root = Path(os.environ.get("VOICE_DATA_DIR") or Path(__file__).resolve().parent)
    return root / "recordings" / "dialogue" / "examples.sqlite3"


def _clean(value, field):
    if (not isinstance(value, str) or not 1 <= len(value) <= 400 or not value.strip()
            or any(unicodedata.category(char) in {"Cc", "Cs"} for char in value)):
        raise ValueError(f"{field} должен содержать от 1 до 400 символов в одной строке.")
    return " ".join(unicodedata.normalize("NFC", value).split())


def _exact(text):
    return text.casefold().replace("’", "'").rstrip(".!?").strip()


# Only transform frames with the same meaning. The topic and any qualifiers
# stay in the key, including names, negation, numbers, objects and their order.
_POLITE = re.compile(r"^(?:(?:excuse me|hey|hello),\s*|please[,]?\s+)")
_ASK = re.compile(r"^(?:(?:can|could|would) you (?:please )?tell me|do you know) ")
_FORMS = (
    (r"(?:where do you live|where you live)", "where do you live"),
    (r"(?:where (?:are you|you are) from|where (?:do you |you )come from)", "where are you from"),
    (r"(?:how old (?:are you|you are)|what(?: is|'s) your age)", "how old are you"),
    (r"(?:what(?:'s| is) your name|what your name is)", "what is your name"),
    (r"(?:what(?:'s| is) (?:the )?capital(?: city)? of (.+)|the capital(?: city)? of (.+))", "capital"),
    (r"(?:what does (.+) mean|what(?:'s| is) the meaning of (.+)|the meaning of (.+))", "meaning"),
    (r"(?:how (?:can|do) i get to (.+)|how to get to (.+))", "route"),
    (r"(?:where(?: is|'s) (.+)|where (.+) is)", "location"),
)
_FORMS = [(re.compile(pattern), family) for pattern, family in _FORMS]
_FAVORITE = re.compile(r"what(?:'s| is) your favou?rite (.+)|(?:what|which) (.+) do you like (?:the )?(?:best|most)")
_HOURS = re.compile(r"(when|what time) (?:does (.+) (open|close)|(.+) (opens|closes))")


def _signature(exact):
    text = _POLITE.sub("", exact).removesuffix(", please").strip()
    interior = _ASK.sub("", text, count=1)
    hours = _HOURS.fullmatch(interior)
    if hours:
        subject, verb = (hours[2], hours[3]) if hours[2] else (hours[4], hours[5][:-1])
        return f"hours:{hours[1]}:{verb}:{subject}"
    favorite = _FAVORITE.fullmatch(interior)
    if favorite:
        topic = favorite[1] or favorite[2]
        if topic == "colour":
            topic = "color"
        return "favorite:" + topic
    for pattern, family in _FORMS:
        match = pattern.fullmatch(interior)
        if match:
            detail = next((item for item in match.groups() if item is not None), "")
            return family + ":" + detail
    # An embedded "where the station is" and a request "tell me where the
    # station is" are covered above. For unknown frames keep the actual words.
    return "text:" + text


def _read(sql, args, legacy_sql=None):
    path = _database()
    if not path.is_file():
        return []
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        # A concurrent first save can create the file just before schema commit.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='examples'").fetchone():
            return []
        if legacy_sql and db.execute("PRAGMA user_version").fetchone()[0] == 0:
            db.create_function("spoken_key", 1, question_key)
            sql = legacy_sql
        return db.execute(sql, args).fetchall()


def _question(value):
    value = _clean(value, "Вопрос")
    if not any(char.isalnum() for char in value):
        raise ValueError("Добавь в вопрос хотя бы одно слово или число.")
    return value


def question_key(text):
    """Comparison key shared by the written and spoken variants of a learned question."""
    exact = _exact(text)
    key = _signature(exact)
    return _signature(question_body(exact)) if key.startswith("text:") else key


def teach(question, answer):
    """Save an explicit teaching example; a correction replaces the previous answer."""
    question, answer = _question(question), _clean(answer, "Ответ")
    signature = question_key(question)
    path = _database()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS examples (
            revision INTEGER PRIMARY KEY AUTOINCREMENT,
            signature TEXT NOT NULL UNIQUE, question TEXT NOT NULL, answer TEXT NOT NULL)""")
        if db.execute("PRAGMA user_version").fetchone()[0] == 0:
            db.execute("ALTER TABLE examples ADD COLUMN spoken_key TEXT")
            db.create_function("spoken_key", 1, question_key)
            db.execute("UPDATE examples SET spoken_key=spoken_key(question)")
            db.execute("CREATE INDEX examples_spoken_key ON examples(spoken_key, revision)")
            db.execute("PRAGMA user_version=1")
        previous = db.execute("SELECT signature,answer FROM examples WHERE spoken_key=? ORDER BY revision DESC LIMIT 1",
                              (signature,)).fetchone()
        stored_key = previous[0] if previous else signature
        db.execute("INSERT OR REPLACE INTO examples(signature,spoken_key,question,answer) VALUES (?,?,?,?)",
                   (stored_key, signature, question, answer))
    return {"question": question, "answer": answer, "updated": bool(previous and previous[1] != answer)}


def lookup(question):
    """Return the saved example and its match type, or None when no example fits."""
    exact = _exact(_question(question))
    rows = _read("SELECT question,answer FROM examples WHERE spoken_key=? ORDER BY revision DESC LIMIT 1",
                 (question_key(exact),),
                 "SELECT question,answer FROM examples WHERE spoken_key(question)=? ORDER BY revision DESC LIMIT 1")
    if not rows:
        return None
    source, answer = rows[0]
    return {"question": source, "answer": answer, "match": "exact" if exact == _exact(source) else "paraphrase"}


def recent_questions(limit=24):
    """Return recently taught wordings for local voice practice, without creating storage."""
    if type(limit) is not int or not 0 <= limit <= 100:
        raise ValueError("Число примеров должно быть от 0 до 100.")
    return [row[0] for row in _read("SELECT question FROM examples ORDER BY revision DESC LIMIT ?", (limit,))]
