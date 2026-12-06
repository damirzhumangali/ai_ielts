"""Offline English pronunciations for text outside the original lesson vocabulary."""
from functools import lru_cache
import gzip
from pathlib import Path
import re
import unicodedata


DICTIONARY = Path(__file__).resolve().parent / "data" / "cmudict.dict.gz"
SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
LOCAL_NAMES = {"damir": "d ax m ih r", "astana": "aa s t aa n ax"}


@lru_cache(maxsize=1)
def _dictionary():
    words = {}
    with gzip.open(DICTIONARY, "rt", encoding="ascii") as source:
        for row in source:
            word, _, phones = row.partition(" ")
            if "(" not in word:
                words[word] = phones.partition("#")[0].strip()
    return words


def pronunciation(word):
    if word in LOCAL_NAMES:
        return LOCAL_NAMES[word].split()
    entry = _dictionary().get(word)
    if entry:
        return ["ax" if phone == "AH0" else phone.rstrip("012").lower() for phone in entry.split()]
    # An unfamiliar name can still be read out letter by letter.
    letters = word.replace("'", "")
    if letters and letters.isascii() and letters.isalpha() and len(letters) <= 40:
        return [phone for letter in letters for phone in
                (["ey"] if letter == "a" else pronunciation(letter))]
    raise ValueError("Для этого слова нет английского произношения.")


def syllable_count(word):
    """CMUdict marks each vowel with a stress digit. Keep unknown names at one beat."""
    phones = _dictionary().get(word.lower().replace("’", "'"), "")
    return max(1, sum(char.isdigit() for char in phones))


def _integer(value):
    if value < 20:
        return SMALL[value]
    if value < 100:
        return TENS[value // 10] + (" " + SMALL[value % 10] if value % 10 else "")
    for divisor, name in ((1000000, "million"), (1000, "thousand"), (100, "hundred")):
        if value >= divisor:
            tail = value % divisor
            return _integer(value // divisor) + " " + name + (" " + _integer(tail) if tail else "")


def speech_text(text):
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": ", ", "×": " times ", "÷": " divided by "}))
    text = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    if not text.isascii() or not re.search(r"[a-z0-9]", text, re.I):
        return ""
    def number(match):
        integer, dot, fraction = match[0].partition(".")
        head = (_integer(int(integer)) if len(integer) <= 9 and not (len(integer) > 1 and integer.startswith("0"))
                else " ".join(SMALL[int(n)] for n in integer))
        return head + (" point " + " ".join(SMALL[int(n)] for n in fraction) if dot else "")
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " minus ", text)
    text = re.sub(r"(?<!\w)-(\d)", r"minus \1", text)
    text = re.sub(r"\$([\d.]+)", r"\1 dollars", text)
    text = re.sub(r"\d+(?:\.\d+)?", number, text)
    return text.replace("&", " and ").replace("+", " plus ").replace("=", " equals ").replace("%", " percent ").strip()
