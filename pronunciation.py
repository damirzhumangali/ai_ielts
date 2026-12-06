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


_VOWEL_BASES = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
})
_IPA_MAP = {
    "AA": "ɑː", "AE": "æ", "AH": "ʌ", "AH0": "ə", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "e", "ER": "ɜːr", "ER0": "ər",
    "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "iː", "JH": "dʒ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ",
    "P": "p", "R": "r", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "UH": "ʊ",
    "UW": "uː", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
_RU_MAP = {
    "AA": "а", "AE": "э", "AH": "а", "AH0": "э", "AO": "о", "AW": "ау", "AY": "ай",
    "B": "б", "CH": "ч", "D": "д", "DH": "ð", "EH": "е", "ER": "ёр", "ER0": "эр",
    "EY": "эй", "F": "ф", "G": "г", "HH": "х", "IH": "и", "IY": "и", "JH": "дж",
    "K": "к", "L": "л", "M": "м", "N": "н", "NG": "н(г)", "OW": "оу", "OY": "ой",
    "P": "п", "R": "р", "S": "с", "SH": "ш", "T": "т", "TH": "θ", "UH": "у",
    "UW": "у", "V": "в", "W": "ў", "Y": "й", "Z": "з", "ZH": "ж",
}
_VALID_ONSETS = frozenset({
    ("P", "L"), ("P", "R"), ("B", "L"), ("B", "R"), ("T", "R"), ("D", "R"),
    ("K", "L"), ("K", "R"), ("K", "W"), ("G", "L"), ("G", "R"), ("F", "L"),
    ("F", "R"), ("TH", "R"), ("SH", "R"), ("S", "K"), ("S", "L"), ("S", "M"),
    ("S", "N"), ("S", "P"), ("S", "T"), ("S", "W"),
})
_SOUND_NOTES = (
    ({"TH", "DH"}, "th", "θ / ð: кончик языка между зубами, без «с», «з» или «ф»"),
    ({"W"}, "wv", "w: округли губы трубочкой без касания верхними зубами"),
    ({"V"}, "wv", "v: верхние зубы мягко касаются нижней губы"),
    ({"AE"}, "ae", "æ: опусти челюсть шире — звук между «а» и «э»"),
    ({"ER"}, "r", "ɜːr / r: загни кончик языка назад без вибрации русского «р»"),
    ({"R"}, "r", "r: язык отведён назад и не касается нёба"),
    ({"NG"}, "ng", "ŋ: носовой задний «н», не добавляй твёрдое «г/к»"),
)
_SILENT_SPELLING_NOTES = (
    (re.compile(r"^kn", re.I), "K", False, "Начальная «k» перед «n» немая и не читается"),
    (re.compile(r"^wr", re.I), "W", False, "Начальная «w» перед «r» немая"),
    (re.compile(r"^ps", re.I), "P", False, "Начальная «p» перед «s» немая"),
    (re.compile(r"stle$", re.I), "T", False, "Буква «t» в сочетании -stle не читается"),
    (re.compile(r"(?:mb|bt)$", re.I), "B", False, "Буква «b» здесь немая и не произносится"),
    (re.compile(r"island", re.I), "S", False, "Буква «s» в слове island немая (читается «АЙ-лэнд»)"),
    (re.compile(r"often", re.I), "T", False, "В разговорной норме «t» в often чаще всего опускается"),
)


def raw_phones(word):
    """Return stressed CMUdict ARPAbet tokens (e.g. `['TH', 'AO1', 'T']`) or empty list."""
    clean = re.sub(r"[^a-z']", "", str(word or "").lower().replace("’", "'"))
    if not clean:
        return []
    entry = _dictionary().get(clean)
    if entry:
        return entry.split()
    try:
        return [p.upper() for p in pronunciation(clean)]
    except ValueError:
        return []


def _split_syllables(phones):
    vowel_idxs = [i for i, ph in enumerate(phones) if ph.rstrip("012") in _VOWEL_BASES]
    if not vowel_idxs:
        return [phones] if phones else []
    syllables = []
    start = 0
    for k in range(len(vowel_idxs) - 1):
        v_cur, v_next = vowel_idxs[k], vowel_idxs[k + 1]
        cluster = phones[v_cur + 1:v_next]
        split_at = v_next
        if len(cluster) == 1 and cluster[0] != "NG":
            split_at = v_cur + 1
        elif len(cluster) >= 2:
            pair = (cluster[-2].rstrip("012"), cluster[-1].rstrip("012"))
            split_at = v_next - (2 if pair in _VALID_ONSETS else 1)
        syllables.append(phones[start:split_at])
        start = split_at
    syllables.append(phones[start:])
    return [s for s in syllables if s]


def _syllable_stress(syllable):
    for ph in syllable:
        if ph.endswith("1"):
            return 1
        if ph.endswith("2"):
            return 2
    return 0


def _phone_to_ipa(ph):
    if ph in _IPA_MAP:
        return _IPA_MAP[ph]
    return _IPA_MAP.get(ph.rstrip("012"), ph.lower())


def _phone_to_ru(ph):
    if ph in _RU_MAP:
        return _RU_MAP[ph]
    return _RU_MAP.get(ph.rstrip("012"), ph.lower())


def articulation_card(word, issue_type=""):
    """Build deterministic IPA, stressed Russian syllable guide, and sound tips for a word."""
    clean = re.sub(r"[^A-Za-z'’\-]", "", str(word or "").strip())
    low = clean.lower().replace("’", "'")
    phones = raw_phones(low)
    if not phones:
        return {
            "word": clean,
            "ipa": "",
            "ruGuide": clean,
            "syllableCount": 1,
            "stressedSyllable": 1,
            "soundTips": [],
        }
    syllables = _split_syllables(phones)
    stressed_idx = next((i + 1 for i, syl in enumerate(syllables) if _syllable_stress(syl) == 1), 1)
    ipa_parts = []
    ru_parts = []
    for i, syl in enumerate(syllables):
        stress = _syllable_stress(syl)
        ipa_syl = "".join(_phone_to_ipa(p) for p in syl)
        if stress == 1 and len(syllables) > 1:
            ipa_parts.append("ˈ" + ipa_syl)
        elif stress == 2 and len(syllables) > 1:
            ipa_parts.append("ˌ" + ipa_syl)
        else:
            ipa_parts.append(ipa_syl)
        ru_syl = "".join(_phone_to_ru(p) for p in syl)
        ru_parts.append(ru_syl.upper() if stress == 1 else ru_syl)

    base_set = {p.rstrip("012") for p in phones}
    tips = []
    for trigger_set, tag, text in _SOUND_NOTES:
        if base_set & trigger_set:
            if issue_type == tag:
                tips.insert(0, text)
            else:
                tips.append(text)
    tail_base = phones[-1].rstrip("012")
    if tail_base in ("B", "D", "G", "V", "Z", "T", "P", "K", "S", "JH", "CH") and (issue_type == "ending" or not tips):
        tips.append(f"Договори финальный согласный /{_phone_to_ipa(phones[-1])}/ в конце до конца.")
    for pattern, missing_phone, present_flag, note in _SILENT_SPELLING_NOTES:
        if pattern.search(low) and ((missing_phone in base_set) is present_flag):
            tips.insert(0, note)
            break

    return {
        "word": clean,
        "ipa": "/" + "".join(ipa_parts) + "/",
        "ruGuide": "-".join(ru_parts),
        "syllableCount": len(syllables),
        "stressedSyllable": stressed_idx,
        "soundTips": tips[:2],
    }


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
