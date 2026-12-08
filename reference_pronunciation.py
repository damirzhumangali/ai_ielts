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


_RU_UNITS = (
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
)
_KK_UNITS = ("нөл", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз")
_KK_TENS = ("", "он", "жиырма", "отыз", "қырық", "елу", "алпыс", "жетпіс", "сексен", "тоқсан")
_KK_MONTHS = (
    "", "қаңтар", "ақпан", "наурыз", "сәуір", "мамыр", "маусым",
    "шілде", "тамыз", "қыркүйек", "қазан", "қараша", "желтоқсан",
)
_RU_TENS = ("", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто")
_RU_HUNDREDS = ("", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот")

_RU_YO_STEMS = {
    "еще": "ещё", "несет": "несёт", "несешь": "несёшь", "несете": "несёте",
    "принес": "принёс", "принесет": "принесёт", "унес": "унёс",
    "пошел": "пошёл", "пришел": "пришёл", "нашел": "нашёл", "зашел": "зашёл",
    "пойдет": "пойдёт", "пойдешь": "пойдёшь", "пойдем": "пойдём",
    "придет": "придёт", "придешь": "придёшь", "придется": "придётся",
    "найдет": "найдёт", "найдешь": "найдёшь", "найдем": "найдём",
    "пройдет": "пройдёт", "дойдет": "дойдёт", "обойдется": "обойдётся", "сойдет": "сойдёт",
    "идет": "идёт", "идешь": "идёшь", "идем": "идём",
    "дает": "даёт", "даешь": "даёшь", "дается": "даётся", "остается": "остаётся", "удается": "удаётся",
    "берет": "берёт", "берешь": "берёшь", "живет": "живёт", "живешь": "живёшь",
    "поймет": "поймёт", "поймешь": "поймёшь", "поймем": "поймём",
    "начнет": "начнёт", "начнешь": "начнёшь", "начнем": "начнём",
    "разберемся": "разберёмся", "разберешься": "разберёшься", "разберется": "разберётся",
    "зовет": "зовёт", "везет": "везёт", "повезет": "повезёт", "вернет": "вернёт", "вернется": "вернётся",
    "ждет": "ждёт", "ждешь": "ждёшь", "ждем": "ждём",
    "врет": "врёт", "врешь": "врёшь", "орет": "орёт", "орешь": "орёшь",
    "смеется": "смеётся", "спасет": "спасёт",
    "черт": "чёрт", "серьезно": "серьёзно", "причем": "причём", "вперед": "вперёд",
    "четко": "чётко", "четкий": "чёткий", "четкая": "чёткая", "четкого": "чёткого", "четкое": "чёткое",
    "легкий": "лёгкий", "легкая": "лёгкая", "легкого": "лёгкого", "легкое": "лёгкое", "легким": "лёгким",
    "тяжелый": "тяжёлый", "тяжелая": "тяжёлая", "тяжелого": "тяжёлого", "тяжелое": "тяжёлое", "тяжелым": "тяжёлым",
    "черный": "чёрный", "черная": "чёрная", "черного": "чёрного", "черное": "чёрное", "черным": "чёрным",
    "зеленый": "зелёный", "зеленая": "зелёная", "зеленого": "зелёного", "зеленое": "зелёное", "зеленым": "зелёным",
    "теплый": "тёплый", "теплая": "тёплая", "теплого": "тёплого", "теплое": "тёплое", "теплым": "тёплым",
    "темный": "тёмный", "темная": "тёмная", "темного": "тёмного", "темное": "тёмное", "темным": "тёмным",
    "надежный": "надёжный", "дешевый": "дешёвый",
    "счет": "счёт", "отчет": "отчёт", "прием": "приём", "подъем": "подъём", "объем": "объём",
    "трех": "трёх", "четырех": "четырёх",
    "ебет": "ебёт", "ебешь": "ебёшь", "ебем": "ебём", "ебете": "ебёте",
    "заебет": "заебёт", "заебешь": "заебёшь", "заебешься": "заебёшься",
    "наебет": "наебёт", "подъебет": "подъебёт", "проебет": "проебёт", "разъебет": "разъебёт",
    "отъебется": "отъебётся", "съебется": "съебётся", "долбоеб": "долбоёб", "долбоеба": "долбоёба",
    "долбоебу": "долбоёбу", "долбоебом": "долбоёбом", "долбоебы": "долбоёбы", "уебок": "уёбок",
    "уебка": "уёбка", "уебки": "уёбки", "уебище": "уёбище", "выебывайся": "выёбывайся",
    "выебываться": "выёбываться", "выебывается": "выёбывается", "выебываются": "выёбываются",
    "заебывает": "заёбывает", "заебывай": "заёбывай", "заеб": "заёб", "наеб": "наёб", "наебка": "наёбка",
    "подъеб": "подъёб", "подъебка": "подъёбка", "проеб": "проёб", "разъеб": "разъёб",
    "съебывай": "съёбывай", "съебывайся": "съёбывайся", "ебнутый": "ёбнутый", "ебнулся": "ёбнулся",
    "ебнуться": "ёбнуться", "пиздеж": "пиздёж", "мудачье": "мудачьё", "хуево": "хуёво", "хуевый": "хуёвый",
    "хуевая": "хуёвая", "хуевое": "хуёвое", "хуеплет": "хуеплёт", "екарный": "ёкарный",
}
_RU_VSYO_PHRASES = re.compile(
    r"\b(все)(?=(?:-таки|\s+(?:равно|хорошо|отлично|нормально|норм|ок|окей|ясно|понятно|просто|верно|правильно|будет|получится|идет|идёт|работает)))\b",
    re.I,
)
_RU_SXUYA_RE = re.compile(r"\bсхуя\s*ли\b", re.I)
_MASKED_PROFANITY_F5 = (
    (re.compile(r"\bпох\*+[йяю]\w*", re.I), lambda m: "похуй" if m[0].lower().endswith("й") else m[0].replace("*", "у")),
    (re.compile(r"\bна\s*х\*+й\b", re.I), "на хуй"),
    (re.compile(r"\bх\*+([йяеёию]\w*)", re.I), r"ху\1"),
    (re.compile(r"\bбл\*+([дт]\w*|я\w*)?", re.I), lambda m: "блядь" if not m[1] else "бля" + m[1]),
    (re.compile(r"\bп\*+зд(\w*)", re.I), r"пизд\1"),
    (re.compile(r"\bеб\*+(\w*)", re.I), r"еба\1"),
    (re.compile(r"\bс\*+к([аиу]\w*)?", re.I), lambda m: "сука" if not m[1] else "сук" + m[1]),
    (re.compile(r"\bf\*+ck(\w*)", re.I), r"fuck\1"),
    (re.compile(r"\bsh\*+t(\w*)", re.I), r"shit\1"),
    (re.compile(r"\bb\*+tch(\w*)", re.I), r"bitch\1"),
)


def _unmask_profanity_f5(text):
    for pattern, repl in _MASKED_PROFANITY_F5:
        text = pattern.sub(
            lambda m, r=repl: (
                lambda out: out[0].upper() + out[1:] if m[0][0].isupper() and out else out
            )(m.expand(r) if isinstance(r, str) else r(m)),
            text,
        )
    return text

_EN_RU_LEXICON = {
    "didn't": "дидэнт", "don't": "доунт", "doesn't": "дазнт", "can't": "кэнт", "won't": "воунт",
    "isn't": "изнт", "aren't": "арнт", "wasn't": "вознт", "weren't": "вёрнт", "haven't": "хэвнт",
    "hasn't": "хэзнт", "hadn't": "хэднт", "wouldn't": "вуднт", "couldn't": "куднт", "shouldn't": "шуднт",
    "i'm": "айм", "you're": "йор", "he's": "хиз", "she's": "шиз", "it's": "итс",
    "we're": "уир", "they're": "зэйр", "i've": "айв", "i'll": "айл", "let's": "лэтс",
    "that's": "зэтс", "what's": "уотс", "there's": "зэрз",
    "go": "гоу", "went": "уэнт", "gone": "гон", "drink": "дринк", "drank": "дрэнк", "drinked": "дринкд",
    "eat": "ит", "ate": "эйт", "eated": "итед", "see": "си", "saw": "со", "seed": "сид",
    "do": "ду", "did": "дид", "done": "дан", "take": "тэйк", "took": "тук", "taked": "тэйкд",
    "buy": "бай", "bought": "бот", "buyed": "байд", "come": "кам", "came": "кэйм", "comed": "камд",
    "write": "райт", "wrote": "роут", "writed": "райтд", "make": "мэйк", "made": "мэйд", "maked": "мэйкд",
    "speak": "спик", "spoke": "споук", "speaked": "спикд", "sleep": "слип", "slept": "слепт",
    "think": "синк", "thought": "сот", "feel": "фил", "felt": "фелт", "run": "ран", "ran": "рэн",
    "swim": "суим", "swam": "суэм", "have": "хэв", "has": "хэз", "had": "хэд",
    "am": "эм", "is": "из", "are": "ар", "was": "воз", "were": "вёр", "be": "би", "been": "бин",
    "i": "ай", "a": "э", "an": "эн", "it": "ит", "this": "зис", "that": "зэт", "these": "зиз", "those": "зоуз",
    "agree": "агр+и", "better": "б+етэр", "easier": "изиэр", "good": "гуд", "bad": "бэд",
    "english": "+инглиш", "grammar": "гр+эмэр", "mistake": "мист+эйк", "mistakes": "мист+эйкс",
    "sentence": "с+ентэнс", "correct": "кор+экт", "example": "игз+эмпл", "instead": "инст+эд",
    "should": "шуд", "would": "вуд", "could": "куд", "years": "йирз", "old": "оулд",
    "homework": "х+оумвёрк", "usually": "+южуали", "always": "+олвэйз", "never": "н+эвэр",
    "very": "вери", "really": "рили", "like": "лайк", "love": "лав", "work": "вёрк",
    "yesterday": "естэрдэй", "today": "тудэй", "tomorrow": "тумороу", "people": "пипл",
    "you": "ю", "she": "ши", "he": "хи", "they": "зэй", "we": "уи", "not": "нот",
    "groo": "гру", "gee": "джи", "pee": "пи", "tee": "ти", "chat": "чат",
    "python": "пайтон", "javascript": "джаваскрипт", "typescript": "тайпскрипт",
    "react": "реакт", "node": "ноуд", "docker": "докер", "git": "гит", "github": "гитхаб",
    "linux": "линукс", "windows": "виндоуз", "macos": "макось", "chrome": "хром", "safari": "сафари",
    "ollama": "олама", "whisper": "виспер", "prompt": "промпт", "token": "токен",
    "backend": "бэкенд", "frontend": "фронтенд", "server": "сервер", "client": "клаент", "file": "файл",
    "event": "ивент", "loop": "луп", "async": "эйсинк", "await": "эуэйт", "function": "фанкшн",
    "class": "клас", "error": "эррор", "bug": "баг", "code": "коуд", "hello": "хэллоу", "sorry": "сори",
    "please": "плиз", "coffee": "кофи", "cool": "кул", "yes": "йес", "no": "ноу", "maybe": "мэйби",
    "yep": "йеп", "yup": "яп", "yeah": "йеа", "nope": "ноуп", "one": "уан", "two": "ту",
    "three": "сри", "four": "фор", "five": "файв", "pizza": "пицца", "water": "уотер",
    "blue": "блу", "yellow": "йеллоу", "bus": "бас", "bro": "бро", "dude": "дьюд",
    "fine": "файн", "well": "уэл", "dummy": "дами", "joke": "джоук", "prank": "прэнк",
    "peace": "пис", "door": "дор", "ball": "бол", "death": "дэс", "duck": "дак", "chop": "чоп", "dish": "диш",
    "pale": "пэйл", "man": "мэн", "near": "нир", "bird": "бёрд", "horror": "хоррор", "show": "шоу",
    "who": "ху", "car": "кар", "on": "он", "peas": "пиз",
    "ok": "окей", "okay": "окей", "ielts": "айэлтс", "speaking": "спикинг",
    "fuck": "фак", "fucking": "факинг", "fucked": "факт", "fucker": "факер",
    "motherfucker": "мазерфакер", "wtf": "вот зэ фак", "bullshit": "булшит",
    "shit": "шит", "shitty": "шити", "bitch": "бич", "bitches": "бичес",
    "ass": "эс", "asshole": "эсхол", "dick": "дик", "bastard": "бастард",
    "damn": "дэм", "hell": "хэлл", "shut": "шат", "up": "ап", "what": "уот", "the": "зэ",
    "suck": "сак", "sucks": "сакс", "idiot": "идиот", "moron": "морон", "crap": "крэп",
    "your": "ёр", "use": "юз", "bicycle": "б+айсикл", "airplane": "э+эрплейн", "genius": "дж+иниус", "mode": "моуд", "tense": "тэнс",
    "api": "эй пи ай", "ai": "эй ай", "ui": "ю ай", "ux": "ю икс",
    "js": "джей эс", "ts": "ти эс", "css": "си эс эс", "html": "эйч ти эм эл",
    "sql": "эс кью эл", "json": "джей сон", "url": "ю эр эл", "http": "эйч ти ти пи",
    "https": "эйч ти ти пи эс", "usb": "ю эс би", "cpu": "си пи ю", "gpu": "джи пи ю",
    "ram": "рэм", "ssd": "эс эс ди", "pdf": "пи ди эф", "vs": "ви эс",
}

_G2P_DIGRAPHS = (
    ("tion", "шн"), ("sion", "шн"), ("ture", "чер"), ("igh", "ай"), ("ought", "от"),
    ("aught", "от"), ("sh", "ш"), ("ch", "ч"), ("th", "з"), ("ph", "ф"), ("wh", "у"),
    ("ck", "к"), ("qu", "кв"), ("ng", "нг"), ("oo", "у"), ("ee", "и"), ("ea", "и"),
    ("ai", "эй"), ("ay", "эй"), ("ei", "эй"), ("ey", "эй"), ("oa", "оу"), ("ou", "ау"),
    ("ow", "оу"), ("oi", "ой"), ("oy", "ой"), ("au", "о"), ("aw", "о"),
    ("ar", "ар"), ("or", "ор"), ("er", "эр"), ("ir", "ёр"), ("ur", "ёр"),
)
_G2P_CHARS = {
    "a": "э", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х",
    "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п",
    "q": "к", "r": "р", "s": "с", "t": "т", "u": "ю", "v": "в", "w": "у", "x": "кс",
    "y": "и", "z": "з",
}


def _ru_under_1000(n, feminine=False):
    parts = []
    if n >= 100:
        parts.append(_RU_HUNDREDS[n // 100])
        n %= 100
    if n >= 20:
        parts.append(_RU_TENS[n // 10])
        n %= 10
    if 1 <= n <= 19:
        if feminine and n == 1:
            parts.append("одна")
        elif feminine and n == 2:
            parts.append("две")
        else:
            parts.append(_RU_UNITS[n])
    elif n == 0 and not parts:
        parts.append("ноль")
    return " ".join(parts)


def _ru_int(n):
    if n < 0:
        return "минус " + _ru_int(-n)
    if n < 1000:
        return _ru_under_1000(n)
    thousands, rest = divmod(n, 1000)
    mod100, mod10 = thousands % 100, thousands % 10
    if 11 <= mod100 <= 19:
        word = "тысяч"
    elif mod10 == 1:
        word = "тысяча"
    elif mod10 in (2, 3, 4):
        word = "тысячи"
    else:
        word = "тысяч"
    head = f"{_ru_under_1000(thousands, feminine=True)} {word}"
    return f"{head} {_ru_under_1000(rest)}" if rest else head


def _percent_word(n):
    mod100, mod10 = n % 100, n % 10
    if 11 <= mod100 <= 19:
        return "процентов"
    if mod10 == 1:
        return "процент"
    if mod10 in (2, 3, 4):
        return "процента"
    return "процентов"


_EN_UNITS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_EN_ACRONYMS = {
    "API": "A P I", "AI": "A I", "UI": "U I", "UX": "U X", "SQL": "S Q L",
    "HTML": "H T M L", "CSS": "C S S", "JS": "J S", "TS": "T S",
    "JSON": "J S O N", "HTTP": "H T T P", "HTTPS": "H T T P S",
    "URL": "U R L", "USB": "U S B", "CPU": "C P U", "GPU": "G P U",
    "RAM": "R A M", "SSD": "S S D", "PDF": "P D F",
}


def _en_under_1000(n):
    parts = []
    if n >= 100:
        parts.append(f"{_EN_UNITS[n // 100]} hundred")
        n %= 100
    if n >= 20:
        word = _EN_TENS[n // 10]
        rem = n % 10
        parts.append(f"{word} {_EN_UNITS[rem]}" if rem else word)
    elif 1 <= n <= 19 or not parts:
        parts.append(_EN_UNITS[n])
    return " ".join(parts)


def _en_int(n):
    if n < 0:
        return "minus " + _en_int(-n)
    if n < 1000:
        return _en_under_1000(n)
    thousands, rest = divmod(n, 1000)
    head = f"{_en_under_1000(thousands)} thousand"
    return f"{head} {_en_under_1000(rest)}" if rest else head


def _en_decimal(whole, frac):
    digits = " ".join(_EN_UNITS[int(ch)] for ch in frac)
    return f"{_en_int(int(whole))} point {digits}"


def _for_english_speech(text):
    """Expand English currency, math symbols, percentages, decimals, numbers, and acronyms for F5."""
    out = re.sub(r"\$(\d{1,6})(?:\.(\d{1,2}))?",
                 lambda m: (f"{_en_int(int(m[1]))} dollars { _en_int(int(m[2])) } cents" if m[2] and int(m[2])
                            else f"{_en_int(int(m[1]))} {'dollar' if int(m[1]) == 1 else 'dollars'}"), text)
    out = re.sub(r"(?:No\.?|#)\s*(\d{1,6})\b", lambda m: f"number {_en_int(int(m[1]))}", out, flags=re.I)
    out = re.sub(r"(\d{1,6})\s*\+(?!\s*\d)", lambda m: f"{_en_int(int(m[1]))} plus", out)
    out = re.sub(r"(\d{1,6})(?:\.(\d{1,3}))?\s*%",
                 lambda m: f"{_en_decimal(m[1], m[2]) if m[2] else _en_int(int(m[1]))} percent", out)
    out = re.sub(r"(?<=\d)\s*\+\s*(?=\d)", " plus ", out)
    out = re.sub(r"(?<=\d)\s+[-−]\s+(?=\d)", " minus ", out)
    out = re.sub(r"(?<=\d)\s*[*×]\s*(?=\d)", " times ", out)
    out = re.sub(r"(?<=\d)\s*/\s*(?=\d)", " divided by ", out)
    out = re.sub(r"(?<=[\da-zA-Z])\s*=\s*(?=[\da-zA-Z-])", " equals ", out)
    out = re.sub(r"(?<![A-Za-z\d.])(\d{1,6})\.(\d{1,4})(?![A-Za-z\d]|\.\d)",
                 lambda m: _en_decimal(m[1], m[2]), out)
    out = re.sub(r"(?<!\d\.)(?<![A-Za-z\d])(-\d{1,6}|\d{1,6})(?![A-Za-z\d]|\.\d)",
                 lambda m: _en_int(int(m[1])), out)
    out = re.sub(r"\b(" + "|".join(_EN_ACRONYMS) + r")\b", lambda m: _EN_ACRONYMS[m[1]], out)
    return " ".join(out.split())


def _en_to_ru_phonetic(word):
    if word == "IT":
        return "ай ти"
    key = word.lower().replace("’", "'")
    if key in _EN_RU_LEXICON:
        return _EN_RU_LEXICON[key]
    clean = key.replace("'", "")
    if len(clean) >= 2 and clean.endswith("e") and clean[-2] not in "aeiouy":
        clean = clean[:-1]
    out, i = [], 0
    while i < len(clean):
        matched = None
        for seq, ru in _G2P_DIGRAPHS:
            if clean.startswith(seq, i):
                matched = (seq, ru)
                break
        if matched:
            out.append(matched[1])
            i += len(matched[0])
            continue
        ch = clean[i]
        nxt = clean[i + 1] if i + 1 < len(clean) else ""
        if ch == "c" and nxt in "eiy":
            out.append("с")
        elif ch == "g" and nxt in "eiy":
            out.append("дж")
        elif ch == "e" and i == 0:
            out.append("э")
        elif ch == nxt and ch.isalpha():
            out.append(_G2P_CHARS.get(ch, ch))
            i += 1
        else:
            out.append(_G2P_CHARS.get(ch, ch))
        i += 1
    return "".join(out) or word


def spoken_text(text, corrections=None):
    """Apply personal readings or built-in pronunciations once, with word boundaries."""
    return _apply_spoken_text(text, corrections)[0]


def _apply_spoken_text(text, corrections=None, *, mark_personal=False, f5_english_respell=True):
    forms = {_term_text(word).casefold(): spoken for word, spoken in (corrections or {}).items()}
    saved_spans = []

    def expand(match):
        name = match.group()
        if match.lastgroup == "personal":
            replacement = forms.get(_term_text(name).casefold(), name)
            if mark_personal:
                token = f"\x01P{len(saved_spans)}\x01"
                saved_spans.append(replacement)
                return token
            return replacement
        if not f5_english_respell:
            return name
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

    return _matcher(tuple(forms)).sub(expand, text), saved_spans


def _kk_under_1000(n):
    if n == 0:
        return _KK_UNITS[0]
    parts = []
    hundreds, rem = divmod(n, 100)
    if hundreds:
        parts.append("жүз" if hundreds == 1 else f"{_KK_UNITS[hundreds]} жүз")
    tens, unit = divmod(rem, 10)
    if tens:
        parts.append(_KK_TENS[tens])
    if unit:
        parts.append(_KK_UNITS[unit])
    return " ".join(parts)


def _kk_int(n):
    if n < 0:
        return "минус " + _kk_int(-n)
    if n == 0:
        return _KK_UNITS[0]
    parts = []
    millions, rem = divmod(n, 1_000_000)
    if millions:
        parts.append(f"{_kk_int(millions)} миллион")
    thousands, rest = divmod(rem, 1000)
    if thousands:
        parts.append("мың" if thousands == 1 and not parts else f"{_kk_under_1000(thousands)} мың")
    if rest:
        parts.append(_kk_under_1000(rest))
    return " ".join(parts)


def _kk_decimal(whole, frac):
    return f"{_kk_int(int(whole))} бүтін {_kk_int(int(frac))}"


def _for_kazakh_speech(text):
    """Expand Kazakh dates, numbers, decimals, percentages, math symbols, and № markers into words."""
    out = re.sub(
        r"\b(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.(\d{4})\b",
        lambda m: f"{_kk_int(int(m[1]))} {_KK_MONTHS[int(m[2])]} {_kk_int(int(m[3]))}",
        text,
    )
    out = re.sub(r"№\s*(\d{1,6})", lambda m: f"нөмір {_kk_int(int(m[1]))}", out)
    out = re.sub(
        r"(\d{1,6})(?:[.,](\d{1,3}))?\s*%",
        lambda m: f"{_kk_decimal(m[1], m[2]) if m[2] else _kk_int(int(m[1]))} пайыз",
        out,
    )
    out = re.sub(r"(\d{1,6})\s*\+(?!\s*\d)", lambda m: f"{_kk_int(int(m[1]))} плюс", out)
    out = re.sub(r"(?<=\d)\s*\+\s*(?=\d)", " қосу ", out)
    out = re.sub(r"(?<=\d)\s+[-−]\s+(?=\d)", " алу ", out)
    out = re.sub(r"(?<=\d)\s*[*×]\s*(?=\d)", " көбейту ", out)
    out = re.sub(r"(?<=[\d\w])\s*=\s*(?=[\d\w-])", " тең ", out)
    out = re.sub(
        r"(?<![A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі\d.-])(\d{1,6})[.,](\d{1,3})(?![A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі\d]|[.,]\d)",
        lambda m: _kk_decimal(m[1], m[2]),
        out,
    )
    out = re.sub(
        r"(?<!\d\.)(?<!\d,)(?<![A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі\d])(\d{1,6})(?![A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі\d]|[.,]\d)",
        lambda m: _kk_int(int(m[1])),
        out,
    )
    return " ".join(out.split())


def for_speech(text, corrections=None, *, english_numbers=True, f5_english_respell=True, language=None):
    """Prepare Kazakh, Russian, English, or mixed speech (numbers, math, symbols, acronyms, yo-words) for TTS."""
    substituted, saved_spans = _apply_spoken_text(
        text, corrections, mark_personal=True, f5_english_respell=f5_english_respell
    )
    substituted = _unmask_profanity_f5(substituted)
    if language == "kk" or re.search(r"[әғқңөұүһі]", substituted, re.I):
        substituted = _for_kazakh_speech(substituted)
    elif re.search(r"[а-яё]", substituted, re.I):
        # 1. Ambiguous missing-ё stems, fixed phrases, and spaced slang idioms.
        substituted = _RU_SXUYA_RE.sub(lambda m: "С хуя ли" if m[0][0].isupper() else "с хуя ли", substituted)
        substituted = _RU_VSYO_PHRASES.sub(lambda m: "Всё" if m[1][0].isupper() else "всё", substituted)
        substituted = re.sub(
            r"\b(" + "|".join(_RU_YO_STEMS) + r")\b",
            lambda m: _RU_YO_STEMS[m[1].lower()].capitalize() if m[1][0].isupper() else _RU_YO_STEMS[m[1].lower()],
            substituted,
            flags=re.I,
        )
        # 2. Math, percentages, ratings (18+), decimals and integers.
        substituted = re.sub(r"№\s*(\d{1,6})", lambda m: f"номер {_ru_int(int(m[1]))}", substituted)
        substituted = re.sub(r"(\d{1,6})\s*\+(?!\s*\d)", lambda m: f"{_ru_int(int(m[1]))} плюс", substituted)
        substituted = re.sub(
            r"(\d{1,6})(?:[.,](\d{1,3}))?\s*%",
            lambda m: (f"{_ru_int(int(m[1]))} и {_ru_int(int(m[2]))} процента" if m[2]
                       else f"{_ru_int(int(m[1]))} {_percent_word(int(m[1]))}"),
            substituted,
        )
        substituted = re.sub(r"(?<=\d)\s*\+\s*(?=\d)", " плюс ", substituted)
        substituted = re.sub(r"(?<=\d)\s+[-−]\s+(?=\d)", " минус ", substituted)
        substituted = re.sub(r"(?<=\d)\s*[*×]\s*(?=\d)", " умножить на ", substituted)
        substituted = re.sub(r"(?<=[\d\w])\s*=\s*(?=[\d\w-])", " равно ", substituted)
        substituted = re.sub(
            r"(?<![A-Za-zА-Яа-яЁё\d.-])(\d{1,6})[.,](\d{1,3})(?![A-Za-zА-Яа-яЁё\d]|[.,]\d)",
            lambda m: f"{_ru_int(int(m[1]))} и {_ru_int(int(m[2]))}",
            substituted,
        )
        substituted = re.sub(
            r"(?<!\d\.)(?<!\d,)(?<![A-Za-zА-Яа-яЁё\d])(\d{1,6})(?![A-Za-zА-Яа-яЁё\d]|[.,]\d)",
            lambda m: _ru_int(int(m[1])),
            substituted,
        )
        # 3. Embedded Latin words & acronyms inside Russian sentences.
        substituted = re.sub(
            r"(?<![A-Za-z\x01])[A-Za-z]+(?:['’][A-Za-z]+)*(?![A-Za-z])",
            lambda m: _en_to_ru_phonetic(m[0]),
            substituted,
        )
        substituted = " ".join(substituted.split())
    elif english_numbers and (re.search(r"[a-z]", substituted, re.I) or re.search(r"\d", substituted)):
        substituted = _for_english_speech(substituted)
    for index, replacement in enumerate(saved_spans):
        substituted = substituted.replace(f"\x01P{index}\x01", replacement)
    return substituted


def for_russian_f5(text, corrections=None):
    """Prepare mixed Russian speech for Russian F5 while keeping pure-English lines untouched."""
    return for_speech(text, corrections, english_numbers=False)
