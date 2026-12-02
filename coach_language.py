"""Resolve the conversation-language slot in Russian and English tutor requests."""
import json
import re
from functools import lru_cache
from pathlib import Path


_EXAMPLES = re.compile(r"""```[\s\S]*?(?:```|$)|`[^`\n]+`|«[^»]*»|“[^”]*”|„[^“]*“|"[^"]*"|(?<!\w)'[^'\n]+'(?!\w)""")
_TOKENS = re.compile(r"[a-z]+(?:['’][a-z]+)?|[а-яё]+", re.I)
_SHARED = {"ielts", "gpt", "chatgpt", "sam", "сэм", "ok", "ок"}
_OPENERS = set(("я ты мы вы как что почему зачем где когда можно объясни переведи подскажи скажи расскажи "
                "дай напиши покажи помоги проверь разбери переключи говори отвечай "
                "i i'm i've we my you how what when why where who could can please explain translate tell").split())


def turn_language(text, previous):
    """Read the conversation language from the user's intent, like ChatGPT."""
    req = request(text)
    if req and req[1] == "switch" and req[0] in ("en", "ru"):
        return req[0]
    cleaned = re.sub(r"https?://\S+", " ", text, flags=re.I)
    outside = _EXAMPLES.sub(" ", cleaned)
    words = _TOKENS.findall(outside) or _TOKENS.findall(cleaned)
    words = [w.casefold().replace("’", "'") for w in words if w.casefold() not in _SHARED]
    if not words:
        return previous
    russian = sum(not word.isascii() for word in words)
    english = len(words) - russian
    # If the user writes Russian outside quotes (even with English code, errors, or terms inside), stay in Russian.
    if russian >= 1:
        return "ru"
    for word in words[:2]:
        if word in _OPENERS:
            return "en" if word.isascii() else "ru"
    if english == russian:
        return previous
    return "en" if english > russian else "ru"


def support_language(text, current):
    if re.search(r"[а-яё]", text, re.I):
        return turn_language(text, current)
    return current


def _words(text):
    return " ".join(re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.casefold().replace("’", "'").replace("ё", "е")))


@lru_cache(maxsize=1)
def _names():
    rows = json.loads((Path(__file__).parent / "data/coach_language_names.json").read_text(encoding="utf-8"))
    names = {}
    for code, (english, russian) in rows.items():
        eng = _words(english)
        for form in (eng, "in " + eng, "to " + eng, "in the " + eng + " language"):
            names[form] = code
        ru = _words(russian)
        if not ru:
            continue
        for form in (ru, "на " + ru, "на языке " + ru, "на " + ru + " язык"):
            names[form] = code
        # For multiword adjective names the first adjective also takes the locative.
        if ru.endswith(("ский", "цкий")):
            locative = " ".join(w[:-2] + "ом" if w.endswith(("ский", "цкий")) else w for w in ru.split())
            for form in (ru[:-1], "по " + ru[:-1], "на " + locative, "на " + locative + " языке", locative):
                names[form] = code
        elif re.search("[бвгджзклмнпрстфхцчшщ]$", ru):
            names["на " + ru + "е"] = code
    return names


# Match the whole utterance after extracting the language. This keeps a mention
# inside a translation, quoted speech, preference or discussion topic in scope.
_CONVERSATION = r"(?:(?: (?:наш|этот))? (?:разговор|диалог|урок)|(?: (?:нашу|эту))? беседу|(?: (?:наше|это))? общение)"
_CONTINUE = rf"(?:продолжить|продолжим|продолжай(?:те)?|вести|вести дальше)(?:{_CONVERSATION})?"
_RU_VERB = rf"(?:говорить|поговорить|разговаривать|беседовать|общаться|пообщаться|отвечать|ответить|{_CONTINUE}|перейти|переключиться|использовать)"
_RU_MODAL = (r"(?:мы (?:можем|могли бы|будем)|(?:можем|будем|могли бы)(?: ли)?(?: мы)?|"
             r"можно(?: ли)?(?: нам| мне| я)?|(?:не )?могли бы мы|могу(?: ли)? я|могу ли)")
_RU_SWITCH = re.compile(
    rf"(?:{_RU_MODAL} {_RU_VERB}|{_RU_VERB} {_RU_MODAL}|"
    rf"(?:давай(?:те)?(?: мы)?(?: (?:будем )?(?:{_RU_VERB}|поговорим|продолжим|перейдем|пообщаемся|переключимся))?|"
    rf"говори(?:те)?|перейди(?:те)?|перейдем|переключись|переключимся|{_CONTINUE}|поговорим|пообщаемся|можно))"
)
_RU_ABILITY = re.compile(
    rf"(?:(?:(?:ты|вы) )?(?:говоришь|говорите|разговариваешь|разговариваете|понимаешь|понимаете|знаешь|знаете)(?: ли)?(?: ты| вы)?|"
    rf"(?:(?:ты|вы) )?(?:можешь|можете|умеешь|умеете)(?: ли)?(?: ты| вы)? {_RU_VERB})"
)
_EN_SWITCH = re.compile(
    r"(?:(?:let's|let us|(?:can|could|may|shall) (?:we|i)|we (?:can|could)) )?"
    r"(?:speak|talk|chat|converse|answer|reply|continue(?: (?:our|the|this) (?:conversation|chat|lesson|discussion))?|"
    r"switch|practice|practise)(?: together| with you| to each other)?"
)
_EN_ABILITY = re.compile(r"(?:(?:do|can|could) you|are you able to) (?:speak|talk|chat|converse|understand)")


def request(text):
    """Return (language code, 'switch' or 'ability') or None for a different intent."""
    key = _words(text)
    key = re.sub(r"^(?:(?:сэм|ну|а|да|кстати|слушай|скажи|подскажи|hey|sam|so|well) )+", "", key)
    key = re.sub(r"\b(?:с тобой|с вами|пожалуйста|теперь|сейчас|сегодня|please|now|today)\b", "", key)
    words = key.split()
    names = _names()
    for start in range(len(words)):
        for end in range(min(len(words), start + 9), start, -1):
            code = names.get(" ".join(words[start:end]))
            if not code:
                continue
            frame = " ".join(words[:start] + words[end:])
            if _RU_ABILITY.fullmatch(frame) or _EN_ABILITY.fullmatch(frame):
                return code, "ability"
            if _RU_SWITCH.fullmatch(frame) or _EN_SWITCH.fullmatch(frame):
                return code, "switch"
    return None


def reply(intent, current):
    code, kind = intent
    if code not in {"ru", "en"}:
        return ("Я работаю с русским и английским. На каком из них продолжим?" if current == "ru" else
                "I can speak English and Russian. Which of those would you like to use?")
    if kind == "ability":
        if current == "ru":
            return "Да, я могу говорить по-русски." if code == "ru" else "Да, я могу говорить по-английски."
        return "Yes, I can speak Russian." if code == "ru" else "Yes, I can speak English."
    return "Да, продолжим по-русски." if code == "ru" else "Yes, let's speak English."
