"""Resolve the conversation language in Kazakh, Russian and English tutor requests."""
import json
import re
from functools import lru_cache
from pathlib import Path


_EXAMPLES = re.compile(r"""```[\s\S]*?(?:```|$)|`[^`\n]+`|«[^»]*»|“[^”]*”|„[^“]*“|"[^"]*"|(?<!\w)'[^'\n]+'(?!\w)""")
_KK_CHARS = re.compile(r"[әғқңөұүһі]", re.I)
_KK_WORDS = re.compile(
    r"\b(?:сәлем|салем|қалай\w*|неге|қайда|қашан|мен|сен|сіз|біз|иә|иа|жоқ|керек|бар|емес|екен|ғой|деп|"
    r"деген|дегеніміз|мағынасы|сөзінің|түсінбедім|айтшы|жазшы|кеше|бүгін|болады|маған|саған|ағылшын\w*|қазақ\w*|түсіндір\w*|аудар\w*|жақсы|рахмет|рақмет|калай\w*|жок|агылшын\w*|казак\w*|болдым|барамын|"
    r"маскара|койшы|кума\w*|жардын|ойбай|аш-аш|котак\w*|котинд\w*)\b|"
    r"\b(?:базар\s+жок|той\s+басталды|такси\s+ұстап\s+кетті)\b",
    re.I,
)
_RU_MARKERS = re.compile(
    r"[ёъьэ]|\b(?:что|как|почему|зачем|привет|давай|скажи|объясни|переведи|меня|не|или|просто|когда|где|если|очень|спасибо|конечно|понятно|нужно|хочу|вчера|сегодня|значит|расскажи|пример)\b",
    re.I,
)
_TOKENS = re.compile(r"[a-z]+(?:['’][a-z]+)?|[а-яёәғқңөұүһі]+", re.I)
_SHARED = {"ielts", "gpt", "chatgpt", "sam", "сэм", "ok", "ок"}
_OPENERS = set(("я ты мы вы как что почему зачем где когда можно объясни переведи подскажи скажи расскажи "
                "дай напиши покажи помоги проверь разбери переключи говори отвечай "
                "мен сен сіз біз неге қайда қашан қалай түсіндір аудар көмектес айт жаз тексер сөйле "
                "i i'm i've we my you how what when why where who could can does do did is are would should please explain translate tell").split())


def turn_language(text, previous):
    """Read the conversation language from the user's intent, supporting Kazakh, Russian, and English."""
    req = request(text)
    if req and req[1] == "switch" and req[0] in ("en", "ru", "kk"):
        return req[0]
    cleaned = re.sub(r"https?://\S+", " ", text, flags=re.I)
    outside = _EXAMPLES.sub(" ", cleaned)
    probe = outside if _TOKENS.search(outside) else cleaned
    words = _TOKENS.findall(probe)
    words = [w.casefold().replace("’", "'") for w in words if w.casefold() not in _SHARED]
    if not words:
        return previous
    # The language of the question takes priority over an unquoted example.
    first = words[0]
    if first in {"i", "i'm", "i've", "my", "we", "you"}:
        if re.search(r"\b(?:деген(?:іміз)?\s+не|нені білдіреді|деп айтамыз|түсіндір\w*)\b", probe, re.I):
            return "kk"
        if re.search(r"\b(?:что значит|что означает|объясни\w*|переведи)\b", probe, re.I):
            return "ru"
    if first in _OPENERS:
        if first.isascii():
            return "en"
        if _KK_CHARS.search(first) or _KK_WORDS.fullmatch(first) or first in {"айт", "жаз", "сөйле"}:
            return "kk"
        return "ru"
    if re.search(r"\b(?:деген(?:іміз)?\s+не|нені білдіреді|деп айтамыз|сөзінің мағынасы)\b", probe, re.I):
        return "kk"
    if _RU_MARKERS.search(probe) and not _KK_CHARS.search(first) and not _KK_WORDS.fullmatch(first):
        return "ru"
    if _KK_CHARS.search(probe) or _KK_WORDS.search(probe):
        return "kk"
    if any(not w.isascii() for w in words):
        return "ru" if previous != "kk" or _RU_MARKERS.search(probe) else "kk"
    return "en"


def support_language(text, current):
    if _KK_CHARS.search(text or "") or re.search(r"[а-яё]", text or "", re.I):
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
    for kk_form, code in (
        ("қазақша", "kk"), ("қазақ тілі", "kk"), ("қазақ тілінде", "kk"), ("қазақ тіліне", "kk"), ("казакша", "kk"),
        ("орысша", "ru"), ("орыс тілі", "ru"), ("орыс тілінде", "ru"), ("орыс тіліне", "ru"),
        ("ағылшынша", "en"), ("ағылшын тілі", "en"), ("ағылшын тілінде", "en"), ("ағылшын тіліне", "en"),
    ):
        names[kk_form] = code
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
_KK_SWITCH = re.compile(
    r"(?:(?:біз )?(?:енді )?(?:сөйлесейік|сөйлесеміз|ауысайық|ауыс|көшейік|жалғастырайық|жауап бер|түсіндір)|"
    r"сөйлесейікші|аудар)"
)
_KK_ABILITY = re.compile(r"(?:сен )?(?:сөйлей аласың ба|түсінесің бе|білесің бе|сөйлейсің бе)")


def request(text):
    """Return (language code, 'switch' or 'ability') or None for a different intent."""
    key = _words(text)
    key = re.sub(r"^(?:(?:сэм|ну|а|да|кстати|слушай|скажи|подскажи|hey|sam|so|well|ал|айтшы|тыңдашы) )+", "", key)
    key = re.sub(r"\b(?:с тобой|с вами|пожалуйста|теперь|сейчас|сегодня|please|now|today|қазір|бүгін|өтінемін|менімен)\b", "", key)
    words = key.split()
    names = _names()
    for start in range(len(words)):
        for end in range(min(len(words), start + 9), start, -1):
            code = names.get(" ".join(words[start:end]))
            if not code:
                continue
            frame = " ".join(words[:start] + words[end:])
            if _RU_ABILITY.fullmatch(frame) or _EN_ABILITY.fullmatch(frame) or _KK_ABILITY.fullmatch(frame):
                return code, "ability"
            if _RU_SWITCH.fullmatch(frame) or _EN_SWITCH.fullmatch(frame) or _KK_SWITCH.fullmatch(frame):
                return code, "switch"
    return None


def reply(intent, current):
    code, kind = intent
    if code not in {"ru", "en", "kk"}:
        if current == "kk":
            return "Мен қазақ, орыс және ағылшын тілдерінде сөйлеймін."
        return ("Я работаю с русским и английским, а также с казахским." if current == "ru" else
                "I speak English, Russian and Kazakh.")
    if code == "kk":
        if kind == "ability":
            if current == "kk":
                return "Иә, мен қазақша сөйлей аламын және түсінемін."
            return "Да, я могу говорить по-казахски." if current == "ru" else "Yes, I can speak Kazakh."
        if current == "kk":
            return "Иә, қазақша сөйлесейік."
        return "Да, давай продолжим по-казахски." if current == "ru" else "Yes, let's speak Kazakh."
    if kind == "ability":
        if current == "kk":
            return "Иә, орысша сөйлей аламын." if code == "ru" else "Иә, ағылшынша сөйлей аламын."
        if current == "ru":
            return "Да, я могу говорить по-русски." if code == "ru" else "Да, я могу говорить по-английски."
        return "Yes, I can speak Russian." if code == "ru" else "Yes, I can speak English."
    if current == "kk":
        return "Жарайды, орысша жалғастырайық." if code == "ru" else "Жарайды, ағылшынша жалғастырайық."
    return "Да, продолжим по-русски." if code == "ru" else "Yes, let's speak English."
