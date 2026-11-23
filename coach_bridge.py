"""Ground common Russian questions in the tutor's existing offline English knowledge."""
import json
import re
from functools import lru_cache
from pathlib import Path

import conversation
import learned_dialogue
import speaking_coach
import world_reasoning


_ROOT = Path(__file__).resolve().parent
_LEAD = re.compile(r"^(?:(?:слушай(?:те)?|скажи(?:те)?|подскажи(?:те)?|напомни|пожалуйста|"
                   r"можешь (?:сказать|подсказать|объяснить)|мне интересно|кстати|сэм|ну|"
                   r"а(?=[ ,]+(?:какая|какова|какой|сколько|на каком|что|как)\b))[ ,]+)*")


def _norm(text):
    return " ".join(text.casefold().replace("ё", "е").replace("’", "'").split()).strip(" .!?,")


def _forms(word):
    # Nominative, genitive and prepositional cover the common country questions.
    for ending, gen, loc in (
        ("ская", "ской", "ской"), ("ная", "ной", "ной"), ("ая", "ой", "ой"),
        ("ые", "ых", "ых"), ("ие", "их", "их"), ("ия", "ии", "ии"), ("ея", "еи", "ее"),
        ("ка", "ки", "ке"), ("га", "ги", "ге"), ("ша", "ши", "ше"), ("ча", "чи", "че"),
        ("а", "ы", "е"), ("я", "и", "е"), ("й", "я", "е"), ("ь", "и", "и"),
        ("ы", "ов", "ах"), ("и", "ов", "ах"),
    ):
        if word.endswith(ending):
            stem = word[:-len(ending)]
            return word, stem + gen, stem + loc
    if re.search(r"[бвгджзклмнпрстфхцчшщ]$", word):
        return word, word + "а", word + "е"
    return word, word, word


@lru_cache(maxsize=1)
def _country_names():
    # Russian display names are the local Unicode ICU region labels for exactly
    # the ISO codes in world_facts.json (see notices/Unicode-CLDR-LICENSE.txt).
    return json.loads((_ROOT / "data/ru_country_names.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _countries():
    names = _country_names()
    places = world_reasoning._index()[0]
    aliases = {
        "США": "US", "Штаты": "US", "Соединённые Штаты": "US",
        "Британия": "GB", "Российская Федерация": "RU", "Южная Корея": "KR",
        "Северная Корея": "KP", "Эмираты": "AE", "ОАЭ": "AE", "Чехия": "CZ",
        "Израиля": "IL", "Израиле": "IL", "Белоруссия": "BY", "Новой Зеландии": "NZ",
    }
    index = {}
    for name, code in [*((n, c) for c, n in names.items()), *aliases.items()]:
        forms = [_forms(word) for word in _norm(name).split()]
        for words in zip(*forms):
            index.setdefault(" ".join(words), set()).add(code)
    for code, row in places.items():
        index.setdefault(_norm(row["name"]), set()).add(code)
        index.setdefault(code.lower(), set()).add(code)
    return {key: next(iter(codes)) for key, codes in index.items() if len(codes) == 1}


_GEO = {
    "capital": (
        r"(?:(?:какая|какова|где) (?:расположена |находится )?|назови )?столица(?: у| в| во)? (.+)",
        r"(?:какой город (?:является |считается )?столицей|как называется столица)(?: у| в)? (.+)",
        r"(?:столицу|название столицы)(?: у)? (.+)",
    ),
    "currency": (
        r"(?:(?:какая|какова) (?:там )?)?валюта(?: у| в| во)? (.+)",
        r"(?:какими деньгами (?:пользуются|расплачиваются)|какую валюту (?:используют|принимают))(?: в| во) (.+)",
    ),
    "continent": (
        r"(?:на каком (?:материке|континенте)|в какой части света)(?: (?:находится|расположен[ао]?))? (.+)",
    ),
}
_QUERIES = {"capital": "What is the capital of {}?", "currency": "What is the currency of {}?",
            "continent": "What continent is {} in?"}
_CAPITALS = {"Lima": "Лима", "Tokyo": "Токио", "Astana": "Астана", "Paris": "Париж",
             "Beijing": "Пекин", "Seoul": "Сеул", "London": "Лондон", "Rome": "Рим",
             "Berlin": "Берлин", "Lisbon": "Лиссабон", "Moscow": "Москва", "Madrid": "Мадрид"}
_CONTINENTS = {"Africa": "Африка", "Asia": "Азия", "Europe": "Европа", "Oceania": "Океания",
               "Antarctica": "Антарктида", "North America": "Северная Америка", "South America": "Южная Америка"}


def _clarify(memory, question, text):
    return conversation._reply(conversation._memory(memory), text, source="unknown", understood=False,
                               unanswered=question.strip()[:400])


def _missing_context(question, key, memory):
    words = key.split()
    previous = conversation._memory(memory)
    anchor = previous["focus"].get("anchor") or previous["entity"]
    if not words:
        line = "Какой вопрос ты хотел задать?"
    elif set(words) & {"он", "она", "они", "него", "нее", "них", "ей", "ему", "им", "их"}:
        line = f"Ты имеешь в виду «{anchor}»?" if anchor else "Кого или что ты имеешь в виду?"
    elif not anchor and set(words) & {"тут", "здесь", "там", "туда", "оттуда"}:
        line = "Какое место ты имеешь в виду?"
    elif words[0] == "почему" and set(words) & {"это", "так", "такое"}:
        line = "Что именно произошло? Опиши ситуацию, чтобы мы могли обсудить причину."
    else:
        line = f"Я пока не знаю ответа на «{question.strip().rstrip('?.!')}?». Что тебе уже известно об этом?"
    return _clarify(previous, question, line)


_ORIGIN = re.compile(r"(?:это|он|она|они)(?: (?:тоже|правда|родом|точно))* из "
                     r"(?P<place>[а-яёa-z]+(?:[ -][а-яёa-z]+){0,4})")
_DEGREE = r"(?:(?:очень|правда|совсем|действительно|уже|еще|не|так) )*"
_PROPERTY = re.compile(
    r"(?:это|он[аои]?) (?:"
    rf"(?:что[- ](?:нибудь|либо|то)|нечто) {_DEGREE}[а-я-]+(?:ое|ее)|"
    rf"(?:кто[- ](?:нибудь|либо|то)|некто) {_DEGREE}[а-я-]+(?:ой|ый|ий)|{_DEGREE}"
    r"(?:нов|стар|дорог|дешев|безопасн|опасн|полезн|вредн|важн|нужн|сложн|трудн|легк|надежн|интересн)"
    r"(?:о|а|ы|ое|ее|ая|яя|ый|ий|ой|ие|ые)?)"
)


def referential_question(text, memory):
    """An unbound demonstrative needs a referent before its origin or quality can be judged."""
    key = re.sub(r"^(?:(?:а|и|но|ну|так)[ ,]+)+", "", _LEAD.sub("", _norm(text)))
    origin = _ORIGIN.fullmatch(key)
    if not origin and not _PROPERTY.fullmatch(key):
        return None
    memory = conversation._memory(memory)
    saved = learned_dialogue.lookup(text)
    if saved:
        return conversation.turn(text, memory, lookup=lambda question: saved)
    focus = memory["focus"]
    anchor = focus.get("anchor") or focus.get("country") or memory["entity"]
    if anchor:
        code = _countries().get(_norm(anchor))
        anchor = _country_names().get(code, anchor)
        line = f"Ты имеешь в виду «{anchor}» или что-то другое?"
    elif origin:
        line = "О ком или о чём ты спрашиваешь? Назови человека или предмет, чьё происхождение тебя интересует."
    else:
        line = "О чём именно ты спрашиваешь? Назови предмет или опиши ситуацию."
    reply = _clarify(memory, text, line)
    reply["memory"]["focus"] = focus
    return reply


def _bilingual(reply, introduction):
    reply["text"] = introduction + " " + reply["text"]
    reply["memory"]["last"] = reply["text"][:600]
    reply["voiceText"] = reply["text"]
    return reply


def _about_tutor(question, action, memory):
    verb, subject = action
    # Language complements change independently of the action and the polite
    # or informal address. The microphone may spell «по-английски» as two words.
    language = re.search(r"\b(?:по[- ]([а-я]+(?:ски|цки))|на ([а-я]+(?:ском|цком))(?: языке)?)\b", subject)
    adjective = re.fullmatch(r"([а-я]+(?:ский|цкий))(?: язык)?", subject)
    if re.match(r"^(?:говор|разговар|поговор|чита|прочита|понима|поня|зна|перев)", verb) and (language or adjective):
        name = next(x for x in language.groups() if x) if language else adjective[1]
        if name.startswith(("английск", "русск")):
            adverb = "по-английски" if name.startswith("английск") else "по-русски"
            if verb.startswith(("понима", "поня", "зна")):
                line = f"Да, я понимаю речь {adverb}. Что ты хочешь обсудить?"
            elif verb.startswith("перев"):
                line = "Да, я помогаю с переводом между русским и английским. Какую фразу разберём?"
            else:
                ability = "читать" if "чита" in verb else "говорить"
                line = f"Да, я могу {ability} {adverb}. С какой фразы начнём?"
        else:
            line = "Я работаю с русским и английским. " + (
                "Можешь прислать отрывок на одном из этих языков, и мы разберём его вместе."
                if "чита" in verb else "На каком из них продолжим?")
        return conversation._reply(conversation._memory(memory), line, source="coach")
    if verb.startswith(("понима", "поня")) and (
            not subject or re.fullmatch(r"(?:ли )?(?:меня|нас|мой вопрос|мою мысль|"
                                        r"(?:то )?что (?:я|мы) (?:хочу|хотим|пытаюсь|пытаемся) (?:сказать|спросить))", subject)):
        return conversation._reply(conversation._memory(memory),
                                   "Я понял твой вопрос. Какую именно мысль ты хочешь передать? "
                                   "Попробуем выразить её по-английски.", source="coach")
    if verb in {"перевести", "переводить", "объяснить", "повторить"} and not subject:
        return _clarify(memory, question, "Какое слово или фразу нужно разобрать? Произнеси или напиши её.")
    detail = " ".join((verb, subject)).strip()[:100]
    if not detail:
        return _clarify(memory, question, "Что ты хочешь попробовать со мной на уроке?")
    return _missing_context(question, _norm(question), memory)


def _geography(question, key, memory):
    relation, label = "", ""
    for name, patterns in _GEO.items():
        match = next((m for pattern in patterns if (m := re.fullmatch(pattern, key))), None)
        if match:
            relation, label = name, match[1]
            break
    follow = re.fullmatch(r"а (?:у|в|во|насчет|что насчет) (.+)", key)
    if not relation and follow:
        if follow[1] in {"меня", "тебя", "нас", "вас", "него", "нее", "них", "этого", "этой"}:
            return None
        focus = (memory or {}).get("focus", {})
        previous = focus.get("question", "")
        relation = next((op for op, pattern in _QUERIES.items()
                         if re.fullmatch(re.escape(pattern.lower().strip("?")).replace(r"\{\}", ".+"), previous)), "")
        if relation:
            label = follow[1]
        else:
            return _clarify(memory, question, "Напомни, что именно тебя интересует об этой стране — столица, валюта или континент?")
    if not relation:
        return None
    code = _countries().get(re.sub(r"^(?:страны|стране) ", "", label))
    if not code:
        return _clarify(memory, question, "Уточни название одной страны. Можно написать его по-русски или по-английски.")
    row = world_reasoning._index()[0][code]
    query = _QUERIES[relation].format(row["name"])
    reply = conversation.turn(query, memory)
    if reply.get("basis") != "world":
        return _clarify(memory, question, "Для этой страны у меня нет надёжного ответа на этот вопрос.")
    if relation == "capital":
        prefix = "Столица — " + _CAPITALS.get(row["capital"], row["capital"]) + "."
    elif relation == "currency":
        prefix = "Код валюты — " + ", ".join(row["currencies"]) + "." if len(row["currencies"]) == 1 else (
            "В справочнике указаны валюты " + ", ".join(row["currencies"]) + ".")
    else:
        prefix = "По справочнику это " + " и ".join(_CONTINENTS.get(c, c) for c in row["continents"]) + "."
    return _bilingual(reply, prefix + " По-английски можно ответить так.")


_UNIT_FORMS = {
    "milliliter": ("мл", r"миллилитр"), "liter": ("л", r"литр"),
    "millimeter": ("мм", r"миллиметр"), "centimeter": ("см", r"сантиметр"),
    "meter": ("м", r"метр"), "kilometer": ("км", r"километр"),
    "gram": ("г", r"грамм"), "milligram": ("мг", r"миллиграмм"), "kilogram": ("кг", r"килограмм"),
    "minute": ("мин", r"минут"), "second": ("с", r"секунд"), "hour": ("ч", r"час"),
    "day": ("дн.", r"(?:день|дн)"), "week": ("нед.", r"недел"),
    "inch": ("дюйм", r"дюйм"), "foot": ("фут", r"фут"), "mile": ("миля", r"мил"),
}


def _unit(word):
    for unit, (symbol, stem) in _UNIT_FORMS.items():
        if word == symbol.strip(".") or re.fullmatch(stem + r"(?:а|у|е|и|ов|ы|ях|ах|ь|ей|я|ю|ею)?", word):
            return unit
    return None


_NUMBERS = {
    "одном": 1, "одном целом": 1, "одной": 1, "один": 1, "одна": 1, "двух": 2, "две": 2, "два": 2,
    "трех": 3, "три": 3, "четырех": 4, "четыре": 4, "пяти": 5, "пять": 5, "шести": 6, "шесть": 6,
    "семи": 7, "семь": 7, "восьми": 8, "восемь": 8, "девяти": 9, "девять": 9, "десяти": 10, "десять": 10,
    "половине": 0.5, "полутора": 1.5, "полтора": 1.5, "полторы": 1.5, "четверти": 0.25,
}


def _amount(value):
    if not value:
        return "1"
    if re.fullmatch(r"[+-]?(?:\d{1,9}|\d{1,3}(?: \d{3}){1,2})(?:[.,]\d{1,8})?", value):
        return value.replace(" ", "").replace(",", ".")
    words = value.removesuffix(" с половиной")
    if words in _NUMBERS:
        return str(_NUMBERS[words] + (0.5 if words != value else 0))
    return ""


def _measurement(question, key, memory):
    match = re.fullmatch(r"сколько (\w+) (?:будет |содержится )?(?:в|во) (.*?)([а-я]+)", key)
    if not match:
        return None
    target, source = _unit(match[1]), _unit(match[3])
    if not target and not source:
        return None
    amount = match[2].strip()
    if not amount and match[3] not in {
        "миллилитре", "литре", "миллиметре", "сантиметре", "метре", "километре",
        "грамме", "миллиграмме", "килограмме", "минуте", "секунде", "часе", "часу",
        "дне", "неделе", "дюйме", "футе", "миле",
    }:
        return _clarify(memory, question, "Какое количество нужно перевести? Назови число и исходную единицу.")
    number = _amount(amount)
    if not source or not target or not number:
        return _clarify(memory, question, "Уточни число и обе единицы. Например, «Сколько миллилитров в 1,5 литрах?»")
    query = f"How many {world_reasoning.UNITS[target].plural} are in {number} {world_reasoning.UNITS[source].plural}?"
    facts = world_reasoning.answer(query)
    if not facts or facts[0].relation != "equals":
        return _clarify(memory, question, "Для этих единиц я не могу выполнить такой перевод. Проверь, что они измеряют одну величину.")
    reply = conversation.turn(query, memory)
    result = facts[0].object.split(maxsplit=1)[0].replace(".", ",")
    return _bilingual(reply, f"Получается {result} {_UNIT_FORMS[target][0]}. По-английски можно ответить так.")


# Ordinary, single-word glosses supplied by this tutor. For other entries we
# label WordNet's English definition as such instead of guessing a translation.
_GLOSSES = {"umbrella": "зонт", "raincoat": "дождевик", "ticket": "билет", "coffee": "кофе",
            "water": "вода", "tea": "чай", "music": "музыка", "book": "книга", "bread": "хлеб",
            "apple": "яблоко", "train": "поезд", "journey": "путешествие", "rain": "дождь",
            "breakfast": "завтрак", "weather": "погода", "airport": "аэропорт"}
_HEADWORD = r"""[«"'“]?([a-z][a-z' -]{0,70}?)[»"'”]?"""
_DICTIONARY = (
    rf"(?:что (?:значит|означает|такое)|объясни (?:значение )?|как переводится)(?: (?:английское )?слово)?\s+{_HEADWORD}",
    rf"(?:как (?:будет|сказать|переводится)|переведи)(?: слово)?\s+{_HEADWORD} (?:по[- ]русски|на русский(?: язык)?|на русском)",
    rf"как (?:будет )?(?:по[- ]русски|на русском)\s+{_HEADWORD}",
)


def ask(text, memory=None):
    """Handle a Russian factual aside after coaching; return a regular talk reply or None."""
    if not isinstance(text, str) or not re.search("[а-яё]", text, re.I):
        return None
    if len(text) > 400:
        raise ValueError("Введи вопрос длиной до 400 символов.")
    key = _LEAD.sub("", _norm(text))
    action = speaking_coach.russian_tutor_action(text)
    if action and action[0] in {"сказать", "подсказать", "объяснить", "напомнить"}:
        clause = action[1].lstrip(", ")
        if re.match(r"^(?:как|сколько|какой|какая|какое|какую|какова|что|на каком)\b", clause):
            key = clause
    if speaking_coach._goal_from_message(key) or speaking_coach._translation(key):
        return None
    saved = learned_dialogue.lookup(text)
    if saved:
        return conversation.turn(text, memory, lookup=lambda question: saved)
    for handler in (_geography, _measurement):
        reply = handler(text, key, memory)
        if reply is not None:
            return reply
    for pattern in _DICTIONARY:
        match = re.fullmatch(pattern, key)
        if not match:
            continue
        word = match[1].strip()
        reply = conversation.turn(f"What does {word} mean?", memory)
        gloss = _GLOSSES.get(word)
        if gloss:
            prefix = f'Один русский перевод слова «{word}» — «{gloss}».'
            if not reply["understood"]:
                return conversation._reply(conversation._memory(memory), prefix, source="knowledge")
        elif reply["understood"] and reply["source"] == "knowledge":
            prefix = "В словаре есть объяснение по-английски."
        else:
            return _clarify(memory, text, f'У меня пока нет значения для «{word}». Проверь написание или приведи предложение с этим словом.')
        return _bilingual(reply, prefix)
    if action:
        return _about_tutor(text, action, memory)
    # Preserve existing Russian grammar lookups or personal-dialogue answers.
    # The coach calls this fallback only after its own prompts and goals.
    if text.rstrip().endswith("?") or re.match(r"^(?:как|кто|что|сколько|почему|где|когда|чем|како[йея])\b", key):
        reply = conversation.turn(text, memory)
        if reply["understood"]:
            return _bilingual(reply, reply.get("hint") or "По-английски можно ответить так.")
        return _missing_context(text, key, memory)
    return None
