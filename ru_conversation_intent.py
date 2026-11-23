"""Ground questions, offers and invitations in what the virtual tutor can do."""

import re


# The microphone often supplies only a final period, including for yes/no questions.
_ADDRESS = re.compile(r"^(?:(?:сэм|ну|а|кстати|скажи(?:те)?|слушай(?:те)?) )*")
_OFFER = re.compile(r"(?:(?:ты|вы) )?(?P<wish>хочешь|хотите)(?: ли)?(?: (?:ты|вы))? "
                    r"(?:(?P<subjunctive>чтобы|чтоб) )?я (?P<clause>.+)")
_ACTIONS = (
    (r"куплю|купил[а]?", "physical", "покупать"),
    (r"принесу|принес(?:ла)?", "physical", "приносить"),
    (r"закажу|заказал[а]?", "physical", "заказывать"),
    (r"приготовлю|приготовил[а]?", "physical", "готовить"),
    (r"помогу|помог(?:ла)?", "help", ""),
    (r"расскажу|рассказал[а]?", "speech", "расскажи"),
    (r"объясню|объяснил[а]?", "speech", "объясни"),
    (r"прочитаю|прочитал[а]?", "speech", "прочитай"),
    (r"переведу|перевел[а]?", "speech", "переведи"),
)
_OFFER_ACTION = re.compile(r"(?:(?:тебе|вам) )?(\w+)(?: (.*))?")
_TO_LISTENER = re.compile(r"\b(?:для (?:тебя|вас)|тебе|вам)\b")
_FIRST_PERSON = re.compile(r"[а-яё]{2,}(?:у|ю)(?:сь)?")
_SUBJUNCTIVE = re.compile(r"[а-яё]{2,}л(?:а)?(?:ся|сь)?")
_TIME = (r"(?:сегодня|завтра|послезавтра|утром|вечером|дн[её]м|позже|"
         r"в (?:понедельник|среду|пятницу|субботу|воскресенье)|во вторник|в четверг)")
_VISIT = re.compile(
    rf"(?:(ты|вы) )?(?:({_TIME}) )?"
    r"(будешь|будете|прид[её]шь|прид[её]те|приедешь|приедете|пойд[её]шь|пойд[её]те)"
    r"(?: ли)?(?: (ты|вы))?(?: (.+))?"
)
_EVENT = re.compile(
    r"\b(?:собрани|встреч|вечеринк|свадьб|выставк|концерт|конференци|семинар|совещани|"
    r"лекци|репетици|спектакл|праздник|дне рождения|день рождения|фестивал|урок|"
    r"заняти|тренировк|школ|университет|офис|театр|библиотек|парк|кафе|дома|домой)\w*\b"
)
_FIGURATIVE = re.compile(r"\b(?:в себя|в (?:чат\w*|сет\w*|порядке|курсе|восторге)|на (?:связи|помощь|стороне)|"
                         r"к (?:выводу|мысли|решению|власти|согласию)|онлайн|виртуальн\w*)\b")
_COMPLEX = re.compile(r"\b(?:если|потому|когда|хотя|чтобы|вместо)\b|\b[а-я]{3,}(?:ться|ть)\b")
_LOCATIVE = re.compile(r"(?:на|в|во|к|ко|у|за) .+|дома|домой|сюда|туда")


def _capitalize(text):
    return text[:1].upper() + text[1:]


def _offer(match):
    polite = match["wish"] == "хотите"
    clause = match["clause"]
    action = _OFFER_ACTION.fullmatch(clause)
    if not action:
        return None
    verb, complement = action[1].replace("ё", "е"), action[2] or ""
    if re.search(r"\b(?:ему\b|ей\b|им\b|для (?!тебя\b|вас\b))", complement):
        return None
    detail = " ".join(_TO_LISTENER.sub("", complement).split())
    if re.search(r"\b(?:если|чтобы|потому|но)\b", detail):
        return None
    for forms, kind, base in _ACTIONS:
        if not re.fullmatch(forms, verb):
            continue
        if kind == "speech":
            imperative = base + ("те" if polite else "")
            if re.search(r"\b(?:я|мой|моя|мое|моё|мою|мои|мы|как|почему)\b", detail):
                return ("Да, с удовольствием послушаю. С чего начнём?",
                        "Мне интересно! Можно начать с самого главного.")
            invitation = (imperative + " " + detail).strip()
            return ("Да, с удовольствием. " + _capitalize(invitation) + ".",
                    "Мне интересно! " + _capitalize(invitation) + ".")
        if kind == "help":
            if detail.startswith(("с ", "со ")):
                subject = _capitalize(detail)
                return (f"Спасибо! {subject} можем разобраться здесь вместе. С чего начнём?",
                        f"{subject} я могу помочь в чате. Какой вопрос разберём первым?")
            return ("Спасибо за предложение! Я работаю здесь, в чате. А чем я могу помочь?",
                    "Спасибо! Если есть задача для нас обоих, можем обсудить её здесь.")
        # A deictic object needs clarification. Named objects stay in their original case.
        named = detail and detail not in {"это", "его", "ее", "их", "что-нибудь", "что-то"}
        if not named and base == "покупать":
            return ("Спасибо за предложение! Мне как виртуальному собеседнику покупки не нужны. А что это за вещь?",
                    "Спасибо! Для меня покупать ничего не нужно. О какой покупке идёт речь?")
        task = (base + " " + detail).strip()
        next_turn = {
            "покупать": "Можем разыграть разговор с продавцом. Как начнём?",
            "заказывать": "Можем потренироваться делать заказ. Что скажем сначала?",
            "готовить": "А что для этого понадобится?",
            "приносить": "Можем обсудить это здесь. Что мне стоит об этом знать?",
        }[base]
        return (f"Спасибо за предложение! {_capitalize(task)} для меня не нужно. {next_turn}",
                f"Спасибо! Я виртуальный собеседник, для меня не нужно {task}. {next_turn}")
    # An unknown predicate can still express an offer. Require an explicit
    # beneficiary for indicative clauses, or the past-tense subjunctive frame.
    addressed = (_SUBJUNCTIVE.fullmatch(verb) if match["subjunctive"] else
                 _FIRST_PERSON.fullmatch(verb) and _TO_LISTENER.search(clause))
    if addressed and verb not in {"сразу", "внизу", "наверху", "поэтому", "почему"}:
        phrase = f"чтобы я {clause}" if match["subjunctive"] else f"я {clause}"
        return (f"Спасибо за предложение! Что имеется в виду под «{phrase}»? Можем обсудить это в чате.",
                f"Давай{'те' if polite else ''} уточним подробности предложения «{phrase}». "
                "Чем я могу помочь в чате?")
    return None


def _attendance(match):
    _, before, verb, _, after = match.groups()
    after = after or ""
    when = re.match(rf"^({_TIME})(?: |$)", after)
    time = " ".join(x for x in (before, when[1] if when else "") if x)
    place = after[when.end():] if when else after
    stationary = verb in {"будешь", "будете"}
    if place.startswith("присутствовать "):
        place = place.removeprefix("присутствовать ")
    if _FIGURATIVE.search(place) or _COMPLEX.search(place):
        return None
    if stationary and not _EVENT.search(place):
        return None
    if place and not _LOCATIVE.fullmatch(place):
        return None
    if not place and not time:
        return None
    informal = verb.endswith("шь")
    place = re.sub(r"\bк нам\b", "к вам", place)
    place = re.sub(r"\bко мне\b", "к тебе" if informal else "к вам", place)
    place = re.sub(r"\bу нас\b", "у вас", place)
    place = re.sub(r"\bу меня\b", "у тебя" if informal else "у вас", place)
    place = re.sub(r"\bмоей\b", "твоей" if informal else "вашей", place)
    detail = _capitalize(" ".join(x for x in (time, place) if x))
    line = f"{detail} меня не будет." if stationary else f"{detail} я прийти не смогу."
    return (line + " Я могу помочь здесь, в чате. Что подготовим заранее?",
            line + " Можем подготовиться вместе здесь. Какие планы?")


_PAST_ACTIVITY = re.compile(
    r"(?:(?:по|съ|при|у)?езди|(?:при|у|по|вы)?лета|путешествова|ката|плава|ныря|танцева|"
    r"гуля|ночева|завтрака|обеда|ужина|гости|быва)л(?:а|и)?(?:ся|сь)?"
)
_PERSONAL = re.compile(
    r"(?:(?:где|куда|когда|часто ли|давно ли) )?(?P<who>ты|вы) "
    r"(?:(?:когда[ -]нибудь|хоть раз|раньше|уже|вчера|сегодня|часто|сам[аи]?|тоже|не) )*"
    r"(?P<verb>[а-яё]+)(?P<detail>(?: .+)?)"
)


def _personal_experience(plain, original):
    # Separate experiences outside the chat from virtual tasks such as reading a message.
    match = _PERSONAL.fullmatch(plain)
    if not match or not (original.rstrip().endswith("?") or plain.startswith(("где ", "куда ", "когда "))
                         or " ли " in plain or "нибудь " in plain):
        return None
    verb, detail = match["verb"], match["detail"].strip()
    if not _PAST_ACTIVITY.fullmatch(verb) or _COMPLEX.search(detail):
        return None
    if re.search(r"\b(?:я|мне|меня|мой|моя|мы|нам|наш|нашем|твой|ваш|ты|вы)\b", detail):
        detail = ""
    elif detail:
        suffix = original.rstrip(" .?!…")[-len(detail):]
        if suffix.casefold() == detail:
            detail = suffix
    # Use the same verb and inflect its past form for Sam. This also preserves
    # the preposition and case of novel places and activities.
    base = re.sub(r"(л)(?:а|и)?(?:ся|сь)$", r"\1ся", verb)
    base = re.sub(r"л(?:а|и)$", "л", base)
    activity = " ".join((base, detail)).strip()
    return (f"Я не {activity}. Я виртуальный собеседник и могу говорить об этом только по чужим рассказам.",
            "У меня нет такого личного опыта. Можем обсудить это по-русски или по-английски.")


def answer(text, previous=""):
    """Return a grounded reply, or None when this turn belongs to another intent."""
    if not isinstance(text, str) or not 2 <= len(text) <= 250:
        return None
    plain = text.casefold().strip().rstrip("!?.…")
    if re.search(r"[.!?;:«»\"“”]", plain):
        return None
    plain = _ADDRESS.sub("", " ".join(plain.replace(",", " ").split()))
    offer = _OFFER.fullmatch(plain)
    visit = _VISIT.fullmatch(plain) if not offer else None
    replies = _offer(offer) if offer else _attendance(visit) if visit else None
    if not replies:
        replies = _personal_experience(plain, text)
    if replies:
        return replies[1] if replies[0] == previous else replies[0]
    return None
