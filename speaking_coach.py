"""Run a local IELTS-style speaking interview about the learner's own experience."""
import re

from question_language import question_body


# Each topic moves from a personal answer to an example and a wider comparison.
TOPICS = {
    "free time": (
        "What do you like doing when you have some free time?",
        "What makes you choose that activity?",
        "Talk me through one time you did that. What happened?",
        "How have the ways people spend their free time changed since you were a child?",
        "Think about yesterday after school or work. What did you do?",
        ("I like music.", "I like reading.", "I play football with my friends."),
    ),
    "home": (
        "What's one thing you notice about the place where you live?",
        "Why does that stand out to you?",
        "Can you describe a moment when you noticed that in your neighbourhood?",
        "How might living there feel different for a visitor?",
        "Picture the street outside your home. What can you see or hear?",
        ("I live in London.", "My street is quiet.", "There is a park near my home."),
    ),
    "learning": (
        "What is something you learned to do outside school?",
        "What made you want to learn it?",
        "Think back to when you were learning. What happened on one particular day?",
        "How does learning with another person compare with learning on your own?",
        "Think of something you can do now that used to be difficult. What is it?",
        ("I learned to cook.", "My dad taught me to swim.", "I play the guitar."),
    ),
    "people": (
        "Tell me about someone you enjoy spending time with. Who comes to mind?",
        "What makes time with that person special for you?",
        "Could you describe something that happened the last time you met?",
        "How does spending time together in person compare with talking online?",
        "Think of someone you saw recently. What did you do together?",
        ("My sister.", "I often see my best friend.", "We play chess together."),
    ),
    "travel": (
        "Tell me about a trip you remember. Where did you go?",
        "What stood out to you about that trip?",
        "Take me to one moment on that trip. What could you see or hear?",
        "How does visiting a place for the first time compare with going back?",
        "Think of a place you visited nearby. How did you get there?",
        ("I went to the mountains.", "I visited my family.", "We took the train."),
    ),
    "sport": (
        "Which sport do you play or watch?",
        "What draws you to that sport?",
        "Think of one game or practice session. What happened?",
        "How does watching a sport compare with taking part?",
        "Think of a game you have seen. Who was playing?",
        ("I like football.", "I play basketball.", "We play with my friends."),
    ),
}

MOVES = ("opening", "reason", "example", "compare")
DETAIL_KINDS = ("quote", "like", "dislike")
RU_TOPICS = {
    "free time": (
        "Что ты любишь делать в свободное время?",
        "Почему ты выбираешь именно это занятие?",
        "Вспомни один такой случай. Что тогда произошло?",
        "Чем досуг людей сегодня отличается от того, как они отдыхали в твоём детстве?",
        "Вспомни вчерашний вечер. Что ты делал после учёбы или работы?",
        ("Мне нравится читать.", "Я играю в футбол с друзьями."),
    ),
    "home": (
        "Чем тебе запоминается место, где ты живёшь?",
        "Почему ты обращаешь на это внимание?",
        "В какой момент ты особенно заметил это в своём районе?",
        "Что заметит гость в твоём городе такого, к чему местные уже привыкли?",
        "Представь улицу у дома. Что там видно или слышно?",
        ("Я живу в Алматы.", "У нас есть парк."),
    ),
    "learning": (
        "Чему ты научился вне школы?",
        "Откуда появился интерес к этому?",
        "Вспомни конкретный день, когда ты этому учился. Что тогда случилось?",
        "Чем отличается учёба с другим человеком от самостоятельных занятий?",
        "Что раньше давалось тебе с трудом, а теперь уже получается?",
        ("Я учусь готовить.", "Мне нравится читать."),
    ),
    "people": (
        "С кем тебе нравится проводить время?",
        "Что делает ваши встречи особенными?",
        "Вспомни вашу последнюю встречу. Что вы делали вместе?",
        "Чем для тебя отличается встреча вживую от общения в интернете?",
        "Вспомни одного человека, с которым ты недавно виделся. Чем вы занимались?",
        ("Вчера я гулял с сестрой.", "Я играю в футбол с друзьями."),
    ),
    "travel": (
        "Какая поездка тебе запомнилась? Куда ты ездил?",
        "Что особенно запомнилось в этой поездке?",
        "Вспомни один момент из поездки. Что можно было увидеть или услышать?",
        "Чем первая поездка куда-то отличается от возвращения в знакомое место?",
        "Вспомни место поблизости, куда ты ездил. Как ты туда добрался?",
        ("Я живу в Алматы.", "Вчера я гулял с сестрой."),
    ),
    "sport": (
        "Каким спортом ты занимаешься или за каким любишь смотреть?",
        "Чем тебя увлекает этот спорт?",
        "Вспомни конкретный матч или тренировку. Что тогда произошло?",
        "Чем отличаются игра на поле и наблюдение с трибуны?",
        "Вспомни один матч. Кто в нём играл?",
        ("Я играю в футбол с друзьями.",),
    ),
}
KK_TOPICS = {
    "free time": (
        "Бос уақытыңда не істегенді ұнатасың?",
        "Неге дәл осы істі таңдайсың?",
        "Сол сәттердің бірін еске түсірші. Не болды?",
        "Қазіргі адамдардың демалысы балалық шағыңдағыдан несімен ерекшеленеді?",
        "Кеше кешке оқу немесе жұмыстан кейін не істедің?",
        ("Маған кітап оқыған ұнайды.", "Достарыммен футбол ойнаймын."),
    ),
    "home": (
        "Тұратын жерің саған несімен ерекше?",
        "Неге дәл соған назар аударасың?",
        "Ауданыңда соны ерекше байқаған кезің есіңде ме?",
        "Қалаңа келген қонақ жергілікті тұрғындар үйреніп кеткен нені бірден байқар еді?",
        "Үйіңнің жанындағы көшені сипаттап берші. Не көрінеді, не естіледі?",
        ("Мен Алматыда тұрамын.", "Бізде саябақ бар."),
    ),
    "learning": (
        "Мектептен тыс қандай нәрсені үйрендің?",
        "Бұған қызығушылығың қалай басталды?",
        "Соны үйренген нақты бір күнді еске түсірші. Не болды?",
        "Басқа адаммен бірге оқу мен өз бетіңше үйренудің айырмашылығы қандай?",
        "Бұрын қиын көрінген, бірақ қазір қолыңнан келетін не бар?",
        ("Тамақ пісіруді үйреніп жүрмін.", "Маған кітап оқыған ұнайды."),
    ),
    "people": (
        "Кіммен уақыт өткізгенді ұнатасың?",
        "Кездесулеріңді не ерекше етеді?",
        "Соңғы кездесулеріңді еске түсірші. Бірге не істедіңдер?",
        "Жүзбе-жүз кездесу мен интернетте сөйлесудің айырмашылығы қандай?",
        "Жақында көрген бір танысыңды еске алшы. Немен айналыстыңдар?",
        ("Кеше әпкеммен серуендедім.", "Достарыммен футбол ойнаймын."),
    ),
    "travel": (
        "Қай сапар есіңде ерекше қалды? Қайда бардың?",
        "Осы сапардан не қатты әсер етті?",
        "Сапардағы бір сәтті еске түсірші. Не көрдің, не естідің?",
        "Алғаш рет барған жер мен таныс жерге оралудың айырмашылығы қандай?",
        "Жақын маңдағы барған бір жеріңді еске алшы. Онда қалай жеттің?",
        ("Мен Алматыда тұрамын.", "Кеше әпкеммен серуендедім."),
    ),
    "sport": (
        "Қай спорт түрімен айналысасың немесе қайсысын көргенді ұнатасың?",
        "Осы спорт сені несімен қызықтырады?",
        "Нақты бір ойынды немесе жаттығуды еске түсірші. Не болды?",
        "Алаңда ойнау мен трибунадан тамашалаудың айырмашылығы қандай?",
        "Бір матчты еске түсірші. Онда кім ойнады?",
        ("Достарыммен футбол ойнаймын.",),
    ),
}
_LANGUAGE = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*|[0-9]+", re.UNICODE)
_REPEAT = re.compile(
    r"(?:(?:can|could|would) you (?:please )?)?(?:repeat(?: (?:that|it|the question))?|"
    r"say (?:that|it) again|ask (?:me )?(?:that|the question) again)(?: please)?"
)
_NEXT = re.compile(
    r"(?:next (?:question|topic)(?: please)?|(?:can we )?skip(?: (?:this|that|it|this topic|this one|this question))?|"
    r"(?:can we |let's )?(?:change|switch) (?:the |this )?(?:topic|subject)s?|"
    r"(?:can we |let's )(?:talk about|discuss) something else|"
    r"(?:i(?:'d| would) rather not|i (?:don't|do not) want to) (?:talk(?: about (?:that|this|it))?|answer(?: that)?|say))"
)
_RU_SKIP = re.compile(
    r"(?:(?:я )?(?:не хочу|пока не готова?|не готова?) (?:об этом говорить|говорить (?:об этом|про это)|отвечать(?: на это)?|это обсуждать)|"
    r"(?:я )?не хочу|пропустим(?: (?:этот вопрос|эту тему))?|(?:давай(?:те)? )?(?:возьмём |возьмем |попробуем )?другую тему|"
    r"(?:давай(?:те)? )?(?:сменим|поменяем) тему|(?:давай(?:те)? )?поговорим о другом)"
)
_RESUME = re.compile(r"(?:(?:can we|let's) )?(?:resume|continue|go back to)(?: (?:the|our|my))? (?:interview|practice|speaking test)")
_QUESTION = re.compile(
    r"^(?:what|why|where|when|how|who|whose|which|can|could|would|will|should|do|does|did|"
    r"is|are|am|was|were|has|have|may i|tell me|explain|define|calculate|translate|"
    r"what about|and you|как|зачем|почему|что|кто|сколько|где|куда|откуда|когда|кому|чем|"
    r"какой|какая|какое|какие|какую|какого|каким|какова?|на каком|можешь|подскажи|объясни|переведи)\b"
)
_EMBEDDED_QUESTION = re.compile(
    r"(?:[.!;]\s*|,?\s+and\s+)(?:what|why|how|who|where|which|could you|can you)\b", re.I
)
_HESITATION = re.compile(
    r"(?:i (?:don't|do not) know(?: what to say)?|(?:i(?:'m| am) )?not sure|"
    r"i (?:can't|cannot) think of anything|no idea|nothing comes to mind|"
    r"yes|no|yeah|okay|ok|maybe|um+|uh+|hm+|help(?: me)?)"
)


def _short_detail(value):
    if not isinstance(value, str):
        return ""
    words = _LANGUAGE.findall(value[:120].replace("’", "'"))
    # A long clause would just replay the learner's turn, often mid-sentence.
    if not 1 <= len(words) <= 10 or len(" ".join(words)) > 72:
        return ""
    return " ".join(words)


def _enum(state, name, choices):
    value = state.get(name)
    return value if isinstance(value, str) and value in choices else next(iter(choices))


def _state(value=None):
    value = value if isinstance(value, dict) else {}
    return {
        "topic": _enum(value, "topic", TOPICS),
        "move": _enum(value, "move", MOVES),
        "kind": _enum(value, "kind", DETAIL_KINDS),
        "detail": _short_detail(value.get("detail")),
        "goal_type": _enum(value, "goal_type", ("", "wealth", "savings", "career", "language", "skill")),
        "goal": _short_detail(value.get("goal")),
        "goal_move": _enum(value, "goal_move", ("choice", "plan", "story")),
        "wording": _enum(value, "wording", ("say", "try")),
    }


def validate_state(value):
    """True only for a bounded state in the canonical wire format."""
    if not isinstance(value, dict) or len(value) != 8 or _state(value) != value:
        return False
    return bool(value["goal"]) == bool(value["goal_type"]) and (
        bool(value["goal"]) or value["goal_move"] == "choice")


def _pick(language, english, russian, kazakh=None):
    if language not in ("en", "ru", "kk"):
        raise ValueError("Выбери русский или английский язык.")
    if language == "kk":
        return kazakh if kazakh is not None else russian
    return russian if language == "ru" else english


def _ask(state, language):
    topic = _pick(language, TOPICS, RU_TOPICS, KK_TOPICS)[state["topic"]]
    move, kind, detail = state["move"], state["kind"], state["detail"]
    if language == "en" and re.search("[а-яёәғқңөұүһі]", detail, re.I):
        detail = ""
    if move == "opening":
        return topic[0]
    if move == "compare":
        return topic[3]
    if language == "kk":
        if move == "reason" and detail and kind == "like":
            return f'«{detail}» туралы толығырақ айтып берші. Саған бұл несімен ұнайды?'
        if move == "reason" and detail and kind == "dislike":
            return f'Жауабыңда «{detail}» дедің. Нақты несі ұнамайды?'
        return (f'Сен «{detail}» дедің. ' if detail else "") + topic[MOVES.index(move)]
    if language == "ru":
        if move == "reason" and detail and kind == "like":
            return f'Давай подробнее про «{detail}». Что тебе в этом особенно нравится?'
        if move == "reason" and detail and kind == "dislike":
            return f'В твоём ответе прозвучало «{detail}». Что именно тебя отталкивает?'
        return (f'Ты говоришь «{detail}». ' if detail else "") + topic[MOVES.index(move)]
    if detail and kind in ("like", "dislike"):
        detail = re.sub(r"\b(?:myself|my|our|us|me)\b", lambda m: {
            "myself": "yourself", "my": "your", "our": "your", "us": "you", "me": "you",
        }[m[0].lower()], detail, flags=re.I)
    if move == "reason" and detail and kind in ("like", "dislike"):
        if detail.lower().startswith("to "):
            return f'You mentioned wanting {detail}. What appeals to you about it?' if kind == "like" else (
                f'You mentioned "{detail}". What puts you off doing that?')
        if kind == "like":
            return f"What do you enjoy most about {detail}?"
        return f"What do you find difficult or unpleasant about {detail}?"
    prefix = ""
    if detail:
        prefix = (f'You said, "{detail}." ' if kind == "quote" else f'You mentioned {detail}. ')
    return prefix + topic[MOVES.index(move)]


def start_session(*, language="en"):
    """Begin with a spoken question; the returned state can round-trip through JSON."""
    state = _state()
    greeting = _pick(language, "Hi, I'm Sam. Let's practise for IELTS. ",
                     "Привет! Я Сэм. Давай потренируем устную часть IELTS. ",
                     "Сәлем! Мен Сэммін. IELTS ауызша бөлімін бірге жаттықтырайық. ")
    return greeting + _ask(state, language), state


def _new_topic(state):
    topics = tuple(TOPICS)
    topic = topics[(topics.index(state["topic"]) + 1) % len(topics)]
    return _state({"topic": topic})


_CONNECTED_SPEECH = {
    r"\bgonna\b": "going to",
    r"\bwanna\b": "want to",
    r"\bgotta\b": "got to",
    r"\bkinda\b": "kind of",
    r"\bsorta\b": "sort of",
    r"\bdunno\b": "don't know",
    r"\bcould've\b": "could have",
    r"\bshould've\b": "should have",
    r"\bwould've\b": "would have",
}


def normalize_connected_speech(text):
    for pattern, replacement in _CONNECTED_SPEECH.items():
        text = re.sub(pattern, replacement, text, flags=re.I)
    return text


def _detail(answer):
    # Select one self-contained clause. Do not turn the learner's statement into
    # a fact about the world or invent an activity for an unfamiliar answer.
    cleaned = re.sub(r"^(?:(?:yeah|yes|well|oh|uh|um|so|actually)\s*[,; ]\s*)+", "", answer, flags=re.I).strip()
    target = normalize_connected_speech(cleaned or answer)

    # When candidate contrasts past and present ("I used to ... but now I prefer ..."),
    # prioritize the current/active preference:
    contrast_parts = re.split(
        r"\b(?:but|however|nowadays|now|currently|these days|rather than|instead of|но|сейчас|теперь|вместо этого)\b",
        target,
        flags=re.I,
    )
    ordered_segments = [contrast_parts[-1]] + contrast_parts[:-1] if len(contrast_parts) > 1 else [target]

    clauses = []
    for seg in ordered_segments:
        clauses.extend(
            [c.strip() for c in re.split(r"[.,;!?]|\s+(?:because|which|потому что|так как)\s+", seg, flags=re.I) if c.strip()]
        )

    for c in clauses:
        preference = re.search(
            r"\bI\s+(?:(?:really|especially|also)\s+)?(like|love|enjoy|prefer|dislike|hate|don't like|want to|am into|'m into|am fond of|'m fond of|am keen on|'m keen on)\s+(.+)",
            c,
            re.I,
        )
        if preference:
            pref_verb = preference[1].lower()
            obj = preference[2].strip()
            if "prefer" in pref_verb:
                obj = re.split(r"\s+(?:to|over|rather than)\s+", obj, maxsplit=1, flags=re.I)[0].strip()
            phrase = _short_detail(obj)
            if phrase and phrase.lower() not in {"it", "that", "this", "them", "doing it"}:
                kind = "dislike" if pref_verb in ("dislike", "hate", "don't like") else "like"
                return kind, phrase
        russian = re.search(
            r"(?:мне\s+(?:не\s+)?нравится|(?:я\s+)?(?:не\s+)?люблю|(?:я\s+)?предпочитаю|(?:я\s+)?обожаю|(?:я\s+)?терпеть\s+не\s+могу)\s+(.+)",
            c,
            re.I,
        )
        if russian:
            kind = "dislike" if ("не " in russian[0] or "терпеть" in russian[0]) else "like"
            obj = russian[1].strip()
            if "предпочитаю" in russian[0]:
                obj = re.split(r"\s+(?:а не|вместо)\s+", obj, maxsplit=1, flags=re.I)[0].strip()
            return kind, _short_detail(obj)

    import english_detail_acoustic as detail_mod
    chosen = clauses[0] if clauses else target
    for c in clauses:
        if any(detail_mod.kind(w) for w in c.split()):
            chosen = c
            break
    return "quote", _short_detail(chosen)


def _opening_topic(answer, previous):
    answer = re.split(r"[.,;!?]|\s+(?:because|потому что|так как)\s+", answer, maxsplit=1, flags=re.I)[0]
    if re.search(r"\b(?:i (?:live|grew up) in|my (?:hometown|neighbourhood|neighborhood|street)|"
                 r"я живу в|мой (?:район|город)|моя улица)\b", answer, re.I):
        return "home"
    if re.search(r"\b(?:i (?:learned|learnt) to|taught me (?:to|how)|я (?:учусь|научил(?:ся|ась))|"
                 r"научил[аи]? меня)\b", answer, re.I):
        return "learning"
    if re.search(r"\b(?:visited|travelled|traveled|went on (?:a |my )?trip|took (?:a|the) train|trip to|"
                 r"побывал[аи]?|съездил[аи]?|ездил[аи]? в|поез(?:дка|дке|дки)|путешеств\w*)\b", answer, re.I):
        return "travel"
    if re.search(r"\b(?:football|volleyball|basketball|hockey|tennis|soccer|cricket|rugby|"
                 r"футбол\w*|волейбол\w*|баскетбол\w*|хокке\w*|теннис\w*)\b", answer, re.I):
        return "sport"
    if re.match(r"(?:i (?:really )?(?:like|love|enjoy)|мне нравится|я люблю)\b", answer, re.I):
        if re.search(r"\b(?:my (?:city|hometown|house|street)|свой (?:город|дом)|свою улицу)\b", answer, re.I):
            return "home"
        if re.search(r"\b(?:spending time with|my (?:sister|friend|brother)|проводить время с)\b", answer, re.I):
            return "people"
        return "free time"
    return previous


_ROLE_NAMES = {
    "поваром": "chef", "врачом": "doctor", "музыкантом": "musician", "учителем": "teacher",
    "программистом": "programmer", "дизайнером": "designer", "инженером": "engineer",
    "пилотом": "pilot", "художником": "artist",
}
_GOAL_LEADING = re.compile(
    r"^(?:(?:слушай(?:те)?|скажи(?:те)?|подскажи(?:те)?|напомни|кстати|сэм|пожалуйста|ну|вот|тогда|так|а|и|"
    r"hey|listen|well|ok(?:ay)?|so|please|tell me|sam)\b[ ,]+)*"
)

# Spoken yes/no questions commonly arrive with a period. Extract the action
# addressed to the teacher while keeping first-person interview answers intact.
_TUTOR_REQUEST = re.compile(
    r"^(?:(?:ты|вы)\s+)?(?:можешь|можете|умеешь|умеете|(?:не )?мог(?:ли)? бы)\b(?:\s+ли)?"
    r"(?:\s+(?:ты|вы))?(?:\s+(?:пожалуйста|мне))?\s*[, ]*"
    r"(?P<ability>.*)$|^(?:(?:вы|ты)\s+)?"
    r"(?P<verb>понима(?:ешь|ете)|понял(?:и)?|говори(?:шь|те)|чита(?:ешь|ете)|"
    r"зна(?:ешь|ете)|переводи(?:шь|те))\b(?:\s+ли)?(?:\s+(?:ты|вы))?\s*[, ]*(?P<object>.*)$"
)


def russian_tutor_action(text):
    body = _GOAL_LEADING.sub("", text.casefold().replace("ё", "е").strip(" .!?,"))
    if not (match := _TUTOR_REQUEST.fullmatch(body)):
        addressed = re.fullmatch(r"(?:ты|вы) ([а-я]+(?:шь|ете|ите))(?: (.*))?", body)
        return (addressed[1], addressed[2] or "") if addressed else None
    if match["ability"] is not None:
        action = match["ability"].split(maxsplit=1)
        return (action[0].rstrip(","), action[1] if len(action) > 1 else "") if action else ("", "")
    if match["verb"] in {"знаешь", "знаете"} and re.match(r"(?:я|мы|мне|нам)\b", match["object"]):
        return None
    return match["verb"], match["object"]


def _goal_from_message(key):
    body = _GOAL_LEADING.sub("", key)
    en = re.match(r"^(?:how (?:can|could|do|should) (?:i|we)|how to|i (?:want|would like) to|i'd like to|"
                  r"what can i do to|what would it take to|what(?:'s| is) a (?:good|simple) way to|"
                  r"(?:can|could) you help me(?: to)?|(?:have you got )?any tips on how to)\s+(.+)$", body)
    ru = re.match(r"^(?:(?:можешь (?:сказать|подсказать)[ ,]+)?как(?: (?:же|бы|мне|нам|можно))*|"
                  r"(?:я )?(?:хочу|мечтаю)|что (?:мне )?(?:(?:надо|нужно) )?с?делать[ ,]+чтобы)\s+(.+)$", body)
    if not en and not ru:
        return None
    action = (en or ru)[1].strip(" ,")
    if re.fullmatch(r"(?:get|become) (?:rich|wealthy|a millionaire)|build wealth|earn more money|"
                    r"(?:стать|сделаться) (?:очень )?(?:богат\w*(?: человеком)?|миллионер\w*)|разбогатеть|зарабатывать больше(?: денег)?", action):
        return "wealth", "wealth"
    if re.fullmatch(r"(?:start |learn to )?sav(?:e|ing) money|(?:научиться |начать )?(?:копить|откладывать) деньги", action):
        return "savings", "saving money"
    if re.fullmatch(r"(?:(?:improve|learn|practi[cs]e) (?:my )?(?:spoken )?english(?: speaking)?|"
                    r"(?:get|become) better at (?:speaking )?english|"
                    r"(?:prepare (?:myself )?for|pass) (?:the )?ielts(?: speaking(?: test)?)?|"
                    r"(?:подготовиться к|сдать) (?:экзамену? )?(?:ielts|айлтс|айелтс)|"
                    r"(?:выучить|учить|подтянуть|улучшить|практиковать) (?:свой )?(?:разговорный )?английский(?: язык)?|"
                    r"(?:научиться )?(?:раз)?гов(?:орить|аривать) по[- ]английски)", action):
        return "language", "English"
    career = re.fullmatch(r"(?:become (?:an? |the )?|стать )(.+)", action)
    skill = re.fullmatch(r"(?:learn (?:how to )?|improve |get better at |научиться |улучшить )(.+)", action)
    if career or skill:
        label = _short_detail((career or skill)[1])
        if label:
            return ("career" if career else "skill"), _ROLE_NAMES.get(label, label)
    return None


def _goal_lines(state, language):
    kind, goal = state["goal_type"], state["goal"]
    if kind == "wealth":
        return _pick(language, (
            "If only an IELTS certificate came with a treasure chest! Think of a useful skill that people pay for.",
            "Today, look at one job that interests you. Write down one skill it asks for and one way you could practise it for free.",
            "Which skill would you start with?",
        ), (
            "Вот бы вместе с сертификатом IELTS выдавали сундук золота! Начни с умения, за которое люди готовы платить.",
            "Сегодня найди одну интересную тебе вакансию. Выпиши требуемый навык и придумай, где его можно попробовать бесплатно.",
            "Какой навык ты бы выбрал? Попробуй назвать его по-английски.",
        ))
    if kind == "savings":
        return _pick(language, (
            "Start by choosing one thing you'd like to save for. A specific goal is easier to describe in an interview.",
            "Write down what you spent yesterday and choose one purchase you'd make differently next time.",
            "What would you like to save for?",
        ), (
            "Для начала выбери одну вещь, на которую хочется накопить. О конкретной цели легче рассказать на экзамене.",
            "Запиши вчерашние траты и выбери одну покупку, к которой в следующий раз подойдёшь иначе.",
            "На что тебе хотелось бы накопить?",
        ))
    if kind == "language":
        return _pick(language, (
            "Pick one moment from your day and describe it out loud. Your kitchen can be the exam room.",
            "Say two sentences about yesterday. Say them again, adding why one moment mattered to you.",
            "What happened yesterday that you'd like to talk about?",
        ), (
            "Выбери один момент из своего дня и расскажи о нём вслух. Кухня вполне сойдёт за экзаменационный зал.",
            "Скажи по-английски две фразы о вчерашнем дне. Повтори их и добавь, почему этот момент тебе запомнился.",
            "О каком вчерашнем событии попробуешь рассказать?",
        ))
    if kind == "career" and goal in ("chef", "cook"):
        return _pick(language, (
            "Even a chef starts with one dish. Pick something simple and pay attention to what changes as it cooks.",
            "Choose a dish you already know and make it again. Write down one thing you changed and what happened.",
            "Which dish would you try first?",
        ), (
            "Даже шеф-повар начинает с одного блюда. Выбери простой рецепт и посмотри, что меняется при готовке.",
            "Приготовь знакомое блюдо ещё раз. Запиши одно изменение в рецепте и то, как оно повлияло на результат.",
            "Какое блюдо ты выберешь для первой попытки?",
        ))
    if language == "en" and re.search("[а-яё]", goal, re.I):
        label = "that goal"
    else:
        label = f'"{goal}"' if language == "en" else f'«{goal}»'
    if kind == "career":
        return _pick(language, (
            f"You have {label} in mind. Find out what someone in that job actually does on a typical day.",
            "Look at a description of the job and find a task you can practise as a beginner.",
            "Which part of the job would you like to try?",
        ), (
            f"Ты говоришь о профессии {label}. Узнай, как проходит один рабочий день такого специалиста.",
            "Посмотри описание этой работы и выбери одну задачу, которую можно попробовать как новичок.",
            "Какая часть этой работы привлекает тебя больше всего?",
        ))
    return _pick(language, (
        f"You mentioned {label}. Pick a small part of that skill that you could practise today.",
        "Try that one part for ten minutes. Write down what worked and what you'd change next time.",
        "Which part would you like to try?",
    ), (
        f"Твоя цель звучит как {label}. Выбери одну часть этого навыка, которую сможешь попробовать сегодня.",
        "Попробуй позаниматься десять минут. Запиши, что получилось и что ты изменишь в следующий раз.",
        "С какой части навыка ты хочешь начать?",
    ))


def _goal_prompt(state, language):
    if state["goal_move"] == "choice":
        return _goal_lines(state, language)[2]
    if state["goal_move"] == "plan":
        return _pick(language, "When could you give that a try?",
                     "Когда ты сможешь попробовать? Можно начать со слов «I could try it on…».")
    return _pick(language, "What would tell you that your first attempt went well?",
                 "Как ты поймёшь, что первая попытка удалась?")


_EXPRESSIONS = {
    "привет": "Hi", "здравствуйте": "Hello", "до свидания": "Goodbye", "спасибо": "Thank you",
    "доброе утро": "Good morning", "добрый день": "Good afternoon", "добрый вечер": "Good evening",
    "большое спасибо": "Thank you very much", "сколько это стоит": "How much does this cost?",
}
_WORDS = {
    "кофе": "coffee", "чай": "tea", "воду": "water", "яблоко": "an apple", "билет": "a ticket",
    "музыка": "music", "музыку": "music", "футбол": "football", "кино": "films", "книги": "books",
    "книгу": "a book", "книга": "a book", "хлеб": "bread", "вода": "water",
    "читать": "read", "плавать": "swim", "готовить": "cook", "путешествовать": "travel", "рисовать": "draw",
    "играть в шахматы": "play chess", "играть в футбол": "play football",
    "гулять": "go for a walk", "ходить пешком": "walk", "бегать": "run", "кататься на велосипеде": "cycle",
    "танцевать": "dance", "фотографировать": "take photographs", "слушать музыку": "listen to music",
}
_ACTIVITIES = {"read", "swim", "cook", "travel", "draw", "play chess", "play football", "go for a walk",
               "walk", "run", "cycle", "dance", "take photographs", "listen to music"}
_COMPLEMENTS = {"в парке": "in the park", "у моря": "by the sea", "по городу": "around the city",
                "с друзьями": "with friends", "с семьей": "with my family", "после работы": "after work"}


def _translation(phrase):
    body = _GOAL_LEADING.sub("", phrase)
    ask = re.fullmatch(r"(?:как (?:сказать|будет) (.+?) (?:по[- ]английски|на английском)|"
                       r"как (?:будет |сказать )?(?:по[- ]английски|на английском)(?: сказать)? (.+)|"
                       r"переведи (.+?) на английский|"
                       r"how (?:do|would|can|could) (?:you|i|we) (?:say|translate) (.+?) (?:in|into) english|"
                       r"(?:what(?:'s| is)|translate) (.+?) (?:in|into) english)", body)
    if not ask:
        return None
    original = next(part for part in ask.groups() if part).strip(' «»"„“”?.!').replace("ё", "е")
    if original in _EXPRESSIONS:
        return _EXPRESSIONS[original]
    if original in _WORDS:
        return _WORDS[original]
    pieces = re.fullmatch(r"(я (?:не )?хочу|мы (?:не )?хотим|я (?:не )?люблю|мы (?:не )?любим|"
                          r"мне (?:не )?нрав(?:ится|ятся)) (.+)", original)
    if not pieces:
        return None
    activity = pieces[2]
    complement = ""
    for ending, translated in _COMPLEMENTS.items():
        if activity.endswith(" " + ending):
            activity = activity.removesuffix(" " + ending)
            complement = " " + translated
            break
    obj = _WORDS.get(activity)
    if not obj or (complement and obj not in _ACTIVITIES):
        return None
    subject = "We" if pieces[1].startswith("мы") else "I"
    negative = " don't" if "не " in pieces[1].split(maxsplit=1)[-1] else ""
    verb = "want" if re.search(r"хочу|хотим", pieces[1]) else "like"
    return f"{subject}{negative} {verb} {'to ' if obj in _ACTIVITIES else ''}{obj}{complement}"


def translation_reply(translated, state, language):
    spoken = translated if translated.endswith("?") else translated + "."
    if state["wording"] == "say":
        reply = _pick(language, f'In English you can say, "{spoken}"',
                      f'По-английски можно сказать «{translated}».')
        state["wording"] = "try"
    else:
        reply = _pick(language, f'Try saying, "{spoken}"', f'Попробуй произнести «{translated}».')
        state["wording"] = "say"
    return reply


_WHEN_MAIN_CLAUSE = re.compile(
    r"^when (?!did\b|does\b|do\b|is\b|was\b|were\b|will\b|can\b|could\b|should\b|has\b|have\b|had\b)"
    r"[^.!?;]{2,140}?[, ]+(?:i|we|she|he|they|it) (?:[a-z']+\b)|"
    r"^когда [^.!?;]{2,140}?,\s*(?!ты (?:знаешь|помнишь)|вы (?:знаете|помните))"
    r"[^,.!?;]{0,60}\b[а-яё]{2,}л(?:а|и|о)?(?:ся|сь)?\b"
)
_WHEN_INVERSION = re.compile(r"\b(?:did|does|do|is|was|were|will|can|could|should|has|have|had) "
                             r"(?:i|we|she|he|they|it)\b")


def is_question(answer):
    # A question quoted inside an account belongs to the original speaker.
    # Leave any question to Sam after the closing quotation mark in the text.
    answer = re.sub(
        r"""(\b(?:asked|said|wondered|asking|saying|thought|спросил[аи]?|сказал[аи]?|подумал[аи]?)"""
        r"""(?:\s+(?:me|us|them|him|her|myself|меня|мне))?[, :]*)(?:“[^”]*”|"[^"]*"|"""
        r"""«[^»]*»|‘[^’]*’|'(?:[^']|'(?=\w))*')""",
        r"\1 their words", answer, flags=re.I,
    )
    body = _GOAL_LEADING.sub("", question_body(answer))
    # Interview answers often begin with a relative clause ("What I love is...",
    # "Where I grew up..."). A direct question can still follow that clause.
    statement = re.match(r"^(?:(?:when|where|what|how) (?:i|we|my|our|they|he|she)|"
                         r"what (?:matters|stands out|surprised me|makes .{1,35} unique) .*\bis|"
                         r"(?:когда|где|как) (?:я|мы|мне|мой)|что (?:до меня|мне нравится)|как по мне)\b", body)
    embedded = _EMBEDDED_QUESTION.search(answer)
    if embedded and "and" in embedded[0].lower():
        # In "I learned how it works and why it matters", both clauses are
        # objects of the same verb. An inverted clause can still address Sam.
        rest = answer[embedded.end():].lstrip()
        direct = re.match(r"(?:do|did|does|is|are|was|were|can|could|would|should|have|has)\s+(?:you|we|i)\b", rest, re.I)
        if not direct:
            embedded = None
    temporal_account = _WHEN_MAIN_CLAUSE.match(body) and not _WHEN_INVERSION.search(body)
    return ("?" in answer or bool(_QUESTION.match(body) and not (statement or temporal_account)) or
            bool(embedded) or russian_tutor_action(answer) is not None)


def continue_session(message, state, *, language="en", max_length=400, exam=False, follow_story=False):
    """Return (coach speech or None, state). A None turn belongs to the general tutor."""
    state = _state(state)
    topics = _pick(language, TOPICS, RU_TOPICS)
    if not isinstance(message, str) or len(message) > max_length:
        raise ValueError(f"Введи реплику длиной до {max_length} символов.")
    answer = " ".join(message.replace("’", "'").split())
    key = answer.lower().strip(" .,!?")
    if _RESUME.fullmatch(key) or key in ("продолжай", "давай дальше", "продолжим интервью", "вернёмся к интервью"):
        state.update(goal_type="", goal="", goal_move="choice")
        return _ask(state, language), state
    if _REPEAT.fullmatch(key) or key in ("повтори вопрос", "можешь повторить вопрос", "повтори", "ещё раз"):
        return (_goal_prompt(state, language) if state["goal"] else _ask(state, language)), state
    if _NEXT.fullmatch(key) or _RU_SKIP.fullmatch(key) or key in ("новая тема", "другая тема", "смени тему", "следующий вопрос"):
        state = _new_topic(state)
        return _ask(state, language), state
    translated = _translation(key)
    if translated:
        return translation_reply(translated, state, language), state
    goal = None if exam else _goal_from_message(key)
    if state["goal"] and re.match(r"(?:i (?:want|would like)|i'd like|я (?:хочу|мечтаю))\b", _GOAL_LEADING.sub("", key)):
        # A stated intention can answer "Which skill would you start with?"
        # while a fresh question can interrupt and switch to another goal.
        goal = None
    practical = re.fullmatch(
        r"(?:what (?:should|can|could) i do (?:first|now|today|next)|what(?: is|'s) (?:the |my )?(?:first|next) step|"
        r"how (?:do|can|should) i (?:start|get started)|where (?:do|should) i (?:start|begin)|what would you suggest (?:doing )?first|"
        r"с чего (?:мне )?начать|какой (?:будет )?(?:первый|следующий) шаг|что (?:мне |посоветуешь )?(?:сделать|делать) (?:сегодня|сначала|сейчас|дальше|в первую очередь))",
        _GOAL_LEADING.sub("", key),
    )
    if goal or (state["goal"] and practical):
        if goal and (state["goal_type"], state["goal"]) != goal:
            state.update(goal_type=goal[0], goal=goal[1], goal_move="choice")
            return _goal_lines(state, language)[0] + " " + _goal_prompt(state, language), state
        state["goal_move"] = "story" if state["goal_move"] == "plan" else "plan"
        return _goal_lines(state, language)[1] + " " + _goal_prompt(state, language), state
    if (not _LANGUAGE.search(answer) or _HESITATION.fullmatch(key) or
            key in ("не знаю", "не уверен", "не уверена", "угу", "да", "нет", "помоги", "не знаю что сказать")):
        if state["goal"]:
            return _goal_lines(state, language)[1] + " " + _goal_prompt(state, language), state
        scaffold = _pick(language, {
            "opening": TOPICS[state["topic"]][4],
            "reason": "Try finishing this sentence in your own words. It matters to me because...",
            "example": "Picture just one day. Where were you, and what happened first?",
            "compare": "Pick two people or two times in your life. What's one difference?",
        }, {
            "opening": topics[state["topic"]][4],
            "reason": "Попробуй закончить фразу своими словами. «Мне это важно, потому что…» По-английски можно начать с «It matters to me because…».",
            "example": "Представь один конкретный день. Где ты был и что произошло сначала?",
            "compare": "Выбери двух людей или два момента в жизни. Назови одно различие.",
        })
        return scaffold[state["move"]], state
    # A spoken question may arrive without punctuation. A time clause at the
    # start of an answer ("When I was nine, ...") is ordinary interview speech.
    if not exam and len(answer) <= 400 and is_question(answer):
        return None, state
    if state["goal"]:
        detail = _short_detail(answer)
        if language == "en" and re.search("[а-яё]", detail, re.I):
            detail = ""
        prefix = _pick(language, f'You said, "{detail}." ', f'Ты говоришь «{detail}». ') if detail else ""
        if state["goal_move"] == "story":
            state.update(goal="", goal_type="", goal_move="choice")
            return _pick(language, "Let's go back to the interview. ", "Вернёмся к интервью. ") + _ask(state, language), state
        state["goal_move"] = "plan" if state["goal_move"] == "choice" else "story"
        return prefix + _goal_prompt(state, language), state
    move = state["move"]
    if move == "compare":
        if follow_story:
            state["kind"], state["detail"] = _detail(answer)
            state["move"] = "reason"
            return _ask(state, language), state
        state = _new_topic(state)
        return _pick(language, "Let's try another topic. ", "Перейдём к другой теме. ") + _ask(state, language), state
    if move == "opening":
        state["topic"] = _opening_topic(answer, state["topic"])
        state["kind"], state["detail"] = _detail(answer)
        gave_reason = re.search(r"\b(?:because|that's why|the reason is|потому что|так как)\s+\w", key)
        state["move"] = "example" if gave_reason else "reason"
    elif move == "reason":
        # The stated reason is the natural bridge to the requested example.
        kind, detail = _detail(answer)
        if detail:
            state["kind"], state["detail"] = kind, detail
        state["move"] = "example"
    else:
        state["move"] = "compare"
    return _ask(state, language), state


def speech_examples(state, *, language="en"):
    """Independent decoder candidates for the pending question and interview controls."""
    state = _state(state)
    lang_code = "kk" if language == "kk" else _pick(language, "en", "ru")
    language = "ru" if lang_code == "kk" else lang_code
    if state["goal_type"]:
        practical = _pick(language, ("What should I do first?", "What can I do today?"),
                          ("С чего начать?", "Что мне сделать сегодня?"))
        step = state["goal_move"]
        if step == "choice":
            focus = {
                "wealth": ("I want to learn to cook.", "Я учусь готовить."),
                "savings": ("A train ticket.", "На билет."),
                "language": ("I played football today.", "Я играю в футбол с друзьями."),
                "career": ("I want to help people.", "Я учусь готовить."),
                "skill": ("I like reading.", "Мне нравится читать."),
            }[state["goal_type"]]
            samples = (_pick(language, *focus),)
        elif step == "plan":
            samples = _pick(language, ("On Sunday.", "Tomorrow morning."), ("В воскресенье.", "Завтра утром."))
        else:
            samples = _pick(language, ("I could do it on my own.",), ("Я смогу сделать это сам.",))
        return (*samples, *practical, *_pick(language, ("Repeat the question.", "Resume the interview."),
                                            ("Повтори вопрос.", "Давай дальше.")))
    if lang_code == "kk":
        by_move = {
            "opening": KK_TOPICS[state["topic"]][5], "reason": ("Бұл маған демалуға көмектеседі.",),
            "example": ("Кеше әпкеммен серуендедім.",), "compare": ("Бізде саябақ бар.",),
        }
        return (*by_move[state["move"]], "Сұрақты қайталашы.", "Жаңа тақырып.", "Әрі қарай.",
                "Кеңес берші.", "Жауабымды тексерші.")
    if language == "ru":
        by_move = {
            "opening": RU_TOPICS[state["topic"]][5], "reason": ("Это помогает мне отдыхать.",),
            "example": ("Вчера я гулял с сестрой.",), "compare": ("У нас есть парк.",),
        }
        return (*by_move[state["move"]], "Повтори вопрос.", "Новая тема.", "Давай дальше.",
                "Дай подсказку.", "Разбери мой ответ.")
    replies = {
        "opening": TOPICS[state["topic"]][5],
        "reason": ("Because it is fun.", "It helps me relax.", "I get to see my friends."),
        "example": ("Last weekend, I went with my sister.", "I tried it for the first time yesterday."),
        "compare": ("People have more choices now.", "I think it depends on the person."),
    }
    return (*replies[state["move"]], "Repeat the question.", "Next topic.", "Resume the interview.")
