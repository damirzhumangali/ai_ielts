"""Ground the IELTS tutor's replies in the transcript of the selected chat."""
import re

import coach_focus_model
import ielts_support
import speaking_coach


MAX_MESSAGES = 512
MAX_CHARS = 120_000


def validate(history):
    if history is None:
        return
    if (not isinstance(history, list) or len(history) > MAX_MESSAGES
            or any(not isinstance(row, dict) or set(row) != {"role", "text"}
                   or row["role"] not in ("user", "assistant") or not isinstance(row["text"], str)
                   for row in history)
            or sum(len(row["text"]) for row in history) > MAX_CHARS):
        raise ValueError("Проверь историю активного чата.")


def _normal(text):
    return " ".join(text.lower().replace("’", "'").replace("ё", "е").strip(" .?!").split())


# Keep separate evidence for birthplace, hometown and current residence.
# A preceding tutor question can supply the subject of a short reply such as “Lima”.
_PERSONAL = (
    (r"\b(?:what(?:'s| is) my name|what is my first name|what did i say my name|как меня зовут|мое имя)\b",
     r"\b(?:my (?:first )?name is|i(?:'m| am) called|меня зовут|мое имя)\b",
     r"\b(?:your (?:first )?name|тебя зовут|твое имя)\b"),
    (r"\b(?:(?:where|which (?:city|town|country)).*\bborn|где я родил|в каком (?:городе|селе) я родил)",
     r"\b(?:i was born|я родил(?:ся|ась))\b", r"\b(?:you (?:were )?born|ты родил(?:ся|ась))\b"),
    (r"\b(?:(?:i|я) (?:grow up|grew up|was raised|вырос(?:ла)?|рос(?:ла)?)|my hometown|where (?:am i|i(?:'m| am)) from|where do i come from|"
     r"откуда я|родно[йм] город|родном городе)\b",
     r"\b(?:i grew up|i was (?:raised|brought up)|my hometown|i(?:'m| am| come) (?:originally )?from|"
     r"я (?:вырос(?:ла)?|родом|из)|мой родной город)\b",
     r"\b(?:your hometown|you (?:grow up|come from)|are you from|ты (?:вырос(?:ла)?|родом)|откуда ты)\b"),
    (r"\b(?:where (?:do i|i) live|(?:which|what) city (?:do i|i) live|where did i say i live|где я живу|в каком городе я живу)\b",
     r"\b(?:i (?:currently |now )?live|i(?:'m| am) living|я (?:сейчас |теперь )?живу)\b",
     r"\b(?:where do you live|где ты живешь)\b"),
)
_PERSONAL = [(re.compile(q), re.compile(a), re.compile(prompt)) for q, a, prompt in _PERSONAL]
_RECALL = re.compile(
    r"(?:what (?:did (?:i|you|we)|(?:have|had) (?:i|you|we)) (?:just |first |already |originally )?"
    r"(?:say|said|ask|asked|mention|mentioned|tell|told|talk|discuss|discussed|write|written|answer)|"
    r"what (?:was|were) (?:my|your|our|the) (?:first |previous |last |earlier )?(?:answers?|messages?|questions?|topic)|"
    r"what (?:do you remember|did you learn) about me|"
    r"(?:summari[sz]e|recap) (?:our|this|the) (?:conversation|chat|discussion)|"
    r"перескажи наш\w* (?:разговор|переписк)|"
    r"что (?:я|ты|мы) (?:тебе |мне |уже |раньше |до этого |тогда |только что |сначала )*"
    r"(?:говорил|сказал|отвечал|ответил|писал|написал|спрашивал|спросил|рассказывал|рассказал|упоминал|обсуждал)\w*|"
    r"о чем (?:я|мы|ты) (?:тебе |уже |раньше )?(?:говорил|рассказывал|обсуждал)\w*|"
    r"что ты (?:обо мне )?(?:запомнил|помнишь)|(?:какой|каким|каков) (?:был )?(?:мой|твой) (?:первый |последний )?(?:вопрос|ответ))")
_SUMMARY = re.compile(r"(?:summari[sz]e|recap|what (?:did|have) we (?:talk|discuss)|"
                      r"our (?:chat|discussion)|about me|перескажи|обо мне|о чем мы|что мы обсуждали|наш(?:у|его)? (?:переписк|разговор))")
_ASSISTANT = re.compile(r"\b(?:what (?:did|have) you (?:just )?(?:ask|say|tell|write|said|asked)|"
                        r"your (?:last |first |previous )?(?:message|question|reply)|что ты (?:спросил|сказал|ответил|писал)|твой (?:первый |последний )?вопрос)")
_FIRST = re.compile(r"\b(?:first|originally|in the beginning|at the start|перв\w*|сначала|в начале)\b")
_TOPIC = re.compile(r"\b(?:about|regarding|concerning|про|насчет|об?)\s+(?!чем\b)(.+)")
_REVIEW = re.compile(
    r"(?:how (?:can|could|should) i improve|(?:can you |could you )?(?:correct|review|improve|give me feedback on)) "
    r"(?:my|the) (?:first|last|previous|earlier) answer\b|"
    r"(?:исправь|оцени|разбери|как (?:мне )?улучшить) (?:мой )?(?:последний|предыдущий|первый) ответ\b")
_REQUEST = re.compile(r"^(?:(?:sam|сэм|please|пожалуйста|скажи|скажи мне|подскажи)[, ]+)+")
_REMIND = re.compile(r"^(?:(?:can|could) you )?(?:remind me|recall|remember)|^do you remember|"
                     r"^(?:ты )?(?:помнишь|напомни(?:те)?|вспомни)(?: мне)?")
_POSSESSIVE_QUESTION = re.compile(
    r"what(?:'s| is| was| are| were) (?:the name of )?my .+|"
    r"(?:как (?:зовут|звали) мо\w+|како\w+ (?:у меня|мо[йияеёю]\w*))\s+.+")
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = set("""a an the in at on of to and i me my our you your what was did we us it them that this before earlier last first here
               again originally previously already ever time said say tell told mention mentioned answer wrote write you to be is
               в на я ты мы мое мои мою мой моей моем моих нас наш раньше своих про и у о об уже тогда этом чате
               свой свою своем тебе мне наша нашего нашу переписка переписку чата моего моему моим
               какую какой какое какие какая как меня are were""".split())
_EQUIVALENTS = (
    r"sisters?|сестр\w*", r"brothers?|брат\w*", r"mothers?|mum|mom|мам\w*|матер\w*",
    r"fathers?|dad|пап\w*|отец|отц\w*", r"famil(?:y|ies)|семь\w*", r"friends?|друг|друз\w*|подруг\w*",
    r"work|jobs?|работ\w*", r"hobb(?:y|ies)|pastimes?|хобби|увлечени\w*",
    r"school|школ\w*", r"travel\w*|путешеств\w*|поездк\w*",
    r"cats?|кот(?:а|у|ом|ик\w*)?|кошк\w*", r"dogs?|пес|пса|собак\w*",
    r"names?|named|called|имя|зовут|звали|кличк\w*", r"colou?rs?|цвет\w*", r"favou?rites?|любим\w*",
)


def _terms(text):
    words = _WORDS.findall(re.sub(r"(?<=\w)'s\b", "", _normal(text)))
    return {next((str(i) for i, alias in enumerate(_EQUIVALENTS) if re.fullmatch(alias, w)), w)
            for w in words if w not in _STOP}


def _answers(history, samples):
    if history is None:
        return [("", s) for s in samples]
    rows = []
    prompt = ""
    for row in history:
        value = row["text"].strip()
        if not value:
            continue
        if row["role"] == "assistant":
            prompt = value
        elif (not speaking_coach.is_question(value) and not ielts_support.intent(_normal(value))
                and not _RECALL.match(_normal(value)) and not _REVIEW.match(_normal(value))
                and not re.match(r"^(?:let['’]s (?:talk|speak)|start part|next question|repeat the question|"
                                 r"finish my answer|i['’]m ready|давай (?:поговорим|по-русски)|перейти к part|"
                                 r"повтори вопрос|завершить монолог|разбор ответа)\b", value, re.I)):
            rows.append((prompt, value))
    return rows


def _quote(text, terms=()):
    # Keep the exact wording. For a very long answer quote the matching
    # sentence first instead of clipping out the name or detail being recalled.
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    if len(text) > 440:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        text = max(sentences, key=lambda s: len(set(terms) & _terms(s))) if terms else sentences[0]
    return text if len(text) <= 440 else text[:436].rsplit(" ", 1)[0] + "…"


def connect(answer, history, samples, prompt, language):
    """Ground an explicit link back to a story in the learner's actual words."""
    cue = re.match(r"^(?:(?:as|like) i (?:said|mentioned|explained)(?: earlier| before)?|"
                   r"(?:как я|я (?:уже|раньше)) (?:уже |раньше )?(?:сказал|говорил|упоминал)а?)\b[, ]*",
                   _normal(answer))
    if not cue:
        return prompt
    terms = _terms(_normal(answer)[cue.end():])
    stop = {"like", "said", "really", "with", "more", "still", "again", "now", "but", "was", "also", "были", "еще", "это"}
    terms -= stop
    if not terms:
        return prompt
    rows = [a for _, a in reversed(_answers(history, samples)) if _normal(a) != _normal(answer)]
    if not rows:
        return prompt
    best = max(rows, key=lambda a: len(terms & _terms(a)))
    shared = terms & _terms(best)
    if len(shared) < 2:
        return prompt
    part = max(re.split(r"(?<=[.!?])\s+", best), key=lambda s: len(shared & _terms(s)))
    if len(part) > 160 or part in prompt:
        return prompt
    return (f'Раньше ты сказал «{part}» ' if language == "ru" else f'Earlier you said, “{part}” ') + prompt


def about_answer(text, previous, language):
    """Answer a check-in about the conversation without consuming an exam turn."""
    key = re.sub(r"^(?:(?:ну|сэм|слушай|hey|sam|but|so)[ ,]+)+", "", _normal(text))
    listening = re.fullmatch(
        r"(?:ты (?:меня |вообще |точно |сейчас )*(?:слушаешь|понимаешь|слышишь)(?: меня| мои ответы)?|"
        r"(?:ты )?(?:опять |снова )?(?:спрашиваешь одно и то же|зада[её]шь (?:одни и те же|те же) вопросы)|"
        r"почему ты (?:опять |снова |все время )?(?:про район|про школу|спрашиваешь одно и то же)|"
        r"are you (?:even |actually |really )?(?:listening(?: to me)?|following me)|"
        r"why (?:are you asking|do you keep asking) (?:me )?the same question(?:s| again)?)", key)
    opinion = re.fullmatch(
        r"(?:(?:а |ну )?(?:ты (?:сам )?как (?:думаешь|считаешь)|что (?:ты )?(?:думаешь|скажешь)"
        r"(?: об этом| по этому поводу)?|как тебе (?:мой ответ|эта идея))|"
        r"(?:and )?(?:what(?:'s| is) your take(?: on (?:it|that))?|what do you think"
        r"(?: (?:of|about) (?:it|that|my answer))?|what about you))", key)
    if not listening and not opinion:
        return None
    ru = bool(re.search("[а-яё]", text, re.I)) or language == "ru"
    if not previous:
        return ("Я слушаю. Расскажи то, о чём хочешь поговорить на занятии."
                if ru else "I'm listening. Tell me what you'd like to talk about in this lesson.")
    detail = (coach_focus_model.select(previous) or previous).strip().rstrip(".!?")
    if len(detail) > 220:
        detail = detail[:217].rsplit(" ", 1)[0] + "…"
    if listening:
        return (f"Ты сказал «{detail}». Давай останемся на этой мысли."
                if ru else f'You said “{detail}”. Let’s stay with that for a moment.')
    return (f"Я бы оставил в твоём ответе «{detail}». Именно эту часть я бы запомнил как слушатель."
            if ru else f'I’d keep “{detail}” in your answer. That’s the part I’d remember as a listener.')


def recall(question, history, samples, language):
    key = _REQUEST.sub("", _normal(question))
    reminder = _REMIND.match(key)
    if reminder:
        key = key[reminder.end():].lstrip(", ")
    personal = next(((stated, prompted) for query, stated, prompted in _PERSONAL if query.search(key)), None)
    explicit = _RECALL.match(key)
    review = _REVIEW.match(key)
    possessive = _POSSESSIVE_QUESTION.fullmatch(key) and not ielts_support.intent(key)
    personal_query = personal and re.match(
        r"(?:where\b|what(?:'s| is) my\b|(?:which|what) (?:city|town|country).*\bi\b|my\b|"
        r"откуда я|что за|мой\b|мое\b|как меня|в каком городе я|где я)", key)
    history_request = reminder and re.match(r"(?:my\b|what i\b|where i\b|our (?:conversation|chat)|"
                                         r"(?:о |про )?м[оои]\w*\b|наш\w* (?:разговор|переписк))", key)
    if not (explicit or review or possessive or (personal_query and (reminder or speaking_coach.is_question(question))) or history_request):
        return None
    ru = bool(re.search("[а-я]", key)) or language == "ru"
    assistant = bool(_ASSISTANT.search(key)) and not _SUMMARY.search(key)
    user_question = re.search(r"\b(?:what did i (?:just )?ask|my (?:last |first |previous )?question|что я спросил|мой (?:первый |последний )?вопрос)", key)
    if assistant or user_question:
        role = "assistant" if assistant else "user"
        rows = [("", row["text"]) for row in history or [] if row["role"] == role and row["text"].strip()
                and (not user_question or speaking_coach.is_question(row["text"]))]
    else:
        rows = _answers(history, samples)
    if not _FIRST.search(key):
        rows.reverse()
    topic = _TOPIC.search(key)
    search_text = topic[1] if topic else ""
    if not search_text and explicit and not assistant and not review:
        tail = key[explicit.end():].strip(", ")
        if re.match(r"^(?:(?:you |that )?my|моя|мою|мой|мои)\s", tail):
            search_text = tail
    if not search_text and history_request and not _SUMMARY.search(key):
        search_text = key
    if not search_text and possessive:
        search_text = key
    terms = _terms(search_text)
    if personal:
        stated, prompted = personal
        def firsthand(value):
            for sentence in re.split(r"[.!?;]\s+", _normal(value)):
                match = stated.search(sentence)
                if match and not re.search(r'["«“]|\b(?:if|suppose|wish|pretend|said|asked|если|сказал\w*)\b',
                                           sentence[:match.start()]):
                    return True
            return False

        rows = [(q, a) for q, a in rows if firsthand(a)
                or len(a.split()) <= 5 and not re.search(r"\b(?:[Ii]|[Ww]e|[Яя]|[Мм]ы)\b", a) and prompted.search(_normal(q))]
    elif terms:
        # User messages are the source of personal facts. The examiner's
        # preceding question can disambiguate a brief elliptical answer.
        def match(row):
            q, a = row
            direct = terms & _terms(a)
            covered = direct | (terms & _terms(q)) if len(a.split()) <= 7 else direct
            return len(covered), len(direct)
        scored = [(match(row), row) for row in rows]
        rows = [row for score, row in sorted(scored, key=lambda item: item[0], reverse=True) if score[0] == len(terms)]
    elif re.search(r"\b(?:about|про|насчет)\s+\S", key) and not _SUMMARY.search(key):
        return None
    if not rows:
        return ("В этой переписке я пока не нашёл ответа на этот вопрос." if ru else
                "I haven't found an answer to that in this chat yet.")
    if review:
        import ielts_practice
        return ielts_practice.feedback_for_answer(" ".join(rows[0][1].split()), "ru" if ru else "en")
    if _SUMMARY.search(key) and not terms and len(rows) > 1:
        choices = rows[:3]
        if not _FIRST.search(key):
            choices.reverse()
        quotes = " ".join(("«" + _quote(a) + "»") if ru else ("“" + _quote(a) + "”") for _, a in choices)
        return ("В нашем разговоре ты сказал " if ru else "In this chat you said ") + quotes
    quote = _quote(rows[0][1], terms)
    if ru:
        return ("Я сказал" if assistant else "Ты сказал") + f' «{quote}»'
    return ("I said" if assistant else "You said") + f', “{quote}”'
