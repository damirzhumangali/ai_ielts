"""A bilingual IELTS Speaking practice session that carries one topic through all three parts."""
import re

import ielts_support
import speaking_coach as coach


# The task card and discussion stay on the same subject. These are original practice tasks.
CARDS = {
    "home": (
        "Describe a place in your area that you enjoy visiting.",
        ("where it is", "what you do there", "who else uses it", "why you like spending time there"),
        ("Why do some neighbourhoods have more places to meet than others?",
         "Should residents or local officials decide how public spaces are used?",
         "How might the places where people meet change in the future?"),
        "Опиши место в своём районе, куда любишь ходить.",
        ("где оно находится", "что ты там делаешь", "кто ещё туда приходит", "почему тебе там нравится"),
        ("Почему в одних районах больше мест для встреч, чем в других?",
         "Кому решать, как использовать общественные пространства — жителям или властям?",
         "Как в будущем могут измениться места, где люди встречаются?")),
    "free time": (
        "Describe an activity you enjoyed during your free time.",
        ("what you did", "where you were", "who you were with", "what made the experience enjoyable"),
        ("Why do people sometimes give up hobbies they enjoy?",
         "Should schools make more time for hobbies? Why?",
         "How might technology change the way people spend their free time?"),
        "Расскажи о занятии, которое доставило тебе удовольствие в свободное время.",
        ("чем ты занимался", "где это было", "с кем ты был", "что тебе особенно понравилось"),
        ("Почему люди иногда бросают даже любимое хобби?",
         "Стоит ли школам выделять больше времени на увлечения? Почему?",
         "Как технологии могут изменить досуг людей?")),
    "learning": (
        "Describe a skill you learned outside school.",
        ("what the skill was", "how you learned it", "what you found difficult", "how you use it now"),
        ("What makes it easier for adults to learn a new skill?",
         "When is learning with a teacher better than studying alone?",
         "Which practical skills might become more important in the future?"),
        "Расскажи о навыке, которому ты научился вне школы.",
        ("что это за навык", "как ты учился", "что было трудно", "как он помогает тебе теперь"),
        ("Что помогает взрослым осваивать новые навыки?", "Когда лучше учиться с преподавателем?",
         "Какие практические навыки станут важнее в будущем?")),
    "people": (
        "Describe a person you like spending time with.",
        ("how you met", "what you do together", "one moment you remember", "why you value their company"),
        ("What helps friendships last when people move apart?",
         "Can online friendships offer the same support as meeting in person?",
         "How could communities help different generations get to know each other?"),
        "Опиши человека, с которым тебе нравится проводить время.",
        ("как вы познакомились", "чем вы занимаетесь вместе", "что тебе запомнилось", "почему ты ценишь это общение"),
        ("Что помогает сохранять дружбу на расстоянии?", "Может ли дружба в интернете дать такую же поддержку, как личные встречи?",
         "Как помочь разным поколениям лучше узнать друг друга?")),
    "travel": (
        "Describe a journey you still remember.",
        ("where you went", "how you travelled", "something that happened", "why you remember the journey"),
        ("Why do travellers and residents sometimes see a place differently?",
         "How can a town welcome visitors while protecting local life?",
         "How might travel habits change over the next twenty years?"),
        "Расскажи о поездке, которая тебе запомнилась.",
        ("куда ты ездил", "как ты добирался", "что произошло", "почему ты помнишь эту поездку"),
        ("Почему туристы и местные жители иногда по-разному воспринимают одно место?",
         "Как городу принимать гостей и сохранять привычную жизнь местных жителей?",
         "Как могут измениться путешествия за следующие двадцать лет?")),
    "sport": (
        "Describe a sporting event you enjoyed.",
        ("what the event was", "where it took place", "who took part", "why it mattered to you"),
        ("What makes some sports easier to take up than others?",
         "Should cities spend more on major events or on facilities for residents?",
         "How might the way people watch sport change in the future?"),
        "Расскажи о спортивном событии, которое тебе понравилось.",
        ("что это было", "где оно прошло", "кто участвовал", "почему оно было для тебя важным"),
        ("Почему одними видами спорта легче начать заниматься, чем другими?",
         "На что городам лучше тратиться — на крупные соревнования или на площадки для жителей?",
         "Как в будущем люди будут смотреть спортивные соревнования?")),
}
PARTS = {"interview": 1, "preparation": 2, "longTurn": 2, "discussion": 3, "complete": 3}
ANSWER_LIMIT = 3000
READY = {"i'm ready", "i am ready", "ready", "let's begin", "начнем", "я готов", "я готова", "я готов говорить", "можно начинать"}
FINISH = {"finish my answer", "i'm finished", "i am finished", "i'm done", "i am done", "i've finished",
          "finished", "that's all", "я закончил", "я закончила", "я все", "это все", "завершить ответ"}
FEEDBACK = re.compile(r"(?:(?:can|could) you )?(?:give me (?:some )?feedback|review my answer|correct my answer|how (?:did i do|was my answer))"
                      r"|(?:(?:а )?(?:можешь |можно )?)?(?:разбери(?: мой)? ответ|оцени(?: мой)? ответ|как я ответил[а]?|дай (?:мне )?обратную связь)")
EXPLAIN = re.compile(r"(?:what (?:does (?:this|that|the) question mean|(?:should|can) i (?:say|talk about))|"
                     r"(?:can you |could you )?(?:explain|rephrase|translate) (?:that|this|the (?:question|task))"
                     r"|i (?:don't|do not) understand(?: (?:the|this) (?:question|task))?|what do you mean(?: by that)?"
                     r"|(?:можешь |можно )?(?:(?:объясни(?:ть)?|переведи|перефразируй) (?:мне )?(?:этот |твой )?(?:вопрос|задание)|"
                     r"что (?:мне )?(?:говорить|сказать|ответить)|о чем (?:мне )?(?:говорить|рассказать)|что значит (?:этот |твой )?вопрос|"
                     r"я не (?:понял[а]?|понимаю)(?: (?:этот |твой )?(?:вопрос|задание))?))")
REASON = re.compile(r"\b(?:because|since|so that|that's why|as a result|потому что|поэтому|так как)\b", re.I)
EXAMPLE = re.compile(r"\b(?:for (?:example|instance)|last (?:week(?:end)?|month|year)|yesterday|one day|when i|например|однажды|вчера|в прошлом|на прошлой)\b", re.I)
PART_REQUEST = re.compile(r"(?:(?:let's |can we |(?:how )?(?:can|could) i )?(?:(?:start|go to|skip to|try|practice|practise) )?(?:speaking )?part "
                          r"(one|two|three|[123])|(?:начать |начни |давай |перейдем к |перейти к )?"
                          r"(?:част[ьи] ([123])|(перв\w+|втор\w+|треть\w+) част[ьи]))")
PART_NUMBERS = {"one": 1, "two": 2, "three": 3, "1": 1, "2": 2, "3": 3, "перв": 1, "втор": 2, "трет": 3}


def _session():
    return {"phase": "interview", "turn": 0, "samples": [], "longAnswer": "", "timing": None,
            "playbackRate": 1, "afterUnclear": False}


def start(language):
    state = coach._state({"topic": "home"})
    state["practice"] = _session()
    greeting = "Привет! Откуда ты?" if language == "ru" else "Where are you from?"
    return greeting, state


def timing_values(value):
    """Accept aggregate local microphone measurements. Timings are approximate seconds."""
    if not isinstance(value, dict) or type(value.get("speechDetected")) is not bool:
        raise ValueError("Нужны результаты записи монолога.")
    result = {"speechDetected": value["speechDetected"]}
    for name in ("durationSeconds", "speakingSeconds", "longestPauseSeconds", "spanSeconds"):
        v = value.get(name)
        if type(v) not in (int, float) or not 0 <= v <= 132:
            raise ValueError("Неверная длительность записи.")
        result[name] = round(min(v, 120.), 2)
    count = value.get("longPauses")
    if type(count) is not int or not 0 <= count <= 100:
        raise ValueError("Неверное число пауз.")
    duration = result["durationSeconds"]
    if any(result[key] > duration + .1 for key in ("speakingSeconds", "longestPauseSeconds", "spanSeconds")):
        raise ValueError("Длительность речи превышает длительность записи.")
    if result["speakingSeconds"] > result["spanSeconds"] + .1 or (
            not result["speechDetected"] and (count or any(result[key] for key in ("speakingSeconds", "spanSeconds", "longestPauseSeconds")))):
        raise ValueError("Проверь интервалы речи и пауз.")
    result["longPauses"] = count
    return result


def validate_state(state):
    if not isinstance(state, dict):
        return False
    base = {key: val for key, val in state.items() if key != "practice"}
    if not coach.validate_state(base):
        return False
    if "practice" not in state:
        return True
    p = state["practice"]
    if not isinstance(p, dict) or set(p) | {"playbackRate", "afterUnclear"} != set(_session()):
        return False
    if type(p.get("afterUnclear", False)) is not bool:
        return False
    if type(p.get("playbackRate", 1)) not in (int, float) or p.get("playbackRate", 1) not in (0.8, 1):
        return False
    if type(p["phase"]) is not str or p["phase"] not in PARTS or type(p["turn"]) is not int or not 0 <= p["turn"] <= 3:
        return False
    if (p["phase"] == "complete") != (p["turn"] == 3) or (p["phase"] in ("preparation", "longTurn") and p["turn"]):
        return False
    samples = p["samples"]
    if (not isinstance(samples, list) or len(samples) > 8 or
            not all(type(s) is str and 1 <= len(s) <= ANSWER_LIMIT for s in samples)):
        return False
    if not isinstance(p["longAnswer"], str) or len(p["longAnswer"]) > 6000:
        return False
    if p["timing"] is None:
        return True
    try:
        return timing_values(p["timing"]) == p["timing"]
    except ValueError:
        return False


def _card(state, language):
    task = CARDS[state["topic"]]
    return task[3:] if language == "ru" else task[:3]


def view(state, language):
    p = state.get("practice") or _session()
    phase = p["phase"]
    title, points, _ = _card(state, language)
    return {"part": PARTS[phase], "phase": phase, "preparationSeconds": 60, "speakingSeconds": 120,
            "cueCard": {"title": title, "points": list(points)} if phase in ("preparation", "longTurn") else None}


# These annotations belong to the learner's accepted transcript. A draft or
# an isolated acoustic excerpt never enters practice.samples or longAnswer.
_RELATIONS = (
    ("correction", re.compile(r"\b(?:sorry[, ]+I mean|no[, ]+I mean|or rather|I mean[t]? to say)\b", re.I)),
    ("contrast", re.compile(r"\b(?:but|whereas|even though|although|instead of|rather than|no longer)\b", re.I)),
    ("condition", re.compile(r"\b(?:only if|unless|if|as long as)\b", re.I)),
    ("reason", re.compile(r"\b(?:because|so that|as a result|that.s why)\b", re.I)),
    ("change", re.compile(r"\b(?:used to|ever since|until then|since then|at first|eventually)\b", re.I)),
    ("example", EXAMPLE),
)
_MEASURE = re.compile(r"\b(?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
                      r"eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand)\s+"
                      r"(?:minutes?|hours?|days?|weeks?|months?|years?|times?|miles?|kilomet(?:er|re)s?|"
                      r"dollars?|pounds?|percent|people|students?)\b", re.I)
_ELABORATE = {
    "correction": "What difference does that distinction make?",
    "contrast": "Which side of that contrast matters more to you, and why?",
    "condition": "What would change if that condition no longer held?",
    "reason": "Can you give me an example?",
    "change": "What do you remember most about that change?",
    "example": "What happened next?",
    "measure": "How did that work out in practice?",
}


def _answer_sentences(answer):
    sentences = []
    for sentence in re.split(r"(?<=[.!?;])\s+", answer.strip()):
        sentence = sentence.rstrip(".!?;")
        if sentences and re.match(r"^(?:but|except|unless|instead|sorry|or rather|no[, ]+I mean)\b", sentence, re.I):
            sentences[-1] += ". " + sentence
        elif sentence:
            sentences.append(sentence)
    return sentences


def _answer_clause(answer):
    """Find a complete, quotable thought; keep its polarity, condition and units."""
    if len(answer.split()) < 13:
        return None
    # Split only at sentence boundaries. Commas often separate a limitation
    # or self-correction from the claim it qualifies.
    clauses = []
    for sentence in _answer_sentences(answer):
        if len(sentence.split()) <= 34:
            clauses.append(sentence)
            continue
        # Microphone transcripts often carry just one final punctuation mark.
        # Split at the start of a new account, keeping "but", "unless", and
        # the words of a correction attached to the claim they qualify.
        clauses.extend(re.split(
            r"\s+(?=(?:and then|after that|later on|for example|for instance|in the end|"
            r"another time|these days|and (?:I|we|they) (?!mean\b|meant\b))\b)",
            sentence, flags=re.I,
        ))
    ranked = []
    for index, segment in enumerate(clauses):
        segment = segment.strip(" .!?;")
        words = segment.split()
        if not 4 <= len(words) <= 34 or not re.search("[A-Za-z]", segment):
            continue
        kind = next((kind for kind, pattern in _RELATIONS if pattern.search(segment)), "")
        if not kind and _MEASURE.search(segment):
            kind = "measure"
        if kind:
            # Prefer a relation with an explicit detail, then adversatives and
            # self-corrections. A later example can expand an earlier assertion.
            salience = 2 * (kind in {"correction", "contrast", "condition"}) + bool(_MEASURE.search(segment))
            ranked.append((salience, index, segment, kind))
    return max(ranked)[2:] if ranked else None


def _grounded_followup(answer, language):
    if language != "en":
        return ""
    clause = _answer_clause(answer)
    if not clause:
        return ""
    quote, kind = clause
    question = _ELABORATE[kind]
    if kind == "reason" and EXAMPLE.search(answer):
        question = _ELABORATE["example"]
    return f'You said “{quote}”. {question}'


def _home_followup(answer, language):
    # Only an explicit current address justifies asking about life there.
    clauses = re.split(r"[.,!?;]+|\s+(?:but|whereas|and|но|а)\s+", answer.strip(" .!?"), flags=re.I)
    last = clauses[-1].strip().replace("’", "'")
    current = re.fullmatch(
        r"(?:(?:now|currently|these days)\s+)?(?:"
        r"(?:i|we)\s+(?:(?:now|currently|still)\s+)?live|"
        r"(?:i(?:'m| am)|we(?:'re| are))\s+(?:(?:now|currently|still)\s+)?living"
        r")\s+in\s+(.+?)(?:\s+(?:now|these days))?", last, re.I)
    if current:
        place = current[1]
        if language == "ru":
            return "Что тебе нравится в месте, где ты сейчас живёшь?"
        if (re.fullmatch(r"[A-Za-zÀ-ž][\w’' -]{0,37}", place) and len(place.split()) <= 4
                and not re.search(r"\b(?:with|because|since|when|where|during|for|until)\b", place, re.I)):
            return f"What do you like most about living in {place}?"
        return "What's your neighborhood like?"
    if re.match(r"(?:сейчас )?(?:я|мы) (?:сейчас )?жив(?:у|ём|ем) в\b", last, re.I):
        return "Что тебе нравится в месте, где ты сейчас живёшь?" if language == "ru" else "What's your neighborhood like?"
    if re.search(r"\b(?:grew up|(?:was|were) raised|used to live|spent (?:my|our) childhood|"
                 r"(?:i|we) lived|я (?:росла?|вырос(?:ла)?|раньше жил[аи]?))\b", last, re.I):
        return "Каким было для тебя это время?" if language == "ru" else "What was that like?"
    if re.match(r"(?:i(?:'m| am)|we(?:'re| are)) (?:originally )?from\b|я (?:родом )?из\b", last, re.I):
        return "Как бы ты описал это место?" if language == "ru" else "How would you describe it?"
    return "Расскажешь подробнее?" if language == "ru" else "Can you tell me more?"


def _part1_prompt(state, language):
    p = state["practice"]
    if p.get("afterUnclear"):
        if state["topic"] == "home" and p["turn"] == 1:
            return "Какой у тебя район?" if language == "ru" else "What's your neighborhood like?"
        topic = (coach.RU_TOPICS if language == "ru" else coach.TOPICS)[state["topic"]]
        return topic[4 if p["turn"] == 1 else 3]
    if p["turn"] and not p["samples"]:
        return coach._ask(state, language)
    if not p["turn"] and state["topic"] == "home":
        return "Откуда ты?" if language == "ru" else "Where are you from?"
    if p["turn"] and p["samples"]:
        follow = _grounded_followup(p["samples"][-1], language)
        if follow:
            return follow
    if state["topic"] == "home" and state["move"] == "reason":
        return _home_followup(p["samples"][-1], language)
    return coach._ask(state, language)


def prompt(state, language):
    p = state["practice"]
    if state["goal"]:
        return coach._goal_prompt(state, language)
    phase = p["phase"]
    if phase == "interview":
        return _part1_prompt(state, language)
    title, points, questions = _card(state, language)
    if phase == "preparation":
        if language == "ru":
            return f"{title} Подумай, {', '.join(points[:-1])} и {points[-1]}. У тебя минута на заметки."
        return f"{title} Think about {', '.join(points[:-1])}, and {points[-1]}. You have a minute to make notes."
    if phase == "longTurn":
        return ("Можешь начинать. Я послушаю. У тебя до двух минут." if language == "ru" else
                "You can begin now. You have up to two minutes. I'm listening.")
    if phase == "discussion":
        follow = questions[min(p["turn"], len(questions) - 1)]
        if p.get("afterUnclear"):
            return follow
        if p["turn"] in (1, 2) and p["samples"]:
            followup = _grounded_followup(p["samples"][-1], language)
            if followup:
                return followup
        if p["turn"] == 1 and p["samples"]:
            last = p["samples"][-1]
            reason = re.search(r"\b(?:because|потому что|так как)\s+([^.,!?;]+)", last, re.I)
            if reason and 2 <= len(reason[1].split()) <= 12:
                quoted_reason = reason[1].strip()
                return (f"Ты объяснил это так — «{quoted_reason}». У какой группы людей опыт мог бы отличаться и почему?"
                        if language == "ru" else
                        f'You said “{quoted_reason}”. Which group of people might experience this differently, and why?')
            if REASON.search(last):
                return ("Ты уже назвал причину. " if language == "ru" else "You've explained one reason. ") + follow
            if EXAMPLE.search(last):
                return ("Теперь посмотрим шире. " if language == "ru" else "Let's look beyond that example. ") + follow
        return follow
    return "Хочешь снова попробовать одну из трёх частей?" if language == "ru" else "Which part would you like to practise again?"


def _feedback(state, language, *, long_only=False):
    p = state["practice"]
    if p["phase"] == "discussion" and not p["turn"] and (p["longAnswer"] or p["timing"]):
        long_only = True
    timing = p["timing"] if long_only or p["phase"] == "complete" else None
    answer = p["longAnswer"] if long_only else (p["samples"][-1] if p["samples"] else p["longAnswer"])
    import real_ai_engine
    if real_ai_engine.is_live_mode() and answer and len(answer.strip()) > 3:
        timing_stats = None
        if timing and timing.get("speechDetected"):
            spoken_sec = timing.get("speakingSeconds", 0)
            words = re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", answer)
            wpm = round(len(words) / (spoken_sec / 60)) if spoken_sec > 0 else 0
            timing_stats = {
                "duration": round(spoken_sec),
                "wpm": wpm,
                "pauses": round(timing.get("longestPauseSeconds", 0)),
            }
        card_title = _card(state, language)[0] if p["phase"] in ("preparation", "longTurn", "discussion") else state.get("topic", "General")
        deep_ai = real_ai_engine.generate_deep_feedback(
            answer,
            phase=p["phase"],
            cue_card=card_title,
            timing_stats=timing_stats,
            language=language
        )
        if deep_ai:
            return deep_ai
    notes = []
    if timing and timing["speechDetected"]:
        duration = round(timing["speakingSeconds"])
        notes.append(f"В монологе микрофон выделил около {duration} с речи." if language == "ru" else
                     f"The microphone picked up about {duration} seconds of speech in your long turn.")
        if timing["longPauses"]:
            gap = round(timing["longestPauseSeconds"])
            notes.append(f"Самая длинная пауза внутри ответа заняла около {gap} с." if language == "ru" else
                         f"The longest pause within your answer was about {gap} seconds.")
        if timing["spanSeconds"] < 55:
            notes.append("Чтобы говорить хотя бы минуту, разверни один пункт карточки в историю с двумя деталями." if language == "ru" else
                         "To build towards a minute, turn one point on the card into a short story with two details.")
        elif timing["speakingSeconds"] >= 20 and answer:
            words = re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", answer)
            if len(words) >= 10:
                wpm = round(len(words) / (timing["speakingSeconds"] / 60))
                if wpm < 85:
                    notes.append(f"Темп речи составил около {wpm} сл/мин. Стремись к более плавному потоку речи (100–140 сл/мин)." if language == "ru" else
                                 f"Your speaking rate was about {wpm} words per minute. Aim for a slightly brisker, more continuous flow (100–140 wpm).")
                elif wpm > 175:
                    notes.append(f"Темп речи был довольно быстрым ({wpm} сл/мин). Делай короткие паузы для смысловых ударений." if language == "ru" else
                                 f"Your speaking rate was quite fast ({wpm} wpm). Make sure to leave natural brief pauses for emphasis.")
                fillers = [w.lower() for w in words if w.lower() in ("um", "uh", "erm", "actually", "basically", "literally", "kinda", "sorta")]
                filler_phrases = len(re.findall(r"\b(?:you know|i mean)\b", answer, re.I))
                total_fillers = len(fillers) + filler_phrases
                if total_fillers >= 4:
                    notes.append(f"Слов-паразитов и заполнителей было {total_fillers}. Замена их короткой паузой на вдохе звучит более уверенно." if language == "ru" else
                                 f"You used filler words {total_fillers} times. Replacing them with silent breathing pauses enhances coherence.")
        if not answer:
            notes.append("Можешь добавить текст записи, и мы разберём лексику и грамматику." if language == "ru" else
                         "You can add the words you used and we can work on vocabulary and grammar.")
    if not answer:
        return " ".join(notes) if notes else ("Дай свой ответ, и я смогу разобрать его вместе с тобой." if language == "ru" else
                                              "Give me an answer and we can work on your own wording.")
    clause = _answer_clause(answer)
    sentences = _answer_sentences(answer)
    excerpts = [s for s in sentences[:1] if 1 <= len(s.split()) <= 30]
    if clause and clause[0] not in excerpts:
        if excerpts and len(excerpts[0].split()) + len(clause[0].split()) > 42:
            excerpts = []
        excerpts.append(clause[0])
    if excerpts:
        quotes = ("» и «" if language == "ru" else "” and “").join(excerpts)
        notes.append(f"В ответе ты сказал «{quotes}»." if language == "ru" else f'You said “{quotes}”.')
    if re.search(r"[а-яё]", answer, re.I) and not re.search(r"\b[A-Za-z]{2,}\b", answer):
        notes.append("Теперь попробуй выразить эту мысль одним предложением по-английски." if language == "ru" else
                     "Try putting that idea into one sentence in English.")
        return " ".join(notes)
    for pattern, fix in (
        (r"\b(?:I am|I'm) agree\b", "I agree"),
        (r"\bpeople is\b", "people are"),
        (r"\b(he|she|it) don't\b", None),
        (r"\bdepend of\b", "depend on"),
        (r"\bdiscuss about\b", "discuss"),
        (r"\bexplain me\b", "explain to me"),
        (r"\bmore better\b", "better"),
        (r"\bmore easier\b", "easier"),
        (r"\blisten music\b", "listen to music"),
    ):
        found = re.search(pattern, answer, re.I)
        if found:
            corrected = fix or found[1] + " doesn't"
            notes.append(f"Попробуй заменить «{found[0]}» на «{corrected}»." if language == "ru" else
                         f'Try replacing “{found[0]}” with “{corrected}”.')
            return " ".join(notes)
    if long_only and answer and len(answer.split()) >= 25:
        content_words = [w.lower() for w in re.findall(r"\b[A-Za-z]{3,}\b", answer) if w.lower() not in {"the", "and", "that", "this", "for", "with", "was", "were", "are", "have", "had", "they", "there"}]
        if content_words:
            ttr = len(set(content_words)) / len(content_words)
            if ttr >= 0.65:
                notes.append("Хорошее лексическое разнообразие: вы использовали богатый словарный запас без лишних повторов." if language == "ru" else
                             "Good lexical resource: you demonstrated a varied vocabulary across your monologue.")
    if REASON.search(answer) and EXAMPLE.search(answer):
        tip = ("Ты привёл и причину, и пример. Теперь попробуй коротко сравнить свой опыт с чужим.",
               "You gave a reason and a concrete example. Now try comparing your experience with someone else's.")
    elif REASON.search(answer):
        tip = ("Ты уже объяснил причину. Добавь один конкретный случай, когда это произошло.",
               "You explained why. Add one specific occasion when that happened.")
    elif EXAMPLE.search(answer):
        tip = ("У тебя уже есть пример. Добавь, почему этот момент был важен для тебя.",
               "You gave a specific example. Say why that moment mattered to you.")
    else:
        tip = ("Развей эту мысль. Добавь одну причину, а затем расскажи о реальном случае.",
               "Take that idea a little further. Give one reason, then tell me about a real occasion.")
    notes.append(tip[0] if language == "ru" else tip[1])
    return " ".join(notes)


def _set_part(state, number, language):
    phase = {1: "interview", 2: "preparation", 3: "discussion"}[number]
    p = state["practice"]
    p.update(phase=phase, turn=0, afterUnclear=False)
    state.update(goal="", goal_type="", goal_move="choice", move="opening", detail="", kind="quote")
    if number <= 2:
        p.update(longAnswer="", timing=None)
    if number == 1:
        p["samples"] = []
    return prompt(state, language), state


def session_state(original):
    state = coach._state(original)
    old = original.get("practice")
    if old is None:
        old = _session()
        old["turn"] = min(2, coach.MOVES.index(state["move"]))
    state["practice"] = {**_session(), **old, "samples": old["samples"].copy()}
    return state


def _part_words(key):
    if key in ("next part", "следующая часть", "дальше по экзамену"):
        return "next"
    match = PART_REQUEST.fullmatch(key)
    if not match:
        return None
    number = next(s for s in match.groups() if s)
    return PART_NUMBERS.get(number) or PART_NUMBERS[number[:4]]


def _remember(p, answer):
    p["samples"] = (p["samples"] + [answer])[-8:]
    p["afterUnclear"] = False


def skip_unclear(state, language):
    """Advance one unanswered question without treating a speech draft as evidence."""
    p = state["practice"]
    p["turn"] += 1
    if p["turn"] < 3:
        p["afterUnclear"] = True
        if p["phase"] == "interview":
            state.update(move="reason" if p["turn"] == 1 else "example", detail="", kind="quote")
    elif p["phase"] == "interview":
        card, _ = _set_part(state, 2, language)
        return (f"Пропустим этот вопрос. Какой пример ты выберешь для второй части? {card}" if language == "ru" else
                f"Let's skip that question. Which example will you choose for Part 2? {card}")
    else:
        p.update(phase="complete", afterUnclear=False)
    lead = "Пропустим этот вопрос. " if language == "ru" else "Let's skip that question. "
    return lead + prompt(state, language)


def detail_questions(word, phase):
    if phase == "discussion":
        return ("Can you give me an example?", "Can you tell me more?")
    if word.lower() in {"city", "town", "village", "park", "street", "school", "country", "beach", "neighborhood"}:
        return ("How would you describe it?", "Can you tell me more?")
    if word.lower().endswith("ed") or word.lower() in {"holiday", "trip", "travel", "concert", "game"}:
        return ("What was that like?", "Can you tell me more?")
    return ("Can you tell me more?", "Can you give me an example?")


def excerpt_questions(text, phase):
    """Ask about the audible detail without treating it as a complete answer."""
    if phase == "discussion":
        return ("What example would illustrate that?", "How might that affect other people?")
    if re.search(r"\b(?:weeks?|months?|years?|yesterday|weekends?)\b", text, re.I):
        return ("What stands out to you about that time?", "What do you remember most about it?")
    if re.search(r"\b(?:town|street|city|neighbourhood|neighborhood|park|village)\b", text, re.I):
        return ("How would you describe that place?", "What detail about that place stands out to you?")
    return ("How does that fit into your own experience?", "Can you give me a specific example?")


def _local_weather(key):
    addressed = re.search(r"\b(?:у (?:вас|тебя)|в (?:твоем|вашем) городе|where you (?:live|are)|"
                          r"in your (?:city|town|area)|over there)\b", key)
    if not addressed:
        return None
    for pattern, phrase in ((r"\b(?:дожд\w*|rain\w*)\b", "Is it raining where you are?"),
                            (r"\b(?:сне[гж]\w*|snow\w*)\b", "Is it snowing where you are?"),
                            (r"\b(?:погод\w*|холодно|жарко|тепло|ветрено|weather|sunny|windy|cold|hot)\b",
                             "What's the weather like where you are?")):
        if re.search(pattern, key):
            if re.search(r"[а-я]", key):
                return f"У меня нет своего города, и погоду за окном я не вижу. Собеседнику по-английски можно задать вопрос «{phrase}»."
            return "I'm a virtual tutor, so I don't have local weather. What's it like where you are?"
    return None


def command(text):
    return " ".join(text.lower().replace("’", "'").replace("ё", "е").strip(" .,!?:").split())


def _needs_english(text, language):
    russian = re.findall(r"[а-яё]+", text, re.I)
    english = re.findall(r"[a-z]+(?:'[a-z]+)?", text, re.I)
    return language == "en" and bool(russian) and len(english) < 2 and len(russian) > len(english)


def _english_scaffold(text, state):
    key = command(text)
    translated = coach._translation("как сказать " + key + " по-английски")
    if translated:
        return f"По-английски твою мысль можно выразить так — «{translated}». Теперь попробуй сам."
    for pattern, beginning in ((r"^(?:я )?(?:родом )?из ", "I'm from"),
                               (r"^я (?:живу|проживаю) в ", "I live in"),
                               (r"^(?:я (?:люблю|обожаю)|мне (?:нравится|нравятся)) ", "I enjoy"),
                               (r"^(?:я думаю|мне кажется|по-моему)", "I think")):
        if re.match(pattern, key):
            return f"Попробуй сказать это по-английски. Можно начать с «{beginning}…»."
    if state["practice"]["phase"] in {"longTurn", "preparation"}:
        task = _card(state, "ru")[0]
    else:
        task = prompt(state, "ru")
    return "Попробуй ответить на этот вопрос по-английски. " + task


def transcript_feedback(state, transcript, language):
    if _needs_english(transcript, language):
        return _english_scaffold(transcript, state), state
    state["practice"]["longAnswer"] = transcript
    line = _feedback(state, language, long_only=True)
    if state["practice"]["phase"] == "discussion":
        line += " " + prompt(state, language)
    return line, state


def turn(text, original, language, timing=None, spoken_text=None):
    """Return text and state. Empty text keeps listening. None delegates an aside to the tutor."""
    state = session_state(original)
    p = state["practice"]
    phase = p["phase"]
    key = command(text)
    help_language = "ru" if re.search("[а-яё]", text, re.I) else language
    if key in ("start a new practice", "restart practice", "начать заново", "новая тренировка"):
        state = coach._new_topic(state)
        state["practice"] = _session()
        state["practice"]["playbackRate"] = p["playbackRate"]
        return prompt(state, language), state
    part = _part_words(key)
    if part:
        return _set_part(state, min(3, PARTS[phase] + 1) if part == "next" else part, language)
    topic = ielts_support.requested_topic(key) if len(key) <= 160 else None
    if topic:
        if topic != state["topic"]:
            p.update(samples=[], longAnswer="", timing=None)
        state["topic"] = topic
        return _set_part(state, PARTS[phase], language)
    assistance = ielts_support.intent(key) if len(key) <= 220 else None
    if assistance in {"practise", "greeting", "nervous"}:
        intros = {
            "practise": ("Давай. Сначала попробуй ответить своими словами. Если захочешь, разберём ответ вместе. ",
                         "Let's practise. Try an answer in your own words and we can work on it together. "),
            "greeting": ("Привет! Я готов к занятию. ", "Hello! I'm ready when you are. "),
            "nervous": ("Можно сделать паузу. Начни с одной короткой мысли. ",
                        "Take a moment. Start with just one short thought. ")}
        return intros[assistance][0 if help_language == "ru" else 1] + prompt(state, language), state
    if assistance in {"slower", "normal"}:
        p["playbackRate"] = .8 if assistance == "slower" else 1
        return prompt(state, language), state
    if assistance == "resume":
        return prompt(state, language), state
    if assistance == "band":
        intro = ("Могу разобрать эту попытку без экзаменационного балла. " if help_language == "ru" else
                 "I can give practice feedback on this answer. An IELTS band needs an examiner's assessment. ")
        return intro + _feedback(state, help_language, long_only=phase == "longTurn"), state
    if assistance == "topic choice":
        current = _card(state, language)[0] if phase in {"preparation", "longTurn"} else prompt(state, language)
        lead = ("Подойдёт любой пример, который раскрывает задание. " if help_language == "ru" else
                "Choose an example that answers this particular question. ")
        return lead + current, state
    if assistance in {"notes", "duration", "test duration", "criteria", "format"}:
        return ielts_support.advice(assistance, phase, help_language), state
    if FEEDBACK.fullmatch(key) or key in {"feedback", "обратная связь", "разбор ответа"}:
        return _feedback(state, help_language, long_only=phase == "longTurn"), state
    if assistance == "hint" or EXPLAIN.fullmatch(coach._GOAL_LEADING.sub("", key)):
        if phase in ("preparation", "longTurn"):
            title, points, _ = _card(state, help_language)
            return title + " " + ("Начни с первого пункта: " if help_language == "ru" else "Start with this point: ") + points[0] + ".", state
        if phase == "interview" and not p["turn"] and state["topic"] == "home":
            return ("Я спрашиваю, откуда ты. Назови город или страну. Можешь начать с «I'm from…»." if help_language == "ru" else
                    "Tell me the name of your hometown or country. You can start with “I'm from…”."), state
        enquiry = prompt(state, help_language)
        tip = " Начни со своей мысли и объясни почему." if help_language == "ru" else " Start with your own view, then explain why."
        return enquiry + tip, state
    if coach._REPEAT.fullmatch(key) or key in {"повтори вопрос", "можешь повторить вопрос", "повтори", "еще раз"}:
        return prompt(state, language), state
    if coach._RESUME.fullmatch(key) or key in {"продолжай", "давай дальше", "продолжим интервью", "вернемся к интервью"}:
        state.update(goal="", goal_type="", goal_move="choice")
        return prompt(state, language), state
    if key in {"hello", "hello sam", "hi", "hi sam", "hey", "привет", "привет сэм", "здравствуйте"}:
        greeting = "Привет!" if help_language == "ru" else "Hello!"
        return greeting + " " + prompt(state, language), state
    if not re.match(r"^(?:i|we|я|мы)\b", key):
        weather = _local_weather(key)
        if weather:
            return weather, state
    if phase in ("preparation", "longTurn") and key in READY:
        p["phase"] = "longTurn"
        return prompt(state, language), state
    if phase in ("preparation", "longTurn") and key in FINISH:
        if spoken_text and _needs_english(spoken_text, language):
            return _english_scaffold(spoken_text, state), state
        if timing is not None:
            p["timing"] = timing
        if spoken_text and spoken_text.strip():
            p["longAnswer"] = " ".join(filter(None, (p["longAnswer"], spoken_text.strip())))[:6000]
        if not p["longAnswer"] and not (p["timing"] and p["timing"]["speechDetected"]):
            return ("Я пока не получил ответ. Можно начать ещё раз или перейти к третьей части." if language == "ru" else
                    "I haven't received your answer yet. You can try again or move on to Part 3."), state
        reflection = _feedback(state, language, long_only=True)
        follow, state = _set_part(state, 3, language)
        return reflection + " " + follow, state
    if phase == "interview":
        line, changed = coach.continue_session(text, state, language=help_language, max_length=ANSWER_LIMIT)
        old = coach._state(state)
        changed["practice"] = p
        if line is None:
            return None, state
        if changed["goal"] or old["goal"] or changed["wording"] != old["wording"]:
            return line, changed
        if coach._state(changed) == old:
            return line, state
        if changed["move"] == "opening" and changed["topic"] != old["topic"] and (
                coach._NEXT.fullmatch(key) or coach._RU_SKIP.fullmatch(key) or
                key in ("новая тема", "другая тема", "смени тему", "следующий вопрос")):
            p.update(turn=0, afterUnclear=False)
            p["samples"] = []
            return prompt(changed, language), changed
        if _needs_english(text, language):
            return _english_scaffold(text, state), state
        if old["move"] == "compare":
            changed["topic"] = old["topic"]
        p["turn"] += 1
        _remember(p, text)
        import real_ai_engine
        if real_ai_engine.is_live_mode() and len(text.strip()) > 1:
            ai_reply = real_ai_engine.generate_examiner_reply(
                text,
                phase="interview",
                topic=state["topic"],
                turn_idx=p["turn"] - 1,
                history=p["samples"],
                language=language
            )
            if ai_reply:
                if p["turn"] >= 3:
                    card_prompt, _ = _set_part(changed, 2, language)
                    return ai_reply + " " + card_prompt, changed
                return ai_reply, changed
        if p["turn"] >= 3:
            return _set_part(changed, 2, language)
        return prompt(changed, language), changed
    if len(text) <= 400 and (coach.is_question(text) or state["goal"]):
        line, changed = coach.continue_session(text, state, language=help_language)
        if line is not None:
            changed["practice"] = p
            if state["goal"] and not changed["goal"]:
                return prompt(changed, language), changed
            return line, changed
        return None, state
    if _needs_english(text, language):
        return _english_scaffold(text, state), state
    if phase in ("preparation", "longTurn"):
        import real_ai_engine
        if real_ai_engine.is_live_mode() and (coach.is_question(text) or re.search(r"\b(why|what|how|where|who|где|что|почему|зачем|как|ответь|почему не)\b", text, re.I)):
            ai_reply = real_ai_engine.generate_examiner_reply(
                text,
                phase=phase,
                topic=state["topic"],
                turn_idx=p["turn"],
                history=p["samples"],
                language=help_language
            )
            if ai_reply:
                return ai_reply, state
        if not coach._LANGUAGE.search(text) or coach._HESITATION.fullmatch(key) or key in {"не знаю", "да", "нет"}:
            cue = _card(state, help_language)[1][0]
            return ("Начни с первого пункта — " if help_language == "ru" else "Try starting with ") + cue + ".", state
        p["phase"] = "longTurn"
        p["longAnswer"] = " ".join(filter(None, (p["longAnswer"], text.strip())))[:6000]
        return "", state
    if phase == "discussion":
        if not coach._LANGUAGE.search(text) or coach._HESITATION.fullmatch(key) or key in {"не знаю", "да", "нет"}:
            return ("Выбери точку зрения и назови одну причину." if help_language == "ru" else
                    "Start with your own view. What is one reason for it?"), state
        _remember(p, text)
        p["turn"] += 1
        import real_ai_engine
        if real_ai_engine.is_live_mode() and len(text.strip()) > 1:
            if p["turn"] >= 3:
                p["phase"] = "complete"
                return _feedback(state, language), state
            ai_reply = real_ai_engine.generate_examiner_reply(
                text,
                phase="discussion",
                topic=state["topic"],
                turn_idx=p["turn"] - 1,
                history=p["samples"],
                language=language
            )
            if ai_reply:
                return ai_reply, state
        if p["turn"] >= 3:
            p["phase"] = "complete"
            return _feedback(state, language), state
        return prompt(state, language), state
    return _feedback(state, help_language) + " " + prompt(state, language), state
