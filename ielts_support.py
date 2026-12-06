"""Recognise short requests about the exam or the current question, in either language."""
import re

from speaking_coach import _GOAL_LEADING


_GRAMMAR_RULES = (
    (r"\b(?:I am|I'm) agree\b", "I agree", "Agree is already a verb.", "Agree уже глагол, поэтому am здесь лишнее."),
    (r"(?:(?:^|[.!?,;])\s*|\b(?:because|and|but|that|so)\s+)(?P<phrase>people is)\b",
     "people are", "People takes a plural verb here.", "People здесь во множественном числе, поэтому нужно are."),
    (r"\b(?P<subject>he|she|it) don't\b", r"\g<subject> doesn't", "In the present simple, he, she and it take doesn't.",
     "В present simple с he, she и it нужно doesn't."),
    (r"\byou is\b", "you are", "You takes are in the present tense.", "В настоящем времени с you нужно are."),
    (r"\byou (looks|sounds) (?:just )?like\b", None, "With you, the verb has no final s.", "С you к глаголу не добавляется s."),
    (r"\b(?:I|we|you|they|he|she) (?P<phrase>goed)\b", "went", "Go has an irregular past tense.",
     "Went — форма прошедшего времени глагола go."),
    (r"\b(?P<phrase>did you got)\b", "did you get", "Did already marks the past, so get stays in its base form.",
     "Did уже указывает на прошлое, поэтому после него нужна начальная форма get."),
    (r"(?:^|[.!?]\s+)(?P<phrase>how you got) (?:that|the|your) scar\b", "How did you get",
     "In a direct past-tense question, put did before you and use get.", "В прямом вопросе о прошлом поставь did перед you и используй get."),
    (r"\bdepend of\b", "depend on", "Depend takes the preposition on.", "После depend нужен предлог on."),
    (r"\bdiscuss about\b", "discuss", "The topic goes directly after discuss.", "Тема ставится сразу после discuss."),
    (r"\bexplain me\b(?!\s+to\b)", "explain to me", "Use to before the person receiving the explanation.",
     "Человек, которому объясняют, указывается с предлогом to."),
    (r"\bmore better\b", "better", "Better already expresses a comparison.", "Better уже сравнительная степень."),
    (r"\bmore easier\b", "easier", "Easier already expresses a comparison.", "Easier уже сравнительная степень."),
    (r"\blisten music\b", "listen to music", "Use to before the thing you listen to.", "После listen перед названием того, что слушаешь, нужен to."),
)
_QUOTED_EXAMPLE = re.compile(r'''«[^»]*»|“[^”]*”|"[^"]*"|(?<!\w)'[^']+'(?!\w)''')


def _grammar_edit(wording):
    for pattern, replacement, en, ru in _GRAMMAR_RULES:
        match = re.search(pattern, wording, re.I)
        if not match:
            continue
        wrong = match.groupdict().get("phrase") or match[0]
        right = match.expand(replacement) if replacement else re.sub(r"(look|sound)s", r"\1", wrong, flags=re.I)
        if re.search(r"\b(?:sorry|I mean|rather|I meant|actually)\b", wording[match.end():], re.I) and re.search(
                rf"\b{re.escape(right)}\b", wording[match.end():], re.I):
            continue
        span = match.span("phrase") if "phrase" in match.groupdict() else match.span()
        return span, right, en, ru


def grammar_note(answer, language):
    """Explain one visible error. Quoted examples and an immediate self-repair are not mistakes to flag."""
    wording = _QUOTED_EXAMPLE.sub(" ", answer.replace("’", "'"))
    if edit := _grammar_edit(wording):
        (start, end), right, en, ru = edit
        wrong = wording[start:end]
        return (f'Вместо «{wrong}» скажи «{right}». {ru}' if language == "ru" else
                f'Try “{right}” in place of “{wrong}”. {en}')
    return ""


_CHECK_SENTENCE = re.compile(
    r"(?:(?:did i (?:say|phrase|word) (?:that|it|this) (?:right|correctly)|"
    r"(?:is|was) (?:that|this|it|my (?:sentence|grammar)) (?:grammatically )?(?:right|correct)|"
    r"(?:can|could) you (?:correct|check) (?:that|my (?:sentence|grammar|last answer)))|"
    r"(?:правильно ли я сказал[аи]?|я (?:это )?правильно сказал[аи]?|"
    r"(?:это |так )?правильно|как (?:это |так )?(?:правильно|лучше) сказать|"
    r"(?:(?:можешь|помоги) )?(?:исправить|проверить|исправь|проверь) (?:мою|мо[её]|мой) (?:фразу|предложение|ответ)))", re.I)

_FINISHED_TIME = r"(?:yesterday|last (?:night|week|weekend|month|year))"


def _simple_verb_edit(sentence):
    """Check one finite verb in a simple declarative sentence the learner asked us to correct."""
    from english_rephrase import PAST, VERBS, verb_form
    match = re.fullmatch(rf"(?:(?P<time>{_FINISHED_TIME})[, ]+)?(?P<subject>I|we|you|they|she|he|it|"
                         r"(?:my|your|his|her|the|our) (?:mother|father|sister|brother|cousin|uncle|aunt|friend|"
                         r"neighbou?r|teacher|grandmother|grandfather|son|daughter)) (?P<verb>[a-z]+)(?P<rest>(?: [^.!?;]+)?)[.!]?",
                         sentence, re.I)
    if not match:
        return None
    verb = match["verb"].lower()
    if re.search(r"\b(?:and|or|but|if|since|until|before|after|when|by yesterday)\b", match["rest"], re.I):
        return None
    if match["time"] or re.search(rf"\b{_FINISHED_TIME}$", match["rest"], re.I):
        if verb in {"have", "has"}:
            participle = re.match(r"\s+([a-z]+)\b", match["rest"], re.I)
            word = participle[1].lower() if participle else ""
            base = {"gone": "go", "seen": "see", "written": "write", "done": "do", "taken": "take",
                    "spoken": "speak", "driven": "drive", "given": "give", "eaten": "eat", "flown": "fly"}.get(word)
            form = verb_form(word) if word.endswith("ed") else None
            if not (base or word in PAST or form and form[1] == "past"):
                return None
            past = next((form for form, lemma in PAST.items() if lemma == base), word)
            span = (match.start("verb"), match.start("rest") + participle.end())
        else:
            past = next((form for form, base in PAST.items() if base == verb), None)
            span = match.span("verb")
        if past:
            return (span, past, "Use the past simple for this finished past event.",
                    "Для события, которое уже закончилось в указанное время, подходит past simple.")
    elif verb in VERBS and verb not in {"put", "read", "let", "set", "cut"} and match["subject"].lower() not in {"i", "we", "you", "they"}:
        if verb == "have":
            right = "has"
        elif re.search(r"[^aeiou]y$", verb):
            right = verb[:-1] + "ies"
        else:
            right = verb + ("es" if verb.endswith(("s", "sh", "ch", "x", "z", "o")) else "s")
        return match.span("verb"), right, "The singular subject needs a third-person verb here.", "Здесь подлежащее в третьем лице единственного числа."


def sentence_feedback(text, previous, language):
    """Resolve an explicit grammar check to the learner's quoted, spoken or preceding sentence."""
    words = text.strip(" !?.").replace("’", "'")
    if len(words) > 400:
        return None
    choice = re.fullmatch(r"(?:как (?:лучше|правильно) сказать(?: по-английски)?|"
                          r"which (?:sentence|form|one) is (?:right|correct)|should i say)[:, ]+"
                          r"(.+?)\s+(?:или|or)\s+(.+?)(?:[?.!]+\s*(?:почему|why))?", words, re.I)
    if choice:
        versions = [s.strip(' .,?!«»“”"') for s in choice.groups()]
        for index, version in enumerate(versions):
            if edit := _grammar_edit(version) or _simple_verb_edit(version):
                (start, end), right, en, ru = edit
                fixed = version[:start] + right + version[end:]
                if fixed.casefold() == versions[1-index].casefold():
                    return f'Лучше «{fixed}». {ru}' if language == "ru" else f'Use “{fixed}”. {en}'
        return None
    example = ""
    quotes = list(_QUOTED_EXAMPLE.finditer(words))
    if len(quotes) == 1:
        quote = quotes[0]
        before, after = words[:quote.start()].strip(" ,:"), words[quote.end():].strip(" .,!?—")
        if (re.fullmatch(r"(?:is|was)", before, re.I) and
                re.fullmatch(r"(?:grammatically )?(?:correct|right)", after, re.I)
                or re.fullmatch(r"(?:is it (?:correct|right) to say|правильно ли (?:сказать|говорить))", before, re.I) and not after
                or _CHECK_SENTENCE.fullmatch(after) and re.fullmatch(
                    r"(?:i (?:just )?said|я (?:(?:вчера|только что) )?сказал[аи]?)?", before, re.I)):
            example = quote[0][1:-1]
    elif not quotes:
        prefix = re.match(r"^(?:is it (?:correct|right) to say|правильно ли (?:сказать|говорить)|"
                          r"(?:(?:can|could) you |please )?(?:fix|check|correct) my (?:sentence|grammar|wording)|"
                          r"(?:исправь|проверь) мо[юёей]+ (?:фразу|предложение|ответ))[, :]+", words, re.I)
        if prefix:
            example = words[prefix.end():]
        elif _CHECK_SENTENCE.fullmatch(words):
            example = previous
            if not example and re.search(r"my|say|phrase|grammar|мо[юёей]|сказал", words, re.I):
                return ("Какую английскую фразу ты хочешь проверить?" if language == "ru" else
                        "Which English sentence would you like me to check?")
        elif suffix := _CHECK_SENTENCE.search(words):
            if suffix.end() == len(words) and suffix.start() > 0 and words[suffix.start()-1] in " .!?,":
                example = words[:suffix.start()].strip(" .,!?")
    example = example.strip()
    if not example or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 .,;:!?'-]{1,398}", example):
        return None
    if edit := _grammar_edit(example) or _simple_verb_edit(example):
        (start, end), right, en, ru = edit
        corrected = example[:start] + right + example[end:]
        corrected = corrected[0].upper() + corrected[1:]
        return (f'Можно сказать «{corrected.rstrip(".")}». {ru}' if language == "ru" else
                f'You can say “{corrected.rstrip(".")}”. {en}')
    return ("Я не нашёл конкретной грамматической ошибки в этой фразе." if language == "ru" else
            "I couldn't identify a specific grammar error in that sentence.")


_HINT = re.compile(
    r"(?:give me |could i (?:get|have) |can i (?:get|have) |(?:can|could|would) you give me )?(?:a |another )?(?:small |quick )?(?:hint|clue)"
    r"|how (?:could|can|should|do) i (?:begin|start)(?: (?:this|my|the) (?:answer|response|story))?"
    r"|(?:can you |could you )?(?:help me (?:get started|start)|give me (?:an example|a starting point))"
    r"|(?:can you |could you |would you )?(?:rephrase|explain) (?:this|that|the question)(?: for me| in (?:simpler|other) words)?"
    r"|(?:can you |could you )?put (?:it|that) (?:in (?:other|simpler) words|another way)"
    r"|i (?:didn't|did not) (?:quite )?(?:catch|understand) (?:that|the question)"
    r"|(?:можно(?: мне)?|дай(?:те)?(?: мне)?|хочу|нужна|нужен|можешь дать(?: мне)?) (?:небольш\w+ |маленьк\w+ |коротк\w+ )?(?:подсказк\w+|пример)"
    r"|(?:как|с чего) (?:мне |лучше |можно )?(?:начать|начинать)(?: (?:отвечать|(?:свой |мой )?(?:ответ|рассказ)))?"
    r"|(?:я )?(?:не (?:совсем |очень )?(?:понял[аи]?|понимаю)|неясно)[, ]+(?:что|о чем|как) .+"
    r"|(?:что от меня (?:требуется|нужно)|что мне (?:нужно |надо )?(?:рассказать|сказать|делать|ответить))"
)
_SPEED = re.compile(
    r"(?:(?:please |(?:can|could|would) you (?:please )?)?(?:say (?:it|that)(?: again)?|repeat(?: that| the question)?|speak|talk|read(?: it| that)?)(?: (?:a (?:little|bit)|slightly|much))? "
    r"(?P<en>more slowly|slower|slowly|at (?:your |a )?(?:normal|usual) (?:pace|speed))"
    r"|(?:(?:можно|можешь|мог бы ты) )?(?:(?:говори(?:ть|те)?|поговори|повтори(?:ть|те)?|скажи(?:те)?|прочитай(?:те)?) (?:это |вопрос )?)?(?:немного |чуть |чуть-чуть )?"
    r"(?P<ru>помедленнее|медленнее|медленно|в (?:обычном|нормальном) темпе))"
)
_LISTENING_DIFFICULTY = re.compile(
    r"(?:(?:я )?(?:правда |так и |плохо |совсем )*(?:не (?:расслышал[аи]?|услышал[аи]?|понял[аи]?))"
    r"|i (?:didn't|did not|couldn't|could not) (?:quite )?(?:hear|catch|follow|understand)"
    r"|i found (?:that|(?:your|the) (?:last )?(?:answer|question|explanation)) (?:confusing|unclear))\b"
)
_REPEAT_CURRENT = re.compile(
    r"(?:(?:не мог(?:ла)? бы ты|можешь|можно|давай) )?(?:повтори(?:шь|те|ть)?|скажи(?:те)? еще раз)"
    r"(?: (?:мне |тот же |свой |этот |последний )?(?:вопрос|это|начало))?(?: еще раз)?"
    r"|(?:(?:can|could|would) you )?(?:repeat(?: (?:that|it|your question|the (?:last )?question))?"
    r"|ask (?:me )?(?:it|that|the question)(?: once more| again)|say (?:that|it) (?:again|once more))"
)
_TOPIC = re.compile(
    r"(?:(?:(?:could|can|shall) we|let's|i(?:'d| would) (?:like|rather) to|i'd rather) "
    r"(?:(?:change|switch) (?:the )?(?:topic|subject)s? and )?(?:talk about|practise|practice|discuss|switch to)|"
    r"(?:давай(?:те)?|можем(?: ли мы)?|можно|хочу) (?:(?:сменить|сменим|поменять|поменяем) тему и )?"
    r"(?:поговорим|поговорить|обсудим|обсудить|перейд[её]м|перейти)(?: о| об| про| к)?) (.+?)(?: instead)?")
_TOPICS = {"travel": r"travel(?:ling|ing)?|holidays?|trips?|путешеств\w*|поездк\w*",
           "sport": r"sports?|fitness|спорт\w*", "free time": r"hobbies|leisure|free time|хобби|увлечени\w*|досуг\w*",
           "home": r"(?:my )?(?:neighbou?rhood|hometown|city|home)|район\w*|город\w*|дом\w*",
           "learning": r"(?:learning|education|studying|skills?)|уч[её]б\w*|образовани\w*|навык\w*",
           "people": r"(?:my )?(?:friendships?|friends|family)|люд\w*|друз\w*|семь\w*|дружб\w*"}


_SUBJECTS = {
    "music": (r"music|songs?|музык\w*|песн\w*", "Какую песню ты слушал в последнее время?", "What song have you had on repeat lately?"),
    "books": (r"books?|reading|книг\w*|чтени\w*", "Какая книга запомнилась тебе в последнее время?", "What have you enjoyed reading lately?"),
    "films": (r"(?:the )?(?:cinema|movies?|films?)|кино|фильм\w*", "Какой фильм тебе хочется пересмотреть?", "Which film would you like to watch again?"),
    "food": (r"food|cooking|meals?|ед[аеуы]|готовк\w*|кулинари\w*", "Что ты любишь готовить дома?", "What do you enjoy making at home?"),
    "animals": (r"(?:my )?(?:pets?|animals?)|питомц\w*|животн\w*", "С каким животным тебе доводилось проводить время?", "What animal have you spent time around?"),
    "art": (r"art|photography|painting|рисовани\w*|фотографи\w*|искусств\w*", "Какую работу тебе запомнилось делать или рассматривать?", "What is one piece you remember making or looking at?"),
}


def requested_topic(key):
    match = _TOPIC.fullmatch(_GOAL_LEADING.sub("", key))
    if match:
        for subject, (forms, _, _) in _SUBJECTS.items():
            if re.fullmatch(forms, match[1]):
                return "free time", subject
        return next(((topic, "") for topic, forms in _TOPICS.items() if re.fullmatch(forms, match[1])), None)
    return None


def subject_question(subject, language):
    return _SUBJECTS[subject][1 if language == "ru" else 2] if isinstance(subject, str) and subject in _SUBJECTS else ""


def intent(key):
    if re.fullmatch(r"(?:(?:can|could|would) you )?(?:please )?tell me about (?:the )?ielts speaking(?: test)?", key):
        return "format"
    key = _GOAL_LEADING.sub("", key)
    # A final direct question still belongs to the learner after a remark about
    # volume, distractions or the last explanation. A quoted line belongs to its speaker.
    last_sentence = re.split(r"[.!?;]+\s*", key)[-1].strip()
    requested_repeat = re.sub(r"\b(?:пожалуйста|please)\b[ ,]*", "", last_sentence).strip(" ,")
    if _REPEAT_CURRENT.fullmatch(requested_repeat):
        return "resume"
    # A listener can first say what went wrong and then ask for an adjustment.
    # Keep personal stories containing dialogue as answers to the interview.
    if _LISTENING_DIFFICULTY.match(key):
        parts = re.split(r"[.!?;]+\s*|,\s*(?=(?:можно|можешь|повтори|please|could|can|would)\b)", key)
        if len(parts) > 1 and parts[-1].strip():
            key = parts[-1].strip()
    key = re.sub(r"[, ]+(?:please|пожалуйста)$", "", key)
    key = " ".join(key.replace(",", " ").split())
    key = re.sub(r"\b(?:please|пожалуйста)\b\s*", "", key).strip()
    if re.fullmatch(r"(?:(?:can|could|would) you )?slow down(?: (?:a bit|a little))?", key):
        return "slower"
    if re.fullmatch(r"(?:(?:can|could|shall) we|(?:can|could|would) you) go (?:over|through) "
                    r"(?:it|that|the question)(?: once (?:more|again)| again)?", key):
        return "hint"
    speed = _SPEED.fullmatch(key)
    if speed:
        return "normal" if re.search(r"normal|usual|обычном|нормальном", speed[0]) else "slower"
    if re.fullmatch(r"(?:(?:can|could|would) you )?(?:show|give)(?: me)? (?:a |an )?(?:sample|model|example) answer"
                    r"(?: (?:to|for) (?:this|that|the current) (?:question|task|card))?|"
                    r"(?:дай|покажи|приведи|можно(?: ли)?(?: мне)?) (?:мне )?(?:пример|образец) ответа"
                    r"(?: на (?:этот вопрос|это задание|эту карточку))?", key):
        return "example"
    if _HINT.fullmatch(key):
        return "hint"
    if re.search(r"\b(?:ielts|айелтс|айлтс)\b", key) and re.search(
            r"^(?:как (?:мне |лучше )?(?:готовиться|подготовиться)|подготовь(?:те)? меня|хочу (?:подготовиться|сдать)|"
            r"how (?:can|do|should) i (?:prepare|practi[sc]e)|help me (?:prepare|practi[sc]e)|"
            r"i (?:want|would like) to (?:prepare for|practi[sc]e)|i(?:'m| am) preparing for)", key):
        return "practise"
    if re.fullmatch(r"(?:привет )?(?:как (?:твои |у тебя )?дела|как настроение|как поживаешь|как ты)", key):
        return "greeting"
    if re.fullmatch(r"(?:я (?:все еще |немного |очень |сильно )*(?:волнуюсь|нервничаю|стесняюсь)|"
                    r"i(?:'m| am| feel) (?:still |a little |a bit |very |quite )*(?:nervous|anxious))"
                    r"(?: (?:перед экзаменом|говорить(?: по-английски)?|about (?:the exam|speaking(?: english)?)))?", key):
        return "nervous"
    if re.fullmatch(r"(?:where (?:were we|did we (?:stop|leave off))|где мы остановились|на чем мы остановились)", key):
        return "resume"
    part = r"(?:part [123]|part (?:one|two|three)|част[ьи] [123]|(?:перв\w+|втор\w+|треть\w+) част\w+)"
    if re.fullmatch(
        rf"(?:(?:can|could|may) i|am i allowed to) (?:write|take|make|use|look at) (?:some |my )?notes"
        rf"(?: (?:during|in|for|before) (?:the )?(?:{part}|test|speaking test|long turn|monologue))?|"
        rf"how (?:long|much (?:preparation )?time) (?:do i (?:get|have|need)|is (?:there|allowed))"
        rf"(?: (?:for preparation|to (?:prepare|plan)(?: my answer)?|for (?:my )?notes))"
        rf"(?: (?:in|for|before) {part})?|"
        rf"(?:можно(?: ли| мне)?|могу (?:ли )?я) (?:делать|сделать|писать|записывать|использовать) "
        rf"(?:заметки|пометки|ключевые слова)(?: (?:в|на|перед|во время) .{{1,40}})?|"
        rf"сколько (?:у меня |дают |дается |есть )?(?:времени|минут\w*|секунд\w*)"
        rf"(?: (?:дают|дается|есть|выделяют))? на подготовку(?: (?:к|в|для) .{{1,35}})?", key):
        return "notes"
    if re.fullmatch(
        r"how long (?:is|does) (?:the |my )?(?:whole |entire )?(?:ielts(?: speaking)?(?: test)?|speaking (?:test|exam)|test|exam)(?: last| take)?|"
        r"сколько (?:времени )?(?:длится|занимает|идет) (?:весь )?(?:устный )?(?:экзамен|тест|ielts)(?: speaking| по говорению)?", key):
        return "test duration"
    if re.fullmatch(
        rf"how long (?:should|can|do|am) i (?:speak(?: for)?|talk(?: for)?|answer|supposed to speak)(?: (?:in|for) {part})?|"
        rf"how long should (?:my|the) (?:answer|monologue|long turn) (?:be|last)(?: (?:in|for) {part})?|"
        rf"(?:сколько (?:времени )?|как долго )(?:мне |я )?(?:нужно |надо |можно |должен |должна )?(?:говорить|отвечать)"
        rf"(?: (?:в|на) {part})?", key):
        return "duration"
    if re.match(r"^(?:(?:can|may|could) i|am i allowed to) (?:talk about|speak about|describe) |"
                r"^(?:можно(?: ли| мне)?|могу (?:ли )?я) (?:говорить (?:о|об|про)|рассказать (?:о|об|про)|отвечать про) ", key):
        return "topic choice"
    if re.fullmatch(r"(?:what(?:'s| is) (?:my|the) (?:ielts )?(?:speaking )?band(?: score)?|"
                    r"what (?:ielts )?band (?:would|did|do|can) i (?:get|receive)|"
                    r"(?:какой|сколько) (?:у меня |мне )?(?:балл\w*|оценк\w*)(?: (?:я |бы я )?(?:получ\w*|наб\w*))?(?: за (?:мой )?ответ)?)", key):
        return "band"
    if re.fullmatch(
        r"how (?:am i|is (?:my |the |an? )?(?:answer|speaking|performance|test)|is ielts(?: speaking)?|"
        r"are (?:we|speaking answers|candidates|my answers)) (?:assessed|marked|graded|scored)(?: (?:in|on|for) (?:the )?(?:test|exam|ielts(?: speaking)?))?|"
        r"what (?:are|is) (?:the |my )?(?:ielts(?: speaking)? )?(?:(?:assessment|marking|grading|scoring|band) )?criteria"
        r"(?: (?:for|in) (?:the )?(?:speaking(?: test)?|ielts(?: speaking)?))?|"
        r"what (?:does|will) (?:the |my |an? )?examiner (?:assess|mark|grade|look for|listen for)(?: in (?:my|an?) answers?)?|"
        r"(?:how (?:does|will) (?:the |my )?examiner (?:mark|grade|assess) (?:me|my (?:answer|speaking)))|"
        r"(?:как|по каким критериям|за что) (?:меня |мой ответ |мою речь )?(?:оценивают|оценивается|оценивается ответ|оценивает экзаменатор)"
        r"(?: (?:мой ответ|ответ|на экзамене|на ielts(?: speaking)?|в ielts(?: speaking)?|ielts speaking))?|"
        r"(?:какие (?:есть )?критерии (?:оценки|оценивания)(?: (?:в |на |для )?(?:ielts(?: speaking)?|устном экзамене|ответа))?|"
        r"что (?:проверяет|оценивает) экзаменатор(?: (?:в ответе|в моем ответе|на ielts(?: speaking)?))?)", key):
        return "criteria"
    if re.fullmatch(
        rf"(?:what(?:'s| is) (?:the )?(?:format|structure) of (?:the )?(?:ielts(?: speaking)?(?: test)?|speaking test)|"
        rf"what(?:'s| is) (?:the )?ielts(?: speaking)?(?: test)?(?: format| structure)?|"
        rf"(?:explain|расскажи (?:о|про)) (?:the )?ielts speaking(?: test)?|"
        rf"how does (?:the )?ielts(?: speaking)?(?: test)? work|"
        rf"how many parts (?:does (?:the )?ielts speaking(?: test)? have|are (?:there )?in (?:the )?(?:ielts )?speaking(?: test)?)|"
        rf"what (?:happens|do (?:we|i) do|does (?:the )?examiner (?:ask|do)) (?:in|during) (?:{part}|(?:the )?(?:ielts )?speaking test)|"
        rf"what(?:'s| is) (?:the )?difference between {part} and (?:{part}|[123])|"
        rf"(?:что такое|как (?:проходит|устроен)|(?:какой формат|какая структура)(?: у)?) (?:экзамен\w* )?ielts(?: speaking)?|"
        rf"чем (?:отличается|отличаются) {part} (?:от|и) (?:{part}|[123])|"
        rf"что (?:происходит|делает экзаменатор|спрашивает экзаменатор|меня спросят) (?:в|на) (?:{part}|ielts(?: speaking)?)|"
        rf"сколько частей (?:в|у) (?:экзамен\w* )?ielts(?: speaking)?)", key):
        return "format"
    return None


def advice(kind, key, language):
    russian = language == "ru"
    if kind == "test duration":
        return ("Весь экзамен IELTS Speaking занимает 11–14 минут и состоит из трёх частей." if russian else
                "The complete IELTS Speaking test lasts 11 to 14 minutes and has three parts.")
    if kind in {"notes", "duration"}:
        if re.search(r"\b(?:part (?:2|two)|част[ьи] 2|втор\w* част\w*|monologue|long turn)\b", key):
            return ("На экзамене в Part 2 дают минуту на заметки, затем кандидат говорит одну-две минуты." if russian else
                    "In the exam, Part 2 allows one minute for notes and one to two minutes for speaking.")
        if re.search(r"\b(?:part (?:3|three)|част[ьи] 3|треть\w* част\w*)\b", key):
            return ("В Part 3 экзаменатор обсуждает с тобой тему четыре-пять минут, без отдельного времени на заметки." if russian else
                    "Part 3 is a four-to-five-minute discussion with the examiner, with no preparation time for notes.")
        if kind == "notes":
            return ("В Part 1 можно немного подумать и сразу ответить своими словами." if russian else
                    "In Part 1 you can pause briefly to think, then answer in your own words.")
        return ("На экзамене Part 1 занимает четыре-пять минут. На каждый вопрос дай прямой ответ и добавь личную деталь." if russian else
                "Part 1 lasts four to five minutes in the exam. For each question, give a direct answer and add a personal detail.")
    if kind == "criteria":
        return ("Экзаменатор оценивает беглость и связность, словарный запас, диапазон и точность грамматики и произношение. У всех четырёх критериев одинаковый вес."
                if russian else "The four equally weighted criteria are fluency and coherence, lexical resource, grammatical range and accuracy, and pronunciation.")
    return ("В Part 1 ты отвечаешь на вопросы о себе. В Part 2 получаешь карточку, минуту на подготовку и до двух минут на монолог. В Part 3 вы с экзаменатором обсуждаете более общие вопросы по этой теме."
            if russian else "In Part 1 you talk about yourself. In Part 2 you get a task card, one minute to prepare and up to two minutes to speak. In Part 3 you discuss broader questions related to the card.")


# Keep the learner's original transcript for the exam. Ignore a discourse
# interjection only when parsing a command or a request for language help.
_FILLER = re.compile(
    r"^(?:(?:ну|сэм|sam|hey)[,\s]+)*(?:бля(?:ть|дь)?|блин|ебать|сука|damn|fuck|shit)"
    r"\b[\s,!:.—–-]+", re.I)
_REQUEST_START = re.compile(
    r"^(?:как|когда|что|како\w*|мож\w*|сколько|почему|повтори|объясни|дай|говори|переведи|"
    r"начни|начать|давай|помоги|помедленнее|следующ\w*|часть|разбери|оцени|"
    r"what|when|why|where|which|how|can|could|would|is|are|should|do|does|start|"
    r"repeat|explain|help|give|speak|slow|next|part|feedback|please)\b", re.I)


def instruction_text(text):
    """Ignore interjections in the instruction parser, leaving quoted vocabulary intact."""
    remaining = text.strip()
    while match := _FILLER.match(remaining):
        remaining = remaining[match.end():]
    if not _REQUEST_START.match(remaining):
        return text
    remaining = re.sub(r"^(what|where|when|why|which|how) the (?:fuck|hell)\b", r"\1", remaining, flags=re.I)
    return re.sub(r"^(как|что|сколько|когда|почему),?\s+(?:бля(?:ть|дь)?|блин),?\s+(?=\w)",
                  r"\1 ", remaining, flags=re.I)


_SPOKEN_FOLLOWUP = re.compile(
    r"\s+(?=(?:на|в|с|о|за|из|к)\s+(?:ч[её]м|ком|кем|кого|чего|како[йм]|какую|какими?)\b"
    r"(?:\s+[а-яё-]+){0,2}\s+(?:я|мы|меня|нам|мне|в итоге|в конце концов)\b)", re.I)
_INDIRECT_LEAD = re.compile(
    r"\b(?:(?:пере)?спро(?:сил\w*|шу)|(?:пере)?спрашива\w*|узна\w*|зна(?:ю|л\w*|ть|ем|ет)|помн\w*|вспомн\w*|"
    r"забы\w*|сказа\w*|рассказ\w*|говор\w*|подум\w*|дума\w*|уточн\w*|интересова\w*|"
    r"поня\w*|выясн\w*|написа\w*|показа\w*|(?:по)?смотр\w*|провер\w*|обсуд\w*|обсужд\w*|"
    r"замет\w*|увид\w*)\b|\b(?:напомни|скажи|реши\w*)\s*$", re.I)


def account_and_question(text):
    """Separate a direct question following a story, keeping questions inside quotations in the story."""
    visible = _QUOTED_EXAMPLE.sub(lambda m: " " * len(m[0]), text)
    # For unpunctuated transcripts an explicit address supplies the boundary.
    # The story reader determines whether the suffix is a supported question.
    splits = list(re.finditer(
        r"(?:(?<=[.!?;])\s+|\s+[—–]\s+|,\s+(?=(?:so|тогда|напомни|скажи)\b)|"
        r"\s+(?=(?:so (?:who|where|why|when|how)|remind me|напомни|скажи)\b))(?:(?:so|тогда)[ ,]+)?",
        visible, re.I))
    # With neither punctuation nor an address, require a completed past action
    # followed by a question referring to the narrator. An indirect question
    # (e.g. «я забыла на чём я приехала») is part of the learner's account.
    for boundary in _SPOKEN_FOLLOWUP.finditer(visible):
        prefix = re.split(r"[.!?;]", visible[:boundary.start()])[-1]
        if (re.search(r"\b[а-яё]{2,}л(?:а|и|о)?(?:ся|сь)?\b", prefix, re.I)
                and not _INDIRECT_LEAD.search(prefix)):
            splits.append(boundary)
    if not splits:
        return None
    split = max(splits, key=lambda match: match.start())
    account = text[:split.start()].rstrip(" ,;")
    if len(account.split()) < 2 or re.search(r"\b(?:asked|wondered|спросил[аи]?|спрашивал[аи]?)\W*$", account, re.I):
        return None
    return account, text[split.end():].strip()


# Each pair illustrates a particular use; a swear word rarely has a single
# neutral substitute that fits every sentence.
_REGISTER = {
    "fucking": (
        "a strong, vulgar intensifier", "грубый усилитель, по смыслу похоже на «очень»",
        "It was fucking cold.", "It was absolutely freezing."),
    "fuck": (
        "a vulgar exclamation of frustration, or a verb for having sex",
        "грубое восклицание досады, а как глагол — грубое обозначение секса",
        "Fuck, I missed the bus!", "I was so annoyed that I missed the bus."),
    "shit": (
        "a vulgar word for excrement that can also express frustration",
        "грубое слово для «дерьмо», а ещё возглас досады",
        "Shit, I missed the bus!", "I was really frustrated when I missed the bus."),
    "damn": (
        "a mild swear word often used for emphasis", "мягкое ругательство, которое часто усиливает эмоцию",
        "It was damn hard.", "It was really tough."),
    "ебать": (
        "a strong Russian exclamation like “holy shit!” when you are surprised, or “to fuck” as a verb",
        "восклицание удивления, по-английски близко к «holy shit!», а в буквальном значении — «to fuck»",
        "Holy shit, that surprised me!", "That completely took me by surprise."),
    "блядь": (
        "a strong Russian swear word, often used like “fuck!” to express frustration",
        "резкое восклицание досады, близкое к английскому «fuck!»",
        "Fuck, I left my keys at home!", "I was annoyed with myself for leaving my keys at home."),
}
_REGISTER["блять"] = _REGISTER["блядь"]
_REGISTER_WORD = re.compile(r"\b(?:" + "|".join(_REGISTER) + r")\b", re.I)


def register_feedback(answer, language):
    """Offer an optional register observation during feedback on a candidate's answer."""
    match = _REGISTER_WORD.search(answer)
    if not match:
        return ""
    term = match[0]
    # An intensifier before an adjective is an easy register correction on
    # the candidate's own words. Other uses need a separate example.
    intensified = re.match(r"\s+(good|bad|hard|difficult|beautiful|cold|hot|funny|amazing|boring|busy|expensive|great)\b",
                           answer[match.end():], re.I)
    if term.lower() in {"damn", "fucking"} and intensified:
        phrase = answer[match.start():match.end() + intensified.end()]
        alternative = "really " + intensified[1].lower()
        return (f'«{phrase}» звучит по-дружески и грубо. Экзаменатору ту же мысль можно передать словами «{alternative}».'
                if language == "ru" else
                f'“{phrase}” is casual and sweary. You could tell the examiner “{alternative}” and keep the emphasis.')
    _, _, casual, neutral = _REGISTER[term.casefold()]
    if language == "ru":
        return (f"Ты употребил «{term}». Сравни два варианта на примере. "
                f"С друзьями можно услышать «{casual}». На экзамене естественнее «{neutral}».")
    return (f'You used “{term}”. Compare two ways of speaking. '
            f'With friends you might hear “{casual}”. In the exam you could say “{neutral}”.')


_TARGET = r"(?:the (?:word|phrase) |(?:слово|слова|выражение|фраза|фразу) )?[«“\"']?([a-zа-яё][a-zа-яё' -]{0,65}?)[»”\"']?"
_MEANING = (
    rf"(?:what does {_TARGET} mean(?: in english)?|what(?:'s| is) the meaning of {_TARGET}|define {_TARGET}|"
    rf"what do you mean by {_TARGET}|"
    rf"что (?:значит|означает) {_TARGET}|как (?:переводится|перевести) {_TARGET}|"
    rf"как (?:сказать|будет) {_TARGET} (?:по[- ]английски|на английском)|"
    rf"как (?:будет |сказать )?(?:по[- ]английски|на английском)(?: сказать)? {_TARGET})"
)
_PRONUNCIATION = (
    rf"(?:how (?:do|can|should|would) (?:i|you) pronounce {_TARGET}|how is {_TARGET} pronounced|"
    rf"(?:can|could) you pronounce {_TARGET}|как (?:правильно )?(?:произнести|произносить|читается|произносится) {_TARGET})"
)
_USAGE = re.compile(
    rf"(?:(?:can|could|should|may) i (?:use|say) {_TARGET}|is {_TARGET} (?:a (?:rude|swear) word|"
    rf"rude|vulgar|informal|appropriate|too (?:casual|informal))|is it (?:ok(?:ay)?|rude|appropriate) to say {_TARGET}|"
    rf"(?:можно|грубо|уместно)(?: ли)?(?: мне)? (?:сказать|говорить|использовать) {_TARGET}|"
    rf"(?:насколько грубо|это грубо) (?:звучит )?{_TARGET})")
_GENERAL_SWEARING = re.compile(
    r"(?:can|may|should) i (?:swear|use (?:swear words|profanity))|is (?:swearing|profanity) (?:ok(?:ay)?|allowed)|"
    r"можно(?: ли)?(?: мне)? (?:ругаться(?: матом)?|материться|(?:использовать )?мат)")
_GRAMMAR_REQUEST = re.compile(
    r"^(?:is (?:it|this) (?:grammatically )?correct|which (?:form|sentence|one) is (?:right|correct)|"
    r"what(?:'s| is) the difference between|(?:when|why|how) (?:do|should|can) (?:i|we) use|"
    r"(?:explain|how do i use) (?:the )?(?:past|present|future)|"
    r"почему (?:здесь|мы говорим|нужно|правильно)|как (?:правильно сказать|использовать)|"
    r"(?:в чем разница|какая разница) между|когда (?:использовать|употреблять)|"
    r"какой вариант (?:правильный|верный)|правильно ли (?:сказать|говорить))\b")


def _pronunciation_tip(term, russian):
    if term == "grew up":
        return ("В «grew up» протяни гласную в «grew», как в слове «blue». Затем коротко скажи «up». "
                "Попробуй слитно «I grew up in Almaty»." if russian else
                '“Grew” rhymes with “blue”. Link the long vowel to the short vowel in “up”. Try “I grew up in Almaty”.')
    import pronunciation
    parts = term.split()
    entries = pronunciation._dictionary()
    if not 1 <= len(parts) <= 4 or not all(part in entries for part in parts):
        return None
    tips = []
    for word in parts:
        card = pronunciation.articulation_card(word)
        if russian:
            syll = f"слог {card['stressedSyllable']} из {card['syllableCount']}" if card["syllableCount"] > 1 else "1 слог"
            sound_note = f" ({card['soundTips'][0]})" if card["soundTips"] else ""
            tips.append(f"«{word}» {card['ipa']} — по-русски примерно [{card['ruGuide']}], ударение: {syll}.{sound_note}")
        else:
            if card["syllableCount"] == 1:
                tips.append(f"“{word}” {card['ipa']} is one syllable.")
            else:
                tips.append(f"In “{word}” {card['ipa']}, stress syllable {card['stressedSyllable']} of {card['syllableCount']}.")
    if tips:
        return " ".join(tips) + (f' Повтори за мной «{term}».' if russian else f' Say “{term}” with me.')
    return None


def wording_for_story(text, previous, language):
    """Offer a phrase for the last answer when no particular word was supplied."""
    key = instruction_text(text).strip(" .?!").casefold().replace("’", "'")
    key = re.sub(r"\s+(?:вместе с тобой|с твоей помощью|вместе|пожалуйста)$", "", key)
    if not re.fullmatch(r"(?:(?:я бы|лучше|давай|пожалуйста|тогда|вместо этого|just|please|then)[, ]+)*"
                        r"(?:(?:(?:можешь |можно )?(?:помоги|помочь|поможешь) (?:мне )?)?(?:подобрать|подобрал[аи]?|подбер[её]м|найти|выбрать) "
                        r"(?:(?:нужные|подходящие|английские) )*(?:слова|выражения)(?: (?:по-английски|на английском))?|"
                        r"(?:can you |could you )?help me (?:find the (?:right |english )?words|"
                        r"(?:say|put) (?:that|it|this) in english))", key):
        return None
    frames = (
        (r"\b(?:боюсь|боится|боятся|боял\w*|afraid|scared)\b", "be afraid of …", "испытывать страх перед чем-то"),
        (r"\b(?:раньше|когда-то|used to)\b", "I used to …", "раньше я обычно…"),
        (r"\b(?:вместо|instead of)\b", "instead of …", "вместо чего-то"),
        (r"\b(?:чтобы|так как|потому что|because)\b", "The reason is that …", "причина в том, что…"),
        (r"\b(?:сначала|сперва|at first|потом)\b", "At first …, then …", "сначала…, а потом…"),
        (r"\b(?:впервые|first time)\b", "It was my first time …", "я впервые попробовал…"),
    )
    for trigger, phrase, meaning in frames:
        if re.search(trigger, previous, re.I):
            return (f"Для твоей мысли подойдёт «{phrase}» — «{meaning}». Попробуешь закончить фразу?"
                    if language == "ru" else f"For the idea you just described, try “{phrase}”. How would you finish it?")
    return ("Какую часть своего ответа хочешь сказать по-английски? Назови слово или короткую фразу."
            if language == "ru" else "Which part of your answer would you like help wording? Give me a word or a short phrase.")


def help_request(text, language):
    """Answer an explicit question about English wording, pronunciation or register."""
    if len(text) > 400:
        return None
    key = instruction_text(text).strip(" .?!").casefold().replace("’", "'").replace("‘", "'").replace("ё", "е")
    key = _GOAL_LEADING.sub("", " ".join(key.split()))
    key = re.sub(r"\s+(?:(?:in|on|for|during) (?:the |my )?(?:ielts(?: speaking)?(?: test)?|speaking (?:test|exam))|"
                 r"(?:в|на|для) (?:моем |моего )?(?:ielts(?: speaking)?|айлтс|экзамене|экзамена))$", "", key)
    russian = language == "ru"
    short_form = re.search(r"[, ]+(?:in (?:one|a single) sentence|briefly|in simple words|"
                           r"одним предложением|коротко|вкратце)$", key)
    comparison_key = key[:short_form.start()] if short_form else key
    comparison = re.fullmatch(
        r"(?:(?:(?:can|could) you )?explain (?:the )?difference between|what(?:'s| is) the difference between|"
        r"(?:объясни (?:разницу|различие)|в чем разница) между) ['\"«“]?([a-z-]+)['\"»”]? (?:and|и) ['\"«“]?([a-z-]+)['\"»”]?"
        r"(?:[?!. ]+(?:i (?:always |often )?(?:mix them up|confuse them)|я (?:часто |всегда )?их путаю))?", comparison_key)
    if comparison:
        from conversation import MEANINGS, _glossary
        a, b = comparison.groups()
        if a != b and not short_form and a in MEANINGS and b in MEANINGS:
            return " ".join(f'«{word}» — {MEANINGS[word][0]}. Например, «{MEANINGS[word][1]}»' if russian else
                            f'“{word}” means {MEANINGS[word][0]}. “{MEANINGS[word][1]}”' for word in (a, b))
        if a != b:
            meanings = [MEANINGS[word][0] if word in MEANINGS else _glossary().get(word) for word in (a, b)]
            if all(meanings) and meanings[0] != meanings[1]:
                return (f'Одно из значений «{a}» — «{meanings[0]}», а «{b}» — «{meanings[1]}».'
                        if russian else f'“{a}” can mean {meanings[0]}, while “{b}” can mean {meanings[1]}.')
    if re.fullmatch(r"(?:(?:как )?ты (?:слышишь|понимаешь|определяешь)|ты можешь (?:услышать|понять)) "
                    r"(?:мой тон|мою интонацию|тон моего голоса)|"
                    r"(?:how (?:do|can) you (?:hear|tell)|can you (?:hear|tell)) my (?:tone|intonation)", key):
        return ("В записи я могу заметить, где меняются высота и сила голоса. Если ты меня подкалываешь, "
                "я учитываю и слова, и эту интонацию. По одному громкому слову трудно понять, злишься ты или шутишь."
                if russian else "In a recording I can hear changes in pitch and volume. When you tease me, "
                "I use those changes along with your words. A loud word alone could be playful or serious.")
    if re.fullmatch(r"how (?:can|do|should) i (?:sound less repetitive|avoid (?:repetition|repeating myself))"
                    r"(?: in part (?:[123]|one|two|three))?|как (?:мне )?(?:не повторяться|избежать повторов)"
                    r"(?: в (?:части [123]|part [123]|третьей части))?", key):
        return ('После своей мысли добавь причину, а потом сравнение. Например, «Public parks bring people together. '
                'For instance, our neighbours meet there every Sunday». Во второй фразе развивается первая мысль.'
                if russian else
                'After your point, add a reason or a concrete example. Try “Public parks bring people together. '
                'For instance, our neighbours meet there every Sunday.” You develop the idea without repeating the opening.')
    hometown = re.fullmatch(
        r"(?:how (?:do|can|would) (?:i|you) say [«“\"']?я (?:родом )?из (.+?)[»”\"']? in english|"
        r"как (?:сказать )?(?:по-английски|на английском)(?: сказать)? [«“\"']?я (?:родом )?из (.+?)[»”\"']?|"
        r"как (?:будет|сказать) [«“\"']?я (?:родом )?из (.+?)[»”\"']? (?:по-английски|на английском))", key)
    if hometown:
        city = next(value for value in hometown.groups() if value)
        names = {"алматы": "Almaty", "астаны": "Astana", "москвы": "Moscow", "лондона": "London",
                 "парижа": "Paris", "самарканда": "Samarkand", "казани": "Kazan", "казахстана": "Kazakhstan"}
        if city in names:
            return f'Можно сказать “I\'m from {names[city]}”.' if russian else f'You can say “I\'m from {names[city]}”.'
        return ('Скажи «I’m from» и добавь название города в его обычной английской форме.'
                if russian else 'Say “I’m from” followed by the usual English form of the city name.')
    if re.fullmatch(r"how (?:can|do|should) i (?:improve|practise|practice) (?:my )?pronunciation|"
                    r"как (?:мне )?(?:улучшить|отработать) (?:мое |свое )?произношение", key):
        return ('Возьми короткую фразу из своего ответа, например «I grew up here». '
                'Произнеси её медленно, выдели голосом главное слово, затем повтори целиком в обычном темпе.'
                if russian else
                'Take a short phrase from your answer, such as “I grew up here”. Say it slowly, '
                'stress the word you want the examiner to notice, then say the whole phrase at a normal pace.')
    usage = _USAGE.fullmatch(key)
    term = next((group for group in usage.groups() if group), "") if usage else ""
    if term and term not in _REGISTER and _REGISTER_WORD.search(term):
        # “Can I say fucking beautiful?” is about register. “Can I use
        # fucking sugar in my cake?” is asking for cooking advice.
        if (re.search(r"[«“\"']|\b(?:say|слово|фразу|сказать|выражение|rude|vulgar|informal|appropriate)\b", key)
                or re.fullmatch(r"(?:fucking|damn) \w+", term)):
            return register_feedback(term, language)
    if term in _REGISTER or _GENERAL_SWEARING.fullmatch(key):
        term = term or "shit"
        _, _, casual, neutral = _REGISTER[term]
        return (f'«{term}» вполне можно услышать между друзьями. Например, «{casual}». '
                f'Экзаменатору можно сказать «{neutral}».' if russian else
                f'You might hear “{term}” between friends. For example, “{casual}” In the interview, try “{neutral}”')
    for pattern in (_PRONUNCIATION, _MEANING):
        match = re.fullmatch(pattern, key)
        if not match:
            continue
        term = next(value.strip(" '\"-") for value in match.groups() if value)
        if pattern == _PRONUNCIATION:
            return _pronunciation_tip(term, russian)
        if term in _REGISTER:
            english, translated, casual, neutral = _REGISTER[term]
            return (f'«{term}» — {translated}. С друзьями можно услышать «{casual}». Для IELTS попробуй «{neutral}».' if russian
                    else f'“{term}” is {english}. With friends you might hear “{casual}” In IELTS Speaking, try “{neutral}”')
        if term == "grew up":
            return ('«Grew up» значит «вырос» или «выросла». Например, «I grew up in Almaty».'
                    if russian else '“Grew up” is the past of “grow up”. Try “I grew up in Almaty” to talk about your childhood.')
        from conversation import MEANINGS, _glossary
        if term in MEANINGS:
            definition, example = MEANINGS[term]
            return (f'Английское определение «{term}» — «{definition}». Например, «{example}».' if russian else
                    f'“{term}” means {definition}. For example, “{example}”')
        if meaning := _glossary().get(term):
            return (f'Одно из английских значений «{term}» — «{meaning}».' if russian else
                    f'One meaning of “{term}” is “{meaning}”.')
    if _GRAMMAR_REQUEST.match(key):
        present_perfect = re.search(r"\b(?:present perfect|настоящее совершенное)\b", key)
        if present_perfect:
            return ('Для опыта без указания конкретного времени подойдёт «I have visited London». '
                    'Если называешь завершённое время, скажи «I visited London last year».' if russian else
                    'Use the present perfect for experience without a finished time, as in “I have visited London.” '
                    'With a finished time, use the past simple, as in “I visited London last year.”')
        import tutor_search
        card = tutor_search.lookup(key)
        if card["found"]:
            example = card["examples"][0]["en"]
            return card["answer"] + " " + example if russian else f'One correct example is “{example}”'
    return None


_TOPIC_EXAMPLES = {
    "home": "I'm from Almaty. From my old street you could see the mountains behind the houses.",
    "free time": "I like sketching when I've got an hour to myself. I usually draw people waiting at the bus stop.",
    "learning": "I learned to cook from my aunt. The first thing she showed me was how to make soup.",
    "people": "I spend a lot of time with my cousin. He can always make me laugh on the walk home.",
    "travel": "I remember a train trip to the mountains. The journey itself was the best part.",
    "sport": "I play volleyball with my neighbours. Our games are friendly, although everyone wants to win.",
}


def example_answer(state, language):
    """Model a personal answer to the current interview question."""
    if not state["practice"]["turn"]:
        example = _TOPIC_EXAMPLES[state["topic"]]
        return (f'Вот как можно начать по-английски. «{example}» Какие детали будут твоими?' if language == "ru" else
                f'One possible opening is “{example}” What detail would you change to make it your own?')
    import ielts_practice
    question = ielts_practice.prompt(state, "en")
    if re.search(r"\b(?:who|group|people|visitor|residents?|different|compare|than|others)\b", question, re.I):
        frame = "For someone who …, it might be easier because … . In my own experience, … ."
    elif re.search(r"\b(?:future|change|might|could)\b", question, re.I):
        frame = "At the moment, … . A few years from now, I think … because … ."
    elif re.search(r"\b(?:why|reason|what makes)\b", question, re.I):
        frame = "The main reason is … . I noticed this when … ."
    else:
        frame = "One moment that comes to mind is … . I remember it especially well because … ."
    return (f'На вопрос «{question}» попробуй начать так. «{frame}» Заполни пропуски своими деталями.'
            if language == "ru" else f'For “{question}”, try this opening and fill in your own details. “{frame}”')
