"""Recognise short requests about the exam or the current question, in either language."""
import re

from speaking_coach import _GOAL_LEADING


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
_TOPIC = re.compile(r"(?:(?:(?:could|can|shall) we|let's|i(?:'d| would) like to) (?:talk about|practise|practice|discuss)|"
                    r"(?:давай(?:те)?|можем(?: ли мы)?|можно|хочу) (?:поговорим|поговорить|обсудим|обсудить)(?: о| об| про)?) (.+?)(?: instead)?")
_TOPICS = {"travel": r"travel(?:ling|ing)?|holidays?|trips?|путешеств\w*|поездк\w*",
           "sport": r"sports?|fitness|спорт\w*", "free time": r"hobbies|leisure|free time|хобби|увлечени\w*|досуг\w*",
           "home": r"(?:my )?(?:neighbou?rhood|hometown|city|home)|район\w*|город\w*|дом\w*",
           "learning": r"(?:learning|education|studying|skills?)|уч[её]б\w*|образовани\w*|навык\w*",
           "people": r"(?:my )?(?:friendships?|friends|family)|люд\w*|друз\w*|семь\w*|дружб\w*"}


def requested_topic(key):
    match = _TOPIC.fullmatch(_GOAL_LEADING.sub("", key))
    if match:
        return next((topic for topic, forms in _TOPICS.items() if re.fullmatch(forms, match[1])), None)
    return None


def intent(key):
    if re.fullmatch(r"(?:(?:can|could|would) you )?(?:please )?tell me about (?:the )?ielts speaking(?: test)?", key):
        return "format"
    key = _GOAL_LEADING.sub("", key)
    key = re.sub(r"[, ]+(?:please|пожалуйста)$", "", key)
    key = " ".join(key.replace(",", " ").split())
    key = re.sub(r"\b(?:please|пожалуйста)\b\s*", "", key).strip()
    if re.fullmatch(r"(?:(?:can|could|would) you )?slow down(?: (?:a bit|a little))?", key):
        return "slower"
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
    if re.fullmatch(r"(?:я (?:немного |очень |сильно )?(?:волнуюсь|нервничаю)|i(?:'m| am| feel) (?:a little |a bit |very )?(?:nervous|anxious))(?: (?:перед экзаменом|about (?:the exam|speaking)))?", key):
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


def advice(kind, phase, language):
    russian = language == "ru"
    if kind == "test duration":
        return ("Весь экзамен IELTS Speaking занимает 11–14 минут и состоит из трёх частей." if russian else
                "The complete IELTS Speaking test lasts 11 to 14 minutes and has three parts.")
    if kind == "notes":
        return ("В Part 2 есть минута на подготовку. Можно записать несколько ключевых слов по карточке. Затем говори одну-две минуты."
                if russian else "In Part 2 you have one minute to prepare. You can jot down keywords from the card. Then speak for one to two minutes.")
    if kind == "duration":
        if phase in ("preparation", "longTurn"):
            return ("Для монолога в Part 2 у тебя одна-две минуты." if russian else "Aim to speak for one to two minutes in Part 2.")
        return ("В первой и третьей частях весь разговор с экзаменатором занимает по четыре-пять минут. В отдельном ответе успей выразить мысль и пояснить её."
                if russian else "Parts 1 and 3 each last four to five minutes in the exam. For this question, give your idea and develop it with a detail.")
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
        vowels = [phone for phone in entries[word].split() if phone[-1:].isdigit()]
        stressed = next((n for n, vowel in enumerate(vowels, 1) if vowel.endswith("1")), None)
        if len(vowels) == 1:
            tips.append(f'«{word}» произносится в один слог.' if russian else f'“{word}” is one syllable.')
        elif stressed:
            tips.append(f'«{word}» — слогов {len(vowels)}, под ударением слог номер {stressed}.' if russian else
                        f'In “{word}”, stress syllable {stressed} of {len(vowels)}.')
    if tips:
        return " ".join(tips) + (f' Повтори за мной «{term}».' if russian else f' Say “{term}” with me.')
    return None


def help_request(text, language):
    """Answer an explicit question about English wording, pronunciation or register."""
    if len(text) > 400:
        return None
    key = instruction_text(text).strip(" .?!").casefold().replace("’", "'").replace("‘", "'").replace("ё", "е")
    key = _GOAL_LEADING.sub("", " ".join(key.split()))
    key = re.sub(r"\s+(?:(?:in|on|for|during) (?:the |my )?(?:ielts(?: speaking)?(?: test)?|speaking (?:test|exam))|"
                 r"(?:в|на|для) (?:моем |моего )?(?:ielts(?: speaking)?|айлтс|экзамене|экзамена))$", "", key)
    russian = language == "ru"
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


# Short examples for the current practice topic. A pupil can change the
# details without memorising a full monologue.
_TOPIC_EXAMPLES = {
    "home": ("I'm from Almaty. From my old street you could see the mountains behind the houses.",
             "There's a small park behind our library. I meet my sister there on Sundays because the benches are quiet enough for a proper conversation.",
             "Some areas have more public space because councils invest in parks. In my neighbourhood, even two benches gave people somewhere to meet."),
    "free time": ("I like sketching when I've got an hour to myself. I usually draw people waiting at the bus stop.",
                  "Last Saturday I took my sketchbook to a café with a friend. We drew the same street, and our pictures turned out completely different.",
                  "People sometimes give up hobbies when their working hours change. An evening class that starts at six can become impossible to attend."),
    "learning": ("I learned to cook from my aunt. The first thing she showed me was how to make soup.",
                 "I taught myself to cook after moving out. My first soup was far too salty, so my aunt taught me to taste it as I went along.",
                 "Adults learn more easily when they can use a skill right away. My driving lessons made more sense once I had a trip to plan."),
    "people": ("I spend a lot of time with my cousin. He can always make me laugh on the walk home.",
               "My cousin and I live on the same street. Once, when I missed my bus, he walked the whole way home with me just to keep me company.",
               "A small habit often keeps a friendship going. For example, my friend abroad sends a voice message every Friday."),
    "travel": ("I remember a train trip to the mountains. The journey itself was the best part.",
               "We took a train to a mountain village. When it stopped unexpectedly, a passenger shared her picnic with us. I still remember her kindness.",
               "Visitors notice unfamiliar things first. A resident might walk past the market every day, while a visitor spends an afternoon there."),
    "sport": ("I play volleyball with my neighbours. Our games are friendly, although everyone wants to win.",
              "Last summer our neighbours organised a volleyball match in the park. My little brother served the winning point and talked about it for weeks.",
              "Equipment makes a difference. A game of football needs little more than a ball, whereas learning to ski can be quite expensive."),
}


def example_answer(state, language):
    """Model an opening for the active exam task without adding to the candidate's answers."""
    practice = state["practice"]
    interview, story, discussion = _TOPIC_EXAMPLES[state["topic"]]
    if practice["phase"] in {"preparation", "longTurn"}:
        example = story
    elif practice["phase"] == "discussion":
        example = discussion if not practice["turn"] else None
    else:
        example = interview if not practice["turn"] else None
    if example:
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
