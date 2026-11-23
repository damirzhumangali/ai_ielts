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
    key = _GOAL_LEADING.sub("", key)
    key = re.sub(r"[, ]+(?:please|пожалуйста)$", "", key)
    key = " ".join(key.replace(",", " ").split())
    key = re.sub(r"\b(?:please|пожалуйста)\b\s*", "", key).strip()
    if re.fullmatch(r"(?:(?:can|could|would) you )?slow down(?: (?:a bit|a little))?", key):
        return "slower"
    speed = _SPEED.fullmatch(key)
    if speed:
        return "normal" if re.search(r"normal|usual|обычном|нормальном", speed[0]) else "slower"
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
    if re.match(r"^(?:how (?:much|long)|сколько|как долго|can i|am i allowed to|можно(?: ли| мне)?|могу (?:ли )?я)\b", key):
        if re.search(r"\b(?:prepar\w*|notes?|пометк\w*|заметк\w*|запис\w*|подготов\w*)\b", key):
            return "notes"
        if re.match(r"^(?:how (?:much|long)|сколько|как долго)", key):
            if re.search(r"\b(?:test|exam|экзамен\w*|speaking test)\b", key):
                return "test duration"
            if re.search(r"\b(?:spea(?:k|king)|talk|answer|говорить|ответ|монолог|выступать|отвечать)\b", key):
                return "duration"
        if re.search(r"\b(?:talk about|speak about|describe|говорить (?:о|об|про)|рассказать (?:о|об|про)|отвечать про)\b", key):
            return "topic choice"
    if re.match(r"^(?:what|which|how|can you|could you|как|каки\w*|како\w*|что|объясни|чем|за что)\b", key):
        if re.search(r"\b(?:bands?|оценк\w*|балл\w*)\b", key) and re.search(r"\b(?:my|i|я|мне|меня|мой|моя|мои)\b", key):
            return "band"
        if re.search(r"\b(?:assess\w*|criter\w*|оценива\w*|критери\w*)\b", key):
            return "criteria"
        if re.search(r"\b(?:ielts|айл[тс]+|экзамен\w*)\b", key) and re.search(r"\b(?:format|work|parts|структур\w*|проходит|устроен\w*|част\w+)\b", key):
            return "format"
        if re.search(r"\b(?:part|част\w+)\b", key) and re.search(r"\b(?:between|differ\w*|разниц\w*|отлич\w*)\b", key):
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
