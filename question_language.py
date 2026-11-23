"""Recover the question inside common spoken English requests."""
import re


_LEADING = re.compile(r"^(?:(?:hey|hi|hello)(?: sam)?|sam|excuse me|by the way|well|so)[ ,]+")
_REQUEST = re.compile(
    r"^(?:(?:(?:can|could|would|will) you (?:please )?(?:tell me|remind me|explain)|"
    r"would you mind (?:telling|reminding) me|(?:do you |any chance you )(?:happen to )?(?:know|recall|remember)|"
    r"i(?:'m| am) (?:just )?curious(?: about)?|i(?:'d| would) (?:like|love) to know|"
    r"i (?:was |am )?(?:just )?wonder(?:ing)?|(?:please )?(?:remind me|tell me)|(?:have you got )?any idea)"
    r"(?: again)?[ ,]+)(?=(?:where|what|when|which|how|why|who|if|whether)\b)"
)
_AUXILIARY = re.compile(r"^(where|when|how old|why|what|which \w+|what \w+) (i|you) (am|are|was|were|can|should|would)\b")
_DO = re.compile(r"^(where|when|what|how|which \w+|what \w+) (i|you) (live|work|come|enjoy|do|like|spend)\b")
_PAST = {"grew": "grow", "called": "call", "named": "name", "said": "say", "told": "tell"}
_PAST_QUESTION = re.compile(r"^(where|when|what|who) (i|you) (grew|called|named|said|told)\b")

_ALL_QUESTIONS_RU = r"(?:все (?:мои )?вопросы|любые вопросы|любой (?:мой )?вопрос|любой из моих вопросов)"
_QUESTION_SCOPE = re.compile(
    r"(?:(?:can|could|will) you answer (?:all (?:of )?(?:my |the )?questions|(?:any|every) question|anything)"
    r"|(?:can|could) i ask you (?:anything|any question)"
    r"|do you (?:know everything|know the answer to (?:any|every) question)"
    r"|what (?:kinds? (?:of )?|types? of )?questions can (?:you answer|i ask you)"
    r"|are there (?:any )?questions you (?:can't|cannot) answer|is there anything you don't know"
    r"|(?:на )?какие вопросы ты (?:можешь ответить|отвечаешь)"
    r"|(?:ты )?(?:(?:можешь|сможешь|умеешь)(?: ли ты)? (?:ответить|отвечать)|будешь отвечать|ответишь|отвечаешь)"
    rf" на {_ALL_QUESTIONS_RU}"
    rf"|(?:ты )?на {_ALL_QUESTIONS_RU} (?:ты )?(?:ответишь|отвечаешь|будешь отвечать|можешь ответить)"
    r"|ты (?:знаешь вс[её]|вс[её] знаешь))"
)


def asks_about_question_scope(text):
    return _QUESTION_SCOPE.fullmatch(text.removeprefix("а ")) is not None


def question_body(text):
    """Strip politeness around a question and restore direct word order."""
    text = text.lower().replace("’", "'").strip(" .!?")
    text = _LEADING.sub("", text, count=1)
    body = _REQUEST.sub("", text, count=1)
    if body == text:
        return text
    body = re.sub(r"^(?:if|whether) (i|you) (like|enjoy|prefer)\b", r"do \1 \2", body)
    body = re.sub(r"^what ((?:my|your|the|an?) [\w '-]+) (is|was)$", r"what \2 \1", body)
    body = _AUXILIARY.sub(r"\1 \3 \2", body)
    body = _DO.sub(r"\1 do \2 \3", body)
    return _PAST_QUESTION.sub(lambda m: f"{m[1]} did {m[2]} {_PAST[m[3]]}", body)
