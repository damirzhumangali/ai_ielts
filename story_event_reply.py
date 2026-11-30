"""Render a stated transport fact with its participant when the selected span is the vehicle."""
import re

from story_reader_features import _TRANSPORT
from story_reply import _display


_RU_QUESTION = re.compile(r"\b(?:на ч[её]м|каким (?:видом )?транспортом|как) (?:же )?"
                          r"(?:(?:я|мы|ты|вы) )?(?:(?:в итоге|обычно|тогда) )?"
                          r"(?:до[её]ха|приеха|добра|добира|еха|езди|поеха|отправи|перес[её]|верну)\w*\b", re.I)
_EN_QUESTION = re.compile(r"\b(?:how did (?:i|we|you) (?:get|arrive|travel|commute|return|go)\b|"
                          r"(?:which|what) (?:vehicle|transport|mode of transport) did (?:i|we|you)\b)", re.I)
_CLAUSE = re.compile(r"[,;.!?—]|\b(?:because|although|while|whereas|but|потому что|хотя|зато|поскольку|но)\b", re.I)
_UNCERTAIN = re.compile(r"[«»“”\"]|\b(?:if|suppose\w*|thought|dream\w*|wish\w*|maybe|"
                        r"(?:was|were|sounds?|seems?) (?:as )?if|said|said that|asked|told|"
                        r"если|кажется|казалось|якобы|мечта\w*|присни\w*|снилось|думал\w*|"
                        r"сказал\w*|спросил\w*|будто|возможно)\b", re.I)
_RU_CARRIER = (r"(?P<actor>(?:(?:мой|моя|наш|наша) )?(?:коллега|сосед(?:ка)?|брат|сестра|мама|папа|"
               r"отец|друг|подруга|водитель|знаком(?:ый|ая))) (?P<verb>подв[её]з(?:ла)?|"
               r"подбросил[аи]?|дов[её]з(?:ла)?|отв[её]з(?:ла)?|прив[её]з(?:ла)?) (?P<object>меня|нас)")
_RU_SOLO = r"(?P<solo>я|мы) (?P<move>(?:поеха|еха|доеха|приеха|езди)л[аи]?|добрал(?:ся|ась|ись)|добрались)"
_EN_CARRIER = (r"(?P<actor>(?:(?:my|our|the|a) )?(?:colleague|co-worker|coworker|friend|neighbou?r|brother|sister|"
               r"father|mother|dad|mum|mom|driver|uncle|aunt)) (?P<verb>drove|took|brought|gave) (?P<object>me|us)"
               r"(?: (?P<lift>a (?:lift|ride)))?")
_EN_SOLO = r"(?P<solo>I|we) (?P<move>took|rode|caught|went|came|travelled|traveled|arrived|got)"
_RU_EVENT = re.compile(r"(?:и |а )?(?:" + _RU_CARRIER + r"|" + _RU_SOLO + r") (?:туда |домой )?"
                       r"(?P<means>на [а-яё-]+|пешком)", re.I)
_EN_EVENT = re.compile(r"(?:and )?(?:" + _EN_CARRIER + r"|" + _EN_SOLO + r") (?:there |home )?"
                       r"(?P<means>(?:(?:on|in|by) )?(?:(?:an?|the|my|our|his|her) )?[a-z-]+)", re.I)


def realize(question, source_turn, left, right):
    if not 0 <= left < right <= len(source_turn):
        return None
    russian = bool(_RU_QUESTION.search(question))
    if not russian and not _EN_QUESTION.search(question):
        return None
    sentence_start = max(source_turn.rfind(mark, 0, left) for mark in ".!?") + 1
    sentence_end = re.search(r"[.!?]", source_turn[right:])
    end = right + sentence_end.end() if sentence_end else len(source_turn)
    sentence = source_turn[sentence_start:end]
    if (_UNCERTAIN.search(sentence) or sentence.endswith("?")
            or re.search(r"[a-z]" if russian else r"[а-яё]", sentence + " " + question, re.I)):
        return None
    for clause in _CLAUSE.finditer(source_turn, sentence_start, left):
        sentence_start = clause.end()
    stop = _CLAUSE.search(source_turn, right, end)
    limit = stop.start() if stop else end
    clause = source_turn[sentence_start:limit]
    match = (_RU_EVENT if russian else _EN_EVENT).fullmatch(clause.strip())
    if not match:
        return None
    offset = sentence_start + len(clause) - len(clause.lstrip())
    a, b = match.span("means")
    means = match["means"]
    vehicle = means.split()[-1].casefold().replace("ё", "е")
    if (left < offset + a or right != offset + b
            or left > offset + a and not source_turn[left - 1].isspace()
            or not (_TRANSPORT.fullmatch(vehicle) or vehicle in {"motorbike", "tramway", "minibus"}
                    or means.lower() == "on foot")):
        return None
    if match["actor"]:
        if russian:
            you = "Тебя" if match["object"].lower() == "меня" else "Вас"
            return f"{you} {match['verb'].lower()} {_display(match['actor'], True).lower()} {means.lower()}."
        if (match["verb"].lower() == "gave") != bool(match["lift"]):
            return None
    line = _display(match[0].strip(), russian)
    line = re.sub(r"^(?:and|и|а) ", "", line, flags=re.I)
    return line[:1].upper() + line[1:] + "."
