"""Find the time expressions actually spoken in a story clause."""
import re
from typing import NamedTuple

from wit_consequence import _NUMBER as NUMBER

_WEEKDAY = (r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|понедельник|вторник|сред[ау]|"
            r"четверг|пятниц[ау]|суббот[ау]|воскресенье")
_MONTH = (r"january|february|march|april|may|june|july|august|september|october|november|december|"
          r"январе|феврале|марте|апреле|мае|июне|июле|августе|сентябре|октябре|ноябре|декабре")
_UNIT = r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|секунд[уыа]?|минут[уыа]?|час(?:а|ов)?|д(?:ень|ня|ней)|недел[июья]|месяц(?:а|ев)?|год(?:а)?|лет"
_QUANTITY = rf"(?:half an? hour|полчаса|{NUMBER}\s+(?:{_UNIT}))"
_CLOCK_NUMBER = r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?"
_CLOCK_WORD = r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|час|два|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать"
# A match consumes its entire span. "At seven hours" and "two days ago"
# must not also become evidence of an elapsed duration.
_TIME = re.compile(
    rf"(?<![\w:-])(?P<date>(?:(?:on|last|this|next|в|во) )?(?:(?:прошл\w+|следующ\w+|этот|эту) )?(?:{_WEEKDAY})|"
    rf"(?:in|в) (?:(?:{_MONTH})(?: (?:19|20)\d\d)?|(?:19|20)\d\d(?: году)?)|"
    rf"yesterday|today|last (?:night|week|month|year)|вчера|сегодня|позавчера|в прошлом (?:году|месяце)|"
    rf"на прошлой неделе|{_QUANTITY} (?:ago|назад))\b|"
    rf"\b(?P<clock>(?:at|в|во) (?:{_CLOCK_NUMBER}|{_CLOCK_WORD})(?: o['’]clock| [ap]m| "
    rf"(?:часа|часов))?(?: (?:in the (?:morning|afternoon|evening)|утра|дня|вечера|ночи))?"
    rf"(?!\s+(?:{_UNIT})\b)|at (?:noon|midnight)|в (?:полдень|полночь))\b|"
    rf"\b(?P<duration>(?:(?:for|за) )?(?:(?:about|around|almost|nearly|at least|more than|"
    rf"примерно|почти|около|больше|меньше) )?{_QUANTITY})(?![\w-]|\s+(?:later|earlier|раньше|позже)\b)",
    re.I)
_CUE = re.compile(r"^(?:(?:actually|no|sorry|i meant|it was|wait|нет|точнее|вернее|поправка|"
                  r"я перепутал[а]?|я имел[а]? в виду|это было)[ ,—-]+)+", re.I)


def details(clause):
    return tuple((match.lastgroup, match[0]) for match in _TIME.finditer(clause))


def without_times(clause):
    return _TIME.sub(",", clause)


def spent_doing(clause):
    """'spent three hours crossing the river' names the activity being timed."""
    amounts = [m for m in _TIME.finditer(clause) if m.lastgroup == "duration"]
    if len(amounts) == 1:
        activity = re.match(r"\s+(?:just |actually )?([a-z]+ing)\b", clause[amounts[0].end():], re.I)
        if activity:
            return activity[1].lower()
    return ""


class Repair(NamedTuple):
    kind: str
    value: str
    previous: str = ""


def correction(turn):
    """Read an explicit replacement in either order: 'on Friday, not on Thursday'."""
    text = turn.strip().rstrip(".!?")
    cue = _CUE.match(text)
    if cue:
        text = text[cue.end():]
        if match := _TIME.fullmatch(text):
            return Repair(match.lastgroup, match[0])
    parts = re.fullmatch(r"(?:not|не) (.+?)\s*(?:,\s*(?:(?:а|but)\s+)?|\s+(?:а|but)\s+)(.+)", text, re.I)
    if parts:
        old, new = parts.groups()
    elif parts := re.fullmatch(r"(.+?),?\s+(?:not|не) (.+)", text, re.I):
        new, old = parts.groups()
    else:
        return None
    previous, value = _TIME.fullmatch(old), _TIME.fullmatch(new)
    if previous and value and previous.lastgroup == value.lastgroup:
        return Repair(value.lastgroup, value[0], previous[0])
    return None
