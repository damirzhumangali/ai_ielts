"""Work out IELTS Speaking timings from the ranges in the official page text."""
from __future__ import annotations

import re


_RANGE = r"(\d+)\s*(?:[–—-]|to)\s*(\d+)\s+minutes?"
_ORDINALS = (r"first|перв\w*", r"second|втор\w*", r"third|трет\w*")
_PART_WORD = r"\b(?:parts?|часть|части|частей|частях|частью|частями?)\b"
_COMPARE = r"longer|shorter|same (?:length|duration|amount of time)|compare|дольше|длиннее|короче|одинаков\w*|сравни\w*|равны"
_TOGETHER = r"combined|together|in total|altogether|overall|вместе|в сумме|в общей сложности|суммарно|всего|весь экзамен"
_LEFT = r"\bleft\b|\bremain\w*|\bоста(?:лось|нется|ется|лось бы)|\bсколько еще"
_TIME_WORDS = (
    "zero|ноль", "one|одна|одну|одной", "two|две|двух", "three|три|трех",
    "four|четыре|четырех", "five|пять|пяти", "six|шесть|шести", "seven|семь|семи",
    "eight|восемь|восьми", "nine|девять|девяти", "ten|десять|десяти",
    "eleven|одиннадцать", "twelve|двенадцать", "thirteen|тринадцать", "fourteen|четырнадцать",
)
_NUMBERS = {word: i for i, forms in enumerate(_TIME_WORDS) for word in forms.split("|")}
_AMOUNT = re.compile(r"\b(\d{1,3}|" + "|".join(_NUMBERS) + r")\s+(?:minutes?|mins?|минут[а-я]*)\b")


def _label_parts(question):
    """Preserve part references separately from numbers of minutes."""
    if not re.search(_PART_WORD, question):
        return question
    words = {"one": "1", "two": "2", "three": "3"}
    q = re.sub(r"\b(parts?)\s+(one|two|three)\b", lambda m: f"{m[1]} {words[m[2]]}", question)
    q = re.sub(_PART_WORD + r"\s+([123])\b", r"@\1", q)
    for number, forms in enumerate(_ORDINALS, 1):
        q = re.sub(rf"\b(?:{forms})\b(?:\s+{_PART_WORD})?", f"@{number}", q)
    # A shared noun in “Parts 1 and 3” also applies to the second numeral.
    for _ in range(2):
        q = re.sub(r"(@[123]\s*(?:and|or|versus|vs\.?|и|или|,|&)\s*)([123])\b(?!\s*(?:min|мин))", r"\1@\2", q)
    return q


def _limits(source, label):
    match = re.search(label + r"\s*" + _RANGE, source, re.I)
    if match:
        lo, hi = map(int, match.groups())
        if 0 < lo <= hi:
            return lo, hi
    return None


def _span(bounds):
    lo, hi = bounds
    return str(hi) if lo == hi else f"{lo}–{hi}"


def _minutes(bounds, *, accusative=False):
    last = bounds[1]
    if last % 10 == 1 and last % 100 != 11:
        unit = "минуту" if accusative else "минута"
    elif 2 <= last % 10 <= 4 and not 12 <= last % 100 <= 14:
        unit = "минуты"
    else:
        unit = "минут"
    return f"{_span(bounds)} {unit}"


def _sum(ranges):
    return tuple(map(sum, zip(*ranges)))


def _comparison(parts, bounds, ru):
    a, b = parts
    first, second = bounds[a], bounds[b]
    if first == second:
        return (f"У частей {a} и {b} одинаковый диапазон — {_minutes(first)}. На самом экзамене одна часть может закончиться раньше другой."
                if ru else f"Parts {a} and {b} have the same time range, {_span(first)} minutes each. Their actual lengths can differ.")
    short, long = sorted(parts, key=bounds.get)
    lo, hi = bounds[short], bounds[long]
    if lo[1] <= hi[0]:
        opening = (f"На часть {short} отводят {_minutes(lo, accusative=True)}, а на часть {long} — {_minutes(hi, accusative=True)}." if ru else
                   f"Part {short} takes {_span(lo)} minutes and Part {long} takes {_span(hi)} minutes.")
        if lo[1] == hi[0]:
            return opening + (f" Обе могут занять по {_minutes((hi[0], hi[0]), accusative=True)}." if ru else f" Both can last {hi[0]} minutes.")
        return opening + (f" Поэтому часть {long} длится дольше." if ru else f" So Part {long} lasts longer.")
    return (f"Часть {a} занимает {_minutes(first, accusative=True)}, часть {b} — {_minutes(second, accusative=True)}. Их диапазоны пересекаются."
            if ru else f"Part {a} takes {_span(first)} minutes and Part {b} takes {_span(second)} minutes. The ranges overlap.")


def time_reasoning(question: str, official_text: str, language: str) -> str | None:
    q = _label_parts(question.casefold().replace("ё", "е").replace("’", "'"))
    parts = list(dict.fromkeys(map(int, re.findall(r"@([123])", q))))
    bounds = {n: _limits(official_text, rf"\bPart\s+{n}\s+(?:is|lasts)\s+") for n in (1, 2, 3)}
    total = _limits(official_text, r"Time allowed\s*:")
    ru = language == "ru"
    amounts = list(_AMOUNT.finditer(q))
    if not amounts and len(parts) > 1 and all(bounds[n] for n in parts):
        if len(parts) == 2 and re.search(_COMPARE, q):
            return _comparison(parts, bounds, ru)
        if re.search(_TOGETHER, q):
            duration = _sum(bounds[n] for n in parts)
            labels = (" и " if ru else " and ").join(map(str, parts))
            return (f"Вместе части {labels} занимают {_minutes(duration, accusative=True)}." if ru else
                    f"Allow {_span(duration)} minutes for Parts {labels} together.")
        return None

    if len(amounts) != 1 or not re.search(_LEFT + "|" + _TOGETHER, q):
        return None
    amount = amounts[0]
    # A decimal, interval or approximation is not an exact elapsed duration.
    if re.search(r"(?:[\d.,–—-]|\b(?:about|around|almost|approximately|около|примерно|почти|до|от|less than|more than|or|или|to))\s*$", q[:amount.start()]):
        return None
    value = amount[1]
    elapsed = int(value) if value.isdecimal() else _NUMBERS[value]
    scenario = q[:amount.start()] + "#" + q[amount.end():]
    completed = re.search(r"@([123])\s+(?:took|lasted|занял[аи]?|длилась)\s+#|"
                          r"(?:spent|потратил[аи]?|затратил[аи]?)\s+#\s+(?:on|на)\s+@([123])", scenario)
    if completed:
        done = int(completed[1] or completed[2])
        if not bounds[done] or not (bounds[done][0] <= elapsed <= bounds[done][1]):
            return None
        remaining = bool(re.search(_LEFT, q))
        other = [n for n in parts if n != done] or [n for n in (1, 2, 3) if n > done or (not remaining and n != done)]
        if not other:
            return "После третьей части экзамен окончен." if ru else "Part 3 is the final part of the interview."
        if remaining and any(n < done for n in other):
            return None
        if not all(bounds[n] for n in other):
            return None
        left = _sum(bounds[n] for n in other)
        if remaining:
            if len(other) == 1:
                return f"На часть {other[0]} отводят {_minutes(left, accusative=True)}." if ru else f"Allow {_span(left)} minutes for Part {other[0]}."
            return (f"На оставшиеся части вместе отводится {_minutes(left)}." if ru else
                    f"The remaining parts take {_span(left)} minutes altogether.")
        combined = _sum((left, (elapsed, elapsed)))
        return (f"С учётом времени на часть {done} получается {_minutes(combined)}." if ru else
                f"Including the time you spent on Part {done}, that comes to {_span(combined)} minutes.")
    if not re.search(_LEFT, q) or len(parts) > 1:
        return None
    if not re.search(r"\b(?:after|после|прошл[ои]|минул[ои])\s+#|#\s+(?:have (?:already )?passed|into\b|уже прошл[ои]|прошл[ои])", scenario):
        return None
    if re.search(r"before|practice|practis|до начала|тренировк|подготов|prepar|warm.?up|разминк|per day|в день", scenario):
        return None
    duration = bounds[parts[0]] if parts else total
    if not duration or elapsed > duration[1]:
        return None
    left = tuple(max(0, limit - elapsed) for limit in duration)
    return (f"Отводится {_minutes(duration)}. Если вычесть {_minutes((elapsed, elapsed), accusative=True)}, остаётся {_minutes(left)}." if ru else
            f"The time range is {_span(duration)} minutes. After {elapsed} minutes, you could have {_span(left)} minutes left.")
