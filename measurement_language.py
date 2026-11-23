"""Evaluate quantities embedded in ordinary questions using dimensions and roles."""
from dataclasses import dataclass
from fractions import Fraction
import re

from answer_realizer import Fact
from world_reasoning import Unit, UNITS, SMALL, TENS, _decimal, _quantity, normalize_numbers


DENOMINATORS = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4,
                "quarters": 4, "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5,
                "eighth": 8, "eighths": 8, "tenth": 10, "tenths": 10}
NUM_WORDS = set(SMALL) | set(TENS) | DENOMINATORS.keys() | {"a", "an", "and", "hundred", "thousand", "point"}
_WORD = "(?:" + "|".join(sorted(NUM_WORDS, key=len, reverse=True)) + ")"
_WRITTEN = r"(?:\d{1,9}(?:\.\d{1,8})?|\.\d{1,8})"
_NUM = rf"(?<![\w.,/'’])(?:minus |negative |[-+])?(?:\d{{1,6}} \d{{1,6}}/\d{{1,6}}|\d{{1,6}}/\d{{1,6}}|{_WRITTEN}|{_WORD}(?:[- ]{_WORD}){{0,12}})(?![\w/])"
_UNIT = "(?:" + "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True)) + ")"
_MEASURE = re.compile(rf"(?P<num>{_NUM})(?: of (?:an? )?|\s*)(?P<unit>{_UNIT})(?!\w)")
_BARE_UNIT = re.compile(rf"(?<!\w){_UNIT}(?!\w)")
_COUNT = re.compile(rf"(?P<num>{_NUM}) +(?P<noun>[a-z]+)")
_RATE = re.compile(rf"\b(?:every|per|each|a|an) (?P<period>{_UNIT})\b")
_ASK = re.compile(r"\b(?:what|how|convert|express|work out|calculate|give|equivalent|in total|in all|altogether)\b")
_RISK = re.compile(r"\b(?:roughly how long will|drive|flight|exchange rate|average speed|per hour driving|"
                   r"possibly|maybe|approximately how many people|ingredient density)\b")


def _cardinal(words):
    if len(words) == 1 and words[0].isdigit():
        return int(words[0])
    if words == ["a"] or words == ["an"]:
        return 1
    if len(words) == 1:
        return SMALL.get(words[0], TENS.get(words[0]))
    if "thousand" in words or "hundred" in words:
        scale = "thousand" if "thousand" in words else "hundred"
        i = words.index(scale)
        left = _cardinal(words[:i])
        rest = words[i + 1:]
        right = _cardinal(rest[1:] if rest[:1] == ["and"] else rest) if rest else 0
        if left is not None and right is not None and left > 0 and right < (limit := 1000 if scale == "thousand" else 100):
            return left * limit + right
    if len(words) == 2 and words[0] in TENS and words[1] in SMALL and 0 < SMALL[words[1]] < 10:
        return TENS[words[0]] + SMALL[words[1]]
    return None


def amount(text):
    text = text.strip()
    sign = -1 if text.startswith(("-", "minus ", "negative ")) else 1
    text = re.sub(r"^(?:minus |negative |[-+])", "", text)
    if re.fullmatch(r"\d+ \d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+", text):
        try:
            return sign * sum(Fraction(part) for part in text.split())
        except ZeroDivisionError:
            return None
    words = text.replace("-", " ").split()
    if len(words) > 1 and words[-1] in {"a", "an"} and words[-2] in DENOMINATORS:
        words.pop()
    if words and words[-1] in DENOMINATORS:
        denominator = DENOMINATORS[words[-1]]
        prefix = words[:-1]
        if "and" in prefix:
            split = len(prefix) - prefix[::-1].index("and") - 1
            whole, numerator = _cardinal(prefix[:split]), _cardinal(prefix[split + 1:])
        else:
            whole, numerator = 0, _cardinal(prefix) if prefix else 1
        if whole is not None and numerator is not None and numerator >= 0:
            return sign * (whole + Fraction(numerator, denominator))
        return None
    if "point" in words:
        i = words.index("point")
        left = _cardinal(words[:i])
        tail = words[i + 1:]
        if left is not None and tail and all(w in SMALL and SMALL[w] < 10 for w in tail):
            return sign * Fraction(str(left) + "." + "".join(str(SMALL[w]) for w in tail))
        return None
    whole = _cardinal(words)
    return sign * Fraction(whole) if whole is not None else None


@dataclass(frozen=True)
class Quantity:
    number: Fraction
    unit: Unit
    start: int
    end: int

    def base(self):
        return self.number * self.unit.scale + self.unit.shift

    def text(self):
        return _quantity(self.number, self.unit)


def _converted(base, dest):
    return _quantity((base - dest.shift) / dest.scale, dest)


def _units(text):
    found = []
    for m in _MEASURE.finditer(text):
        number = amount(m["num"])
        if number is None or (m["unit"] == "in" and re.match(r" [a-z]", text[m.end():])):
            continue
        found.append(Quantity(number, UNITS[m["unit"]], m.start(), m.end()))
    targets = []
    for m in _BARE_UNIT.finditer(text):
        if any(q.start <= m.start() < q.end for q in found):
            continue
        if m[0] == "in" or (len(m[0]) == 1 and m[0] != "m"):
            continue
        targets.append((m.start(), UNITS[m[0]]))
    return found, targets


def _simple_fraction(text):
    m = re.fullmatch(rf"(?:what(?: is|'s) |calculate |how much is )?(?P<part>{_NUM}) of (?P<whole>{_NUM})", text)
    if not m:
        return None
    part, whole = amount(m["part"]), amount(m["whole"])
    if part is None or whole is None:
        return None
    return [Fact("equals", f"{m['part']} of {_decimal(whole)}", _decimal(part * whole))]


def _counts(text):
    entries = []
    for m in _COUNT.finditer(text):
        num = amount(m["num"])
        if num is None or m["num"] in {"a", "an"} or m["noun"] in UNITS:
            continue
        noun = m["noun"]
        singular = noun[:-3] + "y" if noun.endswith("ies") else noun[:-2] if noun.endswith(("xes", "ches", "shes", "sses")) else noun.removesuffix("s")
        entries.append((num, singular, m))
    return entries


def _counted(text):
    entries = _counts(text)
    if len(entries) != 2 or any(e[0] < 0 for e in entries):
        return None
    (first, left, a), (second, right, b) = entries
    if {left, right} & {"and", "of", "in", "more", "extra", "fewer"}:
        return None
    connector = text[a.end():b.start()]
    if left == right and re.search(r"\b(?:left|remain|remaining|now|in all|altogether|total)\b", text):
        received = re.search(r"\b(?:gave|give|sent|send|sold) (?:me|us)\b", connector) or re.match(r"\s+to (?:me|us)\b", text[b.end():])
        other_actor = re.search(r"(?:^|\b(?:and|then|but)|[.,;])\s*([a-z]+) (?:gave|lost|sold|ate|spent|bought|got|found|used)\b", connector.strip())
        if other_actor and other_actor[1] not in {"i", "we", "then", "and"} and not received:
            return None
        if received:
            result, op = first + second, "plus"
        elif re.search(r"\b(?:gave|give|lose|loses|lost|sold|sell|ate|eat|spent|spend|used|use|took away)\b", connector):
            result, op = first - second, "minus"
        elif re.search(r"\b(?:add|get|got|receive|received|bought|buy|find|found|gain|gained|more|another)\b", connector):
            result, op = first + second, "plus"
        else:
            return None
        if result < 0:
            return None
        noun = left if result == 1 else next((m["noun"] for m in [a, b] if m["noun"] != left),
                                             left + ("es" if left.endswith(("x","sh","ch")) else "s"))
        return [Fact("equals", f"{_decimal(first)} {op} {_decimal(second)}", f"{_decimal(result)} {noun}")]
    # One amount is the contents of a container. Identify the container
    # and the requested contents separately, ignoring unrelated noun pairs.
    containers = {"box","bag","pack","packet","basket","crate","carton","row","group","set","shelf","case","bundle","tray"}
    if (left in containers) != (right in containers) and re.search(r"\b(?:each|every|per|apiece)\b", text):
        nc, nq, item = (first, second, b) if left in containers else (second, first, a)
        noun = item["noun"]
        if re.search(r"\bhow many " + re.escape(noun) + r"\b", text) or re.search(r"\b(?:in all|altogether|in total)\b", text):
            return [Fact("equals", f"{_decimal(nc)} times {_decimal(nq)}", f"{_decimal(nc*nq)} {noun}")]
    return None


_MONEY = re.compile(rf"(?P<symbol>[$€£])\s*(?P<value>{_WRITTEN})|(?P<num>{_NUM}) (?P<name>dollars?|euros?|pounds? sterling)\b")
_PERCENT = re.compile(rf"(?P<num>{_NUM})\s*(?:percent|per cent|%)(?![a-z])")


def _shopping(text):
    matches = list(_MONEY.finditer(text))
    if len(matches) != 1 or not re.search(r"\b(?:price|buy|pay|spend|costs?|discount|sale|off|bill|change|save|saved)\b", text):
        return None
    m = matches[0]
    price = amount(m["value"] or m["num"])
    if price is None or price < 0:
        return None
    currency = {"$": "dollars", "€": "euros", "£": "pounds sterling"}.get(m["symbol"], m["name"] or "")
    if currency in {"dollar", "euro"}:
        currency += "s"
    percent = _PERCENT.search(text)
    if percent and re.search(r"\b(?:off|discount|reduction|reduced|sale)\b", text):
        rate = amount(percent["num"])
        if rate is None or not 0 <= rate <= 100 or re.search(r"\b(?:tax|fee|fees|tip|coupon|additional)\b", text):
            return None
        if re.search(r"\b(?:save|saved|savings|size of the discount)\b", text):
            applied = rate
        elif re.search(r"\b(?:pay|new price|cost now|final price|after|sale price)\b", text):
            applied = 100 - rate
        else:
            return None
        return [Fact("equals", f"{_decimal(applied)} percent of {_decimal(price)} {currency}",
                     f"{_decimal(price * applied / 100)} {currency}")]
    if percent or not re.search(r"\b(?:each|apiece|per)\b", text):
        return None
    items = [record for record in _counts(text) if not (m.start() <= record[2].start() < m.end())
             and record[1] not in {"each","apiece","per","a","the","one"}]
    if len(items) == 1 and items[0][0] >= 0 and items[0][0].denominator == 1 and not re.search(r"\b(?:discount|tax|fees|tip|coupon|delivery)\b", text):
        count = items[0][0]
        # Bind "each" to the given price or to the requested price. The same
        # two numbers in a different order can require opposite operations.
        price_is_unit = re.match(r"\s+(?:each|apiece|per|for (?:one|a) )\b", text[m.end():])
        price_is_unit = price_is_unit or re.search(r"\b(?:each [a-z]+ (?:costs|is)|at|per [a-z]+ is)\s*$", text[:m.start()])
        if price_is_unit:
            return [Fact("equals", f"{_decimal(count)} times {_decimal(price)} {currency}", f"{_decimal(count*price)} {currency}")]
        total_is_given = re.search(r"\b(?:total|in all|altogether|paid)\b", text[:max(m.end(), items[0][2].end()) + 12])
        ask_per_item = re.search(r"\b(?:each|per [a-z]+|apiece)\b", text[max(m.end(), items[0][2].end()):])
        if total_is_given and ask_per_item and count != 0:
            return [Fact("equals", f"{_decimal(price)} {currency} divided by {_decimal(count)}", f"{_decimal(price/count)} {currency}")]
    return None


def answer(text):
    text = normalize_numbers(text)
    if text is None or not _ASK.search(text) or _RISK.search(text):
        return None
    calculation = _simple_fraction(text) or _shopping(text)
    if calculation:
        return calculation
    quantities, targets = _units(text)
    if not quantities:
        return _counted(text)
    if len(quantities) > 4:
        return None
    # Do not drop an unparsed number or place value and then convert only the
    # tail. In particular, "1, 500 ml" cannot imply 500 ml or 1500 ml.
    ends = [0, *(q.end for q in quantities)]
    starts = [*(q.start for q in quantities), len(text)]
    if any(re.search(r"[0-9]", text[left:right]) for left, right in zip(ends, starts)):
        return None
    target_units = {u for _, u in targets}
    if len(quantities) == 1:
        source = quantities[0]
        if len(target_units) != 1:
            return None
        dest = next(iter(target_units))
        if dest.dimension != source.unit.dimension or not re.search(
                r"\b(?:in|into|converted|convert|equivalent|express|translate|equal|how many|how much)\b", text):
            return None
        if dest.dimension == "time" and re.search(r"\b(?:before|after|earlier|later|need to leave|will it take|should i wait|will i arrive)\b", text):
            return None
        return [Fact("equals", source.text(), _converted(source.base(), dest))]

    # A measured amount per interval and a total span form a multiplication,
    # even when both are durations (e.g. 20 minutes per day for a week).
    rate = _RATE.search(text)
    if rate and UNITS[rate["period"]].dimension == "time" and re.search(r"\b(?:each|per|every|a day|an hour|a week)\b", rate[0]):
        period = UNITS[rate["period"]]
        before = [q for q in quantities if q.end <= rate.start()]
        spans = [q for q in quantities if q.start >= rate.end() and q.unit.dimension == "time"]
        if len(before) == len(spans) == 1 and not any(q.start > rate.end() and q not in spans for q in quantities):
            source, span = before[0], spans[0]
            possible = {u for _, u in targets if u != period}
            dest = next(iter(possible)) if len(possible) == 1 else source.unit if not possible else None
            if dest and source.unit.dimension == dest.dimension and dest.dimension != "temperature" and span.number >= 0:
                repeats = span.base() / period.scale
                return [Fact("equals", f"{source.text()} times {_decimal(repeats)}", _converted(source.base() * repeats, dest))]
    if len({q.unit.dimension for q in quantities}) != 1 or len(target_units) > 1:
        return None
    dest = next(iter(target_units)) if target_units else quantities[0].unit
    if dest.dimension != quantities[0].unit.dimension or dest.dimension == "temperature":
        return None
    if re.search(r"\b(?:difference|how much (?:longer|shorter|more|less)|by how much)\b", text) and len(quantities) == 2:
        measures = sorted(quantities, key=lambda q: q.base(), reverse=True)
        return [Fact("equals", measures[0].text() + " minus " + measures[1].text(), _converted(measures[0].base() - measures[1].base(), dest))]
    if re.search(r"\b(?:left|remaining|remain)\b", text) and len(quantities) == 2:
        start, used = quantities
        if re.search(r"\b(?:use|used|remove|cut|pour|spent|spend|drank|drink)\b", text[start.end:used.start]) and start.base() >= used.base():
            return [Fact("equals", start.text() + " minus " + used.text(), _converted(start.base() - used.base(), dest))]
    if re.search(r"\b(?:altogether|in all|in total|total|combined|sum|add up|plus|together)\b", text):
        if re.search(r"\b(?:per|each|every|lost|left|minus|except|without)\b", text):
            return None
        return [Fact("equals", " plus ".join(q.text() for q in quantities), _converted(sum(q.base() for q in quantities), dest))]
    return None
