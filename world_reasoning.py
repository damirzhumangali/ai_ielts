"""Answer geographic relations and unit conversions from offline facts."""
import ast
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

from answer_realizer import Fact
from question_language import question_body


DATA = Path(__file__).resolve().parent / "data/world_facts.json"
REGIONS = ("Africa", "Antarctica", "Asia", "Europe", "North America", "Oceania", "South America")
# Examples of sovereign countries. GeoNames itself also includes dependencies.
EXAMPLES = """AR AU AT BD BE BR CA CL CN CO CR HR CU CZ DK EG EE ET FI FR DE GH GR
              HU IS IN ID IE IT JP JO KZ KE LV LU MY MX MN MA NP NL NZ NG NO PK PE
              PH PL PT RO SA SN SG SK KR ES SE CH TH TN TR GB US UY VN ZA""".split()

COUNTRY_ALIASES = {"united states of america": "US", "usa": "US", "us": "US", "uk": "GB",
                   "us virgin islands": "VI", "uae": "AE", "republic of korea": "KR", "czechia": "CZ",
                   "czech republic": "CZ", "turkiye": "TR", "cote d'ivoire": "CI",
                   "cape verde": "CV", "east timor": "TL", "russian federation": "RU"}
CURRENCY_ALIASES = {"yen": "JPY", "yuan": "CNY", "renminbi": "CNY", "tenge": "KZT",
                    "sterling": "GBP", "pound sterling": "GBP", "euros": "EUR",
                    "us dollars": "USD", "american dollars": "USD", "american dollar": "USD",
                    "british pounds": "GBP", "swiss francs": "CHF"}


def _normal(text):
    text = text.casefold().replace("’", "'").replace("−", "-")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _list(values):
    if len(values) <= 1:
        return "".join(values)
    return ", ".join(values[:-1]) + (" and " if len(values) == 2 else ", and ") + values[-1]


@lru_cache(maxsize=1)
def _index():
    data = json.loads(DATA.read_text())
    places, currencies = data["places"], data["currencies"]
    countries, cities, monies = {}, {}, {}

    def add(table, name, value):
        if name:
            table.setdefault(_normal(name).removeprefix("the "), set()).add(value)

    for code, row in places.items():
        add(countries, row["name"], code)
        add(cities, row["capital"].replace("D.C.", "DC"), code)
    for name, code in COUNTRY_ALIASES.items():
        add(countries, name, code)
    for code, name in currencies.items():
        add(monies, name, code)
        # Some ISO codes are ordinary English words (TRY, ALL, MAD).
        if code.casefold() not in {"all", "try", "mad", "pen", "top", "gel", "rub", "sar", "cop", "bam"}:
            add(monies, code, code)
    for name, code in CURRENCY_ALIASES.items():
        add(monies, name, code)
    regions = {_normal(region): region for region in REGIONS}
    names = sorted(countries.keys() | cities.keys() | monies.keys() | regions.keys(), key=lambda name: (-len(name), name))
    matcher = re.compile(r"(?<![\w'])" + r"(?:the )?(" + "|".join(map(re.escape, names)) + r")(?![\w-])")
    return places, currencies, countries, cities, monies, regions, matcher


# All measurements are exact rational multiples of the base unit. A shift is
# applied after scaling for temperature. A calendar month has no fixed duration.
@dataclass(frozen=True)
class Unit:
    dimension: str
    singular: str
    plural: str
    scale: Fraction
    shift: Fraction


def _unit_table():
    table = {}
    def add(dim, singular, plural, scale, aliases=(), shift="0"):
        unit = Unit(dim, singular, plural, Fraction(scale), Fraction(shift))
        for spelling in (singular, plural, *aliases):
            table[spelling] = unit

    add("length", "meter", "meters", "1", ("m", "metre", "metres"))
    add("length", "kilometer", "kilometers", "1000", ("km", "kilometre", "kilometres"))
    add("length", "centimeter", "centimeters", "0.01", ("cm", "centimetre", "centimetres"))
    add("length", "millimeter", "millimeters", "0.001", ("mm", "millimetre", "millimetres"))
    add("length", "inch", "inches", "0.0254", ("in",))
    add("length", "foot", "feet", "0.3048", ("ft",))
    add("length", "yard", "yards", "0.9144", ("yd",))
    add("length", "mile", "miles", "1609.344", ("mi",))
    add("time", "second", "seconds", "1", ("sec", "s"))
    add("time", "minute", "minutes", "60", ("min",))
    add("time", "hour", "hours", "3600", ("hr", "h"))
    add("time", "day", "days", "86400")
    add("time", "week", "weeks", "604800")
    add("mass", "gram", "grams", "1", ("g",))
    add("mass", "kilogram", "kilograms", "1000", ("kg",))
    add("mass", "milligram", "milligrams", "0.001", ("mg",))
    add("mass", "pound", "pounds", "453.59237", ("lb", "lbs"))
    add("mass", "ounce", "ounces", "28.349523125", ("oz",))
    add("volume", "liter", "liters", "1", ("l", "litre", "litres"))
    add("volume", "milliliter", "milliliters", "0.001", ("ml", "millilitre", "millilitres"))
    add("temperature", "degree Celsius", "degrees Celsius", "1", ("celsius", "c", "°c"))
    add("temperature", "degree Fahrenheit", "degrees Fahrenheit", "5/9",
        ("fahrenheit", "f", "°f"), "-160/9")
    add("temperature", "kelvin", "kelvins", "1", ("k",), "-273.15")
    return {name.lower(): unit for name, unit in table.items()}


UNITS = _unit_table()
SMALL = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))


def _number(text):
    if re.fullmatch(r"[+-]?\d{1,9}(?:\.\d{1,8})?", text):
        return Fraction(text)
    words = text.replace("-", " ").split()
    sign = -1 if words[:1] in (["minus"], ["negative"]) else 1
    if sign < 0:
        words = words[1:]
    if words == ["a"] or words == ["an"]:
        return Fraction(1)
    if len(words) == 1 and words[0] in (SMALL | TENS):
        return Fraction(sign * (SMALL | TENS)[words[0]])
    if len(words) == 2 and words[0] in TENS and words[1] in SMALL and 0 < SMALL[words[1]] < 10:
        return Fraction(sign * (TENS[words[0]] + SMALL[words[1]]))
    return None


_U = "(?:" + "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True)) + ")"
_Q = rf"(?P<amount>(?:[+-]?\d{{1,9}}(?:\.\d{{1,8}})?|[a-z][a-z -]{{0,28}}?))\s*(?P<src>{_U})"
_UNIT_QUESTIONS = (
    re.compile(rf"(?:please )?(?:(?:what(?: is|'s)|how much is|convert|change|express) )?{_Q} (?:in|to|into|as) (?P<dest>{_U})"),
    re.compile(rf"how (?:many|much) (?P<dest>{_U}) (?:are (?:there )?in|is (?:there )?in|in|is|are|make up) {_Q}"),
    re.compile(rf"how (?:many|much) (?P<dest>{_U}) (?:do i get from|does) {_Q}(?: equal| make)?"),
)


def _decimal(number):
    with localcontext() as ctx:
        ctx.prec = 14
        result = Decimal(number.numerator) / Decimal(number.denominator)
    digits = format(result, "f")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    return ("" if Fraction(digits) == number else "about ") + digits


def _quantity(number, unit):
    symbol = unit.singular if abs(number) == 1 else unit.plural
    return f"{_decimal(number)} {symbol}"


def _conversion(text):
    for frame in _UNIT_QUESTIONS:
        match = frame.fullmatch(text)
        if not match:
            continue
        src, dest = UNITS[match["src"]], UNITS[match["dest"]]
        amount = _number(match["amount"])
        if amount is None or src.dimension != dest.dimension:
            return None
        converted = (amount * src.scale + src.shift - dest.shift) / dest.scale
        return [Fact("equals", _quantity(amount, src), _quantity(converted, dest))]
    return None


_MATH_WORDS = re.compile(r"\b(?:" + "|".join(TENS) + r")(?:[- ](?:" + "|".join(list(SMALL)[1:10]) +
                             r"))?\b|\b(?:" + "|".join(SMALL) + r")\b")
_OPERATORS = {"plus": "+", "added to": "+", "minus": "-", "times": "*",
              "multiplied by": "*", "divided by": "/", "over": "/"}


def _arithmetic(text):
    expression = re.sub(r"^(?:what (?:is|do (?:i|you) get (?:for|if you calculate))|how much is|calculate|evaluate) ", "", text)
    expression = _MATH_WORDS.sub(lambda m: str(_number(m[0])), expression)
    percent = re.fullmatch(r"(\d{1,8}(?:\.\d{1,8})?) ?(?:%|percent|per cent) of (\d{1,8}(?:\.\d{1,8})?)", expression)
    if percent:
        rate, amount = map(Fraction, percent.groups())
        return [Fact("equals", f"{percent[1]} percent of {percent[2]}", _decimal(rate * amount / 100))]
    for word, symbol in _OPERATORS.items():
        expression = re.sub(r"\b" + word + r"\b", symbol, expression)
    expression = expression.replace("×", "*").replace("÷", "/")
    if (len(expression) > 90 or not re.fullmatch(r"[0-9.()+*/ -]+", expression)
            or not re.search(r"\d|[)]", expression) or not re.search(r"[+*/-]", expression)):
        return None
    try:
        tree = ast.parse(expression, mode="eval").body
        if not isinstance(tree, ast.BinOp) or len(list(ast.walk(tree))) > 48:
            return None
        def value(node):
            if isinstance(node, ast.Constant):
                literal = ast.get_source_segment(expression, node)
                if re.fullmatch(r"\d{1,9}(?:\.\d{1,8})?", literal):
                    return Fraction(literal)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                number = value(node.operand)
                return -number if isinstance(node.op, ast.USub) else number
            if isinstance(node, ast.BinOp):
                left, right = value(node.left), value(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
            raise ValueError("unsupported arithmetic")
        result = value(tree)
    except (ValueError, ZeroDivisionError, SyntaxError):
        return None
    if abs(result) > 10**15:
        return None
    # Preserve the operator grouping in the surface argument.
    display = re.sub(r"\s*([+*/-])\s*", r" \1 ", expression).strip()
    for symbol, word in (("+", "plus"), ("-", "minus"), ("*", "times"), ("/", "divided by")):
        display = display.replace(symbol, word)
    return [Fact("equals", display, _decimal(result))]


# Match the question's structure after entity recognition; words from the
# gazetteer become slots regardless of which row(s) the question mentions.
_CAP = r"(?:the )?capital(?: city)?"
_WH = r"(?:which|what)"
_CURRENCY = r"(?:currency|money)"
_LARGER = r"(?:larger|bigger|greater)"
_SMALLER = r"(?:smaller|tinier)"
_COMP = rf"(?P<comp>{_LARGER}|{_SMALLER})"
_CAPITAL_CONTINENT = {"EG": "Africa", "TR": "Asia", "KZ": "Asia", "RU": "Europe", "ID": "Asia"}


def _matches(text, *patterns):
    return any(re.fullmatch(pattern, text) for pattern in patterns)


def _exact_answer(question):
    """Resolve an unambiguous question frame directly against the data."""
    norm = question_body(_normal(question)).replace("what's ", "what is ").replace("where's ", "where is ")
    norm = norm.replace("u.s.a.", "usa").replace("u.s.", "us").replace("u.k.", "uk")
    norm = norm.replace("washington, d.c", "washington, dc").replace("washington dc", "washington, dc")
    norm = re.sub(r"^(?:please |(?:can|could|would) you (?:please )?(?:tell me )?|i would like to know )", "", norm)
    norm = re.sub(r",? please$", "", norm)
    calculated = _conversion(norm) or _arithmetic(norm)
    if calculated:
        return calculated

    places, currency_names, countries, cities, monies, regions, matcher = _index()
    names = []
    def slot(match):
        names.append(match[1])
        return "@"
    shape = matcher.sub(slot, norm)
    shape = re.sub(r"[,;:—]", " ", shape).strip()
    shape = re.sub(r"\s+", " ", shape)

    def one(table, name):
        possibilities = table.get(name, ())
        return next(iter(possibilities)) if len(possibilities) == 1 else None

    def country(name, allow_city=False):
        code = one(countries, name)
        return code or (one(cities, name) if allow_city else None)

    def currency_fact(code):
        names = ["the " + currency_names[k] for k in places[code]["currencies"]]
        return Fact("uses_currency", places[code]["name"], _list(names)) if names else None

    def group(codes, label, count):
        examples = [places[c]["name"] for c in EXAMPLES if c in codes][:count]
        return [Fact("examples", label, _list(examples), object_plural=len(examples) > 1)] if examples else None

    if len(names) == 1:
        name = names[0]
        code, city_code = country(name), one(cities, name)
        place_code = code or city_code
        if code and _matches(shape, rf"(?:what is |name |tell me |give me )?{_CAP} (?:of|in|for) @",
                             rf"what is @'s capital(?: city)?", rf"what is @ capital(?: city)?", rf"what @'s capital(?: city)? is",
                             rf"{_WH} city (?:is|serves as) (?:the )?capital(?: city)? of @",
                             rf"{_WH} city (?:is|serves as) @'s capital(?: city)?",
                             rf"@'s capital(?: city)?", rf"{_CAP} of @ is (?:what|which city)",
                             rf"what {_CAP} of @ is", rf"what do (?:they|people) call {_CAP} of @"):
            value = places[code]["capital"]
            return [Fact("capital", places[code]["name"], value)] if value else None
        if city_code and _matches(shape,
                rf"{_WH} country (?:has @ as (?:its |a |the )?capital(?: city)?|has its capital (?:in|at) @|is @ (?:the )?capital(?: city)? of)",
                rf"@ is {_CAP} of (?:what|which) country", rf"of {_WH} country is @ (?:the )?capital(?: city)?",
                rf"{_WH} (?:country's|nation's) capital(?: city)? is @", r"whose capital(?: city)? is @",
                r"@ is whose capital(?: city)?", r"where is @ the capital"):
            return [Fact("capital", places[city_code]["name"], places[city_code]["capital"])]
        if city_code and _matches(shape, rf"(?:in )?{_WH} country (?:is|would you find|contains) @(?: in| located| located in| found in)?",
                                  r"where (?:is @|@ is)(?: located)?", rf"where (?:can|would) (?:i|you) find @"):
            return [Fact("located_in", places[city_code]["capital"], places[city_code]["name"])]
        if place_code and _matches(shape, rf"(?:on |in )?{_WH} continent (?:is |would you find |contains )?@(?: (?:in|on|located in|located on|part of|belong to))?",
                                   rf"{_WH} continent does @ belong to", rf"where (?:is @|@ is)(?: located)?",
                                   rf"where in the world is @"):
            row = places[place_code]
            subject = row["name"] if code else row["capital"]
            continents = row["continents"] if code or len(row["continents"]) == 1 else [_CAPITAL_CONTINENT[place_code]]
            return [Fact("located_in", subject, _list(continents))]
        if place_code and _matches(shape,
                rf"{_WH} {_CURRENCY} (?:do|does|would|should|can|will) (?:@|(?:people|they|we|you|i)(?: in @)?) (?:use|need|spend|bring|take|pay with)(?: (?:in|for|to) @)?",
                rf"{_WH} {_CURRENCY} (?:is|can be) (?:used|spent|accepted) in @",
                rf"(?:what is |name |tell me )?(?:the )?(?:official |local )?currency (?:of|in|for) @",
                rf"what is @'s (?:official |local )?currency", rf"(?:what|which) currency @ uses",
                r"what (?:do (?:they|people|you) pay with|can i pay with) in @",
                rf"{_WH} {_CURRENCY} (?:do|should|would|will) i (?:need|use|take|bring) (?:when (?:i )?(?:visit|travel to)|if i (?:visit|go to)) @",
                rf"{_WH} {_CURRENCY} (?:is used|do they use) in (?:the )?country (?:whose capital is|with (?:its )?capital in) @"):
            fact = currency_fact(place_code)
            return [fact] if fact else None
        if code and _matches(shape, r"(?:tell me (?:something |a little )?about|what do you know about|what can you tell me about) @"):
            row = places[code]
            facts = [Fact("located_in", row["name"], _list(row["continents"]))]
            if row["capital"]:
                facts.append(Fact("capital", row["name"], row["capital"]))
            if money := currency_fact(code):
                facts.append(money)
            return facts
        count_words = {"a": 1, "one": 1, "two": 2, "three": 3, "1": 1, "2": 2, "3": 3}
        count_match = re.search(r"\b(a|one|two|three|[123]) (?:examples? of )?countr", shape)
        count = count_words[count_match[1]] if count_match else 3
        group_head = r"(?:which|what(?: are)?|name|list|give me|tell me|give an example of|give me an example of)(?: (?:me |some )?(?:a |one |two |three |[123] )?(?:examples? of )?)? *countr(?:ies|y)"
        if name in regions and _matches(shape, rf"{group_head} (?:are |is |can be found )?(?:in|part of|on) @"):
            region = regions[name]
            return group([k for k, r in places.items() if region in r["continents"]], "countries in " + region, count)
        if city_code and _matches(shape, rf"{_WH} continent (?:is|contains) (?:the )?country (?:whose capital is|with (?:its )?capital in) @(?: in| on)?"):
            row = places[city_code]
            return [Fact("located_in", row["name"], _list(row["continents"]))]
        money = one(monies, name)
        if money and _matches(shape, rf"(?:what is |name )?{_CAP} of (?:the )?country (?:that |which )?uses @"):
            found = [r for r in places.values() if money in r["currencies"]]
            if len(found) == 1 and found[0]["capital"]:
                return [Fact("capital", found[0]["name"], found[0]["capital"])]
        if money and _matches(shape, rf"{group_head} (?:that )?(?:uses?|spends?|pay with) @(?: as (?:its|their) currency)?",
                              rf"(?:in )?{_WH} countr(?:y|ies) is @ (?:used|accepted)(?: in)?", r"where (?:is @ used|can i use @)"):
            codes = [k for k, row in places.items() if money in row["currencies"]]
            obj = "the " + currency_names[money]
            if len(codes) == 1:
                return [Fact("uses_currency", places[codes[0]]["name"], obj)]
            if re.search(r"\bcountry\b", shape) and not count_match:
                count = 1
            choices = [c for c in EXAMPLES if c in codes][:count]
            if len(choices) == 1:
                return [Fact("uses_currency", places[choices[0]]["name"], obj)]
            return group(codes, "countries that use " + obj, count)
        if code and _matches(shape, rf"{group_head} (?:that )?borders? @", r"(?:which|what) countries share a (?:land )?border with @",
                             r"(?:what|which) (?:are )?@'s neighbou?rs"):
            neighbors = [places[k]["name"] for k in places[code]["borders"] if k in places]
            if neighbors:
                selected = neighbors[:count] if count_match else neighbors
                return [Fact("borders", places[code]["name"], _list(selected), object_plural=len(selected) > 1)]
        return None

    if len(names) != 2:
        return None
    a, b = names
    ca, cb = country(a), country(b)
    if ca and cb and ca != cb:
        comparison = re.fullmatch(
            rf"(?:which(?: country| one| of the (?:two|two countries)| of these countries)? (?:is (?:the )?|has (?:a |the )?)|what country is ){_COMP}"
            rf"(?: (?:in size|in area|by area|area|country))? @ (?:or|and) @(?: (?:by area|in area|in size))?", shape)
        if comparison is None:
            comparison = re.fullmatch(rf"(?:between |which (?:is )?)?@ (?:and|or) @ (?:which(?: (?:one|country))? )?(?:is |has (?:a |the )?){_COMP}(?: (?:area|in area|by area))?", shape)
        if comparison is None:
            comparison = re.fullmatch(rf"is @ or @ {_COMP}(?: (?:by area|in size))?", shape)
        if _matches(shape,
                r"do @ and @ (?:use|have|share) (?:the )?(?:same|a common) currenc(?:y|ies)",
                r"are @ and @ (?:using|sharing) the same currency",
                r"does @ (?:use|have|share) the same currency as @",
                r"(?:what|which) currency (?:do|does) (?:both )?@ and @ (?:both )?(?:use|share|have in common)",
                r"is the currency (?:in|of) @ the same as (?:in |that (?:in|of) )?@",
                r"do @ and @ (?:both )?pay (?:in|with) the same currency"):
            first, second = places[ca], places[cb]
            if not first["currencies"] or not second["currencies"]:
                return None
            common = sorted(set(first["currencies"]) & set(second["currencies"]))
            if common and set(first["currencies"]) == set(second["currencies"]):
                obj = _list(["the " + currency_names[k] for k in common])
                affirmative = True if shape.startswith(("do ", "does ", "is ", "are ")) else None
                return [Fact("uses_currency", first["name"], obj, polarity=affirmative),
                        Fact("uses_currency", second["name"], obj)]
            return [currency_fact(ca), currency_fact(cb)]
        if _matches(shape, r"are @ and @ (?:both )?(?:in|on) the same continent",
                    r"what continent are (?:both )?@ and @ (?:both )?(?:in|on)"):
            first, second = places[ca], places[cb]
            if first["continents"] == second["continents"] and len(first["continents"]) == 1:
                region = first["continents"][0]
                return [Fact("located_in", first["name"], region, polarity=True if shape.startswith("are ") else None),
                        Fact("located_in", second["name"], region)]
            return [Fact("located_in", row["name"], _list(row["continents"])) for row in [first, second]]
        verify = re.fullmatch(rf"is @ {_COMP} than @(?: (?:by area|in area|in size))?", shape)
        if comparison or verify:
            x, y = places[ca], places[cb]
            if min(x["area"], y["area"]) <= 0 or x["area"] == y["area"]:
                return None
            comp = (comparison or verify)["comp"]
            relation = "smaller" if comp in {"smaller", "tinier"} else "larger"
            first = (x["area"] < y["area"]) if relation == "smaller" else (x["area"] > y["area"])
            if verify:
                return [Fact(relation, x["name"], y["name"], polarity=first)]
            winner, other = (x, y) if first else (y, x)
            return [Fact(relation, winner["name"], other["name"])]
        if _matches(shape, r"does @ (?:border|share a (?:land )?border with) @",
                    r"do @ and @ (?:share a (?:land )?border|border (?:one another|each other))",
                    r"are @ and @ neighbou?rs", r"is @ (?:next to|a neighbou?r of) @"):
            if cb in places[ca]["borders"] and ca in places[cb]["borders"]:
                return [Fact("borders", places[ca]["name"], places[cb]["name"], polarity=True)]
            return None
    if ca and b in regions and _matches(shape, r"is @ (?:in|located in|part of|on the continent of) @"):
        present = regions[b] in places[ca]["continents"]
        # For countries with overseas territory the primary continent cannot
        # disprove a question about the extent of the entire state.
        if not present and ca in {"AU", "CL", "DK", "ES", "FR", "GB", "NL", "NO", "NZ", "PT", "US"}:
            return None
        return [Fact("located_in", places[ca]["name"], regions[b], polarity=present)]
    if cb and one(cities, a) and _matches(shape, rf"is @ {_CAP} of @", rf"is @ @'s capital(?: city)?"):
        actual = places[cb]["capital"]
        if not actual:
            return None
        if one(cities, a) == cb:
            return [Fact("capital", places[cb]["name"], actual, polarity=True)]
        return [Fact("capital", places[cb]["name"], actual)]
    if one(monies, a) and cb and _matches(shape, r"is @ (?:used|accepted) in @", r"is @ (?:the )?currency of @"):
        a, b = b, a
        ca = cb
        shape = "does @ use @"
    money = one(monies, b)
    if ca and money and places[ca]["currencies"] and _matches(shape, r"does @ (?:use|spend) @", r"do (?:people|they) in @ use @"):
        if money in places[ca]["currencies"]:
            return [Fact("uses_currency", places[ca]["name"], "the " + currency_names[money], polarity=True)]
        return [currency_fact(ca)]
    return None


# Tokenize the entire digit run before interpreting any part of it as a
# quantity. A malformed decimal/group separator must not create a new number.
_NUMBER_RUN = re.compile(r"[0-9]+(?:[.,_'’]+[0-9]+)*")
_NUMBER_LITERAL = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
_UNSUPPORTED_NUMBER = re.compile(r"[0-9][eE][+-]?[0-9]|[0-9]\s*[:_]\s*[0-9]")


def normalize_numbers(text):
    """Canonicalize English decimal and thousands notation, preserving prose punctuation."""
    # Vulgar fractions otherwise decompose to a numerator, a Unicode fraction
    # slash, and a denominator. Preserve a mixed number such as 1½ as well.
    text = re.sub(r"(?P<whole>[0-9])?(?P<fraction>[¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞])",
                  lambda m: ((m["whole"] + " ") if m["whole"] else "") +
                  unicodedata.normalize("NFKC", m["fraction"]), text).replace("⁄", "/")
    text = re.sub(r"(?<=[0-9])\s*/\s*(?=[0-9])", "/", text)
    if _UNSUPPORTED_NUMBER.search(text):
        return None
    pieces = []
    previous = 0
    for token in _NUMBER_RUN.finditer(text):
        if not _NUMBER_LITERAL.fullmatch(token[0]):
            return None
        pieces.extend((text[previous:token.start()], token[0].replace(",", "")))
        previous = token.end()
    pieces.append(text[previous:])
    return "".join(pieces)


def answer(question):
    """Try direct grammar, then bind an inferred operation to typed arguments."""
    from world_context import geographic
    from measurement_language import answer as measure
    question = normalize_numbers(question)
    if question is None:
        return None
    result = _exact_answer(question)
    if result:
        return result
    text = _normal(question).strip(" ?!.,")
    return measure(text) or geographic(text, _index())
