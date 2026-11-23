"""Interpret the operation and bind its place arguments inside conversational clauses."""
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re

from answer_realizer import Fact
from world_intents import classify


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    text: str
    country: str | None
    city: frozenset
    currency: str | None
    region: str | None


@lru_cache(maxsize=1)
def _city_names():
    from world_reasoning import _normal
    with gzip.open(Path(__file__).resolve().parent / "data/world_cities.json.gz", "rt") as data:
        names = {}
        for name, countries in json.load(data).items():
            names.setdefault(_normal(name), set()).update(countries)
    return names


def _unique(values):
    return next(iter(values)) if len(values) == 1 else None


def _mentions(text, index):
    from world_reasoning import _normal
    _, _, countries, capitals, monies, regions, matcher = index
    found = []
    for m in matcher.finditer(text):
        name = m[1]
        # "us" is routinely a pronoun; the country requires a determiner or abbreviation.
        if name == "us" and m[0] == "us" and not re.search(r"\b(?:in|across|from|to) $", text[:m.start()]):
            continue
        found.append(Mention(m.start(), m.end(), name, _unique(countries.get(name, ())),
                             frozenset(capitals.get(name, ())), _unique(monies.get(name, ())), regions.get(name)))
    names = _city_names()
    words = list(re.finditer(r"[a-z][a-z'-]*", text))
    for i, word in enumerate(words):
        if any(m.start <= word.start() < m.end for m in found):
            continue
        for j in reversed(range(i, min(i + 6, len(words)))):
            end = words[j].end()
            spelling = text[word.start():end]
            candidates = names.get(spelling)
            if not candidates or any(m.start < end and m.end > word.start() for m in found):
                continue
            # A place name can be an ordinary word. Require a locative cue
            # for short, ambiguous words such as "nice", "reading", or "mobile".
            if spelling in {"reading", "nice", "mobile", "orange", "spring", "springfield", "commerce", "college", "trip", "travel"}:
                if not re.search(r"\b(?:in|visit|visiting|to|from|near) $", text[:word.start()]):
                    continue
            found.append(Mention(word.start(), end, _normal(spelling), None, frozenset(candidates), None, None))
            break
    return sorted(found, key=lambda m: m.start)


_BLOCK = re.compile(r"\b(?:exchange rate|worth|convert|loan|atm|bank fee|how much money|how much cash|how much does|"
                    r"passport|visa|safe|crime|cheapest|cheaper|expensive|buy|afford|budget|salary|salaries|earn|richer|"
                    r"population|inhabitants|area code|square (?:miles|kilo[mw]e?tre?s?)|born|political|"
                    r"president|prime minister|election|historical|history|used to|years ago|formerly|once was|"
                    r"weather|climate|speed|flight time|how far|how long|why|percent|meaning|define|spell|pronounce|"
                    r"favourite|favorite|opinion|believe|think|rather than|except|instead of|without)\b|\b(?:18|19|20)\d\d\b")
_QUERY = re.compile(r"\b(?:what|which|whose|where|do|does|is|are|tell|give|name|identify|compare|find|wonder|remind|"
                    r"looking for|need to know|trying to remember)\b")
_TOPIC = {
    "currency": r"currency|currencies|money|cash|coins?|banknotes?|pay with|pay in|prices? (?:shown|listed|quoted)",
    "capital": r"capital|seat of (?:the )?government",
    "continent": r"continents?|part of the world",
    "location": r"country|nation|located|where|land in",
    "size": r"bigger|biggest|larger|largest|greater|smaller|smallest|territory|area|space|ground|sizes?|geographically",
    "border": r"borders?|neighbou?rs?|neighbou?ring|adjacent|territories touch",
}


def geographic(text, index):
    """Classify a relation from text, then execute it using typed entities only."""
    from world_reasoning import _CAPITAL_CONTINENT, _list, _normal
    if not _QUERY.search(text) or _BLOCK.search(text) or re.search(r"\b(?:not|never|isn't|isnt|was|were|wasn't)\b", text):
        return None
    mentions = _mentions(text, index)
    if not 1 <= len(mentions) <= 4:
        return None
    # Keep antecedents available when the direct question is in a later clause.
    clauses = list(re.finditer(r"(?:^|[?.,;!]\s+|\s+then\s+)([^?.,;!]+)", text))
    focus = text
    for clause in reversed(clauses):
        if re.search(r"\b(?:what|which|whose|where|how|do|does|are|is|could you|can you)\b", clause[1]):
            focus = clause[1]
            break
    # An unknown named destination cannot acquire the geography of a different
    # place in a subordinate clause. Check the entity immediately governed by
    # common destination prepositions rather than searching the whole sentence.
    for place in re.finditer(r"\b(?:in|visiting|travelling to|traveling to|headed to|trip to|flying to) (?:the )?([a-z][a-z'-]*)", text):
        word = place[1]
        if word in {"a","an","which","what","order","terms","my","the","fact","this","that","area","size","common","country","city","total","person"}:
            continue
        if not any(m.start <= place.start(1) < m.end for m in mentions):
            return None
    masked = text
    for m in reversed(mentions):
        masked = masked[:m.start] + " @ " + masked[m.end:]
    masked_focus = focus
    for m in sorted(mentions, key=lambda item: len(item.text), reverse=True):
        masked_focus = re.sub(r"(?<!\w)" + re.escape(m.text) + r"(?!\w)", " @ ", masked_focus)
    intent = classify(masked_focus) or classify(masked)
    if not intent or not re.search(r"\b(?:" + _TOPIC[intent] + r")\b", focus):
        return None

    places, currencies, _, capitals, _, _, _ = index
    # A topic noun is not enough to change an unsupported question about
    # its properties or a person's finances into a fact about a country.
    if (re.search(r"\b(?:my|your|his|her|their|our) (?:savings|job|family|friend|bank|account)\b", text)
            or re.search(r"\b(?:what|which) (?:colou?r|year|month|language|building|street|type of government)\b", focus)
            or re.search(r"\b(?:how much|how many|when|who founded|who runs|how did)\b", focus)):
        return None

    geo = [m for m in mentions if m.country or m.city]
    money = [m for m in mentions if m.currency]
    if not geo or any(m.region for m in mentions) or money:
        return None
    explicit = {m.country for m in geo if m.country}
    resolved = []
    for m in geo:
        code = m.country or _unique(m.city & explicit) or _unique(m.city)
        if not code or code not in places:
            return None
        resolved.append((m, code))

    # Disambiguate "from A to B" in a world/currency question by the
    # destination role, without assuming either endpoint for comparisons.
    if intent in {"currency", "capital", "location", "continent"} and len(set(c for _, c in resolved)) == 2:
        if len(resolved) == 2:
            (first, _), (second, _) = resolved
            if (re.search(r"\bfrom\s*$", text[:first.start])
                    and re.search(r"\b(?:to|towards)\s*$", text[first.end:second.start])):
                resolved = [resolved[1]]
    codes = list(dict.fromkeys(code for _, code in resolved))
    if len(codes) > 2:
        return None

    if len(codes) == 2:
        first, second = (places[k] for k in codes)
        if any(not m.country for m in geo):
            # Countries supply area and borders. The database has no city areas.
            if intent in {"size", "border"}:
                return None
        if intent == "size":
            if (not re.search(r"\b(?:larger|greater|more|bigger|smaller|less|smallest|largest|most|least|biggest|sizes?)\b", focus)
                    or re.search(r"\b(?:only|urban|forest|water|farmland|land area)\b", focus)):
                return None
            if not all(row["area"] > 0 for row in (first, second)) or first["area"] == second["area"]:
                return None
            small = re.search(r"\b(?:smaller|less|least|smallest)\b", focus)
            rel = "smaller" if small else "larger"
            wins = first["area"] < second["area"] if small else first["area"] > second["area"]
            if re.search(r"\bis\b.*\bthan\b", focus):
                return [Fact(rel, first["name"], second["name"], polarity=wins)]
            if not re.search(r"\b(?:which|what|compare)\b", focus):
                return None
            a, b = (first, second) if wins else (second, first)
            return [Fact(rel, a["name"], b["name"])]
        if intent == "currency" and re.search(r"\b(?:same|both|common|share|different)\b", focus):
            if not all(row["currencies"] for row in (first, second)):
                return None
            return [Fact("uses_currency", row["name"], _list(["the " + currencies[k] for k in row["currencies"]])) for row in (first, second)]
        if intent == "border" and codes[0] in second["borders"] and codes[1] in first["borders"]:
            return [Fact("borders", first["name"], second["name"])]
        return None

    # Pronoun/name + 'from X' does not establish the location of a named third party.
    if re.search(r"\b(?:he|she|friend|boss|brother|sister)\b", focus):
        return None
    code = codes[0]
    row = places[code]
    city = next((m for m, _ in resolved if not m.country and m.city), None)
    city_label = row["capital"] if city and code in capitals.get(city.text, ()) else city.text.title() if city else None
    # A query containing an unfamiliar target cannot borrow an entity from
    # an unrelated earlier sentence. Only an explicit anaphor licenses that.
    focus_keys = [m for m in geo if m.text in _normal(focus)]
    if not focus_keys and not re.search(r"\b(?:there|that|this|it|its|their|they|local|locals|arrive|land|bring|carry|am i in|should i take|will i be|will i use)\b", focus):
        return None
    if re.search(r"\b(?:currency|capital|continent) (?:of|for|in) (?!the (?:country|city)|this |that )([a-z][a-z'-]+)", focus):
        tail = re.search(r"\b(?:currency|capital|continent) (?:of|for|in) (.+)$", focus)[1]
        target = tail.removeprefix("the ")
        if not any(target == m.text or target.startswith(m.text + " ") for m in geo) and not re.match(r"(?:that|this|its|there|country|city)\b", target):
            return None
    if intent == "currency" and row["currencies"]:
        return [Fact("uses_currency", row["name"], _list(["the " + currencies[k] for k in row["currencies"]]))]
    if intent == "capital" and row["capital"]:
        if city and not re.search(r"\b(?:country|nation|national|belongs|whose|visiting)\b", text):
            return None
        if city and re.search(r"\b(?:capital of|national capital)\b", text) and row["capital"] != city_label and not re.search(r"\b(?:country|nation)\b", text):
            return None
        if city and "capital" in focus and re.search(r"\b(?:country|nation|whose)\b", focus) and not re.search(r"\b(?:its|the country's|its country's|country's capital city|capital of the country)\b", focus):
            if code not in capitals.get(city.text, ()):
                return None
        return [Fact("capital", row["name"], row["capital"])]
    if intent == "continent":
        continents = row["continents"]
        if city_label and len(continents) > 1:
            if code not in capitals.get(city.text, ()) or code not in _CAPITAL_CONTINENT:
                return None
            continents = [_CAPITAL_CONTINENT[code]]
        return [Fact("located_in", city_label or row["name"], _list(continents))]
    if intent == "location" and city_label:
        return [Fact("located_in", city_label, row["name"])]
    return None
