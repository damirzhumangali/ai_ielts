"""Read the price of a named purchase from the learner's own account."""
from dataclasses import dataclass
import re

_QUESTION = re.compile(
    r"^(?:(?:а|и|так|тогда|напомни|скажи|сэм|sam|so|and|again|remind me|please)[, :]+)*"
    r"(?:(?:how much(?: money)? (?:(?:did|do|does|has|have|had)\b.*?\b(?:cost|pay|paid|spend|spent|come to)|was|were|is)|"
    r"what (?:was|is) (?:the )?(?:price|cost|fare)|сколько\b.*\b(?:стоил\w*|стоит|стоят|обош[её]л\w*|"
    r"обошл\w*|потрат\w*|(?:за|у|вы)?платил\w*|отдал\w*|вышл\w*)|"
    r"во сколько\b.*\bобош\w*|за сколько\b.*\b(?:купил\w*|покупал\w*|взял\w*)|какая была цена)\b)",
    re.I)
_COST = r"costs?|was|were|came to|стоил[аио]?|стоит|стоят|обош[её]лся|обошл(?:ась|ись|ось)"
_PAY = r"paid|spent|заплатил[аио]?|уплатил[аио]?|отдал[аио]?|потратил[аио]?"
_BUY = r"bought|purchased|купил[аио]?|покупал[аио]?|взял[аио]?"
_CURRENCY = (r"(?:US\s+|Canadian\s+|Australian\s+)?dollars?|bucks?|euros?|pounds?|rubles?|roubles?|tenge|"
             r"cents?|pesos?|yen|yuan|rupees?|francs?|доллар(?:а|ов)?|рубл(?:ь|я|ей)|фунт(?:а|ов)?|"
             r"цент(?:а|ов)?|франк(?:а|ов)?|песо|юан(?:ь|я|ей)|евро|тенге|тг|USD|EUR|GBP|RUB|KZT")
_WORDNUM = (r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
            r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
            r"hundred|thousand|million|один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|"
            r"десять|\w+надцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
            r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тысяч[ауи]?|миллион(?:а|ов)?")
_DIGITS = r"\d+(?:[.,]\d+|[ \u00a0\u202f]\d{3}(?!\d))*(?:\s+(?:тысяч\w*|миллион\w*|thousand|million))?"
_NUMBER = rf"(?:{_DIGITS}|(?:{_WORDNUM})(?:(?:[- ]| and )(?:{_WORDNUM}))*)"
_QUALIFIER = (r"at least|at most|no more than|less than|more than|under|over|about|roughly|around|approximately|"
              r"не больше|не более|не меньше|не менее|меньше|больше|примерно|около|почти")
_MONEY = re.compile(rf"(?<!\w)(?:(?:{_QUALIFIER})\s+)?(?:[$£€₽₸]\s*{_DIGITS}|{_NUMBER}\s*(?:{_CURRENCY})\b|{_DIGITS}\s*[$£€₽₸])", re.I)
_STOP = re.compile(
    rf"\b(?:{_COST}|{_PAY}|{_BUY}|price|the|pricey|spend|pay|how|much|exactly|in|for|of|a|an|"
    r"on|my|own|our|was|did|does|do|has|have|had|much|me|you|i|remind|sam|and|please|so|costing|"
    r"сэм|сколько|стоила?|стоят|цена|цену|была|купить|взяла?|напомни|скажи|во|я|за|для|мы|"
    r"ты|мне|моя|свой|свою|свои|наши|этот|ту|нам|его|каждый|пришлось|"
    r"what|in|that|is|it|its|were|our|your|his|her|theirs|we|she|he|they|this|these|those|to|"
    r"myself|money|in total|the|она|он|они|оно|это|эта|тот|наш|наш[аиу]|мо[йяеёи]|мою|твой|"
    r"ту|эту|ему|ей|за|с|к|и|на|в|а|же|именно|денег|из|того|тот|тогда)\b", re.I)
_UNASSERTED = re.compile(
    r"\b(?:if|might|could|would|should|will|suppose|almost|maybe|budget(?:ed)?|expected|estimated|"
    r"если|может|мог\w*|бы|будет|хотел\w*|почти|кажется|наверное|наверно|бюджет\w*|планир\w*)\b|[«“\x22]", re.I)
_NEGATIVE = re.compile(r"\b(?:did not|(?:didn|wasn|weren)['’]t|never|not|не)\b", re.I)
_CORRECTION = re.compile(r"(?:^|[.,;:]\s*)(?:actually|correction|i mean|rather|in fact|нет|точнее|поправка|вернее|на самом деле)\b", re.I)
_RANGE = re.compile(r"\b(?:between|from|от|до)\s+(?:\d[\d,. ]*\s+(?:до|to)\s+)?$", re.I)
_SPLIT = re.compile(r"(?:,?\s+\b(?:and|but|while|whereas|а|но|и)\b\s+|[,;]\s*)", re.I)
_LINKS = [
    re.compile(rf"\b(?:{_PAY})\s+@\s+(?:for|on|за|на)\s+(?P<item>.+)$", re.I),
    re.compile(rf"^(?P<item>.+?)\s+(?:{_COST})\s+(?:(?:мне|нам|в|me|us)\s+)*@$", re.I),
    re.compile(rf"\b(?:{_BUY})\s+(?P<item>.+?)\s+(?:for|за)\s+@$", re.I),
    re.compile(rf"^(?:за|на)\s+(?P<item>.+?)\s+(?:(?:я|мы)\s+)?(?:{_PAY})\s+@$", re.I),
    re.compile(rf"\b(?:{_PAY})\s+(?:за|на|for)\s+(?P<item>.+?)\s+@$", re.I),
    re.compile(r"^(?P<item>.+?)\s*[—–:]\s*@$", re.I),
]


@dataclass(frozen=True)
class Purchase:
    item: frozenset
    amount: str


def _item(text):
    words = re.findall(r"[а-яa-z]+", _STOP.sub(" ", text.casefold().replace("ё", "е")))
    keys = set()
    for word in words:
        if word.isascii():
            key = word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        else:
            key = re.sub(r"(?<=[а-я]{3})(?:ами|ями|ого|его|ому|ему|ах|ях|ом|ем|ой|ей|ы|и|е|у|ю|а|я|ь)$", "", word)
        keys.add(key)
    return frozenset(keys)


def _purchases(history):
    facts = []
    for turn in history:
        # Mask amounts before splitting so decimals and number words such as
        # "one hundred and five" cannot be mistaken for clause boundaries.
        amounts = list(_MONEY.finditer(turn))
        if not amounts or "@" in turn:
            continue
        masked = _MONEY.sub("@", turn)
        index = 0
        for sentence in re.split(r"(?<=[.!?])\s+", masked):
            corrected = bool(_CORRECTION.search(sentence))
            last_item = frozenset()
            replace_rejected = False
            if re.match(r"\s*(?:if|suppose|если)\b", sentence, re.I) or "?" in sentence or re.search(r'[«“"]', sentence):
                index += sentence.count("@")
                continue
            for part in _SPLIT.split(sentence):
                count = part.count("@")
                values = amounts[index:index + count]
                index += count
                if count != 1 or _UNASSERTED.search(part) or _RANGE.search(part.split("@")[0]):
                    last_item, replace_rejected = frozenset(), False
                    continue
                clause = _CORRECTION.sub("", part).strip(" ,:.!?")
                negation = _NEGATIVE.search(clause)
                if negation:
                    # Keep the same transaction pattern when withdrawing an
                    # earlier amount ("didn't cost", "не стоила", "wasn't").
                    clause = _NEGATIVE.sub(lambda m: "was " if m[0].lower().startswith(("wasn", "weren")) else "", clause)
                    clause = " ".join(clause.split())
                item = frozenset()
                for pattern in _LINKS:
                    if match := pattern.search(clause):
                        item = _item(match["item"])
                        break
                if not item and last_item and (match := re.fullmatch(r"@\s+(?:for|on|за|на)\s+(.+)", clause, re.I)):
                    item = _item(match[1])
                if not item and last_item and replace_rejected and re.fullmatch(r"(?:(?:за|в|it was|it cost) )?@", clause, re.I):
                    item = last_item
                if not item and corrected and facts and re.fullmatch(r"(?:это было |it was |это |it cost )?@", clause, re.I):
                    # An elliptical correction only identifies a purchase when
                    # there is a single possible referent in the active story.
                    candidates = {fact.item for fact in facts}
                    if len(candidates) == 1:
                        item = next(iter(candidates))
                if not item:
                    last_item, replace_rejected = frozenset(), False
                    continue
                amount = values[0][0].strip()
                if negation:
                    facts = [fact for fact in facts if fact.item != item or fact.amount != amount]
                elif corrected or replace_rejected and last_item == item:
                    facts = [fact for fact in facts if fact.item != item]
                if not negation:
                    facts.append(Purchase(item, amount))
                last_item, replace_rejected = item, bool(negation)
    return facts


def answer(question, history, language):
    """Resolve a price question against purchases, keeping the original amount and currency."""
    if (not history or not _QUESTION.match(question) or _UNASSERTED.search(question) or _NEGATIVE.search(question)
            or re.search(r"\bсколько (?:времени|часов|минут|дней|сил|литров)\b", question, re.I)):
        return None
    facts = _purchases(history)
    terms = _item(question)
    if not any(terms.issubset(_item(turn)) for turn in history) or not terms and not facts:
        return None
    matches = [fact for fact in facts if terms.issubset(fact.item)]
    values = {fact.amount for fact in matches}
    if len(values) == 1:
        return next(iter(values)) + "."
    if len(values) > 1:
        return "О какой покупке ты спрашиваешь?" if language == "ru" else "Which purchase do you mean?"
    return ("Из твоего рассказа я не могу определить эту цену." if language == "ru"
            else "I can't tell the price of that item from your story.")
