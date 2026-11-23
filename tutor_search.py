"""Offline grammar lookup. BM25 retrieves cards; only their reviewed text is returned."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from math import log
from pathlib import Path
import re
import unicodedata

CARDS = Path(__file__).resolve().parent / "data" / "grammar.json"
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*|[а-я]+|\d+")
# Strip questions about language while keeping function words a learner may contrast.
_FRAMES = re.compile(
    r"\b(?:what(?:'s| is) the difference between|what(?:'s| is) the rule for|"
    r"when (?:do|should|can) (?:i|we|you) (?:use|say)|"
    r"(?:how|why) (?:do|does|should|can|would) (?:i|we|you) (?:say|use)|"
    r"how (?:do|can) (?:i|we) (?:ask|form)|what does (.+?) mean|"
    r"when (?:is|are) (.+?) used|instead of|в каких случаях|по[ -]английски|"
    r"(?:is (?:it|that) ok)|if i say)\b"
)
_STOP = set("""
а или и же но ведь это этот чем чего для разница между отличается отличаются отличие отличия почему
зачем какой какая какое какие чем когда можно можешь пожалуйста как что где мне в на к по с о об
ли будет нужно надо лучше правильно правильнои неправильно говорить говорим сказать используем
использовать используется надо употреблять употребляется ставить ставится напиши покажи подскажи
объяснить объясните объясни расскажи расскажите помоги example examples please explain rule rules
выбрать выбирать пишут пишет писать говорят пишем употребляют добавлять случаи нужна нужен нужны
значит означает значат означают если такой прав понимать
why how when should using use difference between versus vs grammar english correct correctly
""".split())
_GENERIC = set("""
я ты он она они мы вы мой твой очень фраза слово предложение вопрос пример примеры время правило глагол
грамматика грамматику английский английском английского язык языка языку ошибку ошибки ответ правильно
tense tenses pronoun pronouns verb verbs words word sentence sentences example examples english
grammar grammatical a an the and or but instead what why how when where which who
i me my you your he she we they it in on at of for from to with is was be do does am are s
""".split())
_CONTRACTIONS = {
    "i'm":"i am", "you're":"you are", "we're":"we are", "they're":"they are",
    "he's":"he is", "she's":"she is", "it's":"it is", "there's":"there is",
    "isn't":"is not", "aren't":"are not", "wasn't":"was not", "weren't":"were not",
    "don't":"do not", "doesn't":"does not", "didn't":"did not",
    "can't":"can not", "cannot":"can not", "couldn't":"could not",
    "i've":"i have", "we've":"we have", "they've":"they have",
}
# Common Russian inflectional endings. Keep a meaningful stem even in short words.
_ENDING = re.compile(r"(иями|ьями|иях|иям|ием|ию|ия|ии|ами|ями|ого|ему|ому|его|ыми|ими|"
                     r"ая|ое|ые|ие|ый|ий|ой|ов|ев|ам|ям|ом|ем|ах|ях|ую|юю|ей|а|я|у|ю|ы|и|е|о|ь)$")
_WEEKDAYS = set("monday tuesday wednesday thursday friday saturday sunday".split())
_MONTHS = set("january february march april may june july august september october november december".split())

# Phrasal signatures are indexed from the same editorial aliases as ordinary
# words. They let a learner substitute a name, day or example verb in a question.
_PATTERNS = {
    "@did_go": r"\bdid(?:n't| not)?\s+(?:(?:i|you|she|he|they|we|it)\s+)?went\b",
    "@can_to": r"\bcan\s+to\s+[a-z]+\b|\bпосле can\b.{0,25}\bto\b",
    "@name": r"\bmy name(?: is|'s)\b",
    "@age": r"\bмне\s+(?:\d{1,3}|двадцать|тридцать|сорок|пятьдесят|десять)(?:\s+лет)?(?:\s*$|[?!.,]|\s+лет\b)|\bсколько мне лет\b",
    "@live_question": r"\b(?:спросить|узнать|вопрос)\b.{0,24}\bгде\b.{0,18}\bжив[еёу][а-яё]*",
    "@third_s": r"\b(?:окончани[а-я]+|добавл[а-я]+|нужн[а-я]*)\s+(?:ли\s+)?-?s\b|\bhe works\b|\bthird person\b|\b(?:add|adding)\s+(?:an?\s+)?-?s\b",
    "@article": r"\bартикл[а-я]+\b|\bindefinite article\b|^(?:(?:когда|зачем|где|почему)\s+)?(?:нуж[а-я]+|использ[а-я]+|писать|говорят|употреб[а-я]+)\s+(?:a|an)\s*[?.!]*$|\b(?:a|an)\b.{0,55}\b(?:букв[а-я]*|гласн[а-я]*|согласн[а-я]*)\b",
    "@article_sound": r"\b(?:артикл[а-я]+|a|an)\b.{0,55}\b(?:букв[а-я]*|гласн[а-я]*|согласн[а-я]*|vowel|consonant)\b",
    "@ongoing": r"\b(?:am|is|are)\s+[a-z]{2,}ing\b",
    "@origin": r"\bi(?: am|'m) from\b",
}


def _stem(word):
    if not re.fullmatch(r"[а-я]+", word):
        return word
    match = _ENDING.search(word)
    return word[:match.start()] if match and match.start() >= 3 else word


_STOP_STEMS = {_stem(word) for word in _STOP}
_GENERIC_STEMS = {_stem(word) for word in _GENERIC} | _STOP_STEMS


def tokens(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    text = text.translate(str.maketrans({"’":"'", "‘":"'", "ʼ":"'", "`":"'"}))
    signatures = [tag for tag, pattern in _PATTERNS.items() if re.search(pattern, text.strip())]
    text = _FRAMES.sub(lambda m: next((g for g in m.groups() if g), " "), text)
    terms = []
    for raw in _WORD.findall(text):
        for word in _CONTRACTIONS.get(raw, raw).split():
            stem = "weekday" if word in _WEEKDAYS else "month" if word in _MONTHS else _stem(word)
            if stem not in _STOP_STEMS:
                terms.append(stem)
    return tuple(terms + signatures)


@lru_cache(maxsize=1)
def _index():
    cards = json.loads(CARDS.read_text(encoding="utf-8"))
    records, frequencies = [], Counter()
    for card in cards:
        aliases = list(dict.fromkeys(seq for phrase in [card["title"], *card["aliases"]]
                                     if (seq := tokens(phrase))))
        keys = set().union(*map(set, aliases)) if aliases else set()
        counts = Counter()
        for seq in aliases:
            counts.update(seq)
            counts.update(seq)
        counts.update(tokens(card["rule"]))
        for ex in card["examples"]:
            counts.update(tokens(ex["en"]))
            counts.update(tokens(ex["ru"]))
        frequencies.update(counts.keys())
        records.append((card, aliases, keys, counts, sum(counts.values())))
    return records, frequencies, sum(r[-1] for r in records) / max(1, len(records))


def _contains(sequence, portion):
    return any(sequence[i:i + len(portion)] == portion
               for i in range(len(sequence) - len(portion) + 1))


def _rank(query):
    records, df, mean_len = _index()
    n = len(records)
    if not n or not query:
        return []
    unique = set(query)
    if len(unique) == 1 and next(iter(unique)) in _GENERIC_STEMS:
        return []
    # Unmatched terms stay in the denominator, including words absent from every card.
    idf = {w: log(1 + (n - df[w] + .5) / (df[w] + .5)) for w in unique}
    evidence = {w: (3.5 if w.startswith("@") else .38 if w in _GENERIC_STEMS else 1.0)
                * idf[w] for w in unique}
    total = sum(evidence.values())
    hits = []
    for card, aliases, keys, counts, size in records:
        # The article card covers a/an, not the definite article or its contrast.
        if card["id"] == "a-an" and ("определенн" in unique or
                ("the" in unique and ("артикл" in unique or unique & {"a", "an"}))):
            continue
        common = unique & keys
        if not common:
            continue
        query_coverage = sum(evidence[w] for w in common) / total
        bm25 = sum(idf[w] * (2.4 * counts[w])
                   / (counts[w] + 1.4 * (.3 + .7 * size / mean_len))
                   for w in unique if w in counts)
        best = 0.
        for alias in aliases:
            aset = set(alias)
            shared = unique & aset
            if not shared:
                continue
            covered = sum(evidence[w] for w in shared) / total
            precision = len(shared) / len(aset)
            exact = query == alias
            contiguous = len(alias) >= 2 and _contains(query, alias)
            # Pairs like "a/an" and "do/does" have meaning together. Common words
            # alone in unrelated questions must not authorize a factual answer.
            specific = bool(shared - _GENERIC_STEMS)
            same_pair = len(aset) == 2 and len(shared) == 2
            if not specific and not (len(shared) >= 2 and (exact or contiguous or same_pair)):
                continue
            if len(unique) == 1 and not (exact or (len(aset) <= 4 and df[next(iter(unique))] <= 2)):
                continue
            explicit_example = ("@article_sound" in shared or
                                ("@third_s" in shared and "s" in unique
                                 and bool(unique & {"he", "she", "it"})))
            if covered < (.32 if explicit_example else .50) or query_coverage < (.34 if explicit_example else .60):
                continue
            strength = (1.8 * covered + .8 * precision + 1.0 * query_coverage
                        + 1.1 * exact + .55 * contiguous)
            best = max(best, strength)
        if best:
            hits.append((best + .12 * bm25 / sum(idf.values()), card))
    return sorted(hits, key=lambda entry: entry[0], reverse=True)


def lookup(query: str) -> dict:
    if not isinstance(query, str) or not query.strip() or len(query) > 600:
        candidates = []
    else:
        candidates = _rank(tokens(query))
    if not candidates or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .13):
        return {"found": False,
                "answer": "В моей базе пока нет достаточно точного ответа. Уточни правило или приведи английскую фразу.",
                "source": None, "examples": [], "contrast": ""}
    card = candidates[0][1]
    return {"found": True, "answer": card["rule"],
            "source": {"id": card["id"], "title": card["title"]},
            "examples": [dict(ex) for ex in card["examples"]], "contrast": card.get("contrast") or ""}
