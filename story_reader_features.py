"""Surface features for the bilingual reader. All feature values depend only on the input text."""
from functools import lru_cache
import re

import numpy as np

from english_rephrase import PAST, VERBS
from tutor_search import _stem


_TOKEN = re.compile(r"(?:[$€£₽₸]\s*)?\d+(?:[:.,]\d+)*|[^\W\d_]+(?:['’‑-][^\W\d_]+)*|[^\w\s]|_", re.UNICODE)
_RU = re.compile("[а-яё]", re.I)
def tokens(text):
    """Return matches in the original string so predicted spans preserve case and spacing."""
    return list(_TOKEN.finditer(text))


@lru_cache(maxsize=12000)
def key(word):
    w = word.casefold().replace("ё", "е").replace("’", "'").replace("‑", "-")
    if not w.isalpha() and w.endswith("'s"):
        w = w[:-2]
    if _RU.search(w):
        # Russian past-tense gender/number share a stem with the infinitive.
        w = re.sub(r"(?:ть|л[аои]?)(?:ся|сь)?$", "", w) if re.search(r"[аиеуяыо](?:ть|л[аои]?)(?:ся|сь)?$", w) else w
        return _stem(w)
    if w in PAST:
        return PAST[w]
    if len(w) > 4:
        if w.endswith(("ied", "ies")):
            return w[:-3] + "y"
        if w.endswith(("ed", "ing")):
            base = w[:-2] if w.endswith("ed") else w[:-3]
            if base + "e" in VERBS:
                return base + "e"
            if len(base) > 2 and base[-1] == base[-2]:
                return base[:-1]
            return base
        if w.endswith(("ches", "shes", "xes", "sses")):
            return w[:-2]
        if w.endswith("s") and not w.endswith(("ss", "us", "is")):
            return w[:-1]
    return w


def _words(text):
    return set(text.split())


_PRONOUN = _words("i me you he him she her it we us they them я меня мне мной мы нам нас ты вы он его ему им она её ее ей они их")
_DETERMINER = _words("the a an this that these those another each every some both этот эта это тот этот эти ту эту те каждый оба обе")
_POSSESSIVE = _words("my your his her our their its mine yours ours theirs мой моя мое мои моего моей мою твой твоя наш наша наши свой свою свои его ее их")
_PREP = _words("of for to in on at from by with into onto inside outside under over near beside through across "
               "before after during between against until since about around above behind without "
               "в во на у при с со к ко под над по о об от из из-за до за для перед через около возле между рядом")
_LOCATION_PREP = _words("in on at inside outside into onto under over near beside behind above by between across "
                        "в во на у под над возле за около рядом между")
_TIME_UNIT = re.compile(r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|секунд\w*|минут\w*|час(?:а|у|ов|ами)?|полчаса|день|дня|дней|сут\w*|недел\w*|месяц\w*|год(?:а|ов)?|лет")
_CURRENCY = re.compile(r"pounds?|sterling|bucks?|dollars?|cents?|pence|euros?|rubles?|roubles?|tenge|руб(?:ль|ля|лей|ли|лях)?|тенге|доллар\w*|евро|фунт\w*|копе[еий]\w*")
_CALENDAR = re.compile(r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?|january|february|march|april|may|june|july|august|september|october|november|december|"
                       r"понедельник\w*|вторник\w*|сред[ауые]|четверг\w*|пятниц\w*|суббот\w*|воскресень\w*|январ\w*|феврал\w*|март[ае]?|апрел\w*|ма[ейя]|ию[нл]\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*")
_DAYTIME = _words("yesterday today tomorrow morning noon evening afternoon night midnight dawn осенью весной летом зимой утром вечером днём днем ночью вчера позавчера сегодня завтра полдень полночь")
_NUMWORDS = _words("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
                   "twenty thirty forty fifty sixty seventy eighty ninety hundred thousand half quarter dozen couple both "
                   "один одна одну одно два две три четыре пять шесть семь восемь девять десять оба обе сто двести триста четыреста полтора полторы половина четверть")
_PERSON = re.compile(r"(?:aunt|uncle|brother|sister|mum|mom|dad|mother|father|wife|husband|son|daughter|cousin|child|grandmother|grandfather|"
                     r"friend|neighbour|neighbor|colleague|teacher|tutor|coach|driver|manager|supervisor|visitor|guest|partner|student|clerk|worker)s?|"
                     r"брат\w*|сестр\w*|мам[аеыу]?|пап[аеуы]?|мат[ьиер]\w*|отец|отц\w*|дяд\w*|тет\w*|сын\w*|доч\w*|бабуш\w*|дедуш\w*|"
                     r"друг|другу|друга|подруг\w*|друз\w*|приятел\w*|сосед\w*|учител\w*|преподавател\w*|водител\w*|коллег\w*|тренер\w*|студент\w*")
_PLACE = re.compile(r"(?:room|station|hall|office|school|park|bridge|garden|street|shop|market|town|village|library|beach|floor|studio|garage|kitchen|city|home|house|café|cafe|airport|entrance)s?|"
                    r"комнат\w*|станци\w*|вокзал\w*|офис\w*|школ\w*|парк\w*|улиц\w*|магазин\w*|рын\w*|город\w*|дом[аеу]?|библиотек\w*|гараж\w*|кухн\w*|деревн\w*")
_COLOUR = re.compile(r"red|blue|green|yellow|purple|white|black|orange|brown|grey|gray|pink|красн\w*|син(?:ий|яя|ее|юю|ем|его)|голуб\w*|зелен\w*|желт\w*|бел\w*|черн\w*|фиолет\w*|сер(?:ый|ая|ую|ое)")
_REASON = _words("because since due as потому поскольку ведь из-за чтобы")
_RESULT = _words("therefore so thus hence поэтому вследствие значит пришлось")
_CORRECT = _words("actually sorry instead rather correction meant точнее вернее перепутал перепутала поправка вместо оказалось")
_CONTRAST = _words("but although yet whereas however though но хотя зато однако а")
_NEG = _words("no not never nobody nothing neither нет не ни никто ничего никогда")
_AUX = _words("am is are was were be have has had did do does will can could would should may might must был была было были есть будет")
_NAME_CUE = _words("name named called naming nickname имя имени зовут звали назывался называлась называлось прозвище")
_QUOTE = _words('« » “ ” " ‘ ’')
_TRANSPORT = re.compile(r"(?:bus|train|tram|bicycle|bike|car|ferry|taxi|scooter|motorcycle|boat|plane|subway|metro)s?|"
                        r"автобус\w*|трамва\w*|метро|поезд\w*|машин\w*|такси|велосипед\w*|"
                        r"самокат\w*|мотоцикл\w*|пешком|лодк\w*|паром\w*|электричк\w*")
_MEASURE = re.compile(r"(?:kilo(?:gram|metre|meter)?|gram|litre|liter|metre|meter|mile|foot|feet|inch|yard|pound)s?|"
                      r"км|кг|см|мл|метр\w*|километр\w*|литр\w*|килограмм\w*|грамм\w*|сантиметр\w*")
_SOURCE = _words("from out из изо от со")
_DESTINATION = _words("to into toward towards onto до к ко")
TOKEN_FEATURES = ("letter", "number", "punctuation", "capital", "mid_capital", "pronoun", "determiner", "possessive",
                  "prep", "location_prep", "location", "person", "calendar", "daytime", "unit", "currency", "quantity",
                  "clock", "year", "colour", "action", "auxiliary", "reason", "result", "contrast", "correction",
                  "negation", "name_cue", "quoted", "clause_start", "clause_end", "relative_position", "length",
                  "transport", "measure", "source_prep", "destination_prep")


@lru_cache(maxsize=12000)
def _lexical(raw):
    w = raw.lower().replace("ё", "е").replace("’", "'")
    digit = any(c.isdigit() for c in w)
    letter = any(c.isalpha() for c in w)
    currency = bool(_CURRENCY.fullmatch(w)) or any(c in "$€£₽₸" for c in w)
    quantity = digit or any(part in _NUMWORDS for part in w.split("-")) or bool(re.fullmatch(r"[а-я]+(?:надцать|дцать|десят|сот)|сорок|девяносто|тысяч\w*", w))
    action = key(w) in VERBS or w in PAST or bool(re.fullmatch(r"[a-z]{2,}(?:ing|ed)|[а-я]+(?:ил|ал|ел|ял|ул)[аои]?|[а-я]+(?:ает|яют|ится|ется|или|али|ять|еть|ить|ать)",w))
    return (letter, digit, not letter and not digit, raw[:1].isupper(), w in _PRONOUN, w in _DETERMINER,
            w in _POSSESSIVE or w.endswith("'s"), w in _PREP, w in _LOCATION_PREP, bool(_PLACE.fullmatch(w)),
            bool(_PERSON.fullmatch(w)), bool(_CALENDAR.fullmatch(w)), w in _DAYTIME, bool(_TIME_UNIT.fullmatch(w)),
            currency, quantity, bool(re.fullmatch(r"\d{1,2}:\d{2}|am|pm",w)), bool(re.fullmatch(r"(?:19|20)\d\d",w)),
            bool(_COLOUR.fullmatch(w)), action, w in _AUX, w in _REASON, w in _RESULT, w in _CONTRAST,
            w in _CORRECT, w in _NEG or w.endswith("n't"), w in _NAME_CUE)


def token_features(matches):
    matches = list(matches)
    result = np.zeros((len(matches), len(TOKEN_FEATURES)), dtype=np.float32)
    start, quoted = True, False
    for i, match in enumerate(matches):
        raw = match.group()
        lex = _lexical(raw)
        if raw in _QUOTE:
            quoted = raw in {"«", "“", "‘"} or (raw == '"' and not quoted)
        end = i == len(matches)-1 or matches[i+1].group() in {",", ".", "!", "?", ";", ":"}
        word = raw.casefold().replace("ё", "е")
        result[i] = (*lex[:4], lex[3] and not start, *lex[4:], quoted, start, end,
                     i / max(1,len(matches)-1), min(1.,len(raw)/14), bool(_TRANSPORT.fullmatch(word)),
                     bool(_MEASURE.fullmatch(word)), word in _SOURCE, word in _DESTINATION)
        start = raw in {".", "?", "!", ";", ":", ","}
    return result


# These are overlapping observations, not a forced classification: e.g. a
# question about a person's age mentions both a person and a quantity.
_QUESTION_CUES = {
    "who": r"who|whose|which person|кто|чей|чья|чье|который из людей",
    "recipient": r"to whom|who(?:m)? (?:did|was|were|received|got)|who .* (?:to|for)|для кого|кому|к кому|у кого",
    "where": r"where|which (?:place|room|city|town|building)|what (?:place|city|room)|где|куда|откуда|в как\w+ (?:мест\w*|город\w*|комнат\w*)",
    "when": r"when|what time|which (?:day|month|year)|what (?:day|month|year)|когда|во сколько|в как\w+ (?:день|месяц\w*|год\w*|время)",
    "duration": r"how long|how much time|how many (?:days|weeks|minutes|hours|years)|сколько времени|как долго|на сколько|сколько (?:дней|часов|минут|лет)",
    "money": r"how much|price|cost\w*|paid|pay|charge\w*|fare|стоил\w*|стоят|стоит|заплат\w*|плат\w*|цен[ауеы]|обош\w*|потрат\w*",
    "quantity": r"how many|how much|how often|number of|сколько|как часто|количеств\w*",
    "why": r"why|what (?:made|caused|led|prompted|kept|prevented)|reason|how come|почему|зачем|из-за чего|причин\w*|что (?:заставило|помешало|мешало|вынудило)",
    "what": r"what|which|что|чем|како\w*|каки\w*|какую|какая",
    "name": r"name\w*|called|nickname|имен\w*|имя|зовут|звали|называ\w*|прозвищ\w*",
    "age": r"how old|age|сколько (?:ему |ей |тебе |мне )?лет|возраст\w*",
    "color": r"colou?r\w*|цвет\w*|расцвет\w*",
    "how": r"how|как|каким образом|чем",
    "yes_no": r"^(?:(?:so|and|then|sam)[ ,]+)*(?:did|do|does|can|could|is|was|were|had|has|have)\b|ли|разве",
    "after_correction": r"actually|really|ended up|in the end|finally|eventually|final|after (?:the|your) correction|на самом деле|в итоге|в конце концов|после поправки|окончательн\w*",
    "previous": r"used to|original\w*|at first|first time|initial\w*|expect\w*|plan\w*|раньше|изначально|вначале|сначала|в первый раз|рассчитыва\w*|ожида\w*|планир\w*",
    "origin": r"where .* from|from (?:where|which|whom)|откуда|из как\w*|от кого",
    "vehicle": r"how did .* (?:get there|arrive|travel|commute)|(?:which|what) (?:vehicle|transport)|на чем|каким транспортом|как .* добира\w*",
    "length": r"length|how (?:wide|tall|heavy|far)|distance|how (?:long|much) .* measur\w*|"
              r"длин\w*|ширин\w*|высот\w*|сколько .* веси\w*|весил\w*|расстоян\w*",
    "recorded": r"label\w*|advert\w*|printed|poster|according to|наклейк\w*|этикетк\w*|афиш\w*|согласно|написан\w*",
    "measured": r"measur\w*|weigh\w*|scale\w*|recount\w*|измер\w*|взвес\w*|замер\w*|пересчит\w*",
    "order": r"before|after|first|next|last|до того|после|перед|сперва|перв\w*|последн\w*",
}
QUESTION_FEATURES = tuple(_QUESTION_CUES)
_QUESTION_PATTERNS = tuple(re.compile(r"\b(?:" + pattern + r")\b", re.I) for pattern in _QUESTION_CUES.values())


def question_features(question):
    question = " ".join(question.lower().replace("ё", "е").replace("’", "'").strip().split())
    return np.array([bool(pattern.search(question)) for pattern in _QUESTION_PATTERNS], dtype=np.float32)
