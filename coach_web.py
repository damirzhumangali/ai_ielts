"""Read public reference pages for factual asides in the speaking lesson."""
from dataclasses import dataclass, replace
from functools import lru_cache
from html.parser import HTMLParser
import json
import re
from time import monotonic
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import coach_exam_facts
import coach_language
import coach_web_evidence
import web_explainer

IELTS = "https://ielts.org/take-a-test/test-types/ielts-academic-test/ielts-academic-format-speaking"
_LOOKUP = re.compile(
    r"^(?:(?:с[эе]м|sam)[, ]+)?(?:пожалуйста[, ]+|please )?"
    r"(?:(?:можешь|можно|could you|can you) )?"
    r"(?:найди|поищи|погугли|посмотри в (?:интернете|браузере)|проверь в интернете|"
    r"интернет(?:тен|те)?\s+(?:ізде|тап)|гугл(?:дан)?\s+(?:ізде|тап)|"
    r"look up|search (?:the web|online|the internet)(?: for)?|find (?:out|online))"
    r"(?: (?:в интернете|в браузере|информацию (?:о|про)|для IELTS|online))?[, :]+(.+)$", re.I)
_DEFINITION = re.compile(r"^(?:что такое|кто так(?:ой|ая)|кто такие|what (?:is|are)|who (?:is|was)|what's)\s+(.+)$", re.I)
_EXPLAIN = re.compile(r"^(?:(?:можешь|можете) объяснить|объясни|расскажи|(?:can you |could you |please )?explain)"
                      r"(?:[ ,]+(?:простыми словами|своими словами|in plain english|in (?:simple|your own) words))?[, ]+", re.I)
_CRITERIA = re.compile(r"оценив|критери|assess|criteria|mark(?:ed|ing)|scor(?:ed|ing)|evaluat", re.I)
_DURATION = re.compile(r"сколько|длится|длительность|времени|how (?:long|many|much)|duration|minutes|length", re.I)
_PART = re.compile(r"(?:part\s*|част[ьи]\s*)([123])|(?:перв|втор|треть)\w*\s+част", re.I)
_EXAM = re.compile(r"\b(?:ielts|айлтс|айелтс|айлс)\b", re.I)
_COMPARISON = re.compile(r"дольше|короче|длиннее|вместе|сравни|остал|longer|shorter|together|combined|compare|remaining|time is left", re.I)
_SIMPLE = re.compile(r"(?:а )?(?:объясни (?:это )?(?:попроще|проще|другими словами)|можно (?:проще|попроще)|"
                     r"(?:can you )?(?:say|explain) (?:it|that) (?:more simply|in simpler words)|in simple terms)", re.I)
_FOLLOWUP = {
    "mechanism": re.compile(r"(?:а )?как (?:он[оаи]?|это) работает|(?:and )?how does (?:it|that) work", re.I),
    "purpose": re.compile(r"(?:а )?(?:зачем|для чего) (?:он[оаи]?|это) нуж(?:ен|на|но|ны)|(?:and )?what is (?:it|that) (?:used )?for", re.I),
}
_RELATIONS = {
    "author": ("P50", r"(?:кто написал(?: книгу| роман)?|who wrote(?: the (?:book|novel))?)\s+(.+)"),
    "capital": ("P36", r"(?:(?:what(?: is|'s) )?(?:the )?capital (?:city )?of|(?:какая )?столица(?: у)?)\s+(.+)"),
    "country": ("P17", r"(?:в какой стране (?:находится |расположен[ао]? )?|(?:which|what) country is )(.+?)(?: located in| in)?"),
}


@dataclass(frozen=True)
class Question:
    subject: str
    kind: str
    language: str
    simpler: bool = False
    source_language: str = ""


def _topic_question(subject, kind, language):
    # In “что такое photosynthesis?” the article title is English but Sam
    # should use the Russian/Kazakh article linked from it to explain the term.
    letters = re.findall(r"[a-zа-яёәғқңөұүһі]", subject, re.I)
    source = ""
    if letters and all(c.isascii() for c in letters) and language in ("ru", "kk"):
        source = "en"
    elif letters and all(not c.isascii() for c in letters) and language == "en":
        source = "ru"
    return Question(subject, kind, language, source_language=source)


def question(text, previous=None, *, automatic=False):
    clean = " ".join(text.strip().rstrip("?.!").split())
    clean = re.sub(r"^(?:с[эе]м|sam)[, ]+", "", clean, flags=re.I)
    lang = coach_language.turn_language(clean, "en")
    if _SIMPLE.fullmatch(clean) and previous:
        return Question(previous["subject"], previous["kind"], lang, simpler=True, source_language=previous["language"])
    if previous and previous["kind"] in {"definition", "search", "mechanism", "purpose"}:
        for kind, followup in _FOLLOWUP.items():
            if followup.fullmatch(clean):
                return Question(previous["subject"], kind, lang, source_language=previous["language"])
    explicit = _LOOKUP.fullmatch(clean)
    if not explicit and not automatic:
        return None
    query = (explicit[1] if explicit else clean).strip(" ,:")
    if explicit:
        query = re.sub(r"^(?:информацию (?:о|про)|information (?:on|about))\s+", "", query, flags=re.I)
        query = re.sub(r"[,;]?\s+(?:и (?:объясни|расскажи)|and (?:explain|tell me))\b.*$", "", query, flags=re.I).strip()
    if _EXPLAIN.match(query):
        query = _EXPLAIN.sub("", query, count=1)
        indirect = re.fullmatch(r"what (.+?) (is|are)", query, re.I)
        if indirect:
            query = f"what {indirect[2]} {indirect[1]}"
    personal_answer = re.search(r"\b(?:my|мой|моя|мою|мне|моего|мои|моих)\b.{0,32}(?:балл|бэнд|band|score|answer|ответ|оценк|результат)", query, re.I)
    if _EXAM.search(query) and not personal_answer and (_DURATION.search(query) or _CRITERIA.search(query) or _COMPARISON.search(query)):
        if explicit or re.match(r"(?:а |подскажи[, ]+)?(?:сколько|как|по каким|сравни|если |первая |вторая |третья |how |what |which |compare |is |if |what's)", query, re.I):
            return Question(query[:200], "ielts", lang)
    definition = _DEFINITION.fullmatch(query)
    if not explicit:
        personal = re.search(r"\b(?:i|you|your|my|we|our|me|yourself|я|мы|ты|твой|мой|меня|моя|мои|это|это самое)\b", query, re.I)
        if personal or personal_answer:
            return None
    evidence = coach_web_evidence.parse(query)
    if evidence:
        kind, subject = evidence
        if len(subject) <= 160 and (explicit or len(subject.split()) <= 6):
            return _topic_question(subject, kind, lang)
    for kind, (_, pattern) in _RELATIONS.items():
        match = re.fullmatch(pattern, query, re.I)
        if match:
            subject = match[1].strip(" «»\"")
            if len(subject) <= 160 and (explicit or len(subject.split()) <= 6):
                return _topic_question(subject, kind, lang)
    if not explicit and (not definition or len(definition[1].split()) > 6):
        return None
    subject = (definition[1] if definition else query)
    subject = re.sub(r"(?:[,;]?\s+(?:и (?:объясни|расскажи)|and (?:explain|tell me))\b.*|"
                     r"\s+(?:простыми словами|in (?:simple|your own) words))$", "", subject, flags=re.I).strip(" «»\"")
    if not subject or len(subject) > 160:
        return Question("", "clarify", lang)
    return _topic_question(subject, "definition" if definition else "search", lang)


def is_factual_lookup(text):
    lookup = question(text, automatic=True)
    return bool(lookup and lookup.kind in _RELATIONS)


def wiki_api(q, **params):
    return f"https://{q.source_language or q.language}.wikipedia.org/w/api.php?" + urlencode({"format": "json", "formatversion": 2, **params})


def browser_url(q):
    return wiki_api(q, action="query", list="search", srsearch=q.subject, srlimit=1, srnamespace=0, origin="*")


def _read(url, limit=750000):
    return _read_recent(url, limit, int(monotonic() // 900))


@lru_cache(maxsize=48)
def _read_recent(url, limit, period):
    req = Request(url, headers={"User-Agent": "SamSpeakingTutor/1.0 (personal IELTS study)"})
    with urlopen(req, timeout=4) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Reference page exceeds limit")
    return data.decode("utf-8")


class _PageText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = False
        self.fragments = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = False

    def handle_data(self, data):
        if not self.skip:
            self.fragments.append(data)


def _ielts(q):
    page = _PageText()
    page.feed(_read(IELTS))
    source = " ".join(" ".join(page.fragments).split())
    ru = q.language == "ru"
    topic = q.subject.casefold()
    if (re.search(r"стоит|стои?мость|цена|вопросов|price|cost|how much is|how many questions|\b(?:listening|reading|writing)\b", topic)
            or not re.search(r"speaking|спикинг|устн\w*|монолог|разговорн\w*|част[ьи]|part [123]", topic)):
        return None
    reasoning = coach_exam_facts.time_reasoning(q.subject, source, q.language)
    if reasoning:
        return reasoning
    if _COMPARISON.search(topic) or re.search(r"результат|получить балл|\bresults?\b|(?:minimum|maximum|highest|lowest) (?:band|score)", topic):
        return None
    if _CRITERIA.search(q.subject):
        criteria = {"Fluency and coherence": ("насколько свободно и связно ты говоришь", "fluency and how smoothly you connect ideas"),
                    "Lexical resource": ("насколько точно выбираешь слова", "how well you choose words"),
                    "Grammatical range and accuracy": ("как используешь грамматику", "the range and accuracy of your grammar"),
                    "Pronunciation": ("насколько понятно твоё произношение", "how easy your pronunciation is to understand")}
        if all(key.lower() in source.lower() for key in criteria):
            if q.simpler:
                return "Важны четыре вещи: связность речи, словарь, грамматика и произношение." if ru else "The four areas are fluency and coherence, vocabulary, grammar and pronunciation."
            phrases = [pair[0 if ru else 1] for pair in criteria.values()]
            return (("Экзаменатор слушает, " if ru else "The examiner listens for ") +
                    ", ".join(phrases[:-1]) + (" и " if ru else ", and ") + phrases[-1] + ".")
        return None
    duration = re.search(r"Time allowed\s*:\s*(\d+)\s*[–—-]\s*(\d+) minutes", source, re.I)
    parts = re.search(r"Number of parts\s*:\s*(\d+)", source, re.I)
    part = _PART.search(q.subject)
    if re.search(r"подготов|prepar|make notes", topic):
        if not (re.search(r"монолог|task card|long turn|prepare (?:my|your|the) talk|part 2|част[ьи] 2|втор\w* част", topic)):
            return None
        if "one minute to prepare" in source.lower():
            return "На подготовку к монологу дают одну минуту. Можно набросать план на бумаге." if ru and "paper to make notes" in source else (
                "You get one minute to prepare your talk." if not ru else "На подготовку к монологу дают одну минуту.")
        return None
    if part:
        number = part[1] or ("1" if part[0].lower().startswith("перв") else "2" if part[0].lower().startswith("втор") else "3")
        if number == "2" and re.search(r"\b(?:i|you) (?:have to |need to |should |can )?(?:talk|speak)\b|монолог|говорить|говорю", topic):
            match = re.search(r"keep talking for (\d+) minutes", source, re.I)
            if match:
                return f"На сам монолог дают до {match[1]} минут." if ru else f"For the talk itself, aim to speak for up to {match[1]} minutes."
            return None
        span = re.search(rf"Part {number} (?:is|lasts) (\d+[–—-]\d+) minutes", source, re.I)
        if span:
            return f"На часть {number} отводится {span[1]} минут." if ru else f"Allow {span[1]} minutes for Part {number}."
        return None
    if parts and re.search(r"(?:how many (?:parts|sections)|сколько (?:частей|этапов))", topic):
        return (f"В устном экзамене {parts[1]} части." if ru and parts[1] == "3" else
                f"Количество частей в устном экзамене — {parts[1]}." if ru else
                f"The speaking test has {parts[1]} parts.")
    if duration and parts and re.search(r"how long|(?:how (?:many|much) )?(?:minutes|time)|duration|length|длит|долго|минут|времен|занима|сколько ид[её]т", topic):
        if q.simpler:
            return f"От {duration[1]} до {duration[2]} минут на все части вместе." if ru else f"{duration[1]} to {duration[2]} minutes for the whole interview."
        if ru:
            return f"Весь разговор занимает от {duration[1]} до {duration[2]} минут. За это время ты проходишь три части." if parts[1] == "3" else f"Разговор занимает {duration[1]}–{duration[2]} минут. Число частей — {parts[1]}."
        return f"You spend {duration[1]} to {duration[2]} minutes with the examiner. The interview has {parts[1]} parts."
    return None


def _normal(text):
    return re.sub(r"[^\w ]", "", text.casefold().replace("ё", "е").replace("\u0301", ""))


def _wiki_page(q, page_id):
    if not page_id:
        result = json.loads(_read(browser_url(q)))["query"]["search"]
        if not result:
            return None
        page_id = result[0]["pageid"]
    translate = q.source_language and q.source_language != q.language
    extra = {"lllang": q.language, "lllimit": 1} if translate else {}
    url = wiki_api(q, action="query", pageids=page_id, prop="extracts|description|pageprops" + ("|langlinks" if translate else ""),
                   ppprop="disambiguation|wikibase_item", exintro=1, explaintext=1, exsentences=5, **extra)
    pages = json.loads(_read(url)).get("query", {}).get("pages", [])
    if not pages:
        return None
    page = pages[0]
    if page.get("missing") or "disambiguation" in page.get("pageprops", {}):
        return None
    return page


def _same_topic(q, title):
    subject = re.sub(r"^(?:an? |the )", "", _normal(q.subject))
    name = _normal(title.split(" (")[0])
    if subject in (_normal(title), name):
        return True
    # Search resolves inflected Russian titles, such as «Казахстана».
    return ((q.source_language or q.language) == "ru" and len(name) >= 4 and
            re.sub(r"(?:ии|ия|ие|ой|ы|у|а|и|е|ь)$", "", subject) ==
            re.sub(r"(?:ии|ия|ие|ой|ы|у|а|и|е|ь)$", "", name))


def _relation(q, page):
    entity = page.get("pageprops", {}).get("wikibase_item", "")
    if not _same_topic(q, page["title"]) or not re.fullmatch(r"Q[0-9]+", entity):
        return None, None
    prop = _RELATIONS[q.kind][0]
    api = "https://www.wikidata.org/w/api.php?"
    data = json.loads(_read(api + urlencode(dict(action="wbgetclaims", entity=entity, property=prop, format="json"))))
    candidates = [c for c in data.get("claims", {}).get(prop, []) if c.get("rank") != "deprecated"
                  and "P582" not in c.get("qualifiers", {}) and c.get("mainsnak", {}).get("snaktype") == "value"]
    preferred = [c for c in candidates if c.get("rank") == "preferred"]
    ids = list(dict.fromkeys(c["mainsnak"]["datavalue"]["value"]["id"] for c in (preferred or candidates)))
    if not ids or len(ids) > 6 or not all(re.fullmatch(r"Q\d+", i) for i in ids):
        return None, None
    result = json.loads(_read(api + urlencode(dict(action="wbgetentities", ids="|".join(ids), props="labels", languages=q.language, format="json"))))
    names = [result["entities"][i]["labels"][q.language]["value"] for i in ids]
    value = ", ".join(names)
    title = page["title"].split(" (")[0]
    if q.language == "ru":
        if q.simpler:
            line = value + "."
        elif q.kind == "author":
            line = f"Автор произведения «{title}» — {value}."
        elif q.kind == "capital":
            line = f"Столица — {value}."
        else:
            line = f"Это {value}."
    elif q.simpler:
        line = value + "."
    elif q.kind == "capital":
        line = f"The capital of {title} is {value}."
    elif q.kind == "country":
        line = f"You'll find {title} in {value}."
    else:
        line = f"{value} wrote {title}."
    return line, {"title": "Wikidata · " + title, "url": "https://www.wikidata.org/wiki/" + entity}


def _definition(q, page):
    title = page["title"]
    if not _same_topic(q, title):
        return None
    return web_explainer.explain(title, page.get("description") or "", page.get("extract") or "",
                                 q.language, simpler=q.simpler)


def answer(q, page_id=None):
    ru = q.language == "ru"
    source = detail_source = None
    line = None
    try:
        if q.kind == "ielts":
            line = _ielts(q)
            source = {"title": "IELTS Speaking", "url": IELTS}
        elif q.kind != "clarify":
            page = _wiki_page(q, page_id)
            if page and q.source_language and q.source_language != q.language:
                translations = page.get("langlinks", [])
                if translations and _same_topic(q, page["title"]):
                    q = replace(q, subject=translations[0]["title"], source_language="")
                    page = _wiki_page(q, None)
                else:
                    page = None
            if page and _same_topic(q, page["title"]):
                source = {"title": page["title"], "url": f"https://{q.language}.wikipedia.org/wiki/" + quote(page["title"].replace(" ", "_"))}
                if q.kind in _RELATIONS:
                    line, detail_source = _relation(q, page)
                elif q.kind in {"mechanism", "purpose"}:
                    line = coach_web_evidence.explain(q.kind, page["title"], page.get("extract") or "", q.language)
                else:
                    line = _definition(q, page)
    except (OSError, URLError, ValueError, KeyError, TypeError, IndexError):
        return ("Сейчас не получилось прочитать источник. Попробуй повторить вопрос чуть позже." if ru else
                "I couldn't read the source just now. Try the question again in a moment."), []
    if not line:
        if source:
            line = ("Нашёл страницу, но не смог подтвердить ответ на твой вопрос. Ссылку оставил в переписке." if ru else
                    "I found a page, but couldn't confirm the answer to your question. The link is in our chat.")
        elif q.kind == "clarify":
            line = ("Что именно поискать? Назови термин или задай вопрос про IELTS Speaking." if ru else
                    "What should I look up? Name a topic or ask a question about IELTS Speaking.")
        else:
            line = ("Не нашёл однозначного источника по этому запросу. Попробуй уточнить название." if ru else
                    "I couldn't find a clear match for that topic. Could you give me a more specific name?")
    return line, [s for s in (source, detail_source) if s]
