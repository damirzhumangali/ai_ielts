"""Find explicit statements of purpose or mechanism in a reference article's lead."""
import re
import unicodedata

import web_explainer


_QUESTIONS = {
    "mechanism": r"(?:how (?:does|do) (.+?) work|как (?:работа(?:ет|ют)|действу(?:ет|ют)|устроен[аоы]?) (.+))",
    "purpose": r"(?:what (?:is|are) (.+?) (?:used|designed) for|what is the purpose of (.+)|"
               r"(?:для чего|зачем) (?:нуж(?:ен|на|но|ны)|использу(?:ется|ются)|применя(?:ется|ются)) (.+))",
}
_PERSONAL = re.compile(r"\b(?:i|we|my|our|your|this|that|it|they|меня|мой|моя|моё|мое|наш\w*|тво\w*|это|он[аои]?|ты|я)\b", re.I)
_EN_CLASS = (r"(?:(?:laboratory|scientific|regulating|mechanical|electronic|electrical|measuring|optical|device) ){0,2}"
             r"(?:device|instrument|system|process|machine|component|tool|method|technique)")
_RU_CLASS = (r"(?:(?:оптический|измерительный|научный|механический|электронный|тепловая|электрическая) ){0,2}"
             r"(?:прибор|устройство|инструмент|приспособление|система|способ|метод|процесс|машина)")
_OBJECT = r"[^,;.!?]{1,170}?"
_EN_METHOD = (r"(?:(?:works?|operates?|functions?) (?:only |mainly |primarily )?(?:by|through|on the principle of) |"
              rf"(?:uses?|employs?) {_OBJECT} to |(?:measures?|detects?|senses?|moves?|determines?) {_OBJECT} (?:by|using|so that) |"
              rf"convert(?:s)? {_OBJECT} (?:to|into) )")
_RU_METHOD = (r"(?:(?:работа(?:ет|ют)|действу(?:ет|ют)) (?:только |обычно )?(?:за сч[её]т|благодаря|по принципу|на основе) |"
              rf"(?:использу(?:ет|ют)|применя(?:ет|ют)) {_OBJECT} (?:для |чтобы )|"
              rf"(?:определя(?:ет|ют)|измеря(?:ет|ют)|обнаружива(?:ет|ют)) {_OBJECT} (?:с помощью|по изменению) |"
              rf"преобразу(?:ет|ют) {_OBJECT} в )")
_EN_FUNCTION = (r"(?:(?:(?:is|are|can be|may be) )?(?:(?:mainly|primarily|sometimes|only|often|also) )?"
                r"(?:used|designed|intended) (?:to|for) |(?:measures?|detects?|records?|monitors?|regulates?) )")
_RU_FUNCTION = (r"(?:(?:(?:только|обычно|иногда|главным образом) )?(?:использу(?:ется|ются)|применя(?:ется|ются)|"
                r"предназначен(?:а|о|ы)?) для |(?:измеря(?:ет|ют)|регистриру(?:ет|ют)|обнаружива(?:ет|ют)) )")
_EVIDENCE = {
    ("en", "mechanism"): _EN_METHOD, ("ru", "mechanism"): _RU_METHOD,
    ("en", "purpose"): _EN_FUNCTION, ("ru", "purpose"): _RU_FUNCTION,
}


def parse(text):
    clean = " ".join(text.strip().rstrip("?.!").split())
    clean = re.sub(r"^(?:подскажи|объясни|расскажи|please explain|explain)[, ]+", "", clean, flags=re.I)
    for kind, grammar in _QUESTIONS.items():
        match = re.fullmatch(grammar, clean, re.I)
        if match:
            subject = next(group for group in match.groups() if group).strip(" \"«»")
            if (len(subject) <= 100 and len(subject.split()) <= 6 and not _PERSONAL.search(subject)
                    and re.fullmatch(r"[\w][\w ’'-]*", subject) and not re.search(r"\b(?:and|or|или|и)\b", subject, re.I)):
                return kind, subject
    return None


def _topic(title, language):
    escaped = re.escape(title)
    if language == "en":
        # One lead may describe a specimen in the singular and the whole class in the plural.
        return r"(?:(?:a|an|the|most|some) )?" + escaped + (r"(?:es)?" if title.endswith(("s", "ch", "sh", "x")) else "s?")
    return escaped


def _genitive(word):
    for ending, replacements in (("ый", ("ого",)), ("ой", ("ого",)), ("ий", ("его", "ого")),
                                 ("ое", ("ого",)), ("ее", ("его",)), ("ая", ("ой",)), ("яя", ("ей",)),
                                 ("ия", ("ии",)), ("а", ("и", "ы")), ("я", ("и",)), ("ь", ("я", "и")),
                                 ("й", ("я",)), ("е", ("я",)), ("о", ("а",))):
        if word.endswith(ending):
            return "(?:" + "|".join(re.escape(word[:-len(ending)] + suffix) for suffix in replacements) + ")"
    return re.escape(word) + ("а" if re.search(r"[бвгджзклмнпрстфхцчшщ]$", word) else "")


def _fragments(extract):
    # Preserve qualifications in brackets and avoid splitting an etymology at an abbreviation.
    text = unicodedata.normalize("NFC", re.sub(r"\[\d+\]", "", extract).replace("\u0301", ""))
    text = " ".join(text.split())
    depth = start = 0
    for boundary in re.finditer(r"[()]|[.!?](?=\s+[A-ZА-ЯЁ«]|$)", text):
        mark = boundary[0]
        if mark == "(":
            depth += 1
        elif mark == ")":
            depth = max(0, depth - 1)
        elif not depth:
            yield text[start:boundary.end()].strip()
            start = boundary.end()
    if start < len(text) and not depth:
        yield text[start:].strip()


def explain(kind, title, extract, language):
    evidence = _EVIDENCE.get((language, kind))
    if not evidence or not title or not extract:
        return None
    title = unicodedata.normalize("NFC", title.replace("\u0301", "")).split(" (")[0].strip()
    named = _topic(title, language)
    # A personal pronoun is safe only immediately after a simple class definition.
    plain = (r"(?:is (?:a|an) " + _EN_CLASS + r"|are [\w-]+ (?:devices|instruments))"
             if language == "en" else r"[—–-] (?:это )?" + _RU_CLASS)
    previous_named = False
    previous_goal = ""
    genitive = " ".join(_genitive(word) for word in title.lower().split()) if language == "ru" else ""
    for sentence in _fragments(extract):
        continuation = previous_named
        goal, previous_goal = previous_goal, ""
        previous_named = bool(re.fullmatch(named + r"\s+" + plain + r"\.", sentence, re.I))
        if not 8 <= len(sentence) <= 420 or sentence.endswith("?"):
            continue
        if language == "ru" and kind == "mechanism":
            basis = re.fullmatch(rf"(В отличие от [^:;.?!]{{1,180}}, )?принцип (?:действия|работы) {genitive} основан на (.+)", sentence, re.I)
            if basis:
                # Keep any restriction in the introductory clause. A simple
                # comparison can be omitted; neither the cause nor its effect changes.
                if basis[1]:
                    comparison = basis[1].removesuffix(", ")
                    if (re.search(r"если|лишь|только|иногда|обычно|не всегда", comparison, re.I)
                            or not re.fullmatch(r"[^,]+(?:, котор(?:ая|ое|ый|ые) [^,]+)?", comparison, re.I)):
                        return sentence
                principle, colon, operation = basis[2].partition(": ")
                if (colon and re.match(r"(?:устройство|прибор|система|машина) [а-яё-]+ ", operation, re.I)
                        and not re.search(r"[,;]|\b(?:если|когда|только|лишь|иногда|не|при)\b", principle, re.I)):
                    return operation[:1].upper() + operation[1:].rstrip(".") + ". Такой способ работы основан на " + principle + "."
                return "Действие основано на " + basis[2]
            if goal:
                means = re.fullmatch(r"([а-яё]+(?: [а-яё]+){1,4}) обеспечивается (.+)", sentence, re.I)
                if means:
                    words = means[1].lower().split()
                    if words[0] == goal.split()[0] and all(word in goal.split() for word in words[1:]):
                        return sentence
        subject = named
        if continuation:
            subject += r"|(?:it|they)" if language == "en" else r"|(?:он|она|оно|они)"
        # Keep all conditions before the subject as well as all text after the predicate.
        when = r"(?:only (?:if|when)|if|when)" if language == "en" else r"(?:только если|если|когда)"
        lead = re.match(rf"(?P<condition>{when} [^,;.!?]+, )?(?P<subject>{subject})(?=\s|,)", sentence, re.I)
        if not lead:
            continue
        prefix, name = lead["condition"] or "", lead["subject"]
        rest = sentence[lead.end():].strip()
        if language == "ru":
            rest = re.sub(r"^\((?:от |греч\.|лат\.|англ\.|др\.-греч\.)[^()]*\)(?:, также [а-яё-]+)?\s*", "", rest, flags=re.I)
            rest = re.sub(r"^или [а-яё-]+ (?=[—–-] )", "", rest, flags=re.I)
            purpose = re.match(rf"^[—–-] (?:это )?{_RU_CLASS}(?:, устройство|, предназначенн(?:ый|ое|ая))? для (.+)$", rest, re.I)
            if purpose and not prefix:
                if kind == "purpose":
                    return "Это нужно для " + purpose[1]
                previous_goal = re.sub(r"^([а-яё]+ни)я\b", r"\1е", purpose[1].lower().rstrip("."))
                measured = re.fullmatch(r"(определени|измерени)я ([^,;.]+?) по ((?:изменению|положению|разнице|разности) .+)", purpose[1], re.I)
                if measured:
                    return f"{measured[1].capitalize()}е {measured[2]} выполняют по {measured[3]}"
        else:
            definition = re.match(rf"^is (?:a|an) {_EN_CLASS} (?:(?:which|that) )?", rest, re.I)
            if definition:
                rest = rest[definition.end():]
            if kind == "purpose" and not prefix and re.match(r"(?:is |are )?used to ", rest, re.I):
                tail = re.sub(r"^(?:is |are )?used to ", "", rest, flags=re.I)
                rewritten = web_explainer.explain(title, "", name + " is used to " + tail, "en")
                if rewritten and rewritten.endswith(tail):
                    return rewritten
        if not re.match(evidence, rest, re.I):
            continue
        if language == "en":
            if definition and re.match(r"(?:(?:mainly|primarily|sometimes|only|often|also) )?(?:used|designed|intended) ", rest, re.I):
                rest = "is " + rest
            rest = re.sub(r"^works by\b", "operates by", rest, flags=re.I)
        else:
            rest = re.sub(r"^работает за сч[её]т\b", "действует за счёт", rest, flags=re.I)
        return prefix + name + " " + rest
    return None
