"""Answer factual questions from the learner's active story, citing only its own events."""
from dataclasses import dataclass
from functools import lru_cache
import re

from english_rephrase import verb_form
import story_context
import story_relation
import story_time
from story_reply import _display, _segments


_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_QUESTION = re.compile(r"^(?:(?:sam|сэм|please|пожалуйста|напомни|скажи|remind me|помнишь|"
                       r"do you remember|а|so)[ ,]+)*"
                       r"(кто|где|куда|откуда|в какой город|из какого города|почему|зачем|когда|во сколько|в какой день|в каком году|"
                       r"как долго|сколько (?:времени|минут|часов|дней)|who|where|which city|what city|why|when|what time|what day|"
                       r"what year|how long|how many (?:minutes|hours|days))\b[ ,]*(.*)", re.I)
_NONFACTUAL = re.compile(r"\b(?:should|could|would|can|will|might|suppose|imagine|could've|should've|"
                         r"лучше|стоит ли|нужно|долж\w*|мог\w* бы|можно|посовет\w*|представ\w*|будет|буду|будут)\b", re.I)
_STOP = set("""a an the i we did do does was were is are am have has had whom who now currently originally exactly
    that this these those there still it he she they them his her my your our me us in on from at to by of for just
    originally actually last again before after what and where why then
    и а но же что да кто именно где почему зачем у с на в под над рядом мой моя мое мои наш наша наши этот эта
    это того эту эти тот сейчас теперь раньше точно я мы он она оно они его ее их меня мне ты ваш твой была было был были""".split())
_STOP_ACTORS = {"it", "he", "she", "they", "them", "он", "она", "они", "оно", "это", "нет", "actually", "точнее"}
# Bilingual keys support matching a question in the other language. WordNet
# and regular inflections still match verbs outside these high-frequency pairs.
_ACTIONS = {
    "print": r"print(?:ed|ing|s)?|распечата\w*|печат\w*",
    "shoot": r"photograph(?:ed|ing|s)?|сфотографир\w*|фотографир\w*|сня[лт]\w*|снимал\w*",
    "draw": r"draw(?:s|ing)?|drew|drawn|нарис\w*|рисов\w*",
    "paint": r"paint(?:s|ed|ing)?|покрас\w*|красил\w*",
    "hang": r"hang(?:s|ing)?|hung|hanged|вис(?:ит|еть|ел\w*|ят)|висят|повес\w*|веша\w*",
    "move": r"mov(?:e|es|ed|ing)|relocat\w*|перестав\w*|перен[её]с\w*|перемес\w*|перемещ\w*|переех\w*",
    "place": r"put|puts|plac(?:e|es|ed|ing)|полож\w*|постав\w*",
    "store": r"store[ds]?|keep|kept|keeps|хран\w*|держ\w*",
    "lie": r"l(?:ie|ies|ay)|леж\w*", "stand": r"stand(?:s|ing)?|stood|сто(?:ит|ят|ял\w*)",
    "sit": r"sit(?:s|ting)?|sat|си(?:д\w*|жу)",
    "make": r"make[sd]?|made|сдел\w*|изготов\w*|смастер\w*",
    "write": r"write[sn]?|written|wrote|напис\w*|писал\w*",
    "give": r"give[sn]?|gave|подар\w*|дал[аи]?|передал\w*",
    "send": r"send[s]?|sent|отправ\w*|присла\w*|посла\w*",
    "buy": r"buy[s]?|bought|купил\w*|купит\w*|покуп\w*",
    "find": r"find[s]?|found|нашел|нашл\w*|найти",
    "build": r"build[s]?|built|постро\w*|строил\w*", "fix": r"repair\w*|fix(?:ed|es)?|почин\w*|отремонтир\w*",
    "leave": r"leave[s]?|left|уш[её]л|ушл\w*|уехал\w*|покин\w*",
    "be": r"be|is|was|were|are|находит\w*|оказал(?:ся|ась|ись|ось)",
}
_NOUNS = {
    "photo": r"photo(?:graph)?s?|pictures?|сним(?:ок|к\w*)|фотографи[яюие]\w*|фото",
    "poster": r"posters?|плакат\w*", "drawing": r"drawings?|sketch(?:es)?|рисун\w*|рисовк\w*",
    "box": r"box(?:es)?|короб\w*|ящик\w*", "vase": r"vases?|ваз[ауые]?",
    "map": r"maps?|карт[ауы]|карту", "letter": r"letters?|письм\w*",
    "book": r"books?|книг\w*", "aunt": r"aunt|тет[яиюь]\w*", "sister": r"sister|сестр\w*",
    "mother": r"mother|m[uo]m|мам[аеуы]|мать", "brother": r"brother|брат\w*",
    "father": r"father|dad|пап[ауы]|отец|отц\w*", "friend": r"friends?|друг|друз\w*|приятел\w*|подруг\w*",
}
_ACTIONS = [(name, re.compile(forms)) for name, forms in _ACTIONS.items()]
_NOUNS = [(name, re.compile(forms)) for name, forms in _NOUNS.items()]
_PLACE = re.compile(r"\b(?:in front of|next to|across from|beside|above|behind|under|over|near|inside|outside|"
                    r"at|on|in|by|рядом с|возле|около|перед|под|над|за|на|в)\s+[^,;.!?]{1,72}|"
                    r"\b(?:upstairs|downstairs|outside|indoors|снаружи|дома|наверху|внизу)\b", re.I)
_END = re.compile(r"\s+(?:because|when|while|and|but|for|every|yesterday|today|since|before|after|from|"
                  r"потому|пока|когда|котор\w*|и|но|кажд\w*|сегодня|вчера|раньше|ради|из-за|для)\b", re.I)
_WHERE_AGAIN = re.compile(r"^(?:(?:and|so|а|и)[, ]+)?(?:where (?:was|did) (?:that|it)(?: happen)?"
                          r"(?: again)?|где (?:это|всё) (?:было|произошло)(?: ещё раз)?)$", re.I)
_ORIGIN = re.compile(r"\b(?:from|из) ([^,.!?;]+?)(?=\s+(?:to|into|в|во|на|из-за|для|for|because)\b|[,.;!?]|$)", re.I)
_DENIED_PLACE = re.compile(r",\s*(?:а )?(?:не (?P<ru>в|из|на)|not(?: (?P<en>to|from))?) (?P<place>[^,.!?;]+)$", re.I)
_REPLACED_PLACE = re.compile(r"\b(?:не|not) (в|из|на|from|to) ([^,.;!?]+?),? (?:а|but) \1 ", re.I)
_NOT_PLACE = re.compile(r"^(?:in|on|at|by|в|на|за|под) (?:\d|\w+days?\b|[a-z]+ember\b|march|may|night|"
                        r"\w+ing\b|the (?:morning|evening|weekend|end|time)|a (?:minute|second|week)|"
                        r"пятниц\w*|среду|недел\w*|утр\w*|вечер\w*|час\w*|конце\b)", re.I)
_CORRECTION = re.compile(r"^(?:(?:actually|sorry|wait|нет|погоди)[ ,]+)*(?:actually|i (?:meant|mean)|"
                         r"no[, ]|sorry[, ]+it was|точнее|поправка|вернее|вообще-то|на самом деле|"
                         r"(?:я )?(?:перепутал\w*|имел\w* в виду)|нет[, ]|не .{1,55}?,? а )\b|"
                         r"\b(?:i meant|я перепутал\w*|, actually)\b|^(?:нет|no|неверно)[, ]+|"
                         r"^(?:i|we|я|мы) (?:did not|didn't|не) .+[.!;,].+\b(?:did|это (?:был|сделал)\w*)\b", re.I)
_ACTOR_REPAIR = re.compile(r"(?:(?:actually|sorry|no|it was|i meant|not [^,.]{1,35},? but|"
                           r"на самом деле|нет|точнее|вернее|это|не [^,.]{1,35},? а)[, ]+)+"
                           r"(?P<actor>(?:my|our|моя|мой|наш|наша)? ?[\w'-]+)"
                           r"(?: (?:did|was|did it|это сделал[аи]?))?(?=[.,!?;]|$)", re.I)
_UNASSERTED = re.compile(r"\b(?:if|may|might|would|didn't|did not|doesn't|isn't|never|"
                         r"хотел\w* бы|если|никогда|не)\b|[«“\x22]", re.I)
_PASSIVE = re.compile(r"^(?:is|was|were|are|been|got|gets?) \w+", re.I)
_PASSIVE_TAIL = re.compile(r"\s+(?:is|was|were|are|been|got)\Z", re.I)
_OBJECT_RESULT = re.compile(
    r"\b(it|them)\s+((?:(?:light|dark|bright|pale|deep) )?"
    r"(?:red|blue|green|yellow|white|black|brown|grey|gray|pink|orange|purple)|flat|smooth|dry|clean)\b", re.I)


@lru_cache(maxsize=2048)
def _verb(word):
    for name, forms in _ACTIONS:
        if forms.fullmatch(word):
            return name
    if word.isascii():
        form = verb_form(word)
        if not form and word.endswith("ing") and len(word) > 4:
            stem = word[:-3]
            candidates = [*story_context._lexicon().exceptions["verb"].get(word, ()), stem, stem + "e"]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                candidates.append(stem[:-1])
            for candidate in candidates:
                if candidate != word and verb_form(candidate):
                    return _verb(candidate)
        return form[0] if form else ""
    ending = re.search(r"(?:л[аои]?|ть)(?:ся|сь)?$", word)
    if ending:
        return word[:ending.start()]
    return word if story_context._CARRIED.fullmatch(word) else ""


def _words(text):
    return _WORD.findall(text.lower().replace("ё", "е").replace("’", "'"))


def _noun(word):
    for key, forms in _NOUNS:
        if forms.fullmatch(word):
            return key
    return word.rstrip("s") if word.isascii() else word[:5]


def _terms(text):
    return {_noun(w) for w in _words(text) if w not in _STOP}


def _location(clause, event, verb):
    # Separate a leading place from the subject, and a place from an adjacent
    # date. Otherwise "on Tuesday I bought it at the station" becomes one place.
    clause = story_time.without_times(clause)
    if event.actor:
        subject = re.search(r"\b" + re.escape(event.actor) + r"\b", clause, re.I)
        if subject and subject.start():
            clause = clause[subject.end():] + ", " + clause[:subject.start()]
    if verb == "move" and (dest := re.search(r"\b(?:to|into) ([^,;.!?]{1,72})", clause, re.I)):
        return _END.split(dest[0], maxsplit=1)[0].strip()
    for match in _PLACE.finditer(clause):
        text = _END.split(match[0], maxsplit=1)[0].strip(" ,")
        if len(text.split()) <= 9 and not _NOT_PLACE.search(text):
            return text
    return ""


@dataclass
class Fact:
    event: story_context.Event
    verb: str
    reason: str
    location: str
    ambiguous_actor: bool
    times: tuple
    origin: str = ""


def _facts(history, *, recent_only=False):
    facts, seen, recent = [], [], []
    for turn in history:
        ru = bool(re.search("[а-яё]", turn, re.I))
        context = story_context.resolve(turn, seen, "ru" if ru else "en")
        seen.append(turn)
        parts = _segments(context.text)
        if repair := story_time.correction(turn):
            kind = repair.kind
            if repair.previous:
                discarded = _terms(repair.previous)
                candidates = [f for f in facts if any(k == kind and _terms(v) == discarded
                                                       for k, v in f.times)]
            else:
                candidates = [f for f in recent if any(k == kind for k, _ in f.times)] or recent
            for f in candidates:
                f.times = tuple((k, v) for k, v in f.times if k != kind)
            if len(candidates) == 1:
                candidates[0].times += ((kind, repair.value),)
            recent = candidates
            continue
        recent = []
        correction = _CORRECTION.search(turn.strip())
        previous = facts[-1] if facts else None
        if correction:
            # An elliptical repair may replace a fact several sentences back.
            # Forget disputed facts when the replacement cannot be identified.
            old = facts
            facts = []
            if previous and len(parts) == 1:
                repair = _ACTOR_REPAIR.search(turn)
                actor = repair["actor"].strip() if repair else ""
                inverted = re.fullmatch(r"(?:нет|точнее|на самом деле)[, ]+([а-яё-]+) ((?:моя|мой|наш|наша) [а-яё-]+)[!. ]*", turn, re.I)
                if inverted and _verb(_words(inverted[1])[0]) == previous.verb:
                    actor = inverted[2]
                known_person = any(_noun(w) in {"mother", "father", "sister", "brother", "aunt", "friend"}
                                   or w in story_context._GENDER for w in _words(actor))
                if known_person and previous.verb not in {"is", "be"}:
                    event = story_context.Event(actor, previous.event.action, previous.event.object, turn)
                    facts.extend(old[:-1])
                    facts.append(Fact(event, previous.verb, previous.reason, previous.location, False, previous.times, previous.origin))
                    recent.append(facts[-1])
        negated = re.search(r"\b(?:didn't|did not|не) ([\w'-]+)", turn, re.I)
        if negated and not re.search(r'\b(?:if|suppose|если)\b|[«“\x22]', turn, re.I):
            revoked = _verb(_words(negated[1])[0])
            subject = _terms(turn[:negated.start()])
            facts = [f for f in facts if f.verb != revoked or subject and not subject.issubset(_terms(f.event.actor))]
        prev_segment = ""
        for index, (bridge, clause) in enumerate(parts):
            discarded_place = ""
            corrected_origin = False
            if correction and re.search(r"\b(?:mov(?:e|ed)|relocat(?:e|ed)|переех\w*|переезж\w*)\b", clause, re.I):
                denied = _DENIED_PLACE.search(clause)
                replaced = _REPLACED_PLACE.search(clause)
                if denied:
                    discarded_place = denied["place"]
                    corrected_origin = (denied["ru"] or denied["en"] or "").lower() in {"из", "from"}
                elif replaced:
                    discarded_place = replaced[2]
                    corrected_origin = replaced[1].lower() in {"из", "from"}
                clause = _REPLACED_PLACE.sub(r"\1 ", _DENIED_PLACE.sub("", clause))
            if not _UNASSERTED.search(clause):
                local = story_context.resolve(clause, (), "ru" if ru else "en")
                for event in local.events:
                    actor = story_time.without_times(event.actor).strip(" ,")
                    if actor and actor != event.actor:
                        event = story_context.Event(actor, event.action, event.object, event.clause)
                    verb = _verb(_words(event.action)[-1])
                    if not verb or not _words(event.actor) or _words(event.actor)[0] in {"нет", "actually", "точнее", "вернее"}:
                        continue
                    if not ru and _OBJECT_RESULT.fullmatch(event.object) and verb in {
                        "paint", "dye", "color", "colour", "stain", "hammer", "rub", "wipe", "sand"
                    }:
                        # "Blue" in "painted it blue" describes the outcome.
                        # Resolve the actual object with the same ambiguity checks
                        # as a bare "painted it", retaining the colour as evidence.
                        before = [*seen[:-1], ". ".join(part for _, part in parts[:index])]
                        projection = _OBJECT_RESULT.sub(r"\1", clause, count=1)
                        roles = story_context.resolve(projection, [s for s in before if s], "en")
                        if roles.resolved and not roles.ambiguous and len(roles.events) == 1:
                            obj = roles.events[0].object
                            if obj and obj.lower() not in {"it", "them"}:
                                event = story_context.Event(event.actor, event.action, obj, event.clause)
                    reason = ""
                    if index + 1 < len(parts):
                        next_bridge, following = parts[index + 1]
                        if story_relation.classify(clause, following, next_bridge) in {"cause", "goal"}:
                            reason = (next_bridge + " " + following).strip()
                    if not reason and prev_segment and bridge and story_relation.classify(prev_segment, clause, bridge) == "result":
                        reason = prev_segment
                    location = _location(clause, event, verb)
                    unresolved = event.actor.lower() in _STOP_ACTORS
                    passive_tail = _PASSIVE_TAIL.search(event.actor)
                    if _PASSIVE.match(event.action) or passive_tail:
                        agent = re.search(r"\bby ((?:(?:my|our|the) )?[\w'-]+)(?:\s+(?:in|at|near|yesterday)\b|[.,!?;]|$)", clause, re.I)
                        actor = agent[1] if agent else ""
                        is_person = bool(actor and any(w in story_context._GENDER for w in _words(actor)))
                        patient = event.actor[:passive_tail.start()] if passive_tail else event.actor
                        event = story_context.Event(actor, event.action, patient, event.clause)
                        unresolved = not is_person
                        if agent and location.lower().startswith("by "):
                            location = _location(clause[:agent.start()] + " " + clause[agent.end(1):], event, verb)
                    origin = ""
                    if verb == "move":
                        source = _ORIGIN.search(story_time.without_times(clause))
                        if source:
                            origin = source[0]
                        if discarded_place:
                            updated = [f for f in old if f.verb == verb and f.event.actor.casefold() == event.actor.casefold()
                                       and re.sub(r"^(?:from|to|into|из|в|во|на) ", "", f.origin if corrected_origin else f.location,
                                                  flags=re.I).casefold() == discarded_place.casefold()]
                            if len(updated) == 1:
                                if corrected_origin:
                                    location = location or updated[0].location
                                else:
                                    origin = origin or updated[0].origin
                                facts.extend(f for f in old if f is not updated[0] and f not in facts)
                    facts.append(Fact(event, verb, reason, location, unresolved, story_time.details(event.clause), origin))
                    recent.append(facts[-1])
            prev_segment = clause
    return recent if recent_only else facts


def answer(question, history, language):
    """Use only evidence supplied by this learner in the last five story turns."""
    question = question.strip().rstrip("?! .")
    history = [t for t in (history or [])[-5:] if isinstance(t, str) and t.strip()]
    if _WHERE_AGAIN.fullmatch(question) and history:
        latest = _facts(history, recent_only=True)
        sites = {f.location for f in latest if f.location}
        ru = bool(re.search("[а-яё]", question, re.I))
        # Two locations in a single utterance may have different roles.
        # Only relink an elliptical question when one location is explicit.
        statement = re.sub(r"\bused to (?=[a-z])", "", story_time.without_times(history[-1]), flags=re.I)
        locatives = re.findall(r"\b(?:in|at|on|from|to|в|во|на|из)\s+", statement, re.I)
        if len(sites) == 1 and len(locatives) == 1:
            return _spoken_value(sites.pop(), ru)
        if len(sites) > 1 or len(locatives) > 1 and sites:
            return "О каком месте ты спрашиваешь?" if ru else "Which place in your story do you mean?"
        return "Из последней реплики я не понял, где это было." if ru else "I couldn't tell where that happened from your last answer."
    query = _QUESTION.fullmatch(question)
    if not query or _NONFACTUAL.search(query[2]) or not history:
        return None
    wh, tail = query[1].lower(), query[2].strip()
    who, where = wh in {"кто", "who"}, wh in {"где", "куда", "where", "откуда", "из какого города", "в какой город", "which city", "what city"}
    ru = bool(re.search("[а-яё]", wh))
    time_kinds = {
        "when": ("date", "clock"), "когда": ("date", "clock"),
        "what time": ("clock",), "во сколько": ("clock",),
        "what day": ("date",), "в какой день": ("date",),
        "what year": ("date",), "в каком году": ("date",),
        "how long": ("duration",), "сколько времени": ("duration",), "как долго": ("duration",),
    }.get(wh)
    if wh.startswith(("сколько ", "how many ")):
        time_kinds = ("duration",)
    # A spoken story may itself begin "When I moved, ...".
    if time_kinds and re.search(r"[,;.!]\s+\w", tail):
        return None
    words = _words(tail)
    origin = wh in {"откуда", "из какого города"} or where and words[-1:] == ["from"]
    actions = {w: _verb(w) for w in words if w not in _STOP}
    probe = [(v, {_noun(w) for w in words if w != wd and w not in _STOP}) for wd, v in actions.items() if v]
    if where and not probe:
        probe = [("place?", _terms(tail))]
    deictic = time_kinds and re.fullmatch(
        r"(?:did (?:that|it) (?:happen|take)|was (?:that|it)|(?:это )?(?:было|произошло|длилось|заняло))", tail, re.I)
    if deictic:
        probe = [("event?", set())]
    if not probe:
        return None
    if wh in {"откуда", "из какого города", "в какой город", "which city", "what city"} and not any(v == "move" for v, _ in probe):
        return None
    facts = _facts(history, recent_only=bool(deictic))
    if deictic and len(facts) > 1:
        return ("О каком событии из последней реплики ты спрашиваешь?" if ru else
                "Which event in your last answer do you mean?")
    found, related = [], False
    for fact in facts:
        ev = fact.event
        evidence = story_time.without_times(" ".join((ev.object, ev.actor, ev.clause)))
        anchors = _terms(evidence + " " + " ".join(v for _, v in fact.times))
        activities = {fact.verb, "event?"}
        if time_kinds == ("duration",) and fact.verb == "spend":
            if activity := story_time.spent_doing(ev.clause):
                activities.add(_verb(activity))
        for action, topics in probe:
            same = action in activities or action == "place?" and fact.verb in {"hang", "store", "lie", "sit", "stand", "be", "place"}
            if topics and bool(topics & anchors):
                related = True
            if not same or not topics.issubset(anchors):
                continue
            if not who and (("we" in words or "мы" in words) and ev.actor.lower() not in {"we", "мы"}
                            or ("i" in words or "я" in words) and ev.actor.lower() not in {"i", "я"}):
                continue
            related = True
            if time_kinds:
                matches = [v for k, v in fact.times if k in time_kinds]
                if wh in {"what year", "в каком году"}:
                    matches = [m[0] for v in matches if (m := re.search(r"\b(?:19|20)\d\d\b", v))]
                if wh in {"what day", "в какой день"}:
                    matches = [v for v in matches if not re.search(r"\b(?:19|20)\d\d\b", v)]
                if time_kinds == ("duration",):
                    # Distinct amounts in an unsplit event are alternatives, not a total.
                    found.extend(matches)
                elif matches:
                    found.append(" ".join(matches))
                break
            if where:
                value = fact.origin if origin else fact.location
            elif who:
                value = "" if fact.ambiguous_actor else ev.actor
            else:
                value = fact.reason
            if value:
                found.append(value)
            break
    if not related and facts and probe and any(w in {"it", "them", "его", "ее", "этот", "это", "он", "она"} for w in words):
        related = True
    if not related:
        return None
    answers = list(dict.fromkeys(value.casefold() for value in found))
    if len(answers) != 1:
        if len(answers) > 1:
            return ("В рассказе несколько подходящих деталей. О каком эпизоде ты спрашиваешь?" if ru else
                    "More than one part of your story fits. Which moment do you mean?")
        return ("Эту деталь я пока не могу подтвердить из твоего рассказа." if ru else
                "I couldn't tell that detail from what you've said so far.")
    return _spoken_value(found[-1], ru)


def _spoken_value(source, ru):
    source = source.strip(" ,.;!?")
    source_ru = bool(re.search("[а-яё]", source, re.I))
    if source_ru != ru and not source.isdecimal():
        return (f"В твоём рассказе это «{source}»." if ru else f'You said “{source}”.')
    said = _display(source, ru)
    return said[:1].upper() + said[1:] + "."
