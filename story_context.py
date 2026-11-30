"""Keep locally stated event roles and resolve short references within a learner's story."""
from dataclasses import dataclass
from functools import lru_cache
import re

from english_rephrase import AUX, verb_form
from lexical_reasoning import _lexicon, is_kind


@dataclass(frozen=True)
class Event:
    actor: str
    action: str
    object: str
    clause: str


@dataclass(frozen=True)
class Context:
    text: str
    events: tuple[Event, ...]
    previous: tuple[Event, ...]
    resolved: bool
    ambiguous: tuple[str, ...] = ()
    unresolved: bool = False


_WORD = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", re.UNICODE)
# Preserve the punctuation and conjunction between clauses when substituting.
_BOUNDARY = re.compile(r"[.!?;]+\s*|,\s*(?=(?:but |so |then |and |I |we |he |she |they |it |my |our |the |a |an |"
                       r"а |но |я |мы |он[аио]? |мой |моя |мои |поэтому |это ))|"
                       r"\s+(?:and|but|so|because|и|но|а|потому что) (?=(?:(?:now|then|теперь|потом) )?(?:I|we|she|he|it|they|my|our|"
                       r"я|мы|он[аои]?|мой|моя|мои|наш[аи]?)\b)", re.I)
_PERSONS = {
    'f': set('mother mum mom grandmother grandma daughter aunt wife niece sister woman girl queen мама мать бабушка дочь тётя тетя жена племянница сестра женщина девочка подруга соседка приятельница знакомая'.split()),
    'm': set('father dad grandfather grandpa son uncle husband nephew brother man boy king папа отец дед дедушка сын дядя муж племянник брат мужчина мальчик друг сосед приятель знакомый'.split()),
    '?': set('cousin sibling friend colleague coach teacher manager librarian instructor neighbour neighbor classmate partner boss driver клиент коллега учитель врач тренер преподаватель водитель мастер почтальон продавец'.split()),
}
_GENDER = {word: group for group, words in _PERSONS.items() for word in words}
_PERSON_VARIANTS = {case: name for name, cases in {
    "мама": "маму маме мамой мамы", "бабушка": "бабушку бабушке бабушкой бабушки",
    "тётя": "тётю тёте тётей тёти", "сестра": "сестру сестре сестрой сестры", "жена": "жену жене жены",
    "подруга": "подругу подруге подругой подруги", "папа": "папу папе папой папы", "отец": "отца отцу отцом",
    "брат": "брата брату братом", "дед": "деда", "дедушка": "дедушку дедушке дедушкой", "муж": "мужа мужу",
    "учитель": "учителю учителя", "тренер": "тренеру тренера", "мастер": "мастеру мастера", "дядя": "дядю дяде дяди",
}.items() for case in cases.split()}
_PERSON_PRON = {'she': 'f', 'he': 'm', 'она': 'f', 'он': 'm'}
_FIRST = {'i', 'we', 'я', 'мы'}
_DET = set('my our his her their the a an мой моя наше наш наша моя мои эта этот это эти'.split())
_AREAS = set('at into in on above below inside with without since because after before while during when by under near through for from to out off around next downstairs upstairs yesterday today tomorrow later again already every each then now back home в на к по у об от из под над без вместе рядом до после для пока вчера сегодня завтра потом теперь снова сразу каждый каждую уже сейчас домой назад через обратно'.split())
_PERSONAL = re.compile(r"^(?:it (?:is|was|will be|has been) (?:hard|easy|fun|difficult|worth|important|possible)\b|"
                       r"it (?:rains?|snowed|snows|was raining|was snowing|took)\b|it (?:was|is) .{1,35} (?:who|that)\b)", re.I)
_MAKE_IT = re.compile(r"^it(?:\s+(?:just\s+)?(?:before|by (?!(?:hand|myself|ourselves|\w+ing)\b)|"
                      r"to (?!(?:order|scale|fit|match|measure)\b)|through|past|back|home|there|across|"
                      r"in time|on time|in one piece)\b|\s*[.!?]*$)", re.I)
_CLEFT = re.compile(r"^(?:(?:actually|in fact|no|well|turns out|as it happens)[, ]+)*"
                    r"(?P<it>it) (?:was|is) (?P<actor>[^.,;?!]{1,52}?) (?:who|that) (?P<predicate>.+)$", re.I)
_DISOWNED = re.compile(r"^(?:нет[, ]+)?не (?:я|мы|он|она|они|ты|вы)\b", re.I)
_UNASSERTED = re.compile(r"""(?:["«“]|\b(?:if|suppose|imagine|wish|wanted to|might|would|could|didn't|did not|never|если|хотел[аи]? бы|мечта\w*|никогда не|вряд ли)\b)""", re.I)
_OBJ_PRON = {'it', 'them', 'they', 'его', 'её', 'ее', 'их', 'оно', 'они'}
_RU_INFL = re.compile(r"(?:л[аои]?|лся|лась|лись|лось|ё[лт]|ш[ёе]л|шл[аи]|[её]с|[её]м|[её]т|ит|ают|яют|али|ули|ят|чу|жу|шу|аю|яю|ую|лю|ним|рим)(?:ся|сь)?$", re.I)
_CARRIED = re.compile(r"(?:от|при|под|пере|у|до|по|про|за|вы)?в[её]з")
# These can be forms of Russian verbs but usually introduce a time, subject or object here.
_RU_NONVERBS = set('утром вечером делом март апрель контракт билет свет цвет лет пятницам поезд стол зал стул материал вокзал финал футбол сосед телефон лист'.split())
_SKIP = set('again still also always actually usually often eventually finally just never sometimes first then carefully really был была было были просто тоже обычно впервые только наконец всё все еще ещё также сначала опять лично вдруг уже снова затем сам сама сами даже сразу'.split())
_PREP_HEAD = re.compile(r"^(?:(?:and|then|but|so|now|later|actually|yesterday|since then|on \w+days?|"
                        r"потом|а|и|но|поэтому|затем|сначала|раньше|позже|в итоге|теперь|утром|вчера|сегодня|вечером|через \w+ \w+)[, ]+)+", re.I)
_MATERIAL_ACTION = re.compile(r"^(?:(?:по|пере|от|за|рас|с|вы|на|до|при|про|под|о|у|вс)?)"
                              r"(?:крас|весил|повес|чин|стро|вар|ремонтир|гравир|рисов|печат|шил|скле|кле|"
                              r"леп|мастер|фотографир|куп|купил|чист|суш|шлиф|полир|соби|собра)", re.I)
_SOCIAL_ACTION = re.compile(r"^(?:увид|позва|встрет|познак|поблагодар|приглас|спрос|услыш|замет|навест|обня)", re.I)
_DISPLAYED = re.compile(r"\b(?:висит|висел[аио]?|выставлен[ао]?|помеща\w*)\b|"
                        r"\b(?:лежит|стоит) (?:на полк[еаи]|в рамк[еаи]|в коробк[еаи]|на холодильник\w*)\b", re.I)
_VENUE = re.compile(r"\b(?:room|hall|stage|theat(?:re|er)|studio|square|building|stadium|street|city|park|office|kitchen)$", re.I)
_EN_ALTERNATIVE = re.compile(r"\b(?:and|or|on|inside|into|beside|near|under|behind|above|in) "
                             r"(?P<obj>(?:the|an?|my|our|his|her) (?:(?!(?:and|or|in|inside|on|at|with|beside|near|under|above|behind)\b)[\w'-]+ ){0,3}[\w'-]+?)"
                             r"(?=[.,;:!?]|\s+(?:and|or|inside|in|into|on|at|with|beside|near|under|above|behind)\b|$)", re.I)
_RU_ALTERNATIVE = re.compile(r"\b(?:или|и) (?P<obj>[а-яё-]+(?: [а-яё-]+)?)", re.I)
# These endings mark oblique plural mentions ("по старым указателям",
# "с настенными часами"). The original form cannot fill a subject slot.
_OBLIQUE_PLURAL = re.compile(
    r"\b(?:(?:по|к|на|в|о|при|с|за|между|перед|над|под) )?"
    r"(?P<phrase>(?:[а-яё-]{2,}(?:ыми|ими|ым|им|ых|их) ){0,2}[а-яё-]{2,}(?:ами|ями|ам|ям|ах|ях))\b", re.I)
_AMBIENT = set('rain wind snow fog sunshine spring summer fall autumn winter morning evening air distance past end meantime front middle'.split())
_STATIVE = {'was','were','is','are','am','felt','became','seems','seemed','stayed','stays','remained','remains',
            'был','была','были','стал','стала','казалось'}


def _noun_key(phrase):
    return re.sub(r"^(?:a|an|the)\s+", "", phrase.casefold()).strip()


@lru_cache(maxsize=2048)
def _en_verb(word):
    return word in AUX or word in {'became', 'hung', 'fell', 'broke', 'grew'} or bool(verb_form(word)) or word in _lexicon().exceptions["verb"]


def _verb(word, ru):
    if ru:
        return word not in _RU_NONVERBS and (bool(_RU_INFL.search(word)) or bool(_CARRIED.fullmatch(word))
                                            or word in {'нёс', 'пишу', 'пеку', 'беру', 'дала', 'дал'})
    return _en_verb(word)


def _people(text):
    words = [m[0] for m in _WORD.finditer(text)]
    for i, word in enumerate(words):
        lemma = word.casefold().replace("’", "'").removesuffix("'s")
        base = _PERSON_VARIANTS.get(lemma, lemma)
        if base in _GENDER:
            determiner = words[i-1].lower() if i else ""
            name = (determiner + ' ' if determiner in _DET else '') + base
            yield _GENDER[base], name


def _parts(text, ru):
    start = 0
    for split in _BOUNDARY.finditer(text):
        if split[0].strip() in {'and', 'и'} and not _event(text[start:split.start()], ru):
            continue  # "My sister and I" is one actor, not a completed event.
        if start < split.start():
            yield start, split.start()
        start = split.end()
    if start < len(text):
        yield start, len(text)


def _event(clause, ru):
    trimmed = _PREP_HEAD.sub('', clause.strip())
    words = list(_WORD.finditer(trimmed))
    person = next((i for i, m in enumerate(words) if m[0].lower() in _FIRST | {'he','she','it','they','он','она','они','оно'}), None)
    # Prefer the explicit grammatical subject near the beginning, not one
    # introduced inside someone else's later quotation or subordinate clause.
    if person is not None and person <= 4 and (person == 0 or all(
            w[0].lower() not in _DET and w[0].lower() not in _GENDER for w in words[:person])):
        start = person
    else:
        start = 0
    if len(words)-start < 2:
        return None
    # A fully identified subject such as "my neighbour" or a proper name is one unit.
    first = words[start][0].lower()
    kin = next((i for i in range(start, min(len(words), start+4)) if words[i][0].lower() in _GENDER), None)
    minverb = kin+1 if kin is not None and (first in _DET or kin == start) else start+1
    if first in _DET and minverb == start+1:
        minverb += 1
    for vi in range(minverb, min(len(words), start+7)):
        value = words[vi][0].lower()
        if value in _SKIP or value in _AREAS or value == 'не' or not _verb(value, ru):
            continue
        if not ru and first in _DET and vi+1 < len(words) and _lexicon().entries(value):
            nxt = words[vi+1][0].lower()
            if nxt in AUX or (nxt.endswith(('s','ed')) and _en_verb(nxt)):
                continue  # In "the wooden cart stopped", cart is the subject.
        pend = vi
        while pend > start+1 and words[pend-1][0].lower() in (_SKIP | {'не'}):
            pend -= 1
        preverbal = ""
        if pend > start+1 and words[pend-1][0].lower() in _OBJ_PRON:
            preverbal = words[pend-1][0]
        actor = trimmed[words[start].start():words[pend-1-bool(preverbal)].end()]
        if len(actor.split()) > 5 or actor.lower().split()[0] in (_AREAS - {'now'}) or ',' in actor:
            return None
        # Keep negation / auxiliaries in the predicate. The object is a surface
        # span; locations and recipients remain in clause rather than becoming it.
        vi_end = vi
        if not ru and value in AUX and vi+1 < len(words):
            nxt = words[vi+1][0].lower()
            if nxt.endswith(('ed','ing')) or nxt in {'been','made','given','taken','built'}:
                vi_end += 1
        action = trimmed[words[pend].start():words[vi_end].end()]
        tail = trimmed[words[vi_end].end():].strip(' ,')
        # In "made it to the show", it belongs to the verb and has no
        # antecedent. A bare "made it" is ambiguous, so leave it intact too.
        if not ru and words[vi_end][0].lower() in {'make', 'made', 'makes'} and _MAKE_IT.match(tail):
            return Event(actor, action + ' it', '', clause.strip())
        tail = re.sub(r'^(?:me|us|мне|нам|себе)\s+', '', tail, flags=re.I)
        if value in {"gave", "sent", "showed", "handed", "brought", "lent", "bought"}:
            recipient = re.match(r"^(?:(?:my|our|his|her|the) )([\w'-]+) (?=(?:a|an|the|my|some) )", tail, re.I)
            if recipient and recipient[1].lower() in _GENDER:
                tail = tail[recipient.end():]
        objwords = []
        for match in _WORD.finditer(tail):
            word = match[0].lower()
            if word in _AREAS or word in {'outside','indoors','outdoors','up','away','aside','which','who','that','and','but','с','со','и','но','который','которую','что','чтобы'}:
                break
            if objwords and any(ch in tail[objwords[-1].end():match.start()] for ch in ',;:'):
                break
            objwords.append(match)
        obj = preverbal or (tail[:objwords[-1].end()] if 0 < len(objwords) <= 6 else "")
        if value in _STATIVE and vi_end == vi:
            obj = ""
        return Event(actor, action, obj, clause.strip())
    return None


def _object_labels(phrase, ru):
    """Return pronoun class and the subject and direct-object surface forms."""
    words = phrase.split()
    head = words[-1]
    if any(w.lower() in _OBJ_PRON or w.lower() in _PERSON_PRON or w.lower() in _FIRST for w in words):
        return None
    if not ru:
        # Unknown adjectives/adverbs and predicative complements are not entities.
        if head.lower() in _AMBIENT or not _lexicon().entries(head.lower()) or head.lower() in _GENDER or is_kind(head, 'person'):
            return None
        plural = head.lower().endswith("s") and not head.lower().endswith(("ss","us")) or words[0].lower() in {"both","two","several"}
        obj = re.sub(r"^(a|an|some)\s+", "the ", phrase, flags=re.I)
        return ('p' if plural else 's', obj, obj)
    if head.lower() in _GENDER or head.lower() in _PERSON_VARIANTS or head.lower() in _AREAS:
        return None
    if _OBLIQUE_PLURAL.fullmatch(phrase):
        return None
    end = head[-1].lower()
    if end in 'уяаю':
        # Convert regular feminine accusatives when the whole subject can be
        # inflected consistently. Preserve the attested form in object position.
        endings = (('ую','ая'), ('юю','яя'), ('эту','эта'), ('мою','моя'), ('нашу','наша'))
        nominative = []
        for word in words[:-1]:
            replacement = next((word[:-len(a)]+b for a,b in endings if word.lower().endswith(a)), None)
            if not replacement:
                return None
            nominative.append(replacement)
        return 'f', ' '.join(nominative+[head[:-1]+{'у':'а','ю':'я'}.get(end,end)]), phrase
    if end in 'оеё':
        return 'n', phrase, phrase
    if end in 'ыи':
        return 'p', phrase, phrase
    if end in 'бвгджзклмнпрстфхцчшщй':
        return 'm', phrase, phrase
    return None


def resolve(text, previous_answers, language):
    """Return event roles in source perspective; substitute only unique compatible mentions."""
    ru = language == 'ru'
    people, items = {}, {}
    plural_last_seen = {}
    oblique_mentions = []
    previous, current = [], []
    ambiguous = ()
    unresolved = False
    changed = False
    turns = [s for s in previous_answers if isinstance(s, str) and s.strip()][-3:] + [text]
    result = text
    for index, turn in enumerate(turns):
        live = index == len(turns)-1
        out, start = [], 0
        for lo, hi in _parts(turn, ru):
            clause = turn[lo:hi]
            # Read the preceding clause/turn before adding this clause. A
            # prepositional plural can be the focus even in a verbless reply.
            nearby_obliques = tuple(p for n, p in oblique_mentions if n >= index-1)
            if ru:
                oblique_mentions.extend((index, m['phrase']) for m in _OBLIQUE_PLURAL.finditer(clause))
            if re.match(r"^(?:actually[, ]+(?:my|our)|нет[, ]+|точнее[, ]+|на самом деле[, ]+(?:моя|мой|наш))\b", clause.strip(), re.I):
                people.clear()
            cleft = _CLEFT.match(clause.strip()) if not ru else None
            if cleft:
                # "It was X who did Y" identifies the actor. Only a pronoun
                # inside Y can refer back to an object in the previous turn.
                relative = cleft["predicate"]
                # "The coat that I wore" fills the object, not the actor.
                object_focus = re.match(r"(?:I|we|he|she|they|(?:my|our|his|her|the) \w+)\b", relative, re.I)
                predicate = _event(relative if object_focus else "I " + relative, False)
                original = None
                if predicate:
                    actor = predicate.actor if object_focus else cleft["actor"]
                    obj = predicate.object or cleft["actor"] if object_focus else predicate.object
                    original = Event(actor, predicate.action, obj, clause.strip())
            elif ru and re.match(r"^это\s", clause.strip(), re.I) and _DISOWNED.search(turn[:lo].strip()):
                asserted = _event(clause.strip()[4:], True)
                original = Event(asserted.actor, asserted.action, asserted.object, clause.strip()) if asserted else None
            else:
                original = _event(clause, ru)
            if (not original or _UNASSERTED.search(clause) or '?' in turn[hi:hi+1] or
                    (not cleft and _PERSONAL.match(_PREP_HEAD.sub('', clause.strip()))) or _DISOWNED.match(clause.strip())):
                if ru and live and not original and nearby_obliques and re.search(r"\b(?:они|их)\b", clause, re.I):
                    unresolved = True
                continue
            replacements = []
            # A new explicit participant in this clause competes with earlier participants.
            roles = {"actor": original.actor, "object": original.object}
            # Nonreflexive "she thanked my aunt" and "he saw my friend's
            # drawing" introduce a different participant after the pronoun.
            # Never resolve that pronoun from its own object or possessor.
            mentioned = set()
            for gender, label in _people(clause):
                person_id = _noun_key(label)
                mentioned.add(person_id)
                people.setdefault(person_id, (gender, label))
            name = original.actor
            head = name.split()[-1]
            if (not ru and name.split()[0].lower() in _DET and not list(_people(name))
                    and is_kind(head, "person")):
                label = re.sub(r"^(?:an?|the)\s+", "the ", name, flags=re.I)
                people.setdefault(_noun_key(label), ('?', label))
            if (len(name.split()) == 1 and name.istitle() and name.lower() not in
                    (_FIRST | _OBJ_PRON | _PERSON_PRON.keys() | _GENDER.keys() | _DET | _AREAS) and
                    (re.match(r"^(?:said|showed|gave|taught|called|asked|invited|bought|wrote|answered|"
                              r"сказа|дала?|спросил|позвонил|пригласил|препода|ответи|объясни)", original.action, re.I))):
                people.setdefault(_noun_key(name), ('?', name))
            for word in _WORD.finditer(clause):
                if cleft and word.start() < cleft.start('predicate') + len(clause)-len(clause.lstrip()):
                    continue
                key = word[0].lower()
                if key not in _OBJ_PRON and key not in _PERSON_PRON:
                    continue
                subject = original.actor.lower() == key
                direct = original.object.lower() == key
                if not (subject or direct):
                    continue
                candidates = {}
                if key in _PERSON_PRON and subject and not (ru and _DISPLAYED.search(clause) and items):
                    for tag, label in people.values():
                        if _noun_key(label) not in mentioned and (tag == _PERSON_PRON[key] or tag == '?'):
                            candidates[_noun_key(label)] = label
                types = {'it':'s','them':'p','they':'p','его':('m','n'),'её':'f','ее':'f','их':'p','оно':'n','они':'p','он':'m','она':'f'}.get(key, ())
                expects_person = ru and (subject and _MATERIAL_ACTION.match(original.action) or direct and _SOCIAL_ACTION.match(original.action))
                if not expects_person:
                    for tag, nom, acc in items.values():
                        if ru and key in {'они', 'их'} and plural_last_seen.get(_noun_key(nom), index) < index-1:
                            continue
                        if direct and original.action.lower() in {'wore', 'wear', 'wears', 'put on'} and _VENUE.search(acc):
                            continue
                        if tag in types:
                            label = nom if subject else acc
                            candidates[_noun_key(label)] = label
                blocked_plural = ru and key in {'они','их'} and bool(nearby_obliques)
                if blocked_plural:
                    candidates.update((_noun_key(name), name) for name in nearby_obliques)
                if len(candidates) == 1 and not blocked_plural:
                    new = next(iter(candidates.values()))
                    person_id = _noun_key(new)
                    if subject and key in _PERSON_PRON and person_id in people and people[person_id][0] == '?':
                        people[person_id] = (_PERSON_PRON[key], new)
                    if word.start() == len(clause)-len(clause.lstrip()) and word[0][0].isupper():
                        new = new[:1].upper() + new[1:]
                    replacements.append((word.start(),word.end(),new))
                    roles["actor" if subject else "object"] = new
                elif live:
                    unresolved = True
                    if not ambiguous and 2 <= len(candidates) <= 3:
                        ambiguous = tuple(candidates.values())
            for begin, end, value in reversed(replacements):
                clause = clause[:begin]+value+clause[end:]
            event = Event(roles["actor"], original.action, roles["object"], clause.strip())
            (current if live else previous).append(event)
            if live and replacements:
                changed = True
            out.extend((turn[start:lo],clause))
            start = hi
            alternatives = _RU_ALTERNATIVE if ru else _EN_ALTERNATIVE
            objects = [match["obj"].strip() for match in alternatives.finditer(original.clause)]
            if event.object:
                objects.append(event.object)
            if not ru and original.actor.split()[0].lower() in _DET and not list(_people(original.actor)):
                labels = _object_labels(original.actor, False)
                if labels:
                    # A definite short name often picks up a previously
                    # introduced modified noun ("the bag" / "a canvas bag").
                    head = _noun_key(labels[1])
                    if not any(existing == head or existing.endswith(' ' + head) for existing in items):
                        objects.append(original.actor)
            for item in objects:
                label = _object_labels(item, ru)
                if label:
                    items[_noun_key(label[1])] = label
                    if ru and label[0] == 'p':
                        plural_last_seen[_noun_key(label[1])] = index
        if live:
            result = ''.join(out) + turn[start:]
    return Context(result, tuple(current), tuple(previous), changed, ambiguous, unresolved)
