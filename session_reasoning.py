"""Small, chat-local fact graph. Only stated links and supported transitive links are answers."""
from collections import deque
import re

from answer_realizer import Fact
from lexical_reasoning import is_kind, noun_phrase
from english_rephrase import verb_form


LIMIT = 32
# Each comparison is stored in one direction. Different dimensions never mix.
INVERSE = {'larger': 'smaller', 'taller': 'shorter', 'older': 'younger',
           'heavier': 'lighter', 'before': 'after'}
REVERSE = {other: word for word, other in INVERSE.items()}
ORDER = set(INVERSE)
SCHEDULES = {'opens_at', 'closes_at', 'starts_at', 'ends_at'}
PLACES = {'located_in', 'on', 'under', 'beside'}
RELATIONS = ORDER | PLACES | SCHEDULES | {'owns', 'has', 'is_a', 'causes', 'needs', 'called', 'lives_in', 'works_at'}
TRANSITIVE = ORDER | {'located_in', 'is_a'}
COMPARATIVES = r'larger|bigger|smaller|taller|shorter|heavier|lighter|older|younger'
COMPARISON = rf'(?:{COMPARATIVES}) than|(?:before|after)'
ENTITY = r"[a-z][a-z0-9'’-]*(?: [a-z0-9][a-z0-9'’-]*){0,5}"
ROLE = r"(?:older |younger |best )?(?:sister|brother|mother|father|sibling|wife|husband|aunt|uncle|cousin|friend|neighbor|neighbour|teacher|cat|dog)"
TIME = r"(?:(?:[01]?\d|2[0-3])(?::[0-5]\d)?(?:\s?[ap]m)?|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?: thirty| fifteen| forty-five)?(?: in the (?:morning|evening|afternoon)| [ap]m)?|noon|midnight)"
ACTION = re.compile(r'act/([a-z]{2,24})/(present|[a-z]{2,24})')
PARTICIPLES = {'buy':'bought','build':'built','send':'sent','lend':'lent','bring':'brought','make':'made',
               'read':'read','write':'written','choose':'chosen','give':'given','teach':'taught','take':'taken',
               'eat':'eaten','wear':'worn','see':'seen','sell':'sold','keep':'kept','find':'found','draw':'drawn'}
EXCLUDED_VERBS = {'be','have','do','can','will','must','say','think','believe','hope','wish','want','seem',
                  'mean','claim','might','may','promise','tell','try','hear','appear','suppose'}
FORBIDDEN = {'i', 'you', 'he', 'she', 'we', 'they', 'it', 'my', 'your', 'our', 'their', 'his', 'her',
             'no', 'not', 'never', 'nothing', 'nobody', 'somewhere', 'anywhere', 'nowhere', 'some',
             'if', 'unless', 'maybe', 'perhaps', 'probably', 'possibly', 'either', 'or', 'and',
             'which', 'who', 'what', 'why', 'when', 'where', 'how', 'than', 'that', 'every', 'all',
             'believe', 'think', 'thinks', 'believes', 'said', 'says', 'claims', 'seems', 'might',
             'is', 'was', 'are', 'were', 'has', 'have', 'does', 'would', 'can', 'must', 'should'}


def _key(name):
    return re.sub(r'^(?:a|an|the) ', '', name.casefold())


def _entity(name):
    if not isinstance(name, str) or len(name) > 64 or not re.fullmatch(ENTITY, name, re.I | re.ASCII):
        return False
    parts = _key(name).split()
    if re.fullmatch('my ' + ROLE, name, re.I):
        return True
    return bool(parts and parts[0] not in {'a', 'an', 'the'} and not FORBIDDEN.intersection(parts))


def _value(relation, value):
    if relation.removeprefix('not_') in SCHEDULES:
        return isinstance(value, str) and re.fullmatch(TIME, value, re.I) is not None
    return _entity(value)


def validate(rows):
    if not isinstance(rows, list) or len(rows) > LIMIT:
        raise ValueError('Неверная история фактов.')
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                or (row[0].removeprefix('not_') not in RELATIONS and not ACTION.fullmatch(row[0].removeprefix('not_')))
                or not _entity(row[1]) or not _value(row[0], row[2])):
            raise ValueError('Неверная история фактов.')
    return [list(row) for row in rows]


def _canonical(relation, left, right):
    relation = relation.removesuffix(' than')
    if relation == 'bigger':
        relation = 'larger'
    if relation in REVERSE:
        return REVERSE[relation], right, left
    return relation, left, right


def _name(value):
    # A sentence-initial article stays lowercase if the generator moves this slot.
    return re.sub(r'^(A|An|The) ', lambda m: m[1].lower() + ' ', value)


def _action_statement(text):
    # Require an explicit subject, a finite lexical verb, and a noun object.
    # Modifiers such as "may", "never", and prepositional clauses cannot be
    # stripped away to create a positive fact.
    words = text.split()
    for i in range(1, min(6, len(words)-1)):
        subject, form, obj = ' '.join(words[:i]), words[i].lower(), ' '.join(words[i+1:])
        if not (_entity(subject) and _entity(obj)) or not re.fullmatch('[a-z]+', form):
            continue
        if not (i == 1 or words[0].lower() in {'a','an','the','my'} or all(w.istitle() for w in words[:i])):
            continue
        if words[i+1].lower() in {'a','an','the'} and i+2 >= len(words):
            continue
        if any(w.lower() in {'to','at','on','as','by','for','with','in','from','often','rarely','sometimes','usually','always'}
               or w.lower().endswith('ly') for w in words):
            return None
        parsed = verb_form(form)
        if parsed and parsed[1] in {'past','third'} and parsed[0] not in EXCLUDED_VERBS:
            base, tense = parsed
            return [f"act/{base}/{form if tense == 'past' else 'present'}", _name(subject), _name(obj)]
    return None


def _action_fact(row, polarity=None):
    tag, subject, obj = row
    base, time = ACTION.fullmatch(tag.removeprefix('not_')).groups()
    past = '' if time == 'present' else time
    # Include the passive only for an observed regular past or known participle.
    participle = PARTICIPLES.get(base, past if past.endswith('ed') else '')
    return Fact('action', subject, obj, polarity=polarity, verb=(base,past,participle))


def _ask_action(rows, text):
    actions = [row for row in rows if ACTION.fullmatch(row[0].removeprefix('not_'))]
    if not actions:
        return None
    who = re.fullmatch(r'who ([a-z]+) (.+)', text)
    what = re.fullmatch(r'(?:what|which (.+?)) (did|does|do) (.+?) ([a-z]+)', text)
    polar = re.fullmatch(r'(did|does|do) (.+?) ([a-z]+) (.+)', text)
    results = []
    for row in actions:
        tag, subject, obj = row
        base, time = ACTION.fullmatch(tag.removeprefix('not_')).groups()
        positive = not tag.startswith('not_')
        if positive and who and _key(who[2]) == _key(obj):
            parsed = verb_form(who[1])
            if parsed and parsed[0] == base and (parsed[1] == 'past') == (time != 'present'):
                results.append(_action_fact(row))
        if positive and what and (what[2]=='did') == (time!='present') and _key(what[3])==_key(subject) and what[4]==base:
            if not what[1] or _key(obj)==what[1] or is_kind(_key(obj),what[1]):
                results.append(_action_fact(row))
        if polar and (polar[1]=='did') == (time!='present') and _key(polar[2])==_key(subject) and polar[3]==base and _key(polar[4])==_key(obj):
            results.append(_action_fact(row, positive))
    return results[:3] or None


def statement(text):
    text = text.replace('’', "'").strip().rstrip('.!')
    text = re.sub(r'^(?:(?:actually|in this example|in my story|for this exercise),\s*|(?:suppose|assume|imagine) (?:that )?)', '', text, flags=re.I)
    name = re.fullmatch(rf"(my {ROLE})(?:'s name is| is(?: named| called)?) ([a-z][a-z'-]*(?: [a-z][a-z'-]*)?)", text, re.I)
    reverse = re.fullmatch(rf"([a-z][a-z'-]*) is (my {ROLE})", text, re.I)
    if name or reverse:
        role, person = name.groups() if name else reverse.groups()[::-1]
        if (_entity(person) and not person.lower().startswith(('a ', 'an ', 'the '))
                and (person[0].isupper() or re.search(r"'s name is| is named | is called ", text, re.I))):
            return ['called', role.lower(), person]
    patterns = (
        ('located_in', rf'({ENTITY}) is (not |no longer )?(?:now )?(?:inside of|inside|in|located in) ({ENTITY})'),
        ('on', rf'({ENTITY}) is (not |no longer )?(?:now )?(?:on top of|on) ({ENTITY})'),
        ('under', rf'({ENTITY}) is (not |no longer )?(?:underneath|under|beneath) ({ENTITY})'),
        ('beside', rf'({ENTITY}) is (not |no longer )?(?:next to|beside) ({ENTITY})'),
        ('lives_in', rf"({ENTITY}) (?:now )?(does not |doesn't )?(?:lives?|resides?) in ({ENTITY})"),
        ('works_at', rf"({ENTITY}) (does not |doesn't )?works? (?:at|for) ({ENTITY})"),
        *((rel, rf"({ENTITY}) (does not |doesn't )?{v} at ({TIME})") for rel, v in (
            ('opens_at', 'opens?'), ('closes_at', 'closes?'), ('starts_at', '(?:starts?|begins?)'), ('ends_at', '(?:ends?|finishes)'))),
        ('is_a', rf'({ENTITY}) is (not )?(?:a (?:kind|type|sort) of) ({ENTITY})'),
        ('is_a', rf'({ENTITY}) is (not )?(an? {ENTITY})'),
        ('owns', rf'({ENTITY}) (does not |doesn\'t )?owns? ({ENTITY})'),
        ('has', rf'({ENTITY}) (does not |doesn\'t )?(?:has|have) ({ENTITY})'),
        ('causes', rf'({ENTITY}) (does not |doesn\'t )?(?:causes?|leads? to) ({ENTITY})'),
        ('needs', rf'({ENTITY}) (does not |doesn\'t )?(?:requires?|needs?) ({ENTITY})'),
        ('order', rf'({ENTITY}) (?:is |comes |happens |takes place )(not )?({COMPARISON}) ({ENTITY})'),
    )
    for relation, pattern in patterns:
        match = re.fullmatch(pattern, text, re.I)
        if not match:
            continue
        left, negative, *tail = match.groups()
        right = tail[-1]
        if not _entity(left) or not _value(relation, right) or _key(left) == _key(right):
            return None
        relation, left, right = _canonical(tail[0].lower() if relation == 'order' else relation, _name(left), _name(right))
        return [('not_' if negative else '') + relation, left, right]
    if not text.endswith('?'):
        return _action_statement(text)
    return None


def split_statements(text):
    """Split consecutive premises, preserving periods inside ordinary names and prose."""
    result = []
    start = 0
    for gap in re.finditer(r'[.;]\s+', text):
        premise = text[start:gap.start()]
        if statement(premise):
            result.append(premise)
            start = gap.end()
    return [*result, text[start:]]


def remember(rows, row, *, new_location=False):
    rel, subj, obj = row
    base = rel.removeprefix('not_')
    left, right = _key(subj), _key(obj)
    def superseded(old):
        oldrel, oldsub, oldobj = old
        if new_location and rel in PLACES and oldrel in PLACES and _key(oldsub) == left:
            return True
        if oldrel.removeprefix('not_') != base:
            return False
        a, b = _key(oldsub), _key(oldobj)
        if (a, b) == (left, right):
            return True
        if base in ORDER and oldrel == rel == base:
            return (a, b) == (right, left)
        return a == left and rel == oldrel and rel in {'located_in','lives_in', *SCHEDULES}
    rows[:] = [old for old in rows if not superseded(old)][-(LIMIT-1):] + [row]


def extract_statement(clause, rows):
    if rows and rows[-1][0] == 'called':
        # "My brother is called Remi. He works at the museum."
        clause = re.sub(r'^(?:he|she)\b', lambda _: rows[-1][2], clause, flags=re.I)
    negative = re.fullmatch(r"(.+?) (did|does|do)(?: not|n't) ([a-z]+) (.+)", clause.strip(" .!"), re.I)
    if negative:
        actor, aux, verb, obj = negative.groups()
        for tag, subject, item in reversed(rows):
            action = ACTION.fullmatch(tag.removeprefix('not_'))
            if (action and action[1] == verb.lower() and (aux.lower()=='did') == (action[2]!='present')
                    and _key(actor) == _key(subject) and _key(obj) == _key(item)):
                return ['not_' + action[0], subject, item]
    return statement(clause)


def _reference(rows, name):
    return next((part for row in reversed(rows) for part in row[1:] if _key(part) == _key(name)), None)


def _reachable(rows, relation, left, right):
    start, target = _key(left), _key(right)
    if start == target:
        return False
    denied = {(_key(a), _key(b)) for rel, a, b in rows if rel == 'not_' + relation}
    edges = [(_key(a), _key(b)) for rel, a, b in rows if rel == relation]
    pending, visited = deque([start]), {start}
    while pending:
        node = pending.popleft()
        for a, b in edges:
            if a != node or b in visited or (start, b) in denied:
                continue
            if b == target:
                return True
            if relation in TRANSITIVE:
                pending.append(b)
                visited.add(b)
    return False


def _verdict(rows, rel, left, right):
    pos = _reachable(rows, rel, left, right)
    neg = (any(r == 'not_' + rel and _key(a) == _key(left) and _key(b) == _key(right) for r, a, b in rows)
           or (rel in ORDER and _reachable(rows, rel, right, left)))
    if pos == neg:
        return None
    return pos


def answer(rows, text):
    if not rows:
        return None
    q = text.lower().strip(' .!?').replace('’', "'")
    aliases = {}
    for relation, label, name in rows:
        if relation == 'called':
            aliases.setdefault(_key(label), set()).add(name)
    for label, names in aliases.items():
        if re.search(r'(?<!\w)' + re.escape(label) + r'(?!\w)', q):
            if len(names) != 1:
                return None
            if re.fullmatch(r"(?:what is|what's) " + re.escape(label) + r"'s name|what is " + re.escape(label) + " called", q):
                return [Fact('called', label, next(iter(names)))]
    def resolved(term):
        names = aliases.get(_key(term), ())
        return next(iter(names)) if len(names) == 1 else term
    rows = [[rel, resolved(a), resolved(b)] for rel, a, b in rows if rel != 'called']
    for label in aliases:
        q = re.sub(r'(?<!\w)' + re.escape(label) + r'(?!\w)', resolved(label).lower(), q)
    actions = _ask_action(rows, q)
    if actions:
        return actions
    location = re.fullmatch(r'(?:where|(?:in |at )?(?:which|what) (?:city|town|place)) (?:does|is) (.+?) (live|work|living|working)', q)
    time = re.fullmatch(r'(?:what time|when|at what time) (?:does|will) (.+?) (open|close|start|begin|end|finish)', q)
    if location or time:
        subject, verb = (location or time).groups()
        target = {'live':'lives_in','living':'lives_in','work':'works_at','working':'works_at',
                  'open':'opens_at','close':'closes_at','start':'starts_at','begin':'starts_at','end':'ends_at','finish':'ends_at'}[verb]
        return [Fact(rel,a,b) for rel,a,b in rows if rel == target and _key(subject) == _key(a)][:3] or None
    where = re.fullmatch(r"where (?:is|can i find) (.+?)(?: (?:located|now))?", q)
    owner = re.fullmatch(r"(?:who (?:owns|has)|who is the owner of) (.+)", q)
    if where or owner:
        term = _key((where or owner)[1]); matches = []
        for rel, left, right in reversed(rows):
            if ((where and rel in PLACES and _key(left) == term) or
                    (owner and _key(right) == term and (rel == 'owns' or (rel == 'has' and q.startswith('who has '))))):
                matches.append(Fact(rel, left, right))
        return matches[:3] or None
    cause = re.fullmatch(r'what (?:causes|leads to) (.+)', q)
    requirement = re.fullmatch(r'what (?:does|do) (.+?) (?:require|need)', q)
    if cause or requirement:
        term = _key((cause or requirement)[1])
        return [Fact(rel, a, b) for rel, a, b in rows
                if ((cause and rel == 'causes' and _key(b) == term) or
                    (requirement and rel == 'needs' and _key(a) == term))][:3] or None
    choice = re.fullmatch(rf'(?:which(?: one)?|who|what) is ({COMPARATIVES}|earlier|later)[,:]? (.+?) or (.+)', q)
    if choice:
        adj, first, second = choice.groups()
        adj = {'earlier':'before', 'later':'after', 'bigger':'larger'}.get(adj, adj)
        a, b = _reference(rows, first), _reference(rows, second)
        if a and b:
            rel, x, y = _canonical(adj, a, b)
            if _verdict(rows, rel, x, y) is True:
                return [Fact(adj, a, b)]
            if _verdict(rows, rel, y, x) is True:
                return [Fact(adj, b, a)]
        return None
    patterns = (
        ('located_in', r'is (.+?) (?:inside of|inside|in|located in) (.+)'),
        ('on', r'is (.+?) (?:on top of|on) (.+)'),
        ('under', r'is (.+?) (?:under|beneath|underneath) (.+)'),
        ('beside', r'is (.+?) (?:next to|beside) (.+)'),
        ('lives_in', r'does (.+?) (?:live|reside) in (.+)'),
        ('works_at', r'does (.+?) work (?:at|for) (.+)'),
        ('order', rf'is (.+?) ({COMPARISON}) (.+)'),
        ('order', r'does (.+?) (?:come|happen|take place) (before|after) (.+)'),
        ('owns', r'does (.+?) own (.+)'),
        ('has', r'does (.+?) have (.+)'),
        ('causes', r'does (.+?) (?:cause|lead to) (.+)'),
        ('needs', r'does (.+?) (?:require|need) (.+)'),
        ('is_a', r'is (.+?) (?:a (?:kind|type|sort) of |an? )(.+)'),
    )
    for kind, pattern in patterns:
        m = re.fullmatch(pattern, q)
        if m:
            a, b = _reference(rows, m[1]), _reference(rows, m.groups()[-1])
            if not b and kind == 'is_a' and _entity(m.groups()[-1]):
                b = _key(m.groups()[-1])
            if not a or not b:
                return None
            rel = m[2].removesuffix(' than') if kind == 'order' else kind
            rel = 'larger' if rel == 'bigger' else rel
            base, x, y = _canonical(rel, a, b)
            truth = _verdict(rows, base, x, y)
            if truth is None and rel == 'is_a':
                # Link a class assigned in this chat to the dictionary's taxonomy.
                if any(r == 'is_a' and _reachable(rows, 'is_a', a, known)
                       and is_kind(_key(known), _key(b)) for r, _, known in rows):
                    truth = True
            if truth is None:
                return None
            if rel == 'is_a':
                b = b if re.match(r'^(?:a|an|the) ', b, re.I) else noun_phrase(b)
            return [Fact(rel, a, b, polarity=truth)]
    return None
