"""Listener reactions to stated possibilities, assistance, deadlines and consequences."""
import re

from english_rephrase import verb_form
from story_context import _event
from story_reply import _display, _inside, _segments


_WORD = r"[\w]+(?:['’-][\w]+)*"
_WORDS = re.compile(_WORD)
_GOAL = {'чтобы', 'для того чтобы', 'so that', 'in order to'}
_RESULT = {'поэтому', 'так что', 'в результате', 'в итоге', 'благодаря этому', 'из-за этого',
           'so', 'so now', 'as a result', 'as a consequence', 'which meant', 'which meant that',
           'which means', 'which means that', 'in the end'}
_UNREAL = re.compile(r"\b(?:если|вряд|может быть|бы|наде\w*|хоч\w*|хотел\w*|планир\w*|"
                     r"собира\w*|обеща\w*|попыта\w*|представь|возможно|буду\w*|будет|будем|завтра|"
                     r"говорил[аи]?|сказал[аи]?,? что|спросил[аи]?|якобы|"
                     r"if|would|will|tomorrow|might|maybe|perhaps|hope[ds]?|want(?:ed)?|plan(?:ned)?|intend(?:ed)?|"
                     r"promised|tried|suppose|imagine|said that|told me that|wonder(?:ed)?|whether|wish(?:ed)?)\b", re.I)
_NEGATED = re.compile(r"\b(?:не|ни|нет|not|never|no|without)\b|n['’]t\b", re.I)
_NEAR_MISS = re.compile(r'\b(?:почти|чуть не|едва не|almost|nearly|could have)\b', re.I)
_AUXILIARY = re.compile(r'\b(?:смог(?:ла|ли)?|удалось|получилось|(?:теперь|наконец) (?:мог\w*|мож\w*)|'
                        r'успел[аи]?|(?:was|were) (?:finally )?able to|managed to|got (?:a|the) chance to|'
                        r'(?:can|could)(?: finally| now)?)\s+', re.I)
_HELP = re.compile(r'\b(?:помог(?:ла|ли)?|помогает|helped|helps|enabled|allowed)\s+(.+)$', re.I)
_DEADLINE = re.compile(r'\b((?:до|к началу|к концу|before|by|in time for)\s+[^,;.!?]+)$', re.I)
_TIME_PRESSURE = re.compile(r'\b(?:успел[аи]?|вовремя|опаздыва\w*|опозда\w*|впритык|дедлайн\w*|'
                            r'in time|on time|just in time|late|nearly missed|almost missed|made it|deadline)\b', re.I)
_TIMED_EVENT = re.compile(r'\b(?:закрытия|выступления|начала|отправления|полуночи|рассвета|открытия|'
                          r'closing|sunrise|sunset|departure|midnight|curfew|kickoff|began|started|left|closed)\b', re.I)
_DATIVE = {'я':'тебе', 'мы':'вам', 'он':'ему', 'она':'ей', 'они':'им'}
_ACC = {'he':'him', 'she':'her', 'they':'them', 'I':'you', 'i':'you', 'we':'you'}
_RU_INF = re.compile(r'(?:[а-яё-]+(?:ть|чь)|[а-яё-]*(?:й|ид|нес|вес|вез|рас|плес|спас|полз)ти)(?:ся|сь)?$', re.I)
_COORD = re.compile(r',?\s+(?:и|and)\s+', re.I)


def _short(text, limit, ru):
    """Keep a complete constituent. Never clip it at an arbitrary word count."""
    if len(_WORDS.findall(text)) > limit or not re.fullmatch(rf'{_WORD}(?:\s+{_WORD})*', text):
        return ''
    return _inside(_display(text, ru))


def _task(text, ru):
    if not text or (ru and not _RU_INF.fullmatch(text.split()[0])):
        return ''
    text = re.split(r'\s+(?:because|after|before|without|so that|every|each|'
                    r'потому|после|перед|каждый|каждую|когда)\b', text, maxsplit=1, flags=re.I)[0]
    return _short(text.strip(), 4, ru)


def _last(story, ru):
    parts = _segments(story)
    if not parts:
        return '', ''
    bridge, clause = parts[-1]
    for join in reversed(list(_COORD.finditer(clause))):
        tail = clause[join.end():]
        if _event(tail, ru) or _AUXILIARY.match(tail):
            return 'и' if ru else 'and', tail
    return bridge, clause


def _assistance(clause, ru):
    help_match = _HELP.search(clause)
    if not help_match:
        return None
    words = help_match[1].split()
    if ru:
        idx = next((i for i, word in enumerate(words[:4]) if _RU_INF.fullmatch(word)), None)
    else:
        # An explicit 'to' separates any short recipient from an arbitrary verb.
        # With bare English infinitives, license only an unambiguous pronoun.
        idx = words.index('to') if 'to' in words[:4] else 1 if words[0].lower() in {
            'me', 'us', 'her', 'him', 'them', 'you'} else None
    if not idx:
        return None
    recipient = _short(' '.join(words[:idx]), 3, ru)
    start = idx + (not ru and words[idx:idx+1] == ['to'])
    if start >= len(words) or not recipient or not (task := _task(' '.join(words[start:]), ru)):
        return None
    return (f'Хорошо, что {recipient} было с кем {task}.' if ru else
            f'For {recipient}, that support mattered. Having someone there to {task} makes a difference.')


def respond(story, language):
    if language not in ('ru', 'en') or not story.strip() or story.rstrip().endswith('?'):
        return None
    ru = language == 'ru'
    if ru != bool(re.search(r'[а-яё]', story, re.I)) or re.search(r'[«“"]', story):
        return None
    # Reject reported or hypothetical outcomes, including scope carried across
    # a coordinating conjunction. A lost opportunity in the setup is fine.
    sentence = re.split(r'(?<=[.!?;])\s+', story.strip().rstrip('.!?;…'))[-1]
    bridge, clause = _last(story, ru)
    goal = bridge in _GOAL or (bridge == 'so' and re.search(r'(?<!,) so [^,.!?]+? could\b', sentence, re.I))
    if not clause or _UNREAL.search(sentence) or _NEAR_MISS.search(clause):
        return None
    if _NEGATED.search(clause):
        wish = _short(clause, 4, ru) if goal else ''
        if wish and ru:
            return f'Вот что было важно — {wish}.' if wish.startswith('не ') else f'Замысел был в том, чтобы {wish}.'
        return None
    deadline = _DEADLINE.search(clause)
    span = _short(deadline[1], 4, ru) if deadline else ''
    body = clause[:deadline.start()].strip() if span else clause
    possible = _AUXILIARY.search(body)
    if possible and (task := _task(body[possible.end():].strip(), ru)):
        marker = possible[0].strip().lower()
        raw = re.sub(r'^(?:now|then|теперь|тогда|даже|наконец)\s+', '', body[:possible.start()].strip(), flags=re.I)
        actor = _short(raw, 3, ru)
        if not bridge and len(_segments(story)) == 1 and marker.split()[0] in {'can','could'}:
            return None  # A standalone "I could use …" is not a newly won opportunity.
        dative = _DATIVE.get(raw.lower(), actor if marker in ('удалось', 'получилось') else '')
        if goal:
            return (f'Вот ради чего всё затевалось — дать возможность {task}.' if ru else
                    f'So the aim was to give {_ACC.get(actor, actor) or "someone"} a chance to {task}.')
        if span:
            return (f'Тут ещё и срок имел значение — {span}. А на то, чтобы {task}, время нашлось.' if ru else
                    f'That window of time mattered. There was a chance to {task}, but it had to be {span}.')
        if ru:
            if marker.startswith(('смог', 'успел', 'удалось', 'получилось')):
                return f'Вот это уже результат — {task}{(" " + dative) if dative else ""} всё-таки удалось.'
            return f'Вот что это дало{(" " + dative) if dative else ""} — возможность {task}.'
        if actor:
            if marker == 'managed to':
                return f'I’d count that as a win for {_ACC.get(actor, actor)}. The effort to {task} paid off.'
            return f'That opened a door for {_ACC.get(actor, actor)}. There was a way to {task} after all.'
    if goal:
        # A purpose clause does not certify that the intended action happened.
        wish = _short(body, 4, ru)
        if wish:
            if ru and _RU_INF.fullmatch(body.split()[0]):
                return f'Вот ради чего всё это — {wish}.'
            if ru:
                return f'Теперь понимаю замысел — чтобы {wish}.'
            return f'Ah, the aim was to {wish}.' if bridge == 'in order to' else f'So the idea was that {wish}.'
        return None
    if aid := _assistance(body, ru):
        return aid
    event = _event(body, ru)
    if span and event and (_TIME_PRESSURE.search(sentence) or _TIMED_EVENT.search(span)):
        return (f'Тут ведь и время имело значение. Важно было успеть именно {span}.' if ru else
                f'The timing mattered here. Getting it done {span} made a difference.')
    if bridge not in _RESULT or not event or not event.actor:
        return None
    if ru:
        fact = _short(body, 4, True)
        return f'Так вот к чему всё привело — {fact}. Теперь понятно, как одно связано с другим.' if fact and '«' not in fact else None
    if not event.object:
        return None
    verb = verb_form(event.action.lower())
    obj = _short(event.object, 3, False)
    who = _short(event.actor, 3, False)
    if verb and verb[1] == 'past' and obj and who:
        return f'Without that, I wonder whether {who} would have had the chance to {verb[0]} {obj}.'
    return None
