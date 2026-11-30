"""Continue an everyday narrative from an explicit object, quotation or location."""
import re

from conversation import _vary
from story_context import _verb, resolve
from story_reply import _display


_WORD = r"[\w]+(?:[’'-][\w]+)*"
_QUOTE = re.compile(r'[«“"]([^«»“”"]{1,72})[»”"][.!?…]?\s*$')
_SPOKE = re.compile(r'\b(?:said|told|asked|shouted|whispered|replied|сказал[аи]?|ответил[аи]?|спросил[аи]?|'
                    r'прошептал[аи]?|крикнул[аи]?)\b', re.I)
_CLAUSE = re.compile(r'[.!?;…]+\s+|,\s*(?:но|зато|а|but|yet)\s+|\s+(?:и|and)\s+(?=(?:я|мы|они|он[аои]?|I|we|he|she|they)\s)', re.I)
_UNASSERTED = re.compile(r"\b(?:не|нет|без|ни|никогда|хотел\w*|хочу|хотим|намере\w*|пытал\w*|если|собирал\w*|мечтал\w*|может быть|"
                         r"буду|будем|планир\w*|просил\w*|попросил\w*|велел\w*|not|no|never|without|if|hope\w*|wish\w*|wanted|tried|"
                         r"planned|might|would|won't|couldn't|will|going to|asked (?:me|us|him|her|them) to)\b|n['’]t\b", re.I)
_CUT_OBJECT = re.compile(r'[,;:.!?…]|\s+(?:и|или|а|но|что|как|котор\w*|от|из|с|со|после|для|до|к|в|во|на|под|над|у|там|возле|рядом|когда|'
                         r'to|in|on|at|by|from|for|with|and|or|after|before|because|that was|when|who|which|instead|there)\b', re.I)
_NOT_OBJECT = re.compile(r'^(?:что|как|почему|там|его|е[её]|их|им|это|тот|так|себе|мне|ему|ей|нам|всё|все|не|ни|'
                         r'в|на|от|из|по|об|для|со?|возле|пока|how|whether|him|her$|it|them|there|myself|anyone|someone|'
                         r'something|anything|nothing|by|to|about|with|from|for|up|out|at|in|on)\b', re.I)
_MODIFIERS = set('my your our his her their a an the this some мой мою моя мой мои этот эту старый старую новый новую'.split())
_PLACE = re.compile(r'\b((?:в|на|под|над|возле|рядом с|внутри|at|in|inside|under|above|over|near|beside|on)\s+'
                    rf'{_WORD}(?:\s+{_WORD}){{0,3}})$', re.I)
_PLACED = re.compile(r'\b(?:лежит|лежал\w*|висит|висел\w*|положил\w*|повесил\w*|поставил\w*|оставил\w*|'
                     r'hangs?|hung|kept|put|placed|stored|left)\b', re.I)
_EXPLAINED = re.compile(r'\b(?:потому что|так как|благодаря|поэтому|because|thanks to|that.s why)\b', re.I)
_BEATS = re.compile(r'[.!?;…]+\s*|,?\s+(?:но|и|зато|and|but|yet)\s+', re.I)
_REPORTED = re.compile(r'[«»“”"]|\b(?:если бы|допустим|сказал[аи]?,? что|слышал[аи]?,? что|'
                       r'imagine|suppose|said that|heard that)\b', re.I)
_WORKING = re.compile(r'\b(?:заработал[аои]?|(?:снова|опять|теперь) (?:легко |хорошо |нормально )?'
                      r'(?:работа\w*|включа\w*|открыва\w*|закрыва\w*|заст[её]гива\w*|зажига\w*|завод\w*|двига\w*|пишет)'
                      r'|(?:work(?:ed|s|ing)?|clos(?:ed|es)|open(?:ed|s)?|ran|runs|lit up|started|slid)'
                      r'(?: smoothly| properly| perfectly)? again|back in working order)\b', re.I)
# Infinitives let Sam talk about the method without assigning it to the learner.
_METHODS = (
    (r'нат[её]р(?:ла|ли)?', 'натереть'), (r'прот[её]р(?:ла|ли)?', 'протереть'),
    (r'смазал[аи]?', 'смазать'), (r'подтянул[аи]?', 'подтянуть'),
    (r'заменил[аи]?', 'заменить'), (r'прочистил[аи]?', 'прочистить'),
    (r'промыл[аи]?', 'промыть'), (r'переподключил[аи]?', 'переподключить'),
    (r'rubbed', 'rub'), (r'wiped', 'wipe'), (r'tightened', 'tighten'),
    (r'replaced', 'replace'), (r'oiled', 'oil'), (r'cleaned', 'clean'),
    (r'lubricated', 'lubricate'), (r'reconnected', 'reconnect'),
)
_METHOD = re.compile(r'\b(' + '|'.join(p for p, _ in _METHODS) + r')\s+(.+)$', re.I)
_OWNER = re.compile(r'\b(хозяйка|владелица|хозяин|владелец)\s+(?:наконец\s+)?'
                    r'(?:забрал[аи]?|получил[аи]? обратно) (.+)$|'
                    r"\b(?:the|its|their|her|his) owner (?:finally )?(?:collected|reclaimed|picked up) (.+)$", re.I)
_MISLAID = re.compile(r'\b(?:наш[её]л|нашл[аи]|потерял[аи]?|находк\w*|пропал[аи]?|потерян\w*|'
                      r'found|lost|misplaced|missing)\b', re.I)
_EXTRA = re.compile(r'\b(?:вручил[аи]?|передал[аи]?|дал[аи]?|подарил[аи]?)\s+'
                    r'(?:мне|нам) (.+?) вместе с (.+)$|'
                    r'\b(?:handed|gave|passed) (?:me|us) (.+?) (?:along with|together with) (.+)$', re.I)
_TRANSFER = re.compile(r'\b(?:оставил[аи]?|подарил[аи]?|прислал[аи]?|вручил[аи]?|передал[аи]?) (?:мне|нам)\b|'
                       r'\b(?:left|gave|sent|handed) (?:me|us)\b', re.I)
_KEPT = re.compile(r'\b(?:теперь|сейчас|до сих пор|now|still)\b.*?'
                   r'\b(?:стоит|лежит|висит|держу|храню|keep|hangs|sits|stands)\b', re.I)

# Objects are kept in their original grammatical case. Every Russian prompt
# takes a direct object in that same case. English questions use their bare
# infinitives without guessing whether the learner or someone else acted.
_ACTIONS = (
    (r'наш[её]л|нашл[аи]|обнаружил[аи]?|отыскал[аи]?', r'found|discovered|located',
     ('А что помогло найти {}?', 'Удалось найти {} случайно или была подсказка?'),
     ('What helped in the search for {}?', 'Was finding {} a stroke of luck, or was there a clue?')),
    (r'выбрал[аи]?|предпоч[её]л|предпочл[аи]', r'chose|picked|selected',
     ('Почему выбор пал именно на {}?', 'Другие варианты тоже рассматривали или сразу хотелось выбрать {}?'),
     ('What tipped the choice toward {}?', 'Was there a close second to {}?')),
    (r'починил[аи]?|отремонтировал[аи]?|восстановил[аи]?|склеил[аи]?', r'fixed|repaired|restored|mended',
     ('Трудно было привести в порядок {}?', 'Как удалось починить {}?'),
     ('What did it take to bring {} back into shape?', 'Was {} straightforward to fix?')),
    (r'смастерил[аи]?|сконструировал[аи]?|построил[аи]?|сшил[аи]?', r'built|sewed|knitted|assembled',
     ('Откуда взялась идея сделать {}?', 'А с чего началась работа, чтобы сделать {}?'),
     ('Where did the idea for {} come from?', 'How much work went into making {}?')),
    (r'нарисовал[аи]?|зарисовал[аи]?|изобразил[аи]?|сфотографировал[аи]?', r'photographed|painted|sketched|drew',
     ('А почему захотелось запечатлеть именно {}?', 'Трудно было запечатлеть {}?'),
     ('What made {} stand out as a subject?', 'Was it hard to capture {}?')),
    (r'потерял[аи]?|выронил[аи]?|забыл[аи]?', r'lost|misplaced|dropped',
     ('А когда заметили, что упустили {}?', 'До этого случая часто приходилось искать {}?'),
     ('At what point was {} missed?', 'Was it unusual for {} to go missing?')),
    (r'получил[аи]?|выиграл[аи]?|заработал[аи]?', r'received|won|earned',
     ('Приятно было получить {}?', 'А ожидали получить именно {}?'),
     ('Was {} what you expected?', 'Was receiving {} a surprise?')),
    (r'купил[аи]?|заказал[аи]?|приобр[её]л|приобрел[аи]', r'bought|purchased|ordered',
     ('А почему решили взять именно {}?', 'Давно присматривали {}?'),
     ('What made {} the one to go for?', 'Had {} been on the wish list for long?')),
    (r'прочитал[аи]?|перечитал[аи]?', r'read|reread',
     ('Что больше всего запомнилось, когда читали {}?', 'Кому ещё стоило бы прочитать {}?'),
     ('Who would enjoy reading {}?', 'What is distinctive about {}?')),
)
_ACTIONS = [(re.compile(r'\b(?:' + ru + '|' + en + r')\s+', re.I), ru_lines, en_lines)
            for ru, en, ru_lines, en_lines in _ACTIONS]


def _choose(options, memory, key):
    return _vary(memory, *options, key='story detail ' + key) if memory else options[0]


def _noun_phrase(value, ru):
    if not re.fullmatch(rf'{_WORD}(?:\s+{_WORD}){{0,3}}', value) or _NOT_OBJECT.match(value):
        return None
    words = value.casefold().split()
    if (words[-1] in _MODIFIERS or _CUT_OBJECT.search(value) or
            any(w in {'я','ты','мы','он','она','они','это','i','you','she','he','we','they'} for w in words)):
        return None
    if ru:
        # «Кедровую шишку» agrees in the accusative. The same -ую suffix
        # also occurs on verbs, as in «в зале рисую картину».
        adjective_prefix = words[-1].endswith(('у', 'ю', 'ь'))
        for word in words[:-1]:
            if word in _MODIFIERS:
                continue
            if adjective_prefix and word.endswith(('ую', 'юю')):
                continue
            if _verb(word, True):
                return None
            adjective_prefix = False
    return _display(value, ru)


def _place(clause, ru):
    found = _PLACE.search(clause)
    if not found or re.search(r'\b(?:в итоге|на самом|на этот раз|in fact|in time|on time|at first|in the end)\b', found[1], re.I):
        return None
    after = re.sub(r'^(?:рядом с|\S+)\s+', '', found[1], count=1, flags=re.I)
    return _display(found[1], ru) if _noun_phrase(after, ru) else None


def _situational(text, ru, memory):
    """Respond when adjacent events explicitly link a method or handoff to its outcome."""
    beats = [part.strip(' ,–—') for part in _BEATS.split(text) if part.strip(' ,–—')]
    if not beats or _REPORTED.search(text) or _UNASSERTED.search(beats[-1]):
        return None
    last = beats[-1]
    previous = beats[-2] if len(beats) > 1 else ''

    if _MISLAID.search(text) and (picked := _OWNER.search(last)):
        item = picked[2] if ru else picked[3]
        if item and (obj := _noun_phrase(item, ru)):
            if ru:
                recipient = {'хозяйка': 'хозяйке', 'владелица': 'владелице',
                             'хозяин': 'хозяину', 'владелец': 'владельцу'}[picked[1].lower()]
                options = (f'Приятный финал — удалось вернуть {obj} {recipient}.',
                           f'И каково это — получить {obj} обратно! Я бы запомнил такой день.')
            else:
                options = (f'I’d have loved to see the owner’s face on getting {obj} back.',
                           f'Getting {obj} back must have made quite a difference to the owner.')
            return _choose(options, memory, 'owner ' + str(ru))

    if added := _EXTRA.search(last):
        main, extra = added.groups()[:2] if ru else added.groups()[2:]
        if main and extra and (obj := _noun_phrase(main, ru)) and (bonus := _noun_phrase(extra, ru)):
            options = ((f'Можно было просто вручить {obj}, но с {bonus} куда душевнее.',
                        f'Мне бы это запомнилось. Часто ли получаешь {obj} ещё и с {bonus}?') if ru else
                       (f'{bonus.capitalize()} was a lovely touch. I’d only have expected {obj}.',
                        f'I’d remember that handoff for {bonus} alone.'))
            return _choose(options, memory, 'extra ' + str(ru))

    if not previous or _UNASSERTED.search(previous):
        return None
    if _WORKING.search(last) and (action := _METHOD.search(previous)):
        tail = action[2]
        # An unbounded complement could include a different event or speaker.
        if re.fullmatch(rf'{_WORD}(?:\s+{_WORD}){{0,5}}', tail):
            base = next(inf for pattern, inf in _METHODS if re.fullmatch(pattern, action[1], re.I))
            method = base + ' ' + _display(tail, ru)
            options = ((f'Мне бы в голову не пришло {method}. Возьму на заметку!',
                        f'Интересно, кто первым додумался {method}. Ведь сработало же!') if ru else
                       (f'It wouldn’t have occurred to me to {method}. That’s a trick worth remembering.',
                        f'Now I wonder who first thought to {method}. Quite a fix!'))
            return _choose(options, memory, 'working ' + str(ru))
    if _TRANSFER.search(previous) and _KEPT.search(last) and (spot := _place(last, ru)):
        # The item on display must be the one the speaker received. Don't link
        # an unrelated object in the following sentence to the exchange.
        subject = re.search(r'\b(?:теперь|сейчас)\s+([а-яё-]+)\s+(?:стоит|лежит|висит)\b' if ru else
                            r'\b(?:now |the )?(\w+)\s+(?:still )?(?:sits|stands|hangs)\b', last, re.I)
        if not subject or len(subject[1]) < 4:
            return None
        head = subject[1].lower()
        stem = head[:-1] if ru and head[-1] in 'аяоь' else head
        if not re.search(r'\b' + re.escape(stem) + (r'[а-яё]?\b' if ru else r'\b'), previous, re.I):
            return None
        options = ((f'Смотришь — {head} {spot}, а вспоминается целая история.',
                    f'Вот тебе и маленький сувенир на память — {head} {spot}.') if ru else
                   (f'Now there’s a little reminder of that moment {spot}. I like that.',
                    f'Funny how a spot {spot} can bring back a whole encounter.'))
        return _choose(options, memory, 'kept ' + str(ru))
    return None


def focus(text, language):
    """A short mention for quotation. It may be inflected or include a preposition."""
    if language not in ('ru', 'en') or not text.strip():
        return None
    ru = language == 'ru'
    if ru != bool(re.search(r'[а-яё]', text, re.I)):
        return None
    if quote := _QUOTE.search(text):
        words = quote[1].strip().rstrip('.!?…')
        return words if words and len(words.split()) <= 4 else None
    last = _CLAUSE.split(text.strip().rstrip(' .!?;…'))[-1].strip()
    events = resolve(last, [], language).events
    if events:
        value = _noun_phrase(events[-1].object.strip(), ru)
        if value:
            return value
    return _place(last, ru)


def respond(text, history, language, memory):
    """Return a short grounded follow-up, or abstain on an uncertain reading."""
    if language not in ('ru', 'en') or not text.strip() or text.rstrip().endswith('?'):
        return None
    ru = language == 'ru'
    if ru != bool(re.search(r'[а-яё]', text, re.I)):
        return None
    if quote := _QUOTE.search(text):
        before = _CLAUSE.split(text[:quote.start()])[-1]
        if _SPOKE.search(before) and not _UNASSERTED.search(before) and len(quote[1].split()) <= 4:
            words = quote[1].strip().rstrip('.!?…')
            if words:
                return f'А почему прозвучало именно «{words}»?' if ru else f'Why those particular words, “{words}”?'
        return None
    if comment := _situational(text, ru, memory):
        return comment
    last = _CLAUSE.split(text.strip().rstrip(' .!?;…'))[-1].strip()
    if not last or _UNASSERTED.search(last) or re.search('[«“"]', last):
        return None
    context = resolve(text, history or [], language)
    if context.resolved and not (context.ambiguous or context.unresolved):
        last = _CLAUSE.split(context.text.strip().rstrip(' .!?;…'))[-1].strip()
    for pattern, ru_lines, en_lines in _ACTIONS:
        match = pattern.search(last)
        if not match:
            continue
        if _EXPLAINED.search(last):
            return None  # The speaker has already supplied the motivation.
        obj = _CUT_OBJECT.split(last[match.end():], maxsplit=1)[0].strip(' –—')
        obj = _noun_phrase(obj, ru)
        if obj:
            options = [line.format(obj) for line in (ru_lines if ru else en_lines)]
            return _choose(options, memory, pattern.pattern + language)
    if (verb := _PLACED.search(last)) and (place := _place(last, ru)):
        if ru:
            for start, infinitive in (('положил','положить'), ('поставил','поставить'), ('повесил','повесить')):
                if verb[0].lower().startswith(start):
                    return f'А {infinitive} {place} решили на время или насовсем?'
        return (f'Это постоянное место или временное — {place}?' if ru else
                f'Is the spot {place} a permanent one?')
    return None
