"""Respond to relationships among the learner's own statements in an IELTS story."""
from dataclasses import dataclass
import re

import story_context
import story_mixup
import story_props
import story_relation
import story_scale
from conversation import _vary


# Preserve the connector for the classifier. Splitting at every 'and' would
# detach names and objects in lists, and would change the scope of negations.
_CONNECTOR = (r'as a result|in the end|as a consequence|which meant(?: that)?|which means(?: that)?|'
              r"that(?:'s| is) how|that was how|which is how|that(?:'s| is) why|ever since(?: then)?|since then|and (?:now|then|eventually|afterwards)|after that|"
              r'because(?: of)?|so that|in order to|so (?:now|instead|eventually)|so(?! (?:hard|many|much|long|far|often|well|few|early|late|tired|busy)\b)|but|then|'
              r'since(?= (?:I|we|he|she|they|my|our|the|it) )|поскольку|в результате|в итоге|так что|из-за этого|благодаря этому|из-за того что|потому что|так как|'
              r'для того чтобы|чтобы|поэтому|после этого|с тех пор|и (?:теперь|тогда|потом|сейчас)|'
              r'но|зато|а (?:теперь|потом|сейчас)|вот (?:так|как)|потом')
_BOUNDARY = re.compile(r'(?P<stop>[.!?;]+)\s+|(?:,\s*|\s+)(?P<bridge>' + _CONNECTOR + r')\b[, ]*', re.I)
_LEAD = re.compile(r'^(?:' + _CONNECTOR + r'|now|теперь|тогда|сейчас|затем|eventually|afterwards)\b[ ,]*', re.I)
_WEAK = re.compile(r'^(?:i|it|we|they|я|мы|это|он[аои]?|так|тогда)$', re.I)
_PLAN = re.compile(r"\b(?:might|perhaps|maybe|would like to|want to|plan to|hop(?:e|ing) to|if |хочу|хотелось бы|хотел[аи]? бы|"
                   r"возможно|может быть|планиру\w*|собираюсь|если бы|надеюсь)\b", re.I)
_REUSE = re.compile(r'\b(?:uses?|used|turned|became|serves?|doubled|instead|for keeping|'
                    r'использу\w*|приспособ\w*|преврат\w*|служит|заменил\w*)\b', re.I)
_PLACE = re.compile(r'\b(?:hangs?|hanging|hung|sits?|stands?|stays?|lives?|keeps?|kept|on display|ended up|is now|is still|lies|'
                    r'висит|висят|повесил\w*|вешаю|выстав\w*|занял\w* место|стоит|стоят|лежит|лежат|хран\w*)\b', re.I)
_WHERE = re.compile(r"\b(?:in|on|at|above|over|beside|under|near|by|в|на|над|у|возле|рядом с)\s+[^,.!?;]+", re.I)
_PROBLEM = re.compile(r"\b(?:broke|broken|bent|crack\w*|lopsided|lost|missed|mixed up|confused|leak\w*|heavy|too \w+|"
                      r"didn't work|stopped working|couldn't|did not fit|wasn't enough|not enough|clos(?:ed|ure)|"
                      r"locked|banned|cancelled|canceled|ran out|запер\w*|закры\w*|отмени\w*|разряди\w*|"
                      r"не (?:работа\w*|получи\w*|хват\w*|смог\w*|помещ\w*)|слом\w*|сломал\w*|"
                      r"потер\w*|неудоб\w*|трес\w*|прот[её]к\w*|крив\w*|слишком)\b", re.I)
_REPEATS = re.compile(r'\b(?:every|regularly|each|weekly|daily|кажд\w*|регулярно|по выходным)\b', re.I)
_CHANGE = re.compile(r'\b(?:instead|switched|changed|started|stopped|rather than|replaced|used to|no longer|'
                     r'вместо|переста\w*|стал[аи]?|замен\w*|измен\w*|переш[её]л|перешла|раньше|больше не)\b', re.I)
_HUMAN = re.compile(r'\b(?:my|our|your|her|his|the) (?:friend|mum|dad|neighbou?r|sister|brother|aunt|uncle|'
                    r'teacher|partner|colleague|coach|team|grand\w+)|\b(?:брат|сестр\w*|подруг\w*|друг|приятел\w*|'
                    r'сосед\w*|коллег\w*|дед\w*|мама|папа|учител\w*|ребят\w*)\b', re.I)
_SPEECH = re.compile(r'[«“"]|\b(?:i asked|я спросил[аи]?|what if|что если)\b', re.I)
_EN_YOU = {"i": "you", "i'm": "you're", "i've": "you've", "i'll": "you'll", "i'd": "you'd", "me": "you", "my": "your", "mine": "yours", "myself": "yourself",
           "we": "you", "our": "your", "us": "you", "we're": "you're", "we've": "you've", "ours": "yours"}
_RU_YOU = dict(zip('я меня мне мной мною мой моя моё мое мои моего моей мою моим моем моём моих мы нам наш наша наши нашего'.split(),
                   'ты тебя тебе тобой тобой твой твоя твоё твое твои твоего твоей твою твоим твоем твоём твоих вы вам ваш ваша ваши вашего'.split()))
_PRESENT = dict(zip('люблю могу хочу хожу езжу беру беру́ несу вожу даю иду ищу вижу ношу помню живу жду веду делаю храню пишу держу думаю фотографирую снимаю замечаю'.split(),
                    'любишь можешь хочешь ходишь ездишь берёшь берёшь несёшь водишь даёшь идёшь ищешь видишь носишь помнишь живёшь ждёшь ведёшь делаешь хранишь пишешь держишь думаешь фотографируешь снимаешь замечаешь'.split()))
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)


def _plain(text):
    return ' '.join(text.strip(' ,.!?;—').split())


def _cap(text):
    return text[:1].upper() + text[1:]


def _display(text, ru):
    """Change the viewpoint only when person and verb agreement are preserved."""
    text = _plain(text).replace('’', "'")
    if _SPEECH.search(text):
        return f'«{text}»' if ru else f'“{text}”'
    if not ru:
        text = re.sub(r'\bI (am|was)\b', lambda m: 'you are' if m[1].lower() == 'am' else 'you were', text, flags=re.I)
        text = re.sub(r"\b(my [a-z'-]+) and I\b", r'you and \1', text, flags=re.I)
        return _WORD.sub(lambda m: _EN_YOU.get(m[0].lower(), m[0]), text)
    if re.search(r'\b(?:я|мы)\b', text, re.I):
        # Quoting an unknown conjugation is preferable to speaking bad Russian.
        if re.search(r'\bмы\b', text, re.I) and not re.search(r'\b[а-яё]+ли(?:сь)?\b', text, re.I):
            return f'«{text}»'
        if re.search(r'\bя\b', text, re.I) and not re.search(r'\b[а-яё]+л[аи]?(?:ся|сь)?\b', text, re.I):
            words = {w.lower() for w in _WORD.findall(text)}
            if not words.intersection(_PRESENT):
                return f'«{text}»'
    return _WORD.sub(lambda m: _RU_YOU.get(m[0].lower(), _PRESENT.get(m[0].lower(), m[0])), text)


def _bounded(text):
    return 0 < len(text.split()) <= 26 and len(text) <= 190


@dataclass(frozen=True)
class Link:
    left: str
    right: str
    kind: str
    bridge: str


def _inside(text):
    # Common sentence starters are not proper names when joined mid-sentence.
    return re.sub(r'^(?:The|An?|My|Your|He|She|It|We|They|Our|Last|This|On|One|In|Only|When|'
                  r'Ты|Вы|Она?|Они|Сначала|После|Вчера|Потом|Однажды|Мой|Твой|Наша?|В|На|Через)\b',
                  lambda m: m[0].lower(), text)


def _segments(text):
    # Treat an initial reason/time clause as subordinate to the following main clause.
    leading = re.match(r'^(because|потому что|так как|чтобы|in order to)\s+([^,;.!?]+)[,;]\s*(.+)$', text, re.I)
    if leading:
        return [('', _plain(leading[3])), (leading[1].lower(), _plain(leading[2]))]
    items = []
    start, current = 0, ''
    def append(raw, bridge):
        raw = _plain(raw)
        if not raw:
            return
        marker = _LEAD.match(raw) if not bridge else None
        bridge = _plain(marker[0]).lower() if marker else bridge
        content = _plain(raw[marker.end():] if marker else raw)
        if not content:
            return
        if _WEAK.fullmatch(content) and not bridge:
            if items:
                head, body = items[-1]
                items[-1] = (head, body + ' ' + content)
            return
        items.append((bridge, content))
    for match in _BOUNDARY.finditer(text):
        append(text[start:match.start()], current)
        current = (match['bridge'] or '').lower()
        start = match.end()
    append(text[start:], current)
    return items


def _link(text, history, context):
    parts = _segments(text)
    if not parts:
        return None
    candidates = []
    if history and (parts[0][0] or context.resolved):
        old = _segments(history[-1])
        if old:
            candidates.append((old[-1][1], *parts[0]))
    candidates.extend((a, bridge, b) for (_, a), (bridge, b) in zip(parts, parts[1:]))
    links = []
    for left, bridge, right in candidates:
        if not _bounded(left) or not _bounded(right) or left.casefold() == right.casefold():
            continue
        kind = story_relation.classify(left, right, bridge)
        if re.fullmatch(r"that(?:'s| is| was) how|which is how|that(?:'s| is) why|вот (?:так|как)", bridge):
            kind = 'result'
        elif not kind and bridge == 'since' and not _TIME_FRAME.match(right):
            kind = 'cause'
        elif not kind and re.fullmatch(r'(?:and |и |а )?(?:now|теперь|сейчас)|тогда|in the end|в итоге|eventually|afterwards|затем', bridge):
            # These markers establish a later state, even if the two clauses
            # provide too little evidence to say the first caused the second.
            kind = 'sequence'
        if kind in ('cause', 'result', 'goal', 'sequence'):
            links.append(Link(left, right, kind, bridge))
    # Later consequences are often the point of the story, even when the first
    # sentence offered a reason or was longer than the learner's conclusion.
    return max(reversed(links), key=lambda link: {'result': 4, 'goal': 3, 'cause': 3, 'sequence': 2}[link.kind], default=None)


def _place(right):
    pos = _PLACE.search(right)
    if not pos:
        return ''
    tail = re.sub(r'^\s*(?:(?:still|now|теперь|сейчас|до сих пор)\s+)?', '', right[pos.end():], flags=re.I)
    where = _WHERE.match(tail)
    if not where:
        return ''
    value = re.split(r'\s+(?:and|but|because|since|и|но|потому|уже|когда)\b', where[0], flags=re.I)[0]
    return value.strip(' ,.') if len(value.split()) <= 9 else ''


def _reaction(link, memory, ru, playful):
    left, right = _inside(_display(link.left, ru)), _inside(_display(link.right, ru))
    def choose(key, *options):
        return _vary(memory, *options, key=('story ru ' if ru else 'story en ') + key)
    # Keep an intention and a finished action distinct. A conditional consequence
    # is not evidence that the learner or their relative has already done it.
    if _PLAN.search(link.right) and link.kind in ('result', 'sequence'):
        return None
    if link.kind == 'result' or link.kind == 'sequence':
        if re.fullmatch(r'(?:just|only|только|всего) (?:the |на |в )?(?:first |перв\w* )?(?:week|day|month|night|недел\w*|день|месяц|вечер)', link.left, re.I):
            return ((f'Это продолжалось недолго — {left.lower()}. Затем {right}.' if ru else
                     f'So it only lasted that long — {left.lower()}. After that, {right}.'), 'neutral')
        location = _place(link.right)
        if location:
            return ((_cap(left) + '. ' + _cap(right) + '. ' +
                     ('Чем вам подошло именно это место?' if ru else 'What made that particular spot a good fit?')), 'neutral')
        if _REUSE.search(link.right) and re.search(r'\b(?:for|as|под|для|в качестве)\b', link.right, re.I):
            if ru:
                return (f'{_cap(left)}. И всё же нашлось применение — {right}. Это ведь можно повторить уже нарочно?', 'playful' if playful else 'neutral')
            return (f'{_cap(left)}. So it found another use — {right}. What makes it work for that job?', 'playful' if playful else 'neutral')
        if _PROBLEM.search(link.left):
            return ((f'{_cap(left)}. Вот что пришлось изменить — {right}. Этот выход годится и на следующий раз?' if ru else
                     f'{_cap(left)}. That explains the adjustment — {right}. Would that workaround do the job a second time?'), 'neutral')
        if _REPEATS.search(link.bridge + ' ' + link.right):
            return ((f'{_cap(left)}. И это уже вошло в привычку — {right}. Что поддерживает её до сих пор?' if ru else
                     f'{_cap(left)}. And now it’s part of the routine — {right}. What keeps it going?'), 'neutral')
        if link.kind == 'result':
            return (choose('result',
                           f'{_cap(left)} — вот почему в итоге {right}. Ты такого исхода ожидал?' if ru else f'So the reason {right} was that {left}. Was that the outcome you expected?',
                           f'{_cap(right)}. Теперь понятно, какую роль сыграло «{link.left}».' if ru else f'{_cap(right)}. That makes sense given what you said about “{link.left}”.'), 'neutral')
        if _HUMAN.search(link.left + ' ' + link.right) and not re.search(r"\b(?:he|she|он|она)\b", link.right, re.I):
            return ((f'Сначала {left}, а уже потом {right}. Вы это заранее согласовали или так само сложилось?' if ru else
                     f'First {left}, then {right}. Was that the plan from the start?'), 'neutral')
        return ((f'Теперь я понял порядок. Сначала {left}, потом {right}.' if ru else
                 f'I’ve got the order now. First {left}, and then {right}.'), 'neutral')
    if link.kind == 'goal':
        if _PROBLEM.search(link.left):
            return ((f'{_cap(left)}. Цель была — {right}. Удалось так и сделать?' if ru else
                     f'{_cap(left)}. The aim was “{link.right}”. Did it work the way you hoped?'), 'neutral')
        return ((f'{_cap(left)}. Ты уже объяснил зачем — {right}. По чему поймёшь, что получилось?' if ru else
                 f'{_cap(left)}. The aim was “{link.right}”. How will you know it worked?'), 'neutral')
    if link.kind == 'cause':
        return (choose('cause',
                       f'Раз {right}, то понятно, почему {left}. При других обстоятельствах всё сложилось бы так же?' if ru else f'Given that {right}, it makes sense that {left}. Would it have played out the same way otherwise?',
                       f'{_cap(right)} — вот что повлияло на решение. Поэтому {left}.' if ru else f'{_cap(right)}. That explains why {left}.'), 'neutral')
    return None


# Ask about a genuinely open part of this particular action. The object and
# the actor come from the story; another learner can use entirely new nouns.
_ACTIONS = [(name, re.compile(r'^(?:' + verbs + r')$', re.I)) for name, verbs in (
    ('repair', r'fix(?:ed|es)?|repair(?:ed|s)?|restor(?:e[ds]?)|patch(?:ed)?|rebuild|rebuilt|чин\w+|ремонтир\w+|почин\w+|восстанов\w+'),
    ('share', r'shared?|lent|lends?|donate[ds]?|deliver(?:ed|s)?|sent|sends?|g[ia]ve|gave|gifts?|подар\w+|переда\w+|отда\w+|отдал\w*|присла\w+|отправ\w+|одолж\w+'),
    ('create', r'mad[e]|mak(?:e|es)|built|builds?|drew|draws?|craft(?:s|ed)?|sew(?:ed|s)?|wrote|writes?|compos(?:ed?|es)|design(?:ed|s)?|'
               r'print(?:ed|s)?|paint(?:ed|s)?|knit(?:ted|s)?|photograph(?:ed|s)?|baked?|сп[её]к\w*|сши\w+|связа\w+|сдела\w+|мастер\w+|'
               r'распечата\w+|нарисова\w+|написа\w+|смастер\w+|постро\w+|сфотографир\w+'),
    ('discover', r'noticed?|spotted|found|discovered?|realised?|realized?|heard|увид\w+|услыш\w+|замет\w+|обнаруж\w+|наш[её]л|нашл\w+'),
    ('choose', r'chose|chooses?|picked|decided|voted|выбра\w+|предпоч[её]л|предпочла|решил\w*|голосова\w+'),
    ('learn', r'learnt|learned|mastered|taught|learns?|teaches|науч\w+|осво\w+|выуч\w+'),
    ('move', r'moved|carried|transferred|перен[её]с\w*|перестав\w+|перемест\w+'),
    ('change', r'switched|replaced|changed|exchanged|exchanges|traded|замен\w+|смен\w+|обмен\w+|помен\w+'),
)]


def _event_move(event):
    action = event.action.strip().split()[-1] if event.action else ''
    return next((name for name, verb in _ACTIONS if verb.fullmatch(action)), '')


def _event_followup(event, ru):
    obj = event.object
    if not obj or not event.actor or not _bounded(event.clause) or len(obj.split()) > 7 or _SPEECH.search(event.clause):
        return None
    if _PLAN.search(event.clause) or re.search(r"\b(?:not|never|no|didn't|couldn't|не|никогда)\b", event.clause, re.I):
        return None
    role = _event_move(event)
    if not role:
        return None
    clause = _cap(_display(event.clause, ru))
    prompts = {
        'repair': ('По чему стало понятно, что всё снова работает?', 'How did you test whether the repair had held?'),
        'share': ('Как отреагировал тот, кому это досталось?', 'How did it go down with the person on the receiving end?'),
        'create': ('Какая деталь выдала бы, чья это работа?', 'What detail would give away who made it?'),
        'discover': ('Что первым бросилось в глаза?', 'What first drew your attention to it?'),
        'choose': ('С каким другим вариантом пришлось сравнивать?', 'What was the closest alternative when that choice was made?'),
        'learn': ('Что впервые удалось сделать самостоятельно?', 'What was the first part that could be done without help?'),
        'move': ('Что изменилось после переноса?', 'What difference did moving it make?'),
        'change': ('Что новый вариант позволил делать иначе?', 'What could be done differently with the replacement?'),
    }
    return clause + '. ' + prompts[role][0 if ru else 1], 'neutral'


# Relation words such as “while”, “only” and “as a …” determine which part
# of an event is open for discussion, independent of its particular nouns.
_CLEFT = re.compile(r"^(?:actually[, ]+|in fact[, ]+|no[, ]+)?it was (?P<person>[^.,!?]{2,55}?) (?:who|that) (?P<did>[^.!?]+)", re.I)
_REASSIGN = re.compile(r'^(?:нет[, ]+)?не (?P<wrong>я|мы|он[аи]?|мой [а-яё-]+|моя [а-яё-]+) [^;,.!?]{1,65}[,;.]\s*(?:это |а )?(?P<fact>[^.!?]+)', re.I)
_WHEN = re.compile(r'^(?:when|once|after|когда|после того как|как только)\s+([^,;!?]+)[,;]\s*(.+)$', re.I)
_DURING = re.compile(r'\s+while\s+|,\s*(?:а |в то время как |пока )(?=(?:я|мы|он[аи]?|мо[йя]|[а-яё]+ )\b)', re.I)
_QUALIFIED = re.compile(r'\b(?:only (?:on|when|at|if|after|before|in|once|twice)|только (?:по|в|на|когда|если|после|перед|раз))\s+[^.!?]+', re.I)
_CONCESSION = re.compile(r'\s*[,]?\s+(?:but|yet|зато|но)\s+', re.I)
_MEASUREMENT = re.compile(r'\b(?:hours?|minutes?|days?|kilomet(?:res|ers)|miles?|pounds?|dollars?|'
                          r'час\w*|минут\w*|дн[яеи]\w*|километр\w*|рубл\w*)\b', re.I)
_NEW_USE = re.compile(r'\b(?:kept|saved|uses?|used|doubled)\s+.{0,55}?\bas (?:a|an|my|her|his|our|the) (?P<en>[^,.!?]{2,43})|'
                      r'\b(?:в качестве|вместо) (?P<ru>[а-яё-]+(?: [а-яё-]+)?)', re.I)
_COMPARISON = re.compile(r'\b(?:louder|quieter|taller|larger|bigger|heavier|lighter|smaller|faster|slower|'
                         r'громче|тише|выше|больше|тяжелее|легче|меньше|быстрее|медленнее)\b', re.I)
_ENDPOINT = re.compile(r'\b(?:finally|after all|ended up|at last|in the end|eventually|managed to|'
                       r'наконец|в конце концов|выросл\w*|в итоге|получилось|удалось|оказал\w*)\b', re.I)
_TIME_FRAME = re.compile(r'\b(?:last|this|next) (?:winter|summer|week|month|[a-z]+day)|'
                         r'\b(?:этой|прошл\w+|кажд\w+) (?:весн\w*|осен\w*|год\w*|лет\w*|зим\w*|недел\w*)\b', re.I)
_TASK = re.compile(r'\b(?:for (?:a|an|my|our|the) [^,.!?]{1,60}|чтобы [^.,!?]{2,60}|для [^.,!?]{2,50})$', re.I)
_EXPECTATION = re.compile(r'\b(?:i (?:thought|expected|had expected|assumed|imagined)|'
                          r'я (?:ожидал\w*|думал\w*|предполагал\w*|рассчитыва\w*))\b', re.I)
_REQUEST = re.compile(r'\b(?:asked (?:if|whether|for|to)|asked (?:me|us) to|wanted to (?:use|try|borrow)|'
                      r'спросил\w*[, ]+(?:можно|нельзя|получится)|попросил\w*)\b', re.I)
_UNAFFECTED = re.compile(r"\b(?:did(?:n't| not) (?:affect|change)|was(?:n't| not) affected|made no difference|"
                         r"не (?:повлияло?|изменил\w*|отразил\w*|помешал\w*))\b", re.I)
_TRIGGER = re.compile(r'\s+(?:whenever|every time|as soon as|каждый раз[,]? когда|как только)\s+', re.I)
_UNTIL_RU = re.compile(r",\s*пока\s+(?P<who>(?:[а-яё-]+\s+){0,4})не\s+(?P<did>[а-яё]+(?:л[аио]?|лись|лась|лся)\b[^.!?]*)[.!]?$", re.I)
_COMPLETED_RU = re.compile(r"^(?:показа|убра|забра|приеха|замети|сказа|позвони|приня|догада|откры|закры|верну|"
                           r"приш[её]?|уш[её]?|наш[её]?)(?:л[аио]?(?:сь|ся)?)\b", re.I)
_HOPED = re.compile(r"\b(?:i (?:had )?(?:planned|expected|hoped|meant|intended) to|i went (?:there )?to|we went (?:there )?to|"
                    r"(?:я|мы) (?:планировал[аи]?|собирал(?:ся|ась|ись)|надеял(?:ся|ась|ись)|приш[её]л|пришл[аи]))\s+(?P<aim>[^.,;!?]+)", re.I)
_HAPPENED = re.compile(r"\b(?:(?:but |instead[, ]+|and )?(?:i|we) ended up|all (?:i|we) (?:actually )?did was|"
                       r"(?:а |но )?(?:в итоге|вместо этого|в результате) (?:мы |я )?)\s*(?P<actual>[^.,;!?]+)", re.I)


def _unexpected_itinerary(answer, ru, memory):
    """Retitle a plan from its stated outcome, even when both activities are new."""
    aim, actual = _HOPED.search(answer), _HAPPENED.search(answer)
    if not aim or not actual or actual.start() < aim.start() or '?' in answer:
        return None
    billed = re.split(r'\s+(?:but|instead|although|а|но)\b', aim['aim'], maxsplit=1, flags=re.I)[0].strip()
    happened = actual['actual'].strip()
    if (not 2 <= len(billed.split()) <= 8 or not 2 <= len(happened.split()) <= 10 or
            re.search(r"\b(?:не|потерял\w*|not|never|hurt|lost)\b", billed + ' ' + happened, re.I)):
        return None
    if ru:
        lines = (f'Я бы написал в программе «{billed}», а под звёздочкой — «{happened}». Вот где надо читать мелкий шрифт.',
                 f'«{billed.capitalize()}» — трейлер. А в кино почему-то показывают «{happened}».')
    else:
        lines = (f'I’d put “{billed}” on the brochure and “{happened}” in the small print. Now I know which bit to read.',
                 f'I’d give “{happened}” top billing. “{billed.capitalize()}” can still make a cameo in the trailer.')
    return _vary(memory, *lines, key='IELTS plan and payoff ' + str(ru))


def _shape(answer, history, context, ru, *, playful):
    text = _plain(answer.replace('’', "'"))
    spoken = _plain(context.text)
    last = history[-1] if history else ''
    def say(phrase):
        return _inside(_display(phrase, ru))
    # In the Russian past-tense construction "ждал, пока брат не пришёл",
    # the arrival ended the wait. Do not restate it as a negative action.
    if ru and (end := _UNTIL_RU.search(text)) and _COMPLETED_RU.match(end['did']):
        setup = text[:end.start()]
        if _bounded(setup) and end['who'].strip():
            event = (end['who'] + end['did']).strip()
            return f'{_cap(say(setup))}. А потом {say(event)}.', 'neutral'
    if last and (match := _CLEFT.match(text)):
        person, action = _display(match['person'], False), match['did'].strip(' .!')
        if context.resolved and (match2 := _CLEFT.match(spoken)):
            action = match2['did']
        return f'Ah, it was {person} who {action}. Thanks, that changes who the story is about.', 'encouraging'
    if last and (match := _REASSIGN.match(text)):
        return f'Тогда поправлюсь. {_cap(say(match["fact"]))}. Теперь понятно, кто за это отвечал.', 'encouraging'
    if playful and (use := _NEW_USE.search(text)):
        purpose = re.split(r'\b(?:after|before|when|после|когда)\b', use['ru'] or use['en'], 1, flags=re.I)[0].strip()
        if _bounded(text) and len(purpose.split()) <= 6:
            return ((f'{_cap(say(text))}. У вещи появилась вторая работа. Как возникла идея использовать её именно так?' if ru else
                     f'{_cap(say(text))}. What made it work so well as a {purpose}?'), 'playful')
    if match := _WHEN.match(spoken):
        before, after = match.groups()
        if _bounded(before) and _bounded(after) and (_CHANGE.search(before + ' ' + after) or _PROBLEM.search(before)):
            return ((f'Когда {say(before)}, {say(after)}. Что изменилось для тебя с этим новым вариантом?' if ru else
                     f'Once {say(before)}, {say(after)}. How has the switch worked out for you?'), 'neutral')
    if qualifier := _QUALIFIED.search(text):
        if last and (_bounded(text) or qualifier.start() == 0):
            clause = say(qualifier[0]); prior = _segments(last)
            if prior and _bounded(prior[-1][1]):
                anchor = say(prior[-1][1])
                return ((f'Значит, «{anchor}» — {clause}. А в остальных случаях как ты поступаешь?' if ru else
                         f'So “{anchor}” applies {clause}. What works for you the rest of the time?'), 'neutral')
    sentences = [s for s in re.split(r'[.!?;]+\s+', spoken) if _plain(s)]
    if len(sentences) > 1:
        setup, outcome = map(_plain, sentences[-2:])
        if _bounded(setup) and _bounded(outcome):
            a, b = say(setup), say(outcome)
            if _UNAFFECTED.search(setup):
                return ((f'{_cap(a)}. Изменилось другое — {b}.' if ru else
                         f'{_cap(a)}. The part that did change was that {b}.'), 'neutral')
            if _PROBLEM.search(setup) and re.search(r'\b(?:instead|anyway|вместо|вс[её] равно|пришлось|друг\w* мест\w*)\b', outcome, re.I):
                return ((f'{_cap(a)}. И вы нашли другой выход — {b}. Тебя устроила замена?' if ru else
                         f'{_cap(a)}, so you found a way around it — {b}. How did that option compare?'), 'neutral')
            if _REQUEST.search(outcome):
                return ((f'{_cap(a)}. А тут этим заинтересовался ещё кто-то — {b}. Как ты отнёсся к просьбе?' if ru else
                         f'{_cap(a)}. It caught someone else’s interest — {b}. How did you feel about the request?'), 'neutral')
    if sentences:
        trigger = _TRIGGER.split(sentences[-1], maxsplit=1)
        if len(trigger) == 2 and all(_bounded(part) for part in trigger):
            a, b = map(say, trigger)
            return ((f'Значит, когда {b}, {a}. Это срабатывает каждый раз?' if ru else
                     f'So {b}, and that sets it off — {a}. What reaction have you noticed?'), 'neutral')
    expected = re.split(r',?\s+(?:although|even though|хотя)\s+', spoken, maxsplit=1, flags=re.I)
    if len(expected) == 2 and all(_bounded(s) for s in expected) and _EXPECTATION.search(expected[1]):
        a, b = map(say, expected)
        return ((f'{_cap(b)}, а на деле {a}. Что в этом выборе тебя удивило?' if ru else
                 f'{_cap(b)}, and instead {a}. What surprised you about the actual choice?'), 'neutral')
    simultaneous = _DURING.split(sentences[-1], maxsplit=1) if sentences else []
    if len(simultaneous) == 2 and all(_bounded(part) for part in simultaneous):
        a, b = map(say, simultaneous)
        return ((f'{_cap(a)}, а ты в этот момент {_plain(b[3:])}. Что навело тебя именно на такую мысль?' if ru and b.startswith('ты ') else
                 f'{_cap(a)}, а в это время {b}.' if ru else
                 f'While {b}, {a}. How did each of you come to take that part?'), 'neutral')
    contrast = _CONCESSION.split(spoken, maxsplit=1)
    if len(contrast) == 2 and all(_bounded(part) for part in contrast):
        a, b = map(say, contrast)
        if _MEASUREMENT.search(a) and _ENDPOINT.search(b):
            return ((f'{_cap(a)} — и всё-таки {b}. По-твоему, это стоило затраченного времени?' if ru else
                     f'{_cap(a)}, and the payoff was that {b}. Was it worth the extra time for that alone?'), 'neutral')
    if len(sentences) > 1 and 'before ' in sentences[-1].lower() and _PROBLEM.search(sentences[-2]):
        first, after = map(say, sentences[-2:])
        if _bounded(first) and _bounded(after):
            return (f'{_cap(first)}. Good thing {after}. What might have happened if nobody had noticed?', 'neutral')
    if len(sentences) > 1 and (_TIME_FRAME.search(sentences[-1]) or _TIME_FRAME.search(sentences[-2])):
        first, after = map(say, sentences[-2:])
        if all(_bounded(s) for s in (first, after)):
            if _REPEATS.search(first) or _TASK.search(after):
                return ((f'{_cap(first)}. Вот как это выглядело на деле — {after}. Чем именно этот случай тебе запомнился?' if ru else
                         f'{_cap(first)}. So in practice, {after}. Which part of that particular job took the most care?'), 'neutral')
    if _COMPARISON.search(spoken) and re.search(r'\b(?:котор\w*|which|that|than)\b', text, re.I) and _bounded(spoken):
        return ((f'{_cap(say(spoken))}. Такое сравнение легко представить. Как отреагировали, когда впервые это заметили?' if ru else
                 f'{_cap(say(spoken))}. That comparison gives me a sense of the scale. What was your reaction the first time?'), 'neutral')
    if last and _ENDPOINT.search(spoken) and _bounded(spoken) and not _PLAN.search(spoken):
        return ((f'{_cap(say(spoken))}. Что тебя больше удивило — сам результат или то, как вы к нему пришли?' if ru else
                 f'{_cap(say(spoken))}. Which surprised you more, the result or the way it came about?'), 'neutral')
    return None


def single_event(context, language):
    if len(context.events) == 1:
        return _event_followup(context.events[0], language == 'ru')
    return None


def respond(answer, history, language, memory, *, playful, include_single=False, context=None):
    """Compose only from the current turn and evidence in the active story."""
    ru = language == 'ru'
    context = context or story_context.resolve(answer, history, language)
    if playful and not _CLEFT.match(answer) and not _REASSIGN.match(answer):
        # A self-contained reaction hands the floor back to the learner.
        # Use original wording for contrasts; only the gallery needs resolved roles.
        aside = (story_props.ticket_reply(answer, language, memory)
                 or story_mixup.aside(answer, language, memory)
                 or story_scale.aside(answer, language, memory)
                 or story_props.odd_location(answer, history, language, memory)
                 or story_props.garden_menu(answer, language)
                 or story_props.second_job(answer, history, language, memory)
                 or story_props.gallery(context.events, context.previous, language, memory, _display)
                 or story_props.requests(answer, language, memory)
                 or _unexpected_itinerary(answer, ru, memory))
        if aside:
            return aside, 'playful'
    if shape := _shape(answer, history, context, ru, playful=playful):
        return shape
    if link := _link(context.text, history, context):
        reaction = _reaction(link, memory, ru, playful)
        if reaction:
            return reaction
    if context.ambiguous and not context.resolved and len(answer.split()) <= 12:
        options = [_display(item, ru) for item in context.ambiguous]
        choices = (', '.join(options[:-1]) + (' или ' if ru else ' or ') + options[-1])
        return ((f'Чтобы не перепутать, что имеется в виду — {choices}?' if ru else
                 f'Which one do you mean here — {choices}?'), 'encouraging')
    if context.resolved and context.events:
        event = context.events[-1]
        if personal := _event_followup(event, ru):
            return personal
        if _bounded(context.text) and context.text != answer:
            return _cap(_display(context.text, ru)) + '.', 'neutral'
    if include_single:
        return single_event(context, language)
    return None
