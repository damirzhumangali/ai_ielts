"""Project a comic next step from the selected pair of events.

The numerical path computes the actual break-even point. The other paths
combine an evidenced goal with a shared missing resource or an incompatible
physical effect. The result is an infinitive for the local language model.
"""
from dataclasses import dataclass
from math import ceil
import re

import humor_contradiction as contradiction
import wit_scale_projection


@dataclass(frozen=True)
class Consequence:
    anchor: str
    concept: str
    domain: str


_NUMBERS = {}
for sequence, start, stride in (
    ('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen', 1, 1),
    ('один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать', 1, 1),
    ('twenty thirty forty fifty sixty seventy eighty ninety', 20, 10),
    ('двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто', 20, 10),
    ('сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот', 100, 100),
):
    _NUMBERS.update({word: start + i * stride for i, word in enumerate(sequence.split())})
_NUMBERS.update({'a': 1, 'an': 1, 'одну': 1, 'одна': 1, 'две': 2, 'полтора': 1.5, 'полторы': 1.5,
                 'half': .5, 'hundred': 100})
_NUMWORD = '(?:' + '|'.join(_NUMBERS) + ')'
_NUMBER = r'(?:\d{1,5}(?:[.,]\d+)?|' + _NUMWORD + r'(?:(?:-| (?:and )?)' + _NUMWORD + r'){0,4})'
_MEASURE = re.compile(r'(?<![\w.,-])(?:(' + _NUMBER + r')\s+)?(seconds?|minutes?|hours?|dollars?|рубл\w*|'
                      r'доллар\w*|секунд\w*|минут\w*|час(?:а|ов)?)(?!\w)', re.I)
_APPROX = re.compile(r'\b(?:about|around|roughly|nearly|almost|approximately|up to|over|under|at (?:most|least)|'
                     r'a few|less than|more than|or so|примерно|около|почти|порядка|максимум|минимум|'
                     r'где-то|чуть|меньше|больше|от силы|не более|не менее|до)\b|\d+\s*[-–]\s*\d+', re.I)
_SAVING = re.compile(r'\b(?:sav(?:e|es|ing|ed)|shav(?:e|es|ing|ed)(?: off)?|'
                     r'сэконом\w*|эконом\w*|выигр\w*)\b', re.I)
_SPENDING = re.compile(r"\b(?:took|cost(?:s|ing)?|spen[dt]|paid|work(?:ed|ing)|wasted?|waited|"
                       r"уш(?:ло|ли)|занял\w*|потрат\w*|пров[её]л\w*|стоил\w*|отдал\w*|заплат\w*|убил\w*)\b", re.I)
_NEG_END = re.compile(r"\b(?:not|never|didn['’]t|wouldn['’]t|no longer|не|без|ни)\s+(?:\w+\s+){0,1}$", re.I)
_CONDITIONAL = re.compile(r"\b(?:what if|suppose|hypothetically|если бы|представим|допустим)\b", re.I)


def _amount(text, verb):
    match = verb.search(text)
    if not match or _NEG_END.search(text[:match.start()]):
        return None
    tail = re.split(r'[.,;!?](?=\s|$)|\b(?:but|though|но|зато|хотя)\b', text[match.end():], 1, flags=re.I)[0]
    item = _MEASURE.search(tail)
    if not item or _APPROX.search(tail) or _NEG_END.search(tail[:item.start()]) or len(tail[:item.start()].split()) > 5:
        return None
    count, unit = item.groups()
    unit = unit.lower()
    if count is None:
        if unit not in {'час', 'доллар', 'минуту', 'секунду', 'рубль'}:
            return None
        count = 1
    else:
        count = count.lower()
        if count[0].isdigit():
            count = float(count.replace(',', '.'))
        elif count in {'half an', 'half a'}:
            count = .5
        else:
            total = 0
            for word in re.split(r'[- ]+', count):
                if word == 'hundred':
                    total = max(1, total) * 100
                elif word != 'and':
                    total += _NUMBERS[word]
            count = total
    if unit.startswith(('hour', 'час')):
        family, scale = 'time', 3600
    elif unit.startswith(('minute', 'минут')):
        family, scale = 'time', 60
    elif unit.startswith(('sec', 'секунд')):
        family, scale = 'time', 1
    else:
        family, scale = ('rouble' if unit.startswith('руб') else 'dollar'), 1
    # Two explicit measures in one leg can describe a range, a composite
    # amount, or different costs. A single exact break-even point is unclear.
    if _MEASURE.search(tail[item.end():]):
        return None
    return family, count * scale, item[0]


def _duration_in(text):
    match = _MEASURE.search(text)
    if not match or _APPROX.search(text) or _NEG_END.search(text[:match.start()]):
        return None
    # Reuse the amount reader's unit conversions and composite-amount checks.
    return _amount('took ' + text[match.start():], _SPENDING)


def _break_even(setup, payoff, ru):
    for plan, result in ((setup, payoff), (payoff, setup)):
        saving, cost = _amount(plan, _SAVING), _amount(result, _SPENDING)
        if not saving or not cost or saving[0] != cost[0] or not 0 < saving[1] < cost[1]:
            continue
        rounds = ceil(cost[1] / saving[1])
        if not 2 <= rounds <= 10000:
            continue
        quantity = saving[2].lower()
        if len(quantity.split()) > (3 if ru else 4):
            # Long spelled-out amounts can still be used as a compact topic.
            unit = quantity.split()[-1]
            scale = 3600 if unit.startswith(('hour', 'час')) else 60 if unit.startswith(('minute', 'минут')) else 1
            quantity = f'{saving[1] / scale:g} {unit}'
        anchor = 'экономия в ' + quantity if ru else 'saving ' + quantity
        if ru:
            times = 'раза' if rounds % 10 in (2, 3, 4) and rounds % 100 not in (12, 13, 14) else 'раз'
            concept = f'повторить фокус {rounds} {times} ради ничьей'
        else:
            concept = f'repeat it {rounds} times to break even'
        return Consequence(anchor, concept, 'break_even')
    return None


# Each goal provides an anchor for the language model. Physical effects imply
# equipment; the goal and the effect must contradict one another.
_GOALS = (
    ('noise', r'quiet (?:mode|hours|time)|silent (?:mode|alarm)|silence|peace and quiet|'
     r'lie.in|sleep in|sleep longer|get some (?:rest|sleep)|тишин\w*|бесшум\w* режим\w*|выспаться|поспать',
     'your peace and quiet', 'сеанс тишины'),
    ('wait', r'(?:avoid|skip|bypass|beat) (?:the |a )?(?:wait\w*|queue\w*|line)|express (?:lane|line)|'
     r'без очеред\w*|(?:избеж\w*|обойти|минуя) очеред\w*|быстр\w* касс\w*',
     'the express lane', 'экспресс-очередь'),
    ('clutter', r'declutter\w*|free up (?:some |a little )?(?:space|room)|make (?:some )?room|'
     r'расхлам\w*|освобод\w* место|сэконом\w* место', 'the extra space', 'свободное место'),
    ('rain', r'stay dry|keep (?:myself|us|me|everyone) dry|avoid getting (?:wet|soaked)|'
     r'не промокнуть|остаться сух\w*', 'the dry option', 'сухой маршрут'),
)
_EFFECTS = (
    ('noise', r'blar\w*|deafening|sirens?|woke (?:us|me|everyone|the)|'
     r'разбуд\w*|сирен\w*|загрем\w*|грох\w*', 'ear defenders', 'противошумные наушники'),
    ('wait', r'(?:waited|queued|stood in line) (?:\w+ ){0,2}(?:hours?|minutes?)|another queue|'
     r'втор\w* очеред\w*|стоял\w* (?:\w+ ){0,2}(?:час\w*|минут\w*)', 'a folding chair', 'складной стул'),
    ('clutter', r'nowhere (?:left )?to (?:put|sit|stand)|ran out of (?:space|room)|'
     r'некуда (?:поставить|сесть|встать)|не (?:куда )?помещ\w*', 'a second flat', 'запасную квартиру'),
    ('rain', r'drenched|soaked|soaking|промок\w*|вымок\w*|насквозь', 'a snorkel', 'дыхательную трубку'),
)
_GOALS = [(kind, re.compile(r'\b(?:' + pattern + r')\b', re.I), en, ru) for kind, pattern, en, ru in _GOALS]
_EFFECTS = {kind: (re.compile(r'\b(?:' + pattern + r')\b', re.I), en, ru) for kind, pattern, en, ru in _EFFECTS}


# A concrete choice the speaker made often carries more of the joke than the
# name of its goal. Keep short, complete phrases only. In Russian retain a
# quoted name or a known case-invariant inanimate object.
_EN_CHOICE = re.compile(r"\b(?:bought|installed|downloaded|tried|ordered|hired|booked|enabled|used|took|chose) "
                        r"((?:an?|the|my|our) [a-z’-]+(?: [a-z’-]+){0,3})(?=\s+(?:in order to|so|to|for|that|which|because)\b|[,;.!?]|$)", re.I)
_RU_PROP = re.compile(r"\b(?:будильник|таймер|зонт|зонтик|генератор|прибор|маршрут|органайзер|шкаф|ящик|сервис|пропуск|абонемент)\b", re.I)
_NAME = re.compile(r'[«“"]([^»”"\n,.!?]{2,45})[»”"]')


def _source_anchor(setup, ru, fallback):
    name = _NAME.search(setup)
    if name and len(name[1].split()) <= 4:
        return name[1]
    if ru:
        item = _RU_PROP.search(setup)
        return item[0].lower() if item else fallback
    chosen = _EN_CHOICE.search(setup)
    if chosen and 2 <= len(chosen[1].split()) <= 5 and not re.search(r'\b(?:and|but|with)\b', chosen[1], re.I):
        return re.sub(r'^(?:my|our) ', 'your ', chosen[1].strip(), flags=re.I)
    return fallback


# Phrases denote capabilities and observable effects, never whole dialogue
# turns. Each operation requires evidence from both sides of the account.
def _pattern(words):
    return re.compile(r"\b(?:" + words + r")\b", re.I)


_OFFER = _pattern(r"book\w*|reserv\w*|advertis\w*|promis\w*|brochure|offer\w*|came with|supposed to|chose|ordered|"
                  r"заброниров\w*|обещ\w*|реклам\w*|буклет\w*|заказ\w*|снял\w*|снимал\w*|предлаг\w*|выбра\w*")
_FEATURE_EN = re.compile(r"\b((?:a|an|the) (?:[a-z-]+ ){0,2}view|(?:free|unlimited|fast|reliable) "
                         r"(?:wi-fi|wifi|internet|reception|signal|access)|(?:a |the )?view of (?:the )?[a-z-]+)\b", re.I)
_FEATURE_RU = re.compile(r"\b(вид(?:ом)? на [а-яё-]+(?: [а-яё-]+)?|(?:бесплатн|безлимитн|скоростн)\w* "
                         r"(?:интернет\w*|связь|доступ\w*))\b", re.I)
# Physical workaround -> equipment which takes it one step further.
_ACCESS = (
    ('balance', _pattern(r"tiptoe\w*|balanc(?:ing|ed)|stood on (?:the |a |my )?(?:edge|rim|chair|table|toilet)|"
                         r"climb(?:ed|ing) (?:onto|on top)|цыпоч\w*|балансир\w*|забрал\w* на|встав\w* на (?:край|бортик|стул)"),
     'a gymnast', 'гимнаста'),
    ('optics', _pattern(r"mirror|reflect\w*|binoculars|magnif\w*|squint\w*|зеркал\w*|отражен\w*|бинокл\w*|прищур\w*"),
     'a periscope', 'перископ'),
    ('reach', _pattern(r"dangl\w*|lean(?:ed|ing) out|hang(?:ing)? (?:out|over)|held .{1,22} over .{1,12} head|"
                       r"свеси\w*|высун\w*|вытяну\w* руку|над головой"),
     'a fishing rod', 'удочку'),
)
_TRACKER = _pattern(r"(?:step|fitness|activity|sleep) (?:counter|tracker|watch|app)|pedometer|smartwatch|watch|"
                     r"шагомер\w*|трекер\w*|браслет\w*|приложени\w*|сч[её]тчик\w*|часы")
_REGISTER = _pattern(r"count\w*|logg\w*|record\w*|credit\w*|clock\w*|claim\w*|award\w*|congratulat\w*|show\w*|"
                      r"(?:на|по|за)?счита\w*|запис\w*|зарегистрир\w*|поздрав\w*|показ\w*|зач[её]л\w*")
_DISTANCE = _pattern(r"walk\w*|steps?|strides?|miles?|kilomet\w*|marathon|stair\w*|шаг\w*|километр\w*|этаж\w*|марафон\w*")
_STILL = _pattern(r"without (?:standing|moving|leaving)|never (?:left|stood|got up)|sat|sitting|seated|"
                  r"(?:про)?сидел\w*|сидя|не встава\w*|не сход\w*|с места|не двига\w*")
_HANDS = _pattern(r"conduct\w*|drumm\w*|knit\w*|knead\w*|chopp\w*|stirr\w*|fold\w*|writ\w*|typ(?:ed|ing)|"
                  r"clapp\w*|hammer\w*|waving|по клавиш\w*|печат\w*|дириж\w*|вяза\w*|мешал\w*|рубил\w*|"
                  r"хлопа\w*|барабан\w*|размахива\w*|махал\w*|шил\w*")
_MOTION = _pattern(r"rode|riding|driv\w*|drove|рам\w* по кочкам|трясл\w*|ехал\w*|ездил\w*")
_VEHICLE = _pattern(r"bus|tram|train|cab|taxi|car|автобус\w*|трамва\w*|машин\w*|такси")
_QUIET = _pattern(r"quiet\w*|silen\w*|hush\w*|s[hs]{2,}|soundproof\w*|noiseless|тише|потише|тихо|тишин\w*|бесшум\w*|беззвуч\w*")
_INTRUDE = _pattern(r"yell\w*|shout\w*|shriek\w*|scream\w*|screech\w*|blar\w*|bellow\w*|booming|"
                   r"выкрик\w*|крича\w*|заорал\w*|скандир\w*|вопи\w*|оглуш\w*|громоглас\w*")
_EN_TAUGHT = re.compile(r"\b(?:taught|trained|asked|told) ((?:(?:my|our|his|her|a|the|their) )?[a-z-]+(?: [a-z-]+){0,2}?) "
                        r"(?:to|how to)\b", re.I)
_RU_TAUGHT = re.compile(r'\b(?:научил\w*|приучил\w*|попросил\w*|учил\w*) (?:мо\w+ |сво\w+ )?([а-яё-]+)'
                        r'\s+(?:говорить|просить|напоминать|соблюдать|следить|произносить|повторять|требовать|звать)', re.I)
_SUBJECT_EN = re.compile(r"^(?:and |but |now )?((?:the|my|our) (?:[a-z-]+ ){0,2}[a-z-]+) "
                         r"(?:yell\w*|shout\w*|scream\w*|screech\w*|bellow\w*|blar\w*)", re.I)
_FIND_NOISE = _pattern(r"loud\w*|nois\w*|complain\w*|quieter|keep it down|could hear|woke|disturb\w*|"
                       r"шум\w*|слыш\w*|стуч\w*|громк\w*|потише|разбуд\w*|меша\w*")
_HUMAN_NOISE = (
    (_pattern(r"keyboard|keys|typing|typ(?:ed|ist)|keystroke\w*|клавиш\w*|клавиатур\w*|печат\w*"), 'your fingers', 'пальцы'),
    (_pattern(r"footstep\w*|boots?|shoe\w*|stamp\w*|каблук\w*|ботин\w*|топа\w*"), 'your shoes', 'ботинки'),
    (_pattern(r"breath\w*|snor\w*|дыша\w*|дыхани\w*|храп\w*"), 'your nose', 'нос'),
)
_SILENT_PRODUCT = re.compile(r'\b(?:бесшумн|беззвучн)(?:ая|ую|ый|ое|ые) ((?:[а-яё-]+ )?[а-яё-]+?)(?=[,.!?;»]|$)', re.I)
_EN_PRODUCT = re.compile(r'\b((?:silent|quiet|noiseless|soundproof) [a-z-]+(?: (?:machine|system|keyboard|engine|headphones))?)\b', re.I)


_ACCESS_LINK = _pattern(r"only|just visible|needed|had to|when|by|through|via|seen?|saw|found|did find|spot(?:ted)?|"
                        r"лишь|только|пришлось|видн\w*|видел\w*|увиде\w*|разгляд\w*|если|через|с помощью")
_REAL_WALK = _pattern(r"(?:I|we) (?:walked|ran|climbed)|after (?:my|the|our) (?:run|walk|hike)|"
                      r"(?:я|мы) (?:шли|бежал\w*|прош[её]л\w*)|после (?:пробежки|похода|прогулки)")


def _indirect_access(setup, payoff, ru):
    feat = (_FEATURE_RU if ru else _FEATURE_EN).search(setup)
    if not feat or not _OFFER.search(setup) or not _ACCESS_LINK.search(payoff) or _NEG_END.search(setup[:feat.start()]):
        return None
    props = [row[3 if ru else 2] for row in _ACCESS
             if (m := row[1].search(payoff)) and not _NEG_END.search(payoff[:m.start()])]
    if not props:
        return None
    topic = re.sub('^видом ', 'вид ', feat[1].lower())
    # Advertisements often promise a view and the listener found an indirect
    # way to get it. Combine two different affordances if both were needed.
    if ru and props[0] == 'гимнаста':
        action = 'взять с собой ' + ' и '.join(props[:2])
    else:
        action = ('захватить ' if ru else 'bring ') + (' и ' if ru else ' and ').join(props[:2])
    return Consequence(topic, action, 'fineprint')


def _phantom_exercise(setup, payoff, ru):
    for record, actual in ((setup, payoff), (payoff, setup)):
        device, measurement, activity = _TRACKER.search(record), _REGISTER.search(record), _DISTANCE.search(record)
        if not device or not measurement or not activity or _NEG_END.search(record[:measurement.start()]):
            continue
        if _REAL_WALK.search(actual):
            continue
        if _HANDS.search(actual) and _STILL.search(actual):
            part = 'запястью' if ru else 'your wrist'
        elif _MOTION.search(actual) and _VEHICLE.search(actual):
            part = 'колёсам' if ru else 'the wheels'
        else:
            continue
        anchor = device[0].lower()
        if ru:
            if anchor != 'часы':
                anchor = re.sub(r'(шагомер|трекер|браслет|сч[её]тчик)(?:а|у|ом|е)$', r'\1', anchor)
            concept = 'выдать ' + part + ' беговые кроссовки'
        else:
            anchor = 'your ' + anchor
            concept = 'buy running shoes for ' + part
        return Consequence(anchor, concept, 'registration')
    return None


def _quiet_collision(setup, payoff, ru):
    if not _QUIET.search(setup):
        return None
    intrusive = _INTRUDE.search(payoff)
    if intrusive and not _NEG_END.search(payoff[:intrusive.start()]):
        taught = (_RU_TAUGHT if ru else _EN_TAUGHT).search(setup)
        if not ru:
            actor = re.sub(r'^(my|our) ', 'your ', taught[1].lower()) if taught else ''
            subject = _SUBJECT_EN.search(payoff)
            actor = re.sub(r'^(my|our) ', 'your ', subject[1].lower()) if subject else actor
        elif taught:
            actor = taught[1].lower()
            actor = {'жако': 'жако', 'собаку': 'собака', 'колонку': 'колонка', 'попугая': 'попугай',
                     'ворону': 'ворона', 'ребёнка': 'ребёнок', 'воробья': 'воробей',
                     'сына': 'сын', 'кота': 'кот', 'дочь': 'дочь'}.get(actor, '')
        else:
            actor = ''
        if actor:
            return Consequence(actor, 'выписать себе штраф за шум' if ru else 'issue the noise inspector a ticket',
                               'enforcer')
    product = (_SILENT_PRODUCT if ru else _EN_PRODUCT).search(setup)
    complaint = _FIND_NOISE.search(payoff)
    if product and complaint and not _NEG_END.search(payoff[:complaint.start()]):
        for sound, en_part, ru_part in _HUMAN_NOISE:
            source = sound.search(payoff)
            if not source or _NEG_END.search(payoff[:source.start()]):
                continue
            if ru:
                raw = product[1].lower()
                anchor = re.sub(r'ую\b', 'ая', raw)
                anchor = re.sub(r'у$', 'а', anchor)
                concept = 'перевести ' + ru_part + ' в беззвучный режим'
            else:
                anchor = 'the ' + product[1].lower()
                concept = 'put ' + en_part + ' on silent mode'
            return Consequence(anchor, concept, 'counterexample')
    return None


def infer(setup, payoff, language):
    if language not in ('ru', 'en') or not setup or not payoff or _CONDITIONAL.search(setup + ' ' + payoff):
        return None
    ru = language == 'ru'
    for operation in (_break_even, _indirect_access, _phantom_exercise, _quiet_collision):
        idea = operation(setup, payoff, ru)
        if idea:
            return idea
    scale = wit_scale_projection.project(setup, payoff, language, Consequence, _duration_in)
    if scale:
        return scale
    shared = contradiction.infer(setup, payoff, ru)
    if shared and shared[0] == 'loop':
        resource = shared[1]['prerequisite'].strip().lower()
        target = re.split(r'\b(?:using|with|from|via|через|из|при помощи|с помощью)\b',
                          shared[1]['goal'], 1, flags=re.I)[0]
        if len(resource.split()) <= 4 and contradiction._roots(resource) & contradiction._roots(target):
            if ru:
                # Keep the source's case after нужен/нужна/нужно.
                idea = 'одолжить подсказку у себя из будущего'
            else:
                noun = re.sub(r'^(?:a|an|the|my|your|our|his|her|their) ', '', resource)
                idea = 'borrow tomorrow’s ' + noun + ' today'
            return Consequence(resource, idea, 'prerequisite_loop')
    for kind, goal, en_anchor, ru_anchor in _GOALS:
        aim = goal.search(setup)
        effect, en_prop, ru_prop = _EFFECTS[kind]
        impact = effect.search(payoff)
        if not aim or not impact or _NEG_END.search(payoff[:impact.start()]):
            continue
        if _NEG_END.search(setup[:aim.start()]) and not aim[0].lower().startswith('не '):
            continue
        # The imagined prop is a response to the observed cost, not a fact
        # attributed to the learner. The verb agrees with its object type.
        if kind == 'clutter':
            verb = 'снять' if ru else 'rent'
        else:
            verb = 'захватить' if ru else 'pack'
        anchor = ru_anchor if ru else en_anchor
        return Consequence(_source_anchor(setup, ru, anchor), verb + ' ' + (ru_prop if ru else en_prop), kind)
    return None
