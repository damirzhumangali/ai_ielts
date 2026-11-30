"""Small situational jokes for an explicitly disproportionate effort or carried object."""
import re

from coach_situation_joke import _DENIAL, _HYPOTHETICAL, _SERIOUS
from conversation import _vary
from world_reasoning import SMALL, TENS


_CARRY_EN = re.compile(
    r"(?:(?:yesterday|last week|on the way home)[, ]+)?I (?:carried|lugged|dragged|hauled) "
    r"(?P<item>(?:an?|the|my|our|this) (?:[\w-]+ ){0,2}(?:suitcase|bag|backpack|package|parcel|box|"
    r"cello|guitar|ladder|painting|canvas|plant|poster|bouquet|teddy bear|umbrella|mirror))"
    r"(?:,? (?:which|that) was)? (?:almost |nearly |just )?(?:as (?:tall|big) as (?:me|I am|I was)|"
    r"taller than (?:me|I am|I was)|my (?:own )?height)", re.I)
_CARRY_RU = re.compile(
    r"(?:(?:вчера|по дороге домой|однажды)[, ]+)?я (?:тащил[аи]?|н[её]с|несла|волок(?:ла)?|притащил[аи]?) "
    r"(?P<item>(?:[\w-]+ ){0,2}(?:чемодан|сумку|рюкзак|коробку|посылку|виолончель|гитару|"
    r"лестницу|картину|холст|плакат|букет|зонт|зеркало))[, ]+"
    r"(?:почти |прямо )?(?:с меня ростом|ростом с меня|выше меня|в мой рост|моего роста)", re.I)

# A real count with a modest lower bound avoids treating two people hanging a picture as a crowd.
_COUNT_EN = r"(?:[3-9]|[1-9]\d{1,2}|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|forty|fifty|sixty)"
_COUNT_RU = r"(?:[3-9]|[1-9]\d{1,2}|три|трое|четыре|четверо|пять|пятеро|шесть|семь|восемь|девять|десять|двенадцать|двадцать|тридцать|сорок|пятьдесят)"
_EFFORT_EN = re.compile(
    r"(?:it took (?:me |us )?|(?:I|we) (?:spent|needed) )"
    rf"(?P<amount>{_COUNT_EN} (?P<unit>hours|days|people|friends|neighbou?rs|tries|attempts)) "
    r"(?:just |only )?(?:to )?(?P<job>(?:hang(?:ing)?|hang up|put(?:ting)? up|sew(?:ing)?(?: on)?|"
    r"fix(?:ing)?|attach(?:ing)?|chang(?:e|ing)|tighten(?:ing)?|light(?:ing)?|print(?:ing)?|stick(?:ing)? up) "
    r"(?:one |a single |one single )(?:[\w-]+ ){0,2}(?:button|frame|picture|hook|screw|label|poster|"
    r"sign|candle|page|shelf|bulb|lightbulb))", re.I)
_EFFORT_RU = re.compile(
    r"(?:(?:мне|нам) (?:понадобил(?:ось|ись)|потребовал(?:ось|ись))|(?:я|мы) (?:потратил[аи]?|позвал[аи]?|собрал[аи]?)|ушло) "
    rf"(?P<amount>{_COUNT_RU} (?P<unit>час(?:а|ов)|дня|дней|человек(?:а)?|людей|друзей|друга|сосед(?:а|ей)|попыт(?:ки|ок)))"
    r"\s*,?\s+(?:(?:только|всего лишь|лишь) )?чтобы (?P<job>(?:повесить|пришить|закрутить|вкрутить|"
    r"зажечь|распечатать|заменить|прикрепить|наклеить|прикрутить) (?:одну(?:-единственную)? |один(?:-единственный)? )"
    r"(?:[\w-]+ ){0,2}(?:пуговицу|рамку|картину|крючок|винт|шуруп|наклейку|плакат|табличку|свечку|свечу|"
    r"страницу|полку|лампочку))", re.I)
_PEOPLE = re.compile(r"people|friends|neighbou?rs|человек(?:а)?|людей|друзей|друга|сосед(?:а|ей)", re.I)
_TRY = re.compile(r"tries|attempts|попыт(?:ки|ок)", re.I)
_HAZARD = re.compile(r"\b(?:firefighters?|ambulance|emergency|medical|injur\w*|rescued?|скорая|скорую|пожар\w*|спаса\w*|спасти|экстренн\w*)\b", re.I)

_NUMBERS = {**SMALL, **TENS, **dict(zip(
    'ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать'.split(), range(20))),
    **dict(zip('двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто'.split(), range(20, 100, 10))),
    'a': 1, 'an': 1, 'одна': 1, 'одну': 1, 'две': 2}
_NUM_WORD = '|'.join(_NUMBERS)
_NUM = rf'(?:\d{{1,4}}|(?:{_NUM_WORD})(?:[ -](?:{_NUM_WORD}))?)'
_DURATION = re.compile(rf'(?<![\w.\d/-])(?P<n>{_NUM})\s+(?P<unit>seconds?|minutes?|hours?|секунд(?:ы|у|а)?|минут(?:ы|у|а)?|час(?:а|ов)?)\b', re.I)
_ELIDED = re.compile(rf'\b(?:за|занял[аио]?|took(?: me| us)?|(?:done|finished|there|home) in)\s+(?:(?:всего|only|just) )?(?P<n>{_NUM})[.!]?$', re.I)
_SEPARATION = re.compile(r'[.,;!]\s*|\s+(?:whereas|while|but|но|зато|а)\s+|\s+(?:and|и)\s+(?=I |we |the |я |мы |сам\w* )', re.I)
_UNCERTAIN_TIME = re.compile(r'\b(?:ago|early|earlier|late|later|within|instead of|up to|at least|at most|expected|estimated?|allotted|planned|'
                             r'will|shall|should|tomorrow|forecast|supposed|due|left before|'
                             r'назад|ранее|позже|раньше|вместо|до начала|не меньше|не больше|ожидалось|завтра|'
                             r'долж(?:ен|на|ны)|займ[её]т|буду|будем|отвел[аи]?|планир\w*)\b|[’\x27]ll\b', re.I)
_HISTORICAL = re.compile(r'\b(?:I|we|my|our|the|я|мы|мой|моя|наш\w*)\b|\b\w+(?:ed|ing|л[аи]?)\b', re.I)
_WAITING = re.compile(r'\b(?:wait(?:ed|ing)?|queued?|queuing|line|ждал[аи]?|ожидан\w*|очеред\w*)\b', re.I)
_WALKING = re.compile(r'\b(?:walk(?:ed|ing)?|on foot|пешком|пешк\w*)\b', re.I)
_TRANSIT = re.compile(r'\b(?:bus|train|tram|metro|ferry|автобус\w*|поезд\w*|метро|трамва\w*|электричк\w*)\b', re.I)


def _amount(token):
    words = re.split(r'[- ]', token.lower())
    if len(words) == 1:
        return int(token) if token.isdigit() else _NUMBERS[words[0]]
    tens, ones = map(_NUMBERS.get, words)
    return tens + ones if tens >= 20 and tens % 10 == 0 and 0 < ones < 10 else 0


def _stage(text, duration):
    label = re.sub(r'\b(?:for|in|за|всего|only|just)\s*$', '', text[:duration.start()], flags=re.I)
    label = (label + ' ' + text[duration.end():]).strip(' .,!;—-')
    label = re.sub(r'^(?:(?:а |но |и |so |but |and |then )?(?:I|we|мы|я)\s+)?(?:spent|потратил[аи]?)?\s*', '', label, flags=re.I)
    label = re.sub(r'\s+(?:took(?: me| us)?|lasted|занял[оаи]?|длил\w*)$', '', label, flags=re.I)
    label = re.split(r'\s+(?:чтобы|in order to)\b', label, maxsplit=1, flags=re.I)[0].strip(' ,')
    return ' '.join(label.split())


def _duration_contrast(text, ru, memory):
    if _UNCERTAIN_TIME.search(text):
        return None
    parts = [s for s in _SEPARATION.split(text) if s.strip()]
    stages = []
    for clause in parts:
        matches = list(_DURATION.finditer(clause))
        if len(matches) > 1:
            return None
        match = matches[0] if matches else _ELIDED.search(clause) if len(stages) == 1 else None
        if not match:
            continue
        unit = match['unit'].lower() if matches else stages[-1][0]
        scale = 60 if unit.startswith(('hour', 'час')) else 1 if unit.startswith(('minute', 'минут')) else 1/60
        length = _amount(match['n']) * scale
        # An omitted unit is licensed only by a completed duration in a second clause.
        label = _stage(clause, match)
        if not label or len(label.split()) > 13 or not length:
            return None
        stages.append((unit, length, match[0].strip() if matches else match['n'], label))
    if len(stages) != 2 or not _HISTORICAL.search(text):
        return None
    slow, fast = sorted(stages, key=lambda stage: -stage[1])
    if slow[1] < 4 * fast[1] or slow[3].lower() == fast[3].lower():
        return None
    if _WAITING.search(slow[3]) and _WALKING.search(text) and _TRANSIT.search(text):
        # Walking must describe the quick leg, not the waiting activity.
        fast_context = next((s for s in parts if fast[3] in s), fast[3])
        if not _WALKING.search(fast_context) and not re.search(r'\b(?:пешком|walked|on foot)\b[^.!?]{0,45}' + re.escape(fast[3]), text, re.I):
            return None
        if ru:
            options = (f'Ожидание — {slow[2]}, пешком — {fast[2]}. На табло у остановки впору рисовать пару кроссовок.',
                       f'За такое расписание кроссовкам надо платить как водителю. Только ждать — {slow[2]}, а пешком — {fast[2]}.')
        else:
            options = (f'{slow[2].capitalize()} waiting, {fast[2]} on foot. I’d put a pair of trainers on the departure board.',
                       f'Waiting took {slow[2]} and walking took {fast[2]}. Your shoes should start charging a fare.')
        return _vary(memory, *options, key='IELTS wait versus walk ' + str(ru))
    # A stark ratio alone says little about two unrelated activities. Look for
    # an explicit contrast or setup (rehearsal, queue, preparation) in the account.
    if not re.search(r'\b(?:whereas|but|while|only|just|prep\w*|rehears\w*|queued?|setup|setting up|'
                     r'зато|но|тогда как|всего|лишь|подготов\w*|репет\w*|очеред\w*)\b', text, re.I):
        return None
    a, b = slow[3], fast[3]
    if ru:
        options = (f'«{a}» — {slow[2]}. «{b}» — {fast[2]}. Судя по хронометражу, второй части досталась сценка после титров.',
                   f'Для «{a}» понадобилось {slow[2]}. Я бы заварил чай, но за эти {fast[2]} точно пропустил бы «{b}».')
    else:
        options = (f'“{a}” got {slow[2]} of screen time. “{b}” got {fast[2]}. Blink and you’d miss the second feature.',
                   f'{slow[2].capitalize()} for “{a}”, {fast[2]} for “{b}”. If I got up to make tea I’d miss that entire second act.')
    return _vary(memory, *options, key='IELTS contrasted durations ' + str(ru))


_RETRIES = re.compile(rf'\b(?P<n>{_NUM}) (?P<tries>tries|attempts|takes|попыт(?:ок|ки)|дубл(?:ей|я))\b', re.I)
_FINALLY = re.compile(r'\b(?:before|until|finally|at last|eventually|наконец(?:-то)?|в итоге|в конце концов)\s+([^;.!?]{3,78})[.!]?$', re.I)


def _retries(text, ru):
    tries = _RETRIES.search(text)
    if not tries or _amount(tries['n']) < 4:
        return None
    ending = _FINALLY.search(text, tries.end())
    if not ending or _UNCERTAIN_TIME.search(text) or not _HISTORICAL.search(text):
        return None
    finish = ending[1].strip()
    if len(finish.split()) < 2 or re.search(r'\b(?:gave up|failed|quit|сломал\w*|сдал\w*|бросил\w*)\b', finish, re.I):
        return None
    return (f'Вот бы посмотреть неудачные дубли! На финал «{finish}» ушло {tries[0]} — там наверняка материала на отдельный фильм.'
            if ru else f'Keep the outtakes! With {tries[0]} before “{finish}”, the blooper reel could outlast the final cut.')

_UNIT = re.compile(
    r"\b(?:(?P<volume>(?:milli)?lit(?:re|er)s?|(?:милли)?литр(?:а|ы|ов)?|мл)|"
    r"(?P<weight>(?:kilo)?gram(?:me)?s?|(?:кило)?грамм(?:а|ы|ов)?))\s+(?:of\s+)?"
    r"(?P<abstract>spring|summer|sunshine|autumn|winter|patience|happiness|joy|inspiration|"
    r"весны|лета|солнца|осени|зимы|терпения|счастья|радости|вдохновения)"
    r"(?=$|[.,!?;]|\s+(?:я|мы|ты|на|от|это|там|у|получ\w*|был\w*|in|from|for|and|we|I|it|there|was|were)\b)", re.I)
_MEASURE_TOOLS = {
    'volume': re.compile(r'\b(?:кувшин\w*|мерн\w+ стакан\w*|мензурк\w*|измер\w*|отмер\w*|'
                         r'measur(?:e[ds]?|ing)|jug|beaker)\b', re.I),
    'weight': re.compile(r'\b(?:весы|весах|взвес\w*|взвеш\w*|scales?|weigh(?:ed|s|ing)?)\b', re.I),
}
_FLOWERS = re.compile(r'\b(?:букет\w*|цветы|цветов|тюльпан\w*|bouquet|flowers|tulips)\b', re.I)


def _measurement(text, ru, memory):
    match = _UNIT.search(text)
    if not match:
        return None
    dimension = 'volume' if match['volume'] else 'weight'
    if not _MEASURE_TOOLS[dimension].search(text):
        return None
    idea = match['abstract'].lower()
    if ru != bool(re.search('[а-яё]', idea)):
        return None
    if dimension == 'volume':
        if ru:
            order = 'Если букеты теперь отпускают на розлив' if _FLOWERS.search(text) else 'Раз это теперь отпускают на розлив'
            options = (f'{order}, мне, пожалуйста, ещё пол-литра {idea}.',
                       f'Мне двойную порцию {idea}, пожалуйста. Можно налить чуть выше риски.')
        else:
            order = 'I’ll take my next bouquet on tap' if _FLOWERS.search(text) else 'I’d go back for a refill'
            options = (f'{order}. Another pint of {idea}, please.',
                       f'Pour me a double measure of {idea}. A little over the line won’t hurt.')
    elif ru:
        options = (f'Мне двести граммов {idea}, пожалуйста. Если чуть больше выйдет, оставляйте.',
                   f'Я бы взял килограмм {idea} про запас. Завернёте с собой?')
    else:
        options = (f'I’ll take a kilo of {idea} to go. If the scales go over, leave the extra in.',
                   f'I’d better buy {idea} in bulk before the price per gram goes up.')
    return _vary(memory, *options, key='IELTS figurative units ' + dimension)


# A verb must put the cargo on the vehicle. Two objects merely appearing in
# the same story don't show that a suitcase rode in a stroller.
_CARGO = {
    'suitcase': ('чемодан', r'чемодан\w*|suitcases?'), 'backpack': ('рюкзак', r'рюкзак\w*|backpacks?'),
    'box': ('коробка', r'коробк\w*|boxes|box'), 'bag': ('сумка', r'сумк\w*|bags?'),
}
_CARRIER_RU = re.compile(r'\b(?:в[её]з|везла|везли|пов[её]з|повезла|повезли|тащил[аи]?|катил[аи]?|погрузил[аи]?)\s+'
                         r'(?:(?:наш[ау]?|сво[йю]|эт[уо]т?|мой|мою) )?(?P<load>его|е[её]|чемодан|рюкзак|коробку|сумку)'
                         r'\s+(?:на|в)\s+(?P<vehicle>(?:детск\w* |садов\w* |стар\w* )?(?:санках|санки|коляске|коляску|'
                         r'скейтборд(?:е)?|тачке|тачку))\b', re.I)
_CARRIER_EN = re.compile(r"\b(?:hauled|wheeled|pulled|pushed|carried|loaded|put|towed)\s+"
                         r"(?:(?:my|our|the|a|your) )?(?P<load>it|suitcase|bag|box|backpack) "
                         r"(?:in|into|on|onto) (?:a |an |the |my |our )?(?:kid’s |kid's |child's |little |toy )?"
                         r"(?P<vehicle>sled(?:ge)?|toboggan|stroller|pram|skateboard|wheelbarrow)\b", re.I)
_TRANSPORT = (
    (r'санки|санках|sled(?:ge)?|toboggan', 'санкам', 'snowflakes', 'снежинками'),
    (r'коляск[еу]|stroller|pram', 'коляске', 'pacifiers', 'пустышками'),
    (r'скейтборд[е]?|skateboard', 'скейтборду', 'kickflips', 'трюками'),
    (r'тачк[еу]|wheelbarrow', 'тачке', 'carrots', 'морковками'),
)


def _ride(text, ru, memory):
    carrier = (_CARRIER_RU if ru else _CARRIER_EN).search(text)
    if not carrier:
        return None
    loads = {en: name for en, (name, pattern) in _CARGO.items() if re.fullmatch(pattern, carrier['load'], re.I)}
    if not loads:
        # Resolve “it” only across an explicit failure of the cargo's wheel or
        # handle. A nearby carrier could otherwise be carrying somebody else.
        before = text[:carrier.start()]
        broken = re.search(r'\b(?:слом\w*|отвал\w*|оторва\w*|broke|broken|snapped|fell off|came off|lost)\b', before, re.I)
        wheel = re.search(r'\b(?:кол[её]с\w*|ручк\w*|wheel|handle)\b', before, re.I)
        if not (broken and wheel):
            return None
        if re.search(r'\b(?:реб[её]н\w*|малыш\w*|сына?|дочк\w*|п[её]с|кот[ау]?|собак\w*|child|toddler|kid|son|daughter|dog|cat)\b', before, re.I):
            return None
        loads = {en: name for en, (name, pattern) in _CARGO.items() if re.search(r'\b(?:' + pattern + r')\b', before, re.I)}
    if len(loads) != 1:
        return None
    en, name = next(iter(loads.items()))
    car = carrier['vehicle'].lower()
    for pattern, target, currency, payment in _TRANSPORT:
        if not re.search(r'\b(?:' + pattern + r')$', car):
            continue
        if ru:
            options = (f'Интересно, как {name} расплачивается за такое такси. Надеюсь, {target} можно заплатить {payment}.',
                       f'Надеюсь, {name} оставит {target} хорошие чаевые. Можно даже {payment}.')
        else:
            options = (f'I hope the {en} tipped the {car} driver. I hear that taxi takes payment in {currency}.',
                       f'The {en} gets a {car} taxi. I’d love to see the look on the driver’s face when it pays in {currency}.')
        return _vary(memory, *options, key='IELTS improvised transport ' + en + car)
    return None


def aside(answer, language, memory):
    """Return a punchline only if one affirmative sentence supplies both anchors."""
    if _SERIOUS.search(answer) or _HAZARD.search(answer) or _DENIAL.search(answer) or _HYPOTHETICAL.search(answer):
        return None
    # Don't attribute quoted boasts, comparisons or questions to the learner.
    if any(symbol in answer for symbol in '?«»“”"'):
        return None
    ru = language == 'ru'
    surprise = (_measurement(answer, ru, memory) or _ride(answer, ru, memory) or
                _duration_contrast(answer, ru, memory) or _retries(answer, ru))
    if surprise:
        return surprise
    carried = _CARRY_RU if ru else _CARRY_EN
    effort = _EFFORT_RU if ru else _EFFORT_EN
    for sentence in re.split(r'[.!]+\s*', answer.strip()):
        if match := carried.fullmatch(sentence):
            item = match['item']
            if ru:
                options = (f'Когда несёшь {item} такого роста, уже непонятно, кто из вас чей багаж.',
                           f'При таком росте {item} впору записать в попутчики. На обратном пути пусть тебя несёт.')
            else:
                item = re.sub(r'^(?:my|our)\b', 'your', item, flags=re.I)
                options = (f'At that height I’d put a luggage tag on you too, in case someone mixes you up with {item}.',
                           f'I’d buy {item} its own ticket. At that height it could pass for your travelling companion.')
            return _vary(memory, *options, key='IELTS luggage height ' + language)
        match = effort.fullmatch(sentence)
        if not match:
            continue
        amount, unit, job = match.group('amount', 'unit', 'job')
        if _PEOPLE.fullmatch(unit):
            options = ((f'На «{job}» собралось {amount}. Для титров понадобится больше места, чем для описания работы.',
                        f'Когда на «{job}» собирается {amount}, хочется хоть одного назначить режиссёром.') if ru else
                       (f'A crew of {amount} for one job — “{job}”. The credits will be longer than the job description.',
                        f'With {amount} on “{job}”, I’d stay till the end to see everybody’s name in the credits.'))
        elif _TRY.fullmatch(unit):
            options = ((f'Задача называлась «{job}», а понадобилось {amount}. Почти сериал про упрямство.',
                        f'После такого название «{job}» хочется поменять на «{amount} спустя».') if ru else
                       (f'“{job.capitalize()}” sounds like a short film. With {amount}, it’s a whole series.',
                        f'I’d call the film “{job.capitalize()}”. The {amount} should cover a sequel too.'))
        else:
            options = ((f'Когда на «{job}» уходит {amount}, в конце уже хочется торжественно перерезать ленточку.',
                        f'На «{job}» в календаре пришлось бы выделить {amount}. Вот тебе и мелкий шрифт в списке дел.') if ru else
                       (f'After {amount} on “{job}”, I’d want a ribbon-cutting ceremony.',
                        f'I’d give “{job}” its own calendar event. It clearly needs all {amount}.'))
        return _vary(memory, *options, key='IELTS small job ' + language)
    return None
