"""Project the next unit of work from counted participants, durations or event order."""
from functools import lru_cache
import re

from lexical_reasoning import is_kind

_CREW_EN = re.compile(r"\b(?P<n>\d{1,2}|three|four|five|six|seven|eight|nine|ten|twelve|twenty|both|two)"
                      r" (?:trained |qualified |senior |professional |separate |different )?(?P<who>[a-z-]+)\b", re.I)
_CREW_RU = re.compile(r"\b(?P<n>\d{1,2}|двое|двух|двоих|три|трое|троих|тр[её]х|тр[её]м|четыре|четверо|четверых|"
                      r"пять|пятеро|шесть|семь|восемь|девять|десять)(?:\s+\w+(?:ых|их))? (?P<who>[а-яё-]+)\b", re.I)
_COUNT = {'двое': 2, 'двух': 2, 'двоих': 2, 'both': 2, 'two': 2}
for i, forms in enumerate(('three три трое троих трёх трех трём трем', 'four четыре четверо четверых',
                           'five пять пятеро', 'six шесть', 'seven семь', 'eight восемь', 'nine девять', 'ten десять'), 3):
    _COUNT.update(dict.fromkeys(forms.split(), i))
_COUNT.update({'twelve': 12, 'twenty': 20})
_PERSON_RU = re.compile(r"^(?:люд|человек|ребят|мужчин|женщин|мастер|ювелир|сотрудник|друз|сосед|помощник|взросл|студент|"
                        r"специалист|рабоч|инженер|уч[её]н|эксперт|член|товарищ)|(?:тель|ист|ниц|ник|щик|чик|ант|ент|олог|ир|"
                        r"ёр|арь|ар|ер)(?:а|ов|ев|ей|ам|ям|ами|ями|ки|ок|ы|и)?$", re.I)
_COMMON_PEOPLE = {'friends','people','persons','men','women','staff','adults','kids','children','specialists','experts',
                  'officials','housemates','colleagues','teammates','classmates','neighbours','neighbors','roommates'}
_CREW_SIGNAL = re.compile(r"\b(?:needed|took|had to|managed|figured out|together|between us|ended up|only|one|single|"
                          r"пришл\w*|понадоб\w*|ушло|созва\w*|звал\w*|позва\w*|собра\w*|вместе|всего|одн\w*|единств\w*)\b", re.I)
_TEAM_LINK = re.compile(r"\b(?:we|they|them|all of us|between us|together|the whole team|it took|"
                        r"мы|они|всем|вместе|сообща|пришл\w*|понадоб\w*|удалось|справил\w*|сумели)\b", re.I)
_EN_VERBS = {'open':'open', 'opened':'open', 'unlock':'unlock','unlocked':'unlock','fold':'fold','folded':'fold',
             'unscrew':'unscrew','unscrewed':'unscrew','switch':'switch','switched':'switch','change':'change',
             'changed':'change','light':'light','lit':'light','plug':'plug','plugged':'plug','close':'close',
             'closed':'close','peel':'peel','peeled':'peel','hang':'hang','hung':'hang','turn':'turn','turned':'turn',
             'find':'find','found':'find','stick':'stick','stuck':'stick','connect':'connect','connected':'connect',
             'fix':'fix','fixed':'fix','move':'move','moved':'move','fasten':'fasten','fastened':'fasten',
             'replace':'replace','replaced':'replace','press':'press','pressed':'press','print':'print','printed':'print',
             'tie':'tie','tied':'tie','choose':'choose','chose':'choose','attach':'attach','attached':'attach'}
_EN_TASK = re.compile(r"\b(" + '|'.join(_EN_VERBS) + r") (?:up |on |off |in )?((?:one|a single|a|an|the|my|our|his|her) "
                      r"[a-z-]+(?: [a-z-]+){0,3})", re.I)
_RU_TASK = re.compile(r"\b(открыть|закрыть|заменить|поменять|нажать|подключить|повесить|вкрутить|открутить|закрутить|"
                      r"заклеить|приклеить|застегнуть|прикрепить|переставить|передвинуть|найти|выбрать|снять|поднять|"
                      r"завязать|раскрыть|включить|выключить|зажечь|распечатать|запустить) "
                      r"((?:(?:од(?:ин|н[уо])|эту|этот|это|мой|мою|свой|нашу) )?(?:[а-яё-]+(?:ую|юю|ый|ий|ое) )?[а-яё-]+)", re.I)
_STOP_NP = re.compile(r"\b(?:when|before|and|but|then|that|because|with|for|in|at|on|off|up|of|inside|after|from|it|"
                      r"back|by|just|this|was|were|had|together|today|yesterday|already|without|using|which)\b", re.I)
_RISK = re.compile(r"\b(?:heavy|piano|furniture|safe\b|car\b|building|engine|house\b|boat|patient|emergency|surgery|"
                   r"rescu\w*|crane|авар\w*|пациент\w*|тяж[её]л\w*|дом|автомобил\w*|роня\w*|больни\w*|пианино|рояль)\b", re.I)


@lru_cache(maxsize=256)
def _person(word):
    return word in _COMMON_PEOPLE or is_kind(word, 'person')


def _crowd(setup, payoff, ru, idea):
    both = setup + '. ' + payoff
    if _RISK.search(both) or not _CREW_SIGNAL.search(both):
        return None
    for match in (_CREW_RU if ru else _CREW_EN).finditer(both):
        n, who = (s.lower() for s in match.groups())
        if not (_PERSON_RU.search(who) if ru else _person(who)):
            continue
        count = int(n) if n.isdigit() else _COUNT[n]
        if not 3 <= count <= 50:
            continue
        job = (_RU_TASK if ru else _EN_TASK).search(both)
        if not job:
            continue
        if (job.start() < len(setup)) != (match.start() < len(setup)):
            task_clause = setup if job.start() < len(setup) else payoff
            if not _TEAM_LINK.search(task_clause):
                continue
        verb, noun = (s.lower() for s in job.groups())
        if not ru:
            noun = _STOP_NP.split(noun, 1)[0].strip()
            if not 2 <= len(noun.split()) <= 4:
                continue
            # A printed flyer and a concert hall are both artefacts. Avoid
            # projecting a silly staff requirement for a genuinely large job.
            verb = _EN_VERBS[verb]
            if noun.split()[-1].endswith('s') and noun.split()[0] not in {'a','one'}:
                continue
        task = verb + ' ' + noun
        if len(task.split()) > 5:
            continue
        projection = f'позвать уже {2 * count} человек' if ru else f'book {2 * count} {who}'
        return idea(task, projection, 'crew')
    return None


_PREPARATION = re.compile(r"\b(?:wait\w*|queue\w*|rehears\w*|practi[cs]\w*|prepar\w*|setting up|setup|"
                          r"practice|practise|train\w*|draft\w*|plann\w*|commut\w*|drove|travell?\w*|"
                          r"настрой\w*|настра\w*|репет\w*|готов\w*|подгот\w*|собира\w*|ждал\w*|жил в очереди|"
                          r"простоя\w*|ехал\w*|дорог\w*|планир\w*)\b", re.I)
_FINISHED = re.compile(r"\b(?:last(?:ed|s)?|was over|finished in|was done|only took|entire|just|all over|"
                       r"дли[вл]\w*|законч\w*|кончил\w*|всего|занял\w*|продолжал\w*|управил\w*|только)\b", re.I)
_PAST_NOTICE = re.compile(r"\b(?:by the time|when .{1,28} already|after .{1,45}(?:ended|over|finished|left|closed)|"
                          r"already (?:finished|over|gone|passed|ended|closed|packed|home)|too late|next morning|day after|only then|"
                          r"к тому (?:времени|моменту)|когда .{0,23}уже|уже (?:прош\w*|уш\w*|кончил\w*|закончи\w*|закры\w*)|"
                          r"после (?:окончания|закрытия)|только на следующий день|только потом|слишком поздно)\b", re.I)
_NOTICE = (
    (r'forecast|прогноз\w*', 'the forecast', 'прогноз', 'file'),
    (r'invitations?|приглашени\w*', 'the invitation', 'приглашение', 'date'),
    (r'directions|route guide|map updates?|маршрут\w*|навигатор\w*', 'your directions', 'подсказка навигатора', 'map'),
    (r'alarms?|wake.up call|будильник\w*', 'the alarm', 'будильник', 'date'),
    (r'warnings?|alerts?|notifications?|remind\w*|предупреж\w*|уведомл\w*|напом\w*', 'the alert', 'уведомление', 'file'),
)
_NOTICE = [(re.compile(r'\b(?:'+p+r')\b', re.I),en,ru,op) for p,en,ru,op in _NOTICE]


_CHOSEN = re.compile(r"\b(?:bought|built|made|designed|assembled|ordered|got|installed|unpacked) "
                     r"(?:an?|the|some|my|our) (?:brand.new |new |small |spare |newly built )?([a-z-]+(?: [a-z-]+){0,2}?) "
                     r"(?:for|in order to|so|to)\b", re.I)
_CHOSEN_RU = re.compile(r'\b(?:купил\w*|заказал\w*|сделал\w*|собрал\w*|зав[её]л\w*) '
                        r'(?:нов\w+ |запасн\w+ |больш\w+ )?([а-яё-]+)[, ]+(?:для|чтобы|под)', re.I)
_CONTENT = re.compile(r"\b(?:for|store|organize|organise|keep|hold|carry|fit|display|pack|protect|stow|house) "
                      r"(?:(?:all|my|our|the|some|these|those|spare|loose|extra|new|old) ){0,3}([a-z-]+)\b", re.I)
_CONTENT_RU = re.compile(r"\b(?:для (?:хранения )?|под |хранить |сложить |положить |держать |убрать )"
                         r"(?:(?:все|весь|запасные|лишние|эти|моих|своих) )?([а-яё-]+)\b", re.I)
_NO_ROOM = re.compile(r"\b(?:did(?:n't| not) fit|would(?:n't| not) fit|could(?:n't| not) fit|too (?:big|large|small|wide|tall|short|long)|"
                      r"no room|no space|too (?:narrow|tight)|wouldn't close|couldn't shut|had to leave .{0,24} outside|"
                      r"не вле[зщ]\w*|не поме[сщ]\w*|не закры\w*|не хватило места|слишком (?:больш|мал|узк|широк)\w*|некуда)\b", re.I)
_CONTAINERS = {'box','shelf','drawer','holder','cabinet','folder','bag','box','organizer','organiser','case','basket',
               'rack','sack','jar','tin','cupboard','pocket','bin','tub','crate','desk','shelving'}
_CONTAINERS_RU = re.compile(r"^(?:шкаф|полк|ящик|контейнер|короб|корзи|папк|сумк|пакет|чех|органайзер|кофр|стеллаж|"
                            r"пенал|стакан|карман|мешок|банку|подставк|лоток)")


def _reverse_container(setup, payoff, ru, idea):
    if not _NO_ROOM.search(payoff):
        return None
    chosen = (_CHOSEN_RU if ru else _CHOSEN).search(setup)
    if not chosen:
        return None
    content = (_CONTENT_RU if ru else _CONTENT).search(setup, chosen.end(1))
    if not content:
        return None
    container = chosen[1].lower().split()[-1]
    item = content[1].lower()
    if item == container or item[:4] not in payoff.lower() and not re.search(
        r"\b(?:they|them|none|those|они|ни (?:один|одна)|ничего|все|эти)\b", payoff, re.I
    ):
        return None
    if ru:
        if not _CONTAINERS_RU.search(container) or len(item) < 4:
            return None
        # Reverse the nesting only when the stored object can itself hold
        # something. Otherwise a reversal is merely wordplay with no image.
        if not _CONTAINERS_RU.search(item):
            return None
        behind = re.sub(r'(?:ов|ев|ам|ами|у|ы|и)$', '', item)
        if re.match(r'^(?:короб|пап|сум|пол|бан)(?:к|ок)', item):
            behind = re.sub(r'(?:ок|к(?:а|у|и|ам|ами|ах)?)$', 'ку', item)
        elif item.endswith(('ак','ок')):
            behind = item
        if not behind or behind == container:
            return None
        action = 'сложить ' + container + ' в ' + behind
        return idea('хранить ' + item if not setup[content.start():].lower().startswith('для ') else 'освободить место',
                    action, 'nesting')
    if container not in _CONTAINERS and not is_kind(container, 'container'):
        return None
    if item.endswith(('ches', 'shes', 'xes', 'sses')):
        single = item[:-2]
    elif item.endswith('ies'):
        single = item[:-3] + 'y'
    else:
        single = item[:-1] if item.endswith('s') and not item.endswith('ss') else item
    if single not in _CONTAINERS and not is_kind(single, 'container'):
        return None
    article = 'an' if single[0] in 'aeiou' else 'a'
    return idea('the ' + container, f'pack the {container} in {article} {single}', 'nesting')


_EVENTS = [(re.compile(r'\b(?:' + pattern + ')\\b', re.I), en, ru) for pattern, en, ru in (
    (r'show|concert|solo|song|performance|set|спектакл\w*|концерт\w*|номер\w*|песн\w*', 'encores', 'номер'),
    (r'meal|dinner|lunch|breakfast|ужин\w*|обед\w*|завтрак\w*', 'meals', 'обед'),
    (r'ride|journey|trip|поездк\w*|заезд\w*', 'trips', 'поездку'),
    (r'visit|appointment|meeting|встреч\w*|при[её]м\w*|визит\w*', 'visits', 'встречу'),
    (r'race|lap|run|забег\w*|круг\w*', 'laps', 'забег'),
)]


def project(setup, payoff, language, idea, measure):
    ru = language == 'ru'
    if match := _crowd(setup, payoff, ru, idea):
        return match
    for effort, result in ((setup, payoff), (payoff, setup)):
        if not _PREPARATION.search(effort) or not _FINISHED.search(result):
            continue
        investment, show = measure(effort), measure(result)
        if not investment or not show or investment[0] != 'time' or show[0] != 'time' or show[1] <= 0:
            continue
        repeats = int(investment[1] / show[1])
        if not 4 <= repeats < 10000:
            continue
        anchor = show[2].lower()
        event = next(((en, ru_name) for pattern, en, ru_name in _EVENTS if pattern.search(result)), None)
        if ru:
            if anchor in {'минуту','секунду'}:
                anchor = 'одна ' + anchor[:-1] + 'а'
            elif anchor.startswith(('одну ','1 ')):
                anchor = re.sub(r'^(одну|1) (минут|секунд)у$', r'одна \2а', anchor)
            action = f'повторить {event[1] if event else "это"} ещё {repeats - 1} раз'
        else:
            action = f'squeeze in {repeats - 1} more {event[0]}' if event else f'do it {repeats - 1} more times'
        return idea(anchor, action, 'outlast')
    if flipped := _reverse_container(setup, payoff, ru, idea):
        return flipped
    if not _PAST_NOTICE.search(setup + ' ' + payoff):
        return None
    for pattern, en, noun, op in _NOTICE:
        if (pattern.search(setup) and _PAST_NOTICE.search(payoff)) or (pattern.search(payoff) and _PAST_NOTICE.search(setup)):
            action = ({'map': 'показывать обратный путь во вчера', 'date': 'перевести календарь на вчера',
                       'file': 'сдавать выпуски в исторический архив'} if ru else
                      {'map': 'plot a route back to yesterday', 'date': 'turn the calendar back to yesterday',
                       'file': 'send each update to the history museum'})[op]
            return idea(noun if ru else en, action, 'hindsight')
    return None
