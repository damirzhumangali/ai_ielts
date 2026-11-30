"""Infer an unexpected participant's next privilege from two stated events."""
from dataclasses import dataclass
import re

from lexical_reasoning import _lexicon


@dataclass(frozen=True)
class Right:
    anchor: str
    concept: str
    domain: str
    confidence: float = .97
    duty: str = ''


# The same accidental participant acquires different privileges at a hotel,
# on stage or on a bus. Entries are words for the setting, the qualifying act,
# and a privilege the story has *not* already granted.
_SCENES = (
    (r'bus|coach|train|tram|ferry|flight|driver|автобус\w*|вагон\w*|трамва\w*|поезд\w*|паром\w*',
     r'own ticket|own seat|pay.{0,10}fare|bought.{0,25}ticket|passenger|сво\w+ билет|отдельн\w+ (?:билет|место)|ехал\w*|пассажир\w*',
     'choose the window seat', 'выбирать место у окна', 'check its own luggage', 'самостоятельно сдавать багаж'),
    (r'hotel|hostel|guesthouse|гостиниц\w*|отел\w*|хостел\w*',
     r'check(?:ed)? in|registered|its own (?:key|room)|постоял\w*|зарегистрир\w*|отдельн\w+ номер',
     'ask for late checkout', 'просить поздний выезд', 'hand the key in at reception', 'сдавать ключ на стойке регистрации'),
    (r'camera|portrait|photo\w*|сним\w*|портрет\w*|кадр\w*|фот\w*',
     r'stole the show|beat me to it|took (?:my|our) (?:place|spot)|in my place|in .{0,14} frame|close-ups?|cropped me out|'
     r'заня\w* мо[еёю]\w* мест\w*|вместо меня|крупн\w+ план\w*|попал\w* в кадр',
     'charge a modelling fee', 'запрашивать модельный гонорар', 'sign a modelling contract', 'подписывать модельный контракт'),
    (r'concert|staged?|recital|school play|театр\w*|сцен\w*|спектакл\w*|концерт\w*',
     r'took (?:my|the) (?:place|part)|applaud\w*|standing ovation|round of applause|аплод\w*|сорвал\w* овац\w*',
     'demand a private dressing room', 'требовать отдельную гримёрку', 'stay for the curtain call', 'выходить на поклон'),
    (r'competition|contest|tournament|race|championship|соревнован\w*|турнир\w*|забег\w*|конкурс\w*',
     r'finish line|award\w*|crossed first|winner|prize went|финиш\w*|победил\w*|награди\w*',
     'give an acceptance speech', 'произносить победную речь', 'attend the press conference', 'давать пресс-конференцию'),
    (r'school|lesson|exam|lecture|classroom|урок\w*|экзамен\w*|класс\w*|лекци\w*',
     r'marked .{0,18}present|on the register|enrol\w*|got a grade|отметил\w*|зачисли\w*|получил\w* оценк\w*',
     'collect a diploma', 'получать диплом', 'hand in homework', 'сдавать домашнюю работу'),
    (r'office|shift|interview|factory|workplace|на работе|офис\w*|завод\w*|смен\w*|собеседован\w*',
     r'on the payroll|hired|clocked in|employee|name badge|принял\w* на работ\w*|сотрудник\w*|пропуск\w*',
     'negotiate a pension', 'обсуждать размер пенсии', 'file a timesheet', 'заполнять табель'),
)
_SCENES = [(re.compile(r'\b(?:' + s + r')\b', re.I), re.compile(r'\b(?:' + act + r')\b', re.I),
            {'en': (en, duty_en), 'ru': (ru, duty_ru)})
           for s, act, en, ru, duty_en, duty_ru in _SCENES]
_NOUN = re.compile(r'\b(?:кот(?:а|у|ом|е|ы)?|кошк\w*|п[её]с|собак\w*|'
                   r'мишк\w*|медве(?:дь|дя|жон\w*)|рюкзак\w*|манекен\w*|чемодан\w*|кукл\w*|робот\w*|'
                   r'попуга\w*|пингвин\w*|хомяк\w*|коз[ауые]|сумк\w*|барабан\w*|гитар\w*|табурет\w*)\b', re.I)
_NOM = {'собак': 'собака', 'кошк': 'кошка', 'мишк': 'мишка', 'медве': 'медведь', 'кукл': 'кукла',
        'сумк': 'сумка', 'попуга': 'попугай', 'пёс': 'пёс', 'пес': 'пёс', 'коз': 'коза', 'гитар': 'гитара'}
_NONPARTICIPANTS = set('bus camera driver ticket window minute place seat chair lens train tram stage classroom '
                       'room photo portrait view hotel award medal office school bathroom timer podium'.split())
_CALL = re.compile(r"\b(?:sign|badge|placard|label|called out|name tag|табличк\w*|бейдж\w*|вывеск\w*|позвал\w*)\b", re.I)
_LABEL = re.compile(r'[«“"]([^"»”\r\n]{2,32})[»”"]')
_APPLICANTS = re.compile(r'\b(?:несколько|трое|четверо|пятеро|сразу двое|по очереди|очередь|толпа|several|three|four|five|'
                         r'a (?:crowd|queue|line)|half the|everyone)\b', re.I)
_RESPONDED = re.compile(r'\b(?:отозва\w*|оберну\w*|остановил\w*|выстроил\w*|подош\w*|поднял\w* (?:рук|голов)\w*|'
                       r'answer\w*|respond\w*|turned (?:round|around)|lined up|stopped|came over|raised|put up)\b', re.I)
_FAMILY = re.compile(r'^(?:папа|мама|брат|сестра|дедушка|бабушка|сын|дочь|dad|mum|mom|brother|sister|grandpa|grandma)$', re.I)
_KIN_ROLE = dict(zip('папа мама брат сестра дедушка бабушка сын дочь'.split(),
                     'папы мамы брата сестры дедушки бабушки сына дочери'.split()))
_OFFICIAL = re.compile(r'\b(?:volunteer\w*|on duty|matching shirts|uniform\w*|a badge|волонт[её]р\w*|добровол\w*|'
                       r'в форм[еуы]|футболк\w*|бейдж\w*|дежур\w*)\b', re.I)
_ASK = re.compile(r'\b(?:asked|wanted us to|wondered if|попроси\w*|спроси\w*|предложи\w*)\b', re.I)
_EXTRA = re.compile(r'\b(?:too|as well|also|тоже|заодно|ещ[её] и)\b', re.I)
_SERVICES = (
    (r'clean\w*|tidy\w*|убира\w*|убор\w*|чисти\w*|мыл\w*', r'wipe|polish\w*|clean\w*|протер\w*|протир\w*|помы\w*',
     'get a dedicated cleanup crew', 'получить личную бригаду уборщиков'),
    (r'repair\w*|mend\w*|fix\w*|ремонтир\w*|чини\w*', r'fix\w*|mend\w*|repair\w*|почини\w*|отремонтир\w*',
     'come with a service warranty', 'получить гарантию на ремонт'),
    (r'plant\w*|gardening|landscap\w*|сажал\w*|озелен\w*', r'prune\w*|trim\w*|water\w*|plant\w*|подстрич\w*|полить|посадить',
     'get a personal landscape gardener', 'получить личного садовника'),
    (r'wrapp\w*|pack\w*|упаковыва\w*|заворачи\w*', r'wrap\w*|pack\w*|заверну\w*|упакова\w*',
     'qualify for complimentary gift wrapping', 'получить ещё и подарочный бант'),
)
_SERVICES = [(re.compile(r'\b(?:' + a + r')\b', re.I), re.compile(r'\b(?:' + b + r')\b', re.I), en, ru)
             for a, b, en, ru in _SERVICES]


def _participant(span, language):
    if language == 'ru':
        found = list(_NOUN.finditer(span))
        if len(found) == 1:
            word = found[0][0].lower()
            return next((nom for stem, nom in _NOM.items() if word.startswith(stem)),
                        re.sub(r'(?:ами|ом|ах|ам|а|у|е|ы)$', '', word))
        return ''
    graph = _lexicon()
    # Try the longest attested noun phrase first ("stuffed animal", "guinea
    # pig"). The following word can be a verb, which must not enter the slot.
    terms = {}
    for m in re.finditer(r'\b(?:the|an?|my|our|his|her)\s+', span, re.I):
        phrase = re.match(r'([a-z][a-z-]*(?: [a-z][a-z-]*){0,2})', span[m.end():], re.I)
        if not phrase:
            continue
        words = phrase[1].lower().split()
        for n in range(len(words), 0, -1):
            term = ' '.join(words[:n])
            senses = graph.entries(term)
            if not senses:
                continue
            kind = graph.nodes[senses[0][0]][1]
            # Some animal names also denote their fur. Movement selects the
            # living sense, even when the material is the dictionary's first.
            movement = re.match(r'\s+(?:wander\w*|ran|walk\w*|sat|slept|perched|jump\w*)\b',
                                span[m.end()+len(term):], re.I)
            animal = movement and any(graph.nodes[i][1] == 5 for i, _ in senses)
            if (kind in {5, 6, 13, 20} or animal) and term not in _NONPARTICIPANTS:
                # A pier someone stood on, or a box something came from, is
                # normally a location. Prefer the carried or substituted item.
                prefix = span[:m.start()].casefold().rstrip()
                salience = 0 if re.search(r'\b(?:to|in|on|at|from|beside|along|under|near|behind)$', prefix) else 1
                terms[term] = max(terms.get(term, 0), salience)
            break
    primary = [term for term, salience in terms.items() if salience]
    return 'the ' + primary[0] if len(primary) == 1 else ''


# A new role implies something the character could do with a *second*
# participant in the story. Keep source objects in the direct-object form
# selected by the verb, also usable after the Russian infinitive.
_ROLE_ACTIONS = {
    'critic': (r'tasted?|licked|sampled|ate|надкус\w*|слизал\w*|откус\w*|попробовал\w*|съел\w*',
               'give %s a Michelin star', 'номинировать %s на звезду Мишлен'),
    'courier': (r'delivered|dragged|carried|distributed|stole|доставил\w*|ун[её]с\w*|прин[её]с\w*|утащил\w*|разн[её]с\w*',
                'insure %s against late delivery', 'страховать %s от задержки доставки'),
    'tenant': (r'claimed|commandeered|occupied|занял\w*|облюбовал\w*|захватил\w*',
               'put %s on the lease', 'вписать %s в договор аренды'),
    'publicist': (r'advertised|promoted|praised|recommended|хвалил\w*|рекламировал\w*|рекомендовал\w*',
                  'charge %s a publicity fee', 'включать %s в рекламный бюджет'),
}
_ROLE_ACTIONS = {k: (re.compile(r'\b(?:' + pattern + r')\s+', re.I), en, ru)
                 for k, (pattern, en, ru) in _ROLE_ACTIONS.items()}
_OBJ_END = re.compile(r'[,;:.!?]|\s+(?:out of|off|from|through|to|at|before|with|every|all|again|for|on|away|'
                      r'and|but|so|in|under|across|из|со?|от|за|для|через|до|пока|у|в|на|под|и|а|чтобы)\b', re.I)


def role_consequence(idea, payoff, language):
    projection = _ROLE_ACTIONS.get(idea.domain)
    if not projection:
        return None
    match = projection[0].search(payoff)
    if not match:
        return None
    noun = _OBJ_END.split(payoff[match.end():], maxsplit=1)[0].strip(" ,.'!?").lower()
    if not 1 <= len(noun.split()) <= 3 or not re.fullmatch(r"[\w'-]+(?: [\w'-]+){0,2}", noun):
        return None
    if noun in {'it', 'those', 'them', 'two', 'everything', 'each one', 'его', 'их', 'всё', 'ее', 'её', 'это'}:
        return None
    if language == 'en':
        graph = _lexicon()
        head = graph.entries(noun.split()[-1])
        if not head or (idea.domain == 'critic' and not any(graph.nodes[i][1] == 13 for i, _ in head[:4])):
            return None
        noun = re.sub(r'^(?:my|our) ', 'your ', noun)
    action = (projection[2] if language == 'ru' else projection[1]) % noun
    return Right(idea.anchor, action, 'privilege') if len(action.split()) <= 7 else None


def infer(setup, payoff, language):
    if re.search(r"\b(?:if I were|I might|hadn't|didn't|never|если бы|никогда не)\b|^if we\b", payoff, re.I):
        return None
    label = _LABEL.search(setup)
    if (_CALL.search(setup) and label and len(label[1].split()) <= 3 and
            _APPLICANTS.search(payoff) and _RESPONDED.search(payoff)):
        ru = language == 'ru'
        family = bool(_FAMILY.fullmatch(label[1]))
        anchor = 'кастинг по одному имени' if ru else 'an open audition'
        if family:
            if ru and label[1].casefold() in _KIN_ROLE:
                anchor = 'кастинг на роль ' + _KIN_ROLE[label[1].casefold()]
            elif not ru:
                anchor = 'auditions for a ' + label[1].lower()
            audition = 'просить у кандидатов семейный альбом' if ru else 'audition applicants with their family albums'
        else:
            audition = 'устраивать второй тур собеседований' if ru else 'schedule a second round of auditions'
        return Right(anchor, audition, 'open_invitation')
    request = _ASK.search(payoff)
    if request and _OFFICIAL.search(setup) and _EXTRA.search(payoff):
        for duty, extra, en, ru in _SERVICES:
            if duty.search(setup) and extra.search(payoff[request.start():]):
                anchor = _participant(payoff[:request.start()], language) or _participant(payoff[request.end():], language)
                if anchor and anchor.casefold().removeprefix('the ') not in setup.casefold():
                    return Right(anchor, ru if language == 'ru' else en, 'privilege')
    for scene, qualifies, options in _SCENES:
        if not scene.search(setup + ' ' + payoff):
            continue
        act = qualifies.search(payoff)
        if not act:
            continue
        # A named human is the ordinary recipient of these rights. Only infer
        # a joke about a prop/animal when its role in the payoff is evidenced.
        anchor = _participant(payoff[:act.start()], language)
        if (not anchor and re.search(r'\b(?:him|her|it|its|his own|его|ему|её|свой)\b', payoff, re.I)
                and not re.search(r'\b(?:for|with) (?:my|his|her|our) (?:son|daughter|wife|husband|friend|father|mother)\b', setup, re.I)):
            anchor = _participant(setup, language)
        if not anchor and language == 'ru' and act[0].lower().startswith('ехал'):
            anchor = _participant(payoff[act.end():], language)
        if anchor and not scene.search(anchor):
            privilege, duty = options[language]
            return Right(anchor, privilege, 'privilege', duty=duty)
    return None
