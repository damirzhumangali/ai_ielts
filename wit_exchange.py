"""Count the same load on two legs of a trip and infer an unsolicited gain."""
from dataclasses import dataclass, replace
import re

from tutor_search import _stem
from world_reasoning import SMALL, TENS


@dataclass(frozen=True)
class Exchange:
    domain: str
    anchor: str
    concept: str
    sent: int
    received: int
    item: str
    filled: bool
    confidence: float = 1.0
    host: str = ''


@dataclass(frozen=True)
class Load:
    count: int
    count_word: str
    state: str
    adjective: str
    noun: str
    bonus: str
    cargo: str = ''


_RU_ONES = 'ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать'.split()
_RU_TENS = 'двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто'.split()
_NUMBERS = dict(SMALL, **TENS)
_NUMBERS.update({word: i for i, word in enumerate(_RU_ONES)})
_NUMBERS.update({word: i*10 for i, word in enumerate(_RU_TENS, start=2)})
for n, forms in enumerate(('a an одну одна одно одной одним', 'две двумя', 'тремя', 'четырьмя',
                           'пятью', 'шестью', 'семью', 'восемью', 'девятью', 'десятью'), start=1):
    _NUMBERS.update(dict.fromkeys(forms.split(), n))
_TEN = '|'.join([*TENS, *_RU_TENS])
_UNIT = '|'.join([*list(SMALL)[1:10], *_RU_ONES[1:10], 'одна', 'одно', 'две'])
_COUNT = re.compile(r'(?<![\w.\-])(?:\d{1,4}|(?:' + _TEN + ')(?: |-)(' + _UNIT + ')|' + '|'.join(_NUMBERS) + r')\b', re.I)
_WORD = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*")
_EMPTY = re.compile(r'empty|пуст(?:ая|ое|ой|ые|ых|ую|ыми|ым|ого)?', re.I)
_FULL = re.compile(r'full|filled|packed|пол(?:н(?:ая|ое|ой|ые|ых|ую|ыми|ым|ого)|он|на|ны)|наполненн\w*', re.I)
_OUT = re.compile(r"\b(?:return(?:ed|ing)?|to give back|dropp(?:ed|ing) off|hand(?:ed|ing) (?:back|over)|"
                  r"gave|giving|brought|bringing|took|taking|went (?:over |out )?with|went out|set off with|outbound|"
                  r"верну(?:ть|л[аои]?)|отн[её]с(?:ла|ли)?|отнести|отв[её]з(?:ла|ли)?|сдал[аи]?|сдать|"
                  r"отда(?:л[аи]?|ть)|прин[её]с(?:ла|ли)?|принести|у[её]хал[аи]?|уш[её]л|ушла|туда)\b", re.I)
_IN = re.compile(r"\b(?:came (?:back|home)|got (?:back|home)|went home|walked (?:back|home)|left (?:with|carrying)|"
                 r"headed (?:back|home)|returned (?:home |back )?with|took home|brought (?:back|home)|in return|"
                 r"walked away with|sent (?:me|us) (?:away|back|home) with|gave (?:me|us) back|got back|back with|"
                 r"ун[её]с(?:ла|ли)?|уноси[лт]\w*|ув[её]з(?:ла|ли)?|забрал[аи]?|вернул(?:ся|ась|ись)|"
                 r"(?:уш[её]л|ушла|ушли|вышел|вышла|уехал[аи]?) (?:от [\wё-]+ )?с(?:о)?|"
                 r"взамен|обратно|домой|получил[аи]?(?:\s+назад)?)\b", re.I)
_SKIP = re.compile(r'\b(?:buy|bought|purchase\w*|paid|owed|rented|sold|price|refund\w*|salary|as agreed|as promised|'
                   r'заплат\w*|доплат\w*|оплат\w*|купил\w*|за деньги|заказ\w*|арендо\w*|по договор\w*|как договар\w*|'
                   r'если бы|мечта\w*|планировал\w*|собирал\w*сь|надея\w*|if|would|might|almost|nearly|roughly|'
                   r'about|around|up to|примерно|почти|около|не вернул\w*|не отдал\w*|не получил\w*|не ун[её]с\w*)\b|'
                   r"\b(?:couldn|didn|wasn|weren)['’]t\b|\?|(\d)\s*[-–]\s*(\d)", re.I)
_FIRST = re.compile(r'\b(?:I|we|me|us|я|мы|меня|нам|мне)\b', re.I)
_IN_VERB_RU = re.compile(r'\b(?:вернул\w*|ун[её]с\w*|ув[её]з\w*|забрал\w*|получил\w*|пон[её]с\w*|'
                         r'взял\w*|прив[её]з\w*|прин[её]с\w*|[пу]ш[её]л|[пу]шла|ушли|уехал[аи]?)\b', re.I)
_ADVERBS_EN = re.compile(r"^(?:(?:and|but|so|then|eventually|later|instead|finally|back|in return)\s*)*$", re.I)
_WHO_RU = re.compile(r'\b(?:он[аи]?|они|(?:мой|моя|наш|наша)\s+\w+|папа|мама|отец|брат|сестра|тётя|'
                     r'дядя|дедушка|бабушка|сын|дочь|друг|подруга|сосед|соседка|коллега)\b', re.I)
_EXTRA = re.compile(r'\s+(?:and(?: also| even)?|plus|along with|as well as|(?:и|да)(?: ещё| еще| даже)?(?: со?)?|плюс|вдобавок)\s+', re.I)
_NP_END = re.compile(r'[,;:.!?]|\s+(?:to|from|at|over|home|back|in|for|with|toward|that|which|where|before|'
                     r'к|ко|из|от|у|до|на|в|домой|обратно|за|для|когда|чтобы|знаком\w*|сосед\w*|бабуш\w*|другу)\b', re.I)
_NO_ITEM = re.compile(r'^(?:hours?|minutes?|days?|people|men|women|friends?|children|dollars?|pounds?|percent|'
                      r'минут\w*|час(?:а|ов)?|дня|дней|день|рубл\w*|тенге|человек\w*|люд\w*|друз\w*)$', re.I)
_BONUS_CASE = {'сумку': 'сумка', 'коробку': 'коробка', 'корзину': 'корзина', 'корзинку': 'корзинка',
               'банку': 'банка', 'пачку': 'пачка', 'связку': 'связка', 'бутылку': 'бутылка',
               'сумкой': 'сумка', 'коробкой': 'коробка', 'пачкой': 'пачка', 'пакетом': 'пакет',
               'корзиной': 'корзина', 'корзинкой': 'корзинка', 'связкой': 'связка', 'бутылкой': 'бутылка'}
_HOST_RU = dict(zip('бабушке дедушке маме папе отцу матери сестре брату дяде тёте подруге другу соседу соседке'.split(),
                    'бабушки дедушки мамы папы отца матери сестры брата дяди тёти подруги друга соседа соседки'.split()))
_RECIPIENT_RU = re.compile(r'\b(' + '|'.join(_HOST_RU).replace('ё', '[её]') + r')\b', re.I)
_KIN_EN = r'(?:grandmother|grandma|gran|grandfather|granddad|granny|mother|mom|mum|dad|father|aunt|uncle|sister|brother|neighbou?r|friend)'
_RECIPIENT_EN = re.compile(r'\b(?:to|at|gave|brought|took)\s+(?:(my|our|his|her|their|your)\s+)?(' + _KIN_EN + r')\b', re.I)
_REQUESTED = re.compile(r'\b(?:занести|отнести|принести|вернуть|завезти|to bring|to return|asked for)\s+'
                        r'(?:(?:мне|ей|ему|им|его|её|ее|my|your|the|her|his|their|those|these)\s+)*'
                        r'([^.,!?;:]{2,65})$', re.I)
_OWNER_OR_PLACE = re.compile(r'\b(?:брата|сестры|мамы|папы|друга|сына|дочери|соседа|бабушки|тёти|дяди|моего|моей|'
                             r'за|у|из|на|под|между|через|по|для|возле|около|в|от)\b', re.I)


def _bonus(text, ru):
    raw = _NP_END.split(text.strip(' .,!?—–'), maxsplit=1)[0].lower()
    words = raw.split()
    if not words or len(words) > 4 or not all(_WORD.fullmatch(w) for w in words):
        return ''
    if re.search(r'\b(?:not|never|no|then|had|have|more|later|also|не|ни|потом|пришлось|ещ[её]|затем)\b', raw, re.I):
        return ''
    if ru:
        # Preserve a quantity/package instead of guessing the nominative of
        # an unknown genitive plural (“пакет угощений” can stand as it is).
        words[0] = _BONUS_CASE.get(words[0], words[0])
        if len(words) == 1 and words[0].endswith(('ками', 'гами', 'хами', 'чами', 'шами', 'щами', 'цами')):
            stem = words[0][:-3]
            words[0] = stem + ('ы' if stem.endswith('ц') else 'и')
        if len(words) == 1 and words[0].endswith(('у', 'ю', 'ами', 'ями', 'ыми', 'ими')):
            return ''  # an unknown noun's case cannot safely fill this slot
    elif words[0] in {'some', 'a', 'an', 'the'}:
        words[0] = 'the'
    else:
        words.insert(0, 'the')
    return ' '.join(words)


def _load(clause, marker, ru):
    tail = clause[marker.end():]
    # A count in an extra gift ("a flask of soup and two loaves") does
    # not describe the returning flask.
    item_text = _EXTRA.split(tail, maxsplit=1)[0]
    for count in _COUNT.finditer(item_text):
        number = count[0].lower()
        value = int(number) if number.isdigit() else sum(_NUMBERS[w] for w in re.split('[- ]', number))
        if value < 1:
            continue
        phrase = tail[count.end():].strip(' ,—–.:!?')
        main, *extra = _EXTRA.split(phrase, maxsplit=1)
        main = _NP_END.split(main, maxsplit=1)[0].strip(' ,—–.!?')
        contents = ''
        if not ru and ' of ' in main.lower():
            main, contents = re.split(r'\s+of\s+', main, maxsplit=1, flags=re.I)
            if not re.fullmatch(r"[a-z'-]+(?: [a-z'-]+){0,1}", contents, re.I):
                contents = ''
        words = main.split()
        if not words or len(words) > 4 or any(not _WORD.fullmatch(w) for w in words):
            continue
        if any(w.casefold() in _NUMBERS and w.casefold() != 'one' for w in words):
            continue  # e.g. "gave a neighbour three empty cans"
        state, adjective, content = '', '', []
        for word in words:
            lower = word.lower().replace('ё', 'е')
            if _FULL.fullmatch(lower) or _EMPTY.fullmatch(lower):
                state = 'empty' if _EMPTY.fullmatch(lower) else 'full'
                adjective = word.lower()
            elif lower not in {'ones', 'one', 'таких', 'же'}:
                content.append(lower)
        noun = content[-1] if content else ''
        if _NO_ITEM.fullmatch(noun) or (not noun and not state and not re.search(r'\bones?\b', main, re.I)):
            continue
        cargo = f'{number} {main} of {contents}' if contents and noun else ''
        return Load(value, number, state or ('loaded' if cargo else ''), adjective, noun,
                    _bonus(extra[0], ru) if extra else '', cargo)
    return None


def _single(clause, marker, ru, sent=None):
    """Only recover 'one' from singular grammar or a singular source pronoun."""
    phrase = clause[marker.end():].strip(' ,.—–')
    core, *extras = _EXTRA.split(phrase, maxsplit=1)
    bonus = _bonus(extras[0], ru) if extras else ''
    if _COUNT.search(core):
        return None
    if sent and sent.count == 1:
        pronoun = (r'(?:со?\s+)?(?:ним|ней|нею)' if ru else r'(?:with\s+)?it')
        if re.fullmatch(pronoun, core.strip(' ,.?!'), re.I):
            return Load(1, sent.count_word if ru else 'one', '', '', sent.noun, bonus)
    if ru:
        state_match = re.search(r'\b(пустой|пустое|пустая|пустую|одолженную|свою|свой|мою|мой)\s+([а-яё-]+)\b', core, re.I)
        if state_match and sent is None:
            adj, noun = state_match[1].lower(), state_match[2].lower()
            return Load(1, 'одну' if adj in {'пустую', 'мою', 'свою', 'одолженную'} else 'одно' if adj == 'пустое' else 'один',
                        'empty' if adj.startswith('пуст') else '', adj if adj.startswith('пуст') else '', noun, bonus)
        if sent:
            # The instrumental singular agrees with the known object of the
            # outward action. A plural without a count supplies no quantity.
            core = re.sub(r'^(?:с|со)\s+', '', core.strip(), flags=re.I)
            parts = _WORD.findall(core.lower())
            for i, word in enumerate(parts):
                if word.endswith(('ом', 'ем', 'ой', 'ей', 'ью')) and _key(word, True) == _key(sent.noun, True):
                    remainder = ' '.join(parts[i+1:])
                    cargo = ''
                    if remainder and len(parts[i+1:]) <= 2 and not _OWNER_OR_PLACE.search(remainder):
                        # Russian puts contents in the genitive. Keep the
                        # entire instrumental phrase from the original text.
                        if re.search(r'(?:а|я|и|ы|ов|ев|ей)$', remainder):
                            cargo = 'с ' + ' '.join(parts[i:])
                    return Load(1, sent.count_word if sent.count == 1 else 'один', 'loaded' if cargo else '',
                                '', word, bonus, cargo)
    else:
        np = re.match(r'(?:with |carrying )?(?:(?:my|our|the|her|his|their) )'
                      r'(?:(empty|full|borrowed|old|spare) )?([a-z-]+)(?=\s+(?:back|to|from|of|with|filled)\b|[,;:.!?]|$)',
                      core.strip(), re.I)
        if np and not np[2].lower().endswith('s'):
            state, noun = (np[1] or '').lower(), np[2].lower()
            if not _NO_ITEM.fullmatch(noun) and (not sent or _key(sent.noun, False) == _key(noun, False)):
                return Load(1, 'one', state if state in {'empty','full'} else '',
                            state if state in {'empty','full'} else '', noun, bonus)
    return None


def _mentioned_item(before):
    # Only the object of an explicit request may complete "took three
    # empty ones". A colourful unrelated noun in an earlier sentence cannot.
    previous = re.split(r'[.!?;]+', before)
    if len(previous) < 2:
        return ''
    request = _REQUESTED.search(previous[-2].strip())
    if not request or re.search(r'\b(?:и|или|and|or|для|возле|beside|with)\b', request[1], re.I):
        return ''
    words = _WORD.findall(request[1])
    return words[-1].lower() if 1 <= len(words) <= 3 else ''


def _key(word, ru):
    if not ru:
        return re.sub(r'(?:ies|(?<=[xszo])es|(?<=sh)es|(?<=ch)es|s)$',
                      lambda m: 'y' if m[0] == 'ies' else '', word)
    stem = _stem(word)
    # беглые гласные in genitive plurals, e.g. коробок/коробки.
    return re.sub(r'(?<=[бвгджзклмнпрстфхцчшщ])[ое](?=к$)', '', stem)


def _count_spoken(load, ru, other):
    state = load.adjective
    if ru and load.count_word.endswith(('мя', 'ью', 'ной', 'ним')):
        word = _RU_ONES[load.count] if load.count < len(_RU_ONES) else str(load.count)
        if load.state in {'full', 'empty'} and load.count % 10 in (2, 3, 4) and load.count % 100 not in (12, 13, 14):
            if other.adjective.endswith(('ые', 'ых')):
                end = other.adjective[-2:]
                return word + ' ' + ('полн' if load.state == 'full' else 'пуст') + end
        return word
    if not ru and load.count_word in {'a', 'an'}:
        word = 'one'
    else:
        word = load.count_word
    return f'{word} {state}' if state else word


def _same_carrier(payoff, homeward, ru):
    if not ru:
        if re.match(r'(?:sent (?:me|us)|gave (?:me|us))\b', homeward[0], re.I):
            return True
        prefix = payoff[:homeward.start()].strip(' ,;:.—–')
        return bool(_ADVERBS_EN.fullmatch(prefix) or re.search(r'\b(?:I|we)\s*$', prefix, re.I))
    verb = _IN_VERB_RU.search(payoff)
    if not verb:
        # A directional note ("обратно — две полные") can omit its verb.
        return not _WHO_RU.search(payoff[:homeward.end()])
    prefix = payoff[:verb.start()]
    if re.search(r'\bне\s*$', prefix, re.I) or _WHO_RU.search(prefix):
        return False
    words = prefix.strip(' ,;:.—–').split()
    # A named new subject can precede the return verb or follow "домой".
    return not any(w.istitle() and i > 0 and words[i-1].casefold() in {'а', 'но', 'домой', 'обратно'}
                   for i, w in enumerate(words))


def _host(clause, ru):
    if ru:
        names = list(_RECIPIENT_RU.finditer(clause))
        if len(names) == 1:
            name = names[0][0].lower().replace('тете', 'тёте')
            return 'у ' + _HOST_RU[name]
    else:
        names = list(_RECIPIENT_EN.finditer(clause))
        if len(names) == 1:
            poss, name = names[0].groups()
            poss = {'my': 'your', 'our': 'your'}.get((poss or '').lower(), (poss or '').lower())
            if poss or name.lower() in {'grandma', 'granddad', 'mom', 'mum', 'dad', 'granny', 'gran'}:
                return 'at ' + (poss + ' ' if poss else '') + name.lower() + '’s'
    return ''


def infer(setup, payoff, language):
    if language not in {'ru', 'en'} or not setup or not payoff or _SKIP.search(setup + ' ' + payoff):
        return None
    ru = language == 'ru'
    outward = next(iter(reversed(list(_OUT.finditer(setup)))), None)
    homeward = _IN.search(payoff)
    if not outward or not homeward or not _same_carrier(payoff, homeward, ru):
        return None
    prefix = re.split(r'[.!?;]', setup[:outward.start()])[-1]
    first_leg = prefix + setup[outward.start():]
    if (_IN.search(first_leg) or re.search(r'\bhome[.!?\s]*$', first_leg, re.I)
            or ru and _WHO_RU.search(prefix) and not _FIRST.search(prefix)
            or not ru and prefix.strip() and not re.search(r'\b(?:I|we)\b', prefix, re.I)):
        return None
    sent = _load(setup, outward, ru) or _single(setup, outward, ru)
    if sent and not sent.noun:
        sent = replace(sent, noun=_mentioned_item(setup[:outward.start()]))
    received = _load(payoff, homeward, ru)
    if not received and sent and sent.noun:
        received = _single(payoff, homeward, ru, sent)
    if not sent or not received or not sent.noun or sent.count > received.count:
        return None
    if received.noun and _key(sent.noun, ru) != _key(received.noun, ru):
        return None
    filled = sent.state == 'empty' and received.state == 'full'
    if sent.state == 'full' and received.state == 'empty':
        return None
    if not (received.count > sent.count or filled or sent.state == 'empty' and received.state == 'loaded' or received.bonus):
        return None
    out, back = _count_spoken(sent, ru, received), _count_spoken(received, ru, sent)
    if received.cargo:
        anchor = f'{out} туда, обратно {received.cargo}' if ru else f'{out} out, back with {received.cargo}'
    else:
        anchor = f'{out} туда, {back} обратно' if ru else f'{out} out, {back} back'
    fallback = 'грузовое такси' if ru else 'a luggage trolley'
    return Exchange('exchange_bonus' if received.bonus else 'exchange_load', anchor, received.bonus or fallback,
                    sent.count, received.count, sent.noun, filled, host=_host(setup, ru))


def projected_count(exchange, language):
    """Hypothetical next load if the absolute gain were repeated once."""
    if exchange.received <= exchange.sent:
        return None
    value = 2 * exchange.received - exchange.sent
    if value < len(_RU_ONES):
        return _RU_ONES[value] if language == 'ru' else list(SMALL)[value]
    return str(value)


def event_pairs(text):
    """Also handle notes with an em dash, a conjunction or no second verb."""
    if not isinstance(text, str):
        return []
    pairs = []
    for match in re.finditer(r'[.!?;,]+\s*|\s+[—–]\s+|\s+(?=(?:а обратно|а домой|и обратно|и вернул|'
                             r'(?:and|but) (?:I |we )?(?:went home|came back|came home|left with|returned with))\b)', text, re.I):
        setup, payoff = text[:match.start()].strip(), text[match.end():].strip(' .!?')
        if _OUT.search(setup) and _IN.search(payoff):
            pairs.append((setup, payoff))
    return pairs
