"""Project a second, accidental activity from what actually filled a planned event."""
from dataclasses import dataclass
import re


# A setting licenses a compact subject for the spoken sentence. The label also
# prevents an ordinary action in its own setting being interpreted as a twist.
_SETTINGS = (
    ('music', r'концерт\w*', 'концерт', r'concert', 'a concert'),
    ('music', r'репетиц\w*', 'репетиция', r'rehearsal|choir practice|orchestra practice', 'a rehearsal'),
    ('sport', r'тренировк\w*|забег\w*|марафон\w*', 'тренировка', r'workout|fitness class|training session', 'a workout'),
    ('picture', r'фотосесси\w*|семейное фото', 'фотосессия', r'photo shoot|family photo|group portrait', 'a photo shoot'),
    ('cook', r'кулинарн\w+ (?:урок\w*|мастер-класс\w*|курс\w*)', 'кулинарный урок', r'cook(?:ing|ery) (?:class|lesson|workshop)', 'a cooking lesson'),
    ('debate', r'совещани\w*|дебат\w*|собрани\w*', 'собрание', r'staff meeting|debate|committee meeting', 'a meeting'),
    ('show', r'спектакл\w*|спектакль|выступлени\w*', 'выступление', r'play rehearsal|school play|talent show|recital', 'a show'),
    ('tour', r'экскурси\w*', 'экскурсия', r'guided tour|walking tour|field trip', 'a tour'),
    ('study', r'лекци\w*|семинар\w*|мастер-класс\w*|заняти\w*|урок\w*|курс\w*', 'занятие', r'lesson|workshop|seminar|class|course', 'a class'),
    ('party', r'свадьб\w*|день рожден\w*|вечеринк\w*', 'праздник', r'wedding|birthday party|housewarming', 'a party'),
    ('meal', r'зван\w+ ужин|семейн\w+ ужин', 'ужин', r'dinner party|family dinner', 'a dinner'),
    ('meal', r'пикник\w*', 'пикник', r'picnic', 'a picnic'),
)
# Payoff predicates describe performed actions. The inferred action projects
# the consequence one step further, as an imagined next visit. Either language
# can supply the fact; generation uses the interlocutor's current language.
_ACTIVITIES = (
    ('search', r'искал\w*|искать|разыскива\w*|обыскал\w*|в поисках|обшар\w*|search(?:ed|ing)?|hunt(?:ed|ing)? for|look(?:ing)? for|trying to find',
     'детектива', 'a detective'),
    ('race', r'бега\w* за|догоня\w*|гонял\w* за|бежал\w* туда|ran back and forth|running back and forth|chasing|chased|sprinted',
     'олимпийского спринтера', 'an Olympic sprinter'),
    ('paperwork', r'заполня\w*|оформля\w*|собира\w* подписи|filling (?:in|out)|fill(?:ed)? out|collect(?:ed|ing) signatures',
     'нотариуса', 'a notary'),
    ('debate', r'спорил\w*|спори\w*|обсужда\w*|голосова\w*|argu(?:e|ed|ing)|debat(?:e|ed|ing)|vot(?:e|ed|ing) on',
     'спикера парламента', 'a parliamentary speaker'),
    ('picture', r'фотографир\w*|позир\w*|делали селфи|tak(?:ing|e) selfies|took selfies|posing|posed|photograph(?:ed|ing)',
     'папарацци', 'a tabloid photographer'),
    ('sport', r'таска\w*|перетаскива\w*|тягал\w*|lugging|haul(?:ed|ing)|lifting|carrying .+ back and forth',
     'тяжелоатлета', 'a weightlifter'),
    ('linguist', r'переводи\w*|переводил\w*|расшифровыва\w*|decipher(?:ed|ing)|translat(?:ed|ing)|trying to spell',
     'синхронного переводчика', 'a simultaneous interpreter'),
    ('repair', r'чинить|чинил\w*|ремонтир\w*|прикручи\w*|repair(?:ed|ing)?|fix(?:ing|ed)?|rewir(?:e|ed|ing)',
     'слесаря', 'a mechanic'),
    ('clean', r'отмыва\w*|драил\w*|оттира\w*|вытира\w*|scrubb(?:ed|ing)|mopp(?:ed|ing)|wiping down',
     'профессионального уборщика', 'a professional cleaner'),
    ('nap', r'заснул\w*|уснул\w*|храпи\w*|храпел\w*|fell asleep|snooz(?:ed|ing)|snor(?:ed|ing)',
     'специалиста по сну', 'a sleep specialist'),
)
_TURN = re.compile(r'\b(?:instead|ended up|spent (?:all|most|the whole|more)|the (?:entire|whole) time|'
                   r'all (?:anyone|we|they|I) (?:did|managed)|did nothing but|only managed|never even|'
                   r'так и не|вместо|только и делал\w*|(?:весь|всю|всё|все) (?:занятие|вечер|урок|время|дорогу)|'
                   r'больше всего времени|в итоге|весь день|ползанятия|почти вс[еюёь])\b', re.I)
_NEGATED = re.compile(r"\b(?:didn't|did not|never|не|никто не|не пришлось)\s*$", re.I)
_ACQUIRED = re.compile(r'\b(?:bought|ordered|downloaded|installed|borrowed|rented|made|built|tried|'
                       r'купил\w*|заказал\w*|скачал\w*|установил\w*|арендовал\w*|смастерил\w*)\s+', re.I)
_NP_END = re.compile(r'[,;.!?:]|\s+(?:to|for|because|so|with|at|from|that|hoping|чтобы|для|на|с|из|у|и|ради)\b', re.I)
_EXTRA_WORK = re.compile(r"\b(?:had to|needed to|only worked|wouldn't .{0,18} until|that meant|took (?:us|me)|"
                         r"kept having to|the only way|пришлось|заработа\w* только|приходи\w*|только после|понадобил\w*)\b", re.I)
_SETTINGS = [(key, re.compile(r'\b(?:' + ru + '|' + en + r')\b', re.I), a, b)
             for key, ru, a, en, b in _SETTINGS]
_ACTIVITIES = [(key, re.compile(r'\b(?:' + words + r')\b', re.I), ru, en)
               for key, words, ru, en in _ACTIVITIES]


@dataclass(frozen=True)
class Consequence:
    domain: str
    anchor: str
    concept: str
    confidence: float = .90


def infer(setup, payoff, language):
    if not (_TURN.search(payoff) or _EXTRA_WORK.search(payoff)):
        return None
    setting = next((row for row in _SETTINGS if row[1].search(setup)), None)
    purchased = _ACQUIRED.search(setup)
    item = _NP_END.split(setup[purchased.end():], maxsplit=1)[0].strip() if purchased else ''
    if not setting and not (item and len(item.split()) <= 4):
        return None
    for activity, pattern, ru, en in _ACTIVITIES:
        action = pattern.search(payoff)
        arena = setting[0] if setting else 'purchase'
        if (not action or arena == activity or pattern.search(setup) or
                (arena, activity) in {('sport', 'race'), ('tour', 'picture'), ('music', 'show')} or
                _NEGATED.search(payoff[:action.start()])):
            continue
        # Who belongs in the accidental activity? What would that person do
        # at the *intended* event? Neither field alone determines the payoff.
        if arena == 'purchase':
            # Short object nouns are supplied by the current turn. In Russian
            # keep the purchase in its original accusative after an infinitive.
            if language == 'ru':
                verb = next((v for start, v in (('купил', 'купить'), ('заказал', 'заказать'), ('скачал', 'скачать'),
                                                ('установил', 'установить'), ('арендовал', 'арендовать'), ('смастерил', 'смастерить'))
                             if purchased[0].lower().startswith(start)), '')
                if not verb:
                    continue
                anchor = f'идея {verb} ' + item
                if len(anchor.split()) > 5:
                    continue
            else:
                anchor = re.sub(r'^(?:my|our) ', 'your ', item, flags=re.I)
            task = f'брать в комплект {ru}' if language == 'ru' else f'budget for {en} as well'
            return Consequence('unexpected_help', anchor, task)
        if arena in {'music', 'show'}:
            task = f'вызывать на бис {ru}' if language == 'ru' else f'give {en} an encore'
        elif arena in {'study', 'cook'}:
            task = f'брать в преподаватели {ru}' if language == 'ru' else f'hire {en} to teach'
        elif arena in {'sport', 'debate'}:
            task = f'сажать на скамейку запасных {ru}' if language == 'ru' else f'keep {en} on the bench'
        else:
            task = f'вписывать в список гостей {ru}' if language == 'ru' else f'save a seat for {en}'
        return Consequence('accidental_' + activity, setting[2 if language == 'ru' else 3], task)
    return None
