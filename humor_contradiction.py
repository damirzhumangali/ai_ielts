"""Infer a comic reversal from shared participants, prerequisites or incompatible actions."""
import re


_GOAL = re.compile(r"\b(?:in order to|so that|so (?:the |we |it )|so (?:I|we) could |"
                   r"to (?:help (?:(?:him|her|me|us|them|you) )?)?(?=find|recover|locate|open|unlock|remember|save|avoid|reduce|stop|keep|cut|speed|read|retrieve|start|get|check)|"
                   r"aimed to|meant to|чтобы|для того чтобы|с советом|с просьбой)\s*([^,;.!?]+)", re.I)
_NEED = re.compile(r"\b(?:need(?:ed|s)?|requir(?:ed|es?)|have to have|can only use .+? with|would only open with|"
                   r"нуж(?:ен|на|ны|но)|понадобил(?:ась|ись|ся|ось)|треб(?:уется|овался|овалась|уются))\s+([^.!?;,]+)", re.I)
_BOUND = re.compile(r'\s+(?:in order to|before|in order|for|to|without|because|when|для|чтобы|перед|без|когда|иначе)\s+', re.I)
_PREFIX = re.compile(r"^(?:(?:and|but|yet|instead|now|then|теперь|в итоге|зато|но|и|а)\b[ ,]*)+", re.I)
_WORD = re.compile(r"[^\W\d_]+", re.U)
_IGNORED = set('actually again already also always an and are became bought both came could does down each even every first from have help helping into just make many more most much normally only other over really some still that their them then there they this those through under very went were what when which with would your для мне эти сам себе чтобы моей меня было стала тоже всё эти этой могли нужно просто этом уже только один одна всех этот своим опять здесь'.split())
_FIND = re.compile(r'\b(?:find|locate|recover|retrieve|get back|unlock|open|start|remember|разблокир\w*|восстанов\w*|отыскать|вернуть|найти|запуст\w*|откр\w*|вспомнить)\b', re.I)

# These axes describe actions and their practical effects, rather than topics.
# Match opposite ends in different events, never on a shared noun alone.
_AXES = (
    (r'paperless|paper.free|stop printing|without paper|безбумаж\w*|без бумаги|отказ\w* от бумаги',
     r'printed|printing|photocop\w*|распечата\w*|напечата\w*'),
    (r'save time|finish early|avoid (?:a |the )?wait\w*|speed up|сэконом\w* время|законч\w* пораньше|эконом\w* времени',
     r'until midnight|all (?:night|afternoon|morning)|took \w+ hours|hours? .+ later|до полуночи|до ночи|цел\w* вечер|\w+ часа'),
    (r'sleep in|sleep longer|rest|lie in|peace and quiet|выспаться|поспать|тишин\w*',
     r'woke|alarm\w*|rang|blaring|shouted|разбудил\w*|разбуди\w*|грем\w*|будил\w*|зазвони\w*'),
    (r'save money|spend less|budget|free of charge|сэконом\w*|сберечь|бесплатн\w*',
     r'charged|cost me|paid|bought|bill for|переплат\w*|доплат\w*|купил\w*|заплат\w*'),
    (r'stay dry|keep .+? dry|avoid getting wet|сух\w+|не промокнуть',
     r'drench\w*|soak\w*|got wet|промок\w*|насквозь|вымок\w*'),
    (r'patien\w*|calmest|calmly|терпелив\w*|выдержк\w*|спокойств\w*',
     r'kept asking|asked .+ times|couldn.t wait|asked .+ when|переспрашива\w*|несколько раз спросил|не дождал\w*'),
    (r'anonymous|blind(?:folded)?|unrecognis\w*|secret|disguise\w*|анонимн\w*|вслепую|тайн\w*|неузнаваем\w*',
     r'recognis\w*|recogniz\w*|guessed|price tag|signature|опозна\w*|узна\w*|ценник\w*|подпис\w*'),
    (r'organis\w*|organiz\w*|tidy|declutter\w*|clear some space|room for|навести порядок|освободить место|избавиться от',
     r'nowhere|more boxes|more clutter|filled up|lost the|некуда|ящика вещей|застав\w*'),
    (r'less often|cut down|cut back|use .+ less|limit|screen time|реже|огранич\w*|сократ\w*',
     r'every (?:hour|minute)|kept checking|over and over|every time|кажд\w+ (?:час|минут\w*)|каждый раз|снова провер\w*'),
)
_AXES = [(re.compile(r'\b(?:' + a + r')\b', re.I), re.compile(r'\b(?:' + b + r')\b', re.I))
         for a,b in _AXES]
_BLOCK = re.compile(r'\b(?:did not|didn.t|never|не)\s*$', re.I)
_NAME_AWARD = re.compile(r"\b(?:medal|award|trophy|prize) (?:for (?:being )?|as )(.+?)$|"
                         r"\b((?:лучший|самый|лучшая|самая) [а-яё-]+(?: [а-яё-]+)?)\b", re.I)
_WON = re.compile(r'\b(?:победил[аи]?|выиграл[аи]?|победителем (?:стал[аи]?|оказал\w*))\s+([^:;.!?]+)|'
                  r'\b(?:winner (?:was|turned out to be)|prize went to)\s+([^:;.!?]+)', re.I)
_OPPOSING = re.compile(r'\b(?:disable|turn off|mute|silence|stop|avoid|cut down|отключ\w*|выключ\w*|переста\w*|избега\w*|отказ\w*|запрет\w*)\b', re.I)
_MESSAGE = re.compile(r'\b(?:sent|remind\w*|print\w*|alert\w*|email\w*|notifi\w*|присла\w*|напомина\w*|отправ\w*|рассыла\w*)\b', re.I)


def _roots(text):
    words = [w.lower().replace('ё','е') for w in _WORD.findall(text)]
    return {w[:5] for w in words if len(w) >= 3 and w not in _IGNORED and w not in {'the','for','and','her','his','она','или'}}


def _short(text):
    text = _PREFIX.sub('', text).strip(' ,.!—')
    if not text or len(text.split()) > 11:
        return ''
    return text


def _describe(clause, marker):
    # Keep the meaningful consequence next to its marker, without chopping up
    # a relative clause or losing "not". Prefer the full fact if already short.
    clean = _short(clause)
    if clean and len(clean.split()) <= 7:
        return clean
    parts = re.split(r'[.,:;!?]|\s+(?:because|хотя|котор\w*|чтобы)\s+', clause, flags=re.I)
    return next((s.strip() for s in parts if marker[0].lower() in s.lower() and 1 < len(s.split()) <= 9),
                marker[0] if len(marker[0].split()) > 1 else '')


def infer(setup, payoff, ru):
    """Return a move and two short semantic labels; leave wording to the learned decoder."""
    if not setup or not payoff:
        return None
    goal = _GOAL.search(setup)
    need = _NEED.search(payoff)
    if goal and need and _FIND.search(goal[1]):
        aim = _short(goal[1])
        requisite = _short(_BOUND.split(need[1], maxsplit=1)[0])
        if aim and requisite and _roots(requisite) & _roots(aim) and not _BLOCK.search(payoff[:need.start()]):
            return 'loop', {'goal': aim, 'prerequisite': requisite}
    award, winner = _NAME_AWARD.search(setup), _WON.search(payoff)
    if award and winner:
        who = _short(winner[1] or winner[2])
        title = _short(award[1] or award[2])
        if who and title:
            return 'honour', {'winner': who, 'award': title}
    for purpose, opposite in _AXES:
        a, b = purpose.search(setup), opposite.search(payoff)
        if a and b and not _BLOCK.search(payoff[:b.start()]):
            if re.search(r'\b(?:print\w*|напечат\w*|распечат\w*)\b', b[0], re.I):
                return 'promotion', {'worker': 'принтер' if ru else 'the printer',
                                     'job': 'начальник безбумажного отдела' if ru else 'head of the paperless office'}
            rule = _short(goal[1]) if goal else ''
            violation = _describe(payoff, b)
            rule = rule or _describe(setup, a)
            if rule and violation:
                return 'backfire', {'rule': rule, 'violation': violation}
    # An injunction may be delivered by the very action it forbids, even
    # with entirely unfamiliar nouns (messages, alerts, reminders, mail).
    forbid = _OPPOSING.search(payoff)
    if forbid and _MESSAGE.search(setup) and _roots(setup) & _roots(payoff[forbid.end():]):
        return 'backfire', {'rule': _short(payoff[forbid.start():]), 'violation': _short(setup)}
    return None
