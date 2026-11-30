"""Short, grounded asides about objects that have acquired an unexpected role."""
import re

from conversation import _vary
from lexical_reasoning import is_kind


_ART = re.compile(r"\b(?:photos?|photographs?|pictures?|portraits?|drawings?|paintings?|posters?|prints?|"
                  r"фото(?:графи[\wё]*)?|сним(?:ок|к[аиуомев]*)|рисун(?:ок|к[аиуомев]*)|портрет\w*|плакат\w*|картин\w*)\b", re.I)
_HANG = re.compile(r"\b(?:hangs?|hung|hanging|framed|on display|displayed|висит|висят|повесил[аи]?|вывесил[аи]?)\b", re.I)
# Match the locative phrase, rather than treating every mention of a kitchen
# as the speaker's kitchen. Third-party and public settings keep their owner.
_ROOM = re.compile(r"\b(?:(?:у (?:меня|тебя|нас|вас|неё|нее|него|них) )?(?:на кухне|в (?:прихожей|коридоре|гостиной|кабинете|спальне|офисе|комнате))|"
                   r"(?:in (?:my|your|our|the|his|her|their|our shared|the school) (?:kitchen|hallway|hall|office|living room|bedroom)))\b", re.I)
_CREATE = re.compile(r"\b(?:распечата\w*|напечат\w*|нарисова\w*|сфотографирова\w*|проявил\w*|написа\w*|"
                     r"printed|framed|sketched|painted|drew|photographed)\b", re.I)
_UNCERTAIN = re.compile(r"\b(?:if|unless|perhaps|maybe|might|would|could|should|wish|plan(?:s|ned)?|hop(?:e|ing)|"
                        r"want(?:s|ed)?|не|никогда|нет|если|возможно|хотел\w*|хочу|может|планиру\w*|"
                        r"not|never|no|neither|\w+n't)\b|[?]", re.I)
# Exclude locations inside a subordinate clause or attached to a different actor.
_CLAUSE_END = re.compile(r"[;.!?,]|\s+(?:and|but|while|because|although|which|когда|где|потому|но|хотя|пока|а|и)\s+", re.I)


def gallery_details(events, previous, language, display):
    """Require the hanging artwork and room to belong to the same event."""
    ru = language == 'ru'
    if not events:
        return None
    event = events[-1]
    if not _HANG.search(event.action) or _UNCERTAIN.search(event.clause):
        return None
    source = events[-2] if len(events) > 1 else (previous[-1] if previous else None)
    art = _ART.search(event.actor + ' ' + event.object)
    if (not art and source and _CREATE.fullmatch(source.action)
            and re.fullmatch(r'(?:(?:it|they)(?: now)?|он[аои]?)', event.actor, re.I)
            and not re.search(r'\b(?:and|with|or|или|и|с)\b', source.object, re.I)
            and not _UNCERTAIN.search(source.clause)):
        art = _ART.search(source.object)
    if not art:
        return None
    predicate = _HANG.search(event.clause)
    place = _ROOM.search(_CLAUSE_END.split(event.clause[predicate.end():], maxsplit=1)[0]) if predicate else None
    if not place:
        return None
    location = display(place[0], ru)
    # A print credit is part of the joke when a preceding action supplies it.
    # Only use the previous event if its object shares the artwork noun.
    credit = ''
    if source:
        same_art = any(m[0].casefold() == art[0].casefold() for m in _ART.finditer(source.object))
        if same_art and _CREATE.search(source.action) and not _UNCERTAIN.search(source.clause) and len(source.clause.split()) <= 14:
            artwork = _ART.search(source.object)[0] if ru else 'it'
            credit = display(' '.join((source.actor, source.action, artwork)), ru).strip(' ,.!?')
            credit = credit[:1].upper() + credit[1:] + '. '
    photo = bool(re.match(r'photo|сним|фото', art[0], re.I))
    return credit, location, photo


def gallery(events, previous, language, memory, display):
    details = gallery_details(events, previous, language, display)
    if not details:
        return None
    credit, location, photo = details
    ru = language == 'ru'
    art_name = 'фотовыставка' if photo else 'выставка'
    if ru:
        intro = f'{art_name.capitalize()} {location}.'
        if 'кухне' in location:
            options = (f'{intro} Если зайду на чай, мне ещё и билет покупать?',
                       f'{intro} А чайник свистит к открытию или к концу экскурсии?')
        else:
            options = (f'{intro} Надо успеть заглянуть, пока вход свободный.',
                       f'{intro} Представляю табличку у двери «Экскурсии по предварительной записи».')
    else:
        intro = f'A {"photo gallery" if photo else "gallery"} {location}.'
        if 'kitchen' in location:
            options = (f'{intro} If I come for tea, do I need a ticket too?',
                       f'{intro} I like a gallery where the kettle announces opening time.')
        else:
            options = (f'{intro} Better visit before they start charging admission.',
                       f'{intro} I’d better check the visiting hours.')
    return credit + _vary(memory, *options, key='IELTS gallery ' + language)


_REUSE = re.compile(r"\b(?:uses?|used|repurposed|reused) (?P<tool>[^.,;!?]{1,55}?) (?:as (?:an? |the )?|for (?:holding |storing |keeping )?)(?P<job>[^,.;!?]+)|"
                   r"\b(?P<subject>(?:my|our|the|an?) [\w' -]{1,38}?) (?:doubles|doubled) as (?:an? )?(?P<role>[^,.;!?]+)|"
                   r"\b(?:приспособил[аи]?|использу(?:ю|ет|ем|ют)|использовал[аи]?) (?P<thing>[^.,;!?]{1,55}?) (?:под |в качестве |вместо |для хранения )(?P<use>[^.,;!?]+)", re.I)
_JOB_END = re.compile(r"\s+(?:and|which|because|but|when|after|since|in|on|at|by|from|for|когда|после|потому|и|котор\w*|на|в|из|для)\s+", re.I)
_PROP = re.compile(r"\b(cups?|mugs?|bowls?|pots?|jars?|tea(?:pots?|kettles?)|kettles?|suitcases?|boots?|shoes?|bottles?|"
                   r"tins?|cans?|boxes|box|башмак\w*|сапог\w*|чаш\w*|круж\w*|чайник\w*|мис[коч]\w*|горш\w*|бан[коч]\w*|"
                   r"бутыл\w*|короб\w*|чемодан\w*)\b", re.I)
_CUP = re.compile(r"\b(?:cups?|mugs?|teapots?|kettles?|чаш\w*|круж\w*|чайник\w*)\b", re.I)
_STORAGE = re.compile(r"\b(?:paintbrush(?:es)?|pencils?|pens?|keys?|coins?|flowers?|plants?|cutlery|"
                      r"кист\w*|карандаш\w*|руч[ек]\w*|ключ\w*|монет\w*|цвет\w*|столов\w+ прибор\w*)\b", re.I)
_NEW_JOB = re.compile(r"\b(?:holders?|stands?|tables?|stools?|doorstops?|drums?|seats?|planters?|vases?|watering cans?|shelves|shelf|"
                      r"подстав\w*|столик\w*|стол\w*|табурет\w*|лейк\w*|ва[зс]\w*|барабан\w*|полк\w*|кашпо)\b", re.I)
_REF = re.compile(r"^(?:it|them|(?:the |my )?(?:first |second |crooked |little )?one|его|ее|её|их)$", re.I)
_DRINK = re.compile(r"\b(?:tea|coffee|water|drinking|чай|ча[яй]|кофе|вод\w*)\b", re.I)


def second_job_details(answer, previous, language):
    text = answer.replace('’', "'")
    if _UNCERTAIN.search(text) or not (match := _REUSE.search(text)):
        return None
    if bool(match['thing']) != (language == 'ru'):
        return None
    explicit_role = bool(re.search(r'\bas |\bпод |\bв качестве |\bвместо ', match[0], re.I))
    tool = (match['tool'] or match['subject'] or match['thing']).strip()
    job = _JOB_END.split(match['job'] or match['role'] or match['use'], maxsplit=1)[0].strip()
    if not job or len(job.split()) > 4 or len(tool.split()) > 6:
        return None
    if _REF.fullmatch(tool):
        # Only use a nearby, unique source prop. The first clause of this
        # utterance can name it explicitly even when the preceding turn didn't.
        source = text[:match.start()]
        props = list(_PROP.finditer(source))
        if not props and previous:
            props = list(_PROP.finditer(previous[-1]))
        names = {m[0].casefold() for m in props}
        if len(names) != 1:
            return None
        tool = props[-1][0]
    noun = _PROP.search(tool)
    ru = language == 'ru'
    # An explicit "as a …" can name two newly encountered objects. Check
    # their physical senses in the local dictionary before changing careers.
    open_role = False
    if explicit_role and not ru and not _REF.fullmatch(tool):
        source_noun, role_noun = tool.lower().split()[-1], job.lower().split()[-1]
        open_role = (source_noun != role_noun and is_kind(role_noun, 'artifact')
                     and (is_kind(source_noun, 'artifact') or is_kind(source_noun, 'food')))
    if not (noun or open_role) or _DRINK.search(job) and not _NEW_JOB.search(job):
        return None
    storage = bool(_STORAGE.fullmatch(job))
    if not storage and not (open_role or explicit_role and _NEW_JOB.search(job)):
        return None
    purpose = text[match.end('thing'):match.start('use')].strip() + ' ' + job if ru else job
    return tool, job, storage, purpose


def second_job(answer, previous, language, memory):
    details = second_job_details(answer, previous, language)
    if not details:
        return None
    tool, job, storage, purpose = details
    ru = language == 'ru'
    if storage and _CUP.search(tool):
        if ru:
            options = (f'В меню теперь «{job}». Хорошо, что я сначала спросил, что наливают.',
                       f'«{job}» вместо чая? Вот почему в гостях стоит заглянуть в чашку до первого глотка.')
        else:
            options = (f'I’d better check the drinks menu. Apparently “a cup of {job}” is an option now.',
                       f'One serving of {job}, please. I’ll remember to ask what’s in the cup before I take a sip.')
    elif ru:
        options = (f'«Мне, пожалуйста, {tool} {purpose}». Интересно, в какой отдел меня отправят.',
                   f'«Купите {tool} {purpose}». Вот такую инструкцию я бы дочитал до конца.')
    else:
        thing = re.sub(r'^(?:my|our|your|an?|the)\s+', '', tool, flags=re.I)
        options = (f'“{thing}” under Education and “{job}” under Current Job. Now that’s a CV I’d read.' if not storage else
                   f'Imagine losing those {job} and having to tell someone to check the {thing}.',
                   f'I can see the shop label now. “{thing.capitalize()}. Previous experience in the {job} department.”')
    return _vary(memory, *options, key='IELTS repurposed ' + language)


_REQUESTS = {
    'en': re.compile(r"\b(?P<group>everyone|everybody|all my [\w-]+|my (?:flatmates|neighbou?rs|colleagues|classmates|teammates|friends)) "
                     r"(?:(?:now |always )?asks?|keep asking|started asking|(?:all |now )?want(?:s)?) me to (?P<job>[^.;,!?]+)", re.I),
    'ru': re.compile(r"\b(?P<group>все(?: мои [а-яё-]+)?|(?:мои )?(?:соседи|друзья|коллеги|одноклассники|ребята)) "
                     r"(?:теперь |уже |постоянно )?(?:просят|стали просить) (?:меня )?(?P<job>[^.;,!?]+)", re.I),
}
_TASK = re.compile(r'^(?:bake|make|draw|paint|print|knit|sew|take|design|build|play|bring|fix|'
                   r'испечь|печь|нарисовать|связать|сшить|напечатать|распечатать|починить|исправить|сделать|принести|сыграть|снять|снимать)\s+', re.I)


def requests(answer, language, memory):
    match = _REQUESTS[language].search(answer)
    if not match or _UNCERTAIN.search(answer):
        return None
    job = match['job'].strip()
    if not _TASK.match(job) or not 2 <= len(job.split()) <= 8:
        return None
    group = match['group'].lower()
    if language == 'ru':
        group = re.sub(r'\bмои\b', 'твои', group)
        options = (f'«{job.capitalize()}» — смотрю, {group} уже записались. А ты вообще помнишь, когда открывал приём заказов?',
                   f'Скоро понадобится автоответчик. «Если вы тоже хотите {job}, оставайтесь на линии».')
    else:
        group = re.sub(r'\bmy\b', 'your', group)
        options = (f'I’d put “{job}” on a price list before {group} get too used to the free trial.'
                   if group not in ('everyone', 'everybody') else
                   f'I’d put “{job}” on a price list before {group} gets too used to the free trial.',
                   f'You need office hours. I can hear the voicemail already — “To request that I {job}, please press one.”')
    return _vary(memory, *options, key='IELTS demand ' + language)


_ENTRY = re.compile(r'выставк|галере|вернисаж|\bgallery\b|exhibition|private viewing|часы работы.{0,40}билет', re.I)
_PRICE = {
    'ru': re.compile(r"\b(?:вход|билет|пускаю|впускаю|впущу|пущу|плачу|платят|плата|только) (?:друзей |только )?(?:за |по цене )(?P<price>[^.,;!?]+)", re.I),
    'en': re.compile(r"\b(?:only if (?:you|they|guests) bring|admission is|the (?:price|ticket) is|i charge|you pay with) (?P<price>[^.,;!?]+)", re.I),
}
_SNACK = re.compile(r'\b(?:печень\w*|конфет\w*|булоч\w*|шоколад\w*|пирог\w*|cookies?|biscuits?|chocolate|cakes?|sweets?)\b', re.I)


def ticket_terms(answer, language, memory):
    if not _ENTRY.search(memory['last']):
        return None
    free = re.search(r"\b(?:вход (?:бесплатн\w*|свободн\w*)|(?:пускаю|пущу|впускаю) бесплатно|"
                     r"(?:admission|entry) is free|(?:friends|you) (?:get|come) in (?:for )?free)\b", answer, re.I)
    if free and not re.search(r"\b(?:не|разве|вряд|никогда|not|never|isn't|isn’t)\b|\?", answer, re.I):
        self_service = re.search(r"\b(?:самому|самим|самостоятельно|сам|yourself|their own|your own)\b", answer, re.I)
        tea = re.search(r"\b(?:чая?|чай|завар\w*|tea|teapot|brew)\b", answer, re.I)
        if self_service and tea:
            return 'self_service', ''
        if not re.search(r"\b(?:но|зато|если|кроме|but|if|except)\b", answer, re.I):
            return 'free', ''
    if _UNCERTAIN.search(answer):
        return None
    match = _PRICE[language].search(answer)
    if not match or len(match['price'].split()) > 5 or not _SNACK.search(match['price']):
        return None
    return 'snack', match['price'].strip()


def ticket_reply(answer, language, memory):
    """Pick up a price offered in reply to Sam's own invitation joke."""
    terms = ticket_terms(answer, language, memory)
    if not terms:
        return None
    kind, price = terms
    if kind == 'self_service':
        return ('На выставку меня берут гостем, а на кухню — на смену. Ладно, ставлю чайник.'
                if language == 'ru' else 'Free admission and a shift as the tea maker. Fair enough, I’ll put the kettle on.')
    if kind == 'free':
        return ('Бесплатно? Тогда сдачу с билета я возьму экскурсией.' if language == 'ru' else
                'Free entry? I’ll take my change in guided tours.')
    return (f'Вход за {price}? Главное теперь не съесть билет по дороге.' if language == 'ru' else
            f'{price[:1].upper() + price[1:]} for admission? I’d better not eat my ticket on the way over.')


# A specific container matters only if the action actually locates the missing
# object there. The same location can then be the setting for a child's game.
_HIDING_PLACES = (
    ('shoe', r'ботинке|сапоге|тапке|кроссовке|кеде|башмаке|shoe|boot|slipper|sneaker|trainer'),
    ('cold', r'морозилке|морозильнике|холодильнике|fridge|freezer|refrigerator'),
    ('music', r'гитаре|рояле|пианино|барабане|piano|drum|guitar'),
)
_PLACE_NOUN = '|'.join(nouns for _, nouns in _HIDING_PLACES)
_UNLIKELY_PLACE = re.compile(rf"\b(?:in|inside|в|во) (?:(?!the |a )[^\W\d_]{{2,16}}['’]s |the |an? |my |his |her |our |"
                             rf"dad’s |mum’s |[а-яё-]+ом |[а-яё-]+ой |моём |её |его ){{0,2}}(?P<place>{_PLACE_NOUN})\b", re.I)
_LOST_PROP = re.compile(r"\b(?:keys?|rings?|passport|wallet|phone|watch|remote|ticket|glasses|"
                        r"ключ[иа]?|кольцо|паспорт|кошел[её]к|телефон|часы|пульт|билет|очки)\b", re.I)
_FIND = re.compile(r"\b(?:found|discovered|turned up|наш[её]л|нашл[аи]|нашлись|наш[её]лся|обнаружил[аи]?)\b", re.I)
_SEARCH = re.compile(r"\b(?:look(?:ed|ing) for|search(?:ed|ing) for|lost|miss(?:ing|ed)|искал[аи]?|потерял[аи]?|пропал[аи]?)\b", re.I)
_PRETEND_PLACE = re.compile(r"\b(?:устроил[аи]?|построил[аи]?|оборудовал[аи]?|открыл[аи]?) там (?P<ru>[^.?!,;]+)|"
                            r"\b(?:built|made|opened|set up) (?:an? |the )(?P<en>[^.?!,;]+?) (?:there|in it)\b", re.I)
_PLAY = re.compile(r"\b(?:игрушечн\w*|кукольн\w*|для кукол|понарошку|toy|dolls?|pretend|make-believe|model)\b", re.I)


def odd_location_details(answer, history, language):
    if _UNCERTAIN.search(answer):
        return None
    ru = language == 'ru'
    if play := _PRETEND_PLACE.search(answer):
        recent = list(_UNLIKELY_PLACE.finditer(history[-1])) if history else []
        if len(recent) != 1 or not _PLAY.search(play[0]):
            return None
        where = recent[0]
        activity = play['ru'] or play['en']
        if len(activity.split()) > 7:
            return None
        anchor = f'{activity.capitalize()} {where[0]}'
    else:
        found = _FIND.search(answer)
        where = _UNLIKELY_PLACE.search(answer, found.end()) if found else None
        if not where or re.search(r'[.;!?]|\b(?:and|но|потому что|while|because)\b', answer[found.end():where.start()], re.I):
            return None
        item = _LOST_PROP.search(answer[found.end():where.start()])
        if not item:
            before = answer[:found.start()]
            if not _SEARCH.search(before):
                return None
            items = list(_LOST_PROP.finditer(before))
            if len(items) != 1:
                return None
            item = items[0]
        anchor = f'{item[0].capitalize()} {where[0]}'
    kind = next(name for name, nouns in _HIDING_PLACES if re.fullmatch(nouns, where['place'], re.I))
    return anchor, kind


def odd_location(answer, history, language, memory):
    details = odd_location_details(answer, history, language)
    if not details:
        return None
    anchor, kind = details
    ru = language == 'ru'
    if ru:
        lines = {'shoe': ('Главное теперь не сунуть туда ногу по привычке.', 'Я бы и второй проверил, прежде чем обуваться.'),
                 'cold': ('Пункт первый в инструкции — дать оттаять перед использованием.', 'Теперь придётся разбирать покупки в варежках.'),
                 'music': ('Перед концертом придётся проверить, что именно там гремит.', 'Вот откуда берутся лишние ноты.')}
    else:
        lines = {'shoe': ('I’d check the other one before putting my foot in it.', 'Good reason to look down before getting dressed.'),
                 'cold': ('I’d add “defrost before use” to the instructions.', 'I’d wear oven gloves to unpack that fridge.'),
                 'music': ('I’d check what’s rattling in there before the next concert.', 'That might explain the extra percussion.')}
    return anchor + '! ' + _vary(memory, *lines[kind], key='IELTS surprise location ' + kind + language)


_HERB = re.compile(r'\b(?:укроп|петрушка|мята|базилик|кинза|розмарин|тимьян|dill|parsley|mint|basil|cilantro|rosemary|thyme)\b', re.I)
_MOW = re.compile(r'\b(?:косить|кошу|косим|покос|стриг\w*|mow(?:ing)?|mowed|mows)\b', re.I)
_DISH = re.compile(r'\b(?:суп|салат|соус|омлет|пицц[ау]|soup|salad|sauce|omelette|pizza)\b', re.I)


def garden_menu(answer, language):
    herb, dish = _HERB.search(answer), _DISH.search(answer)
    # "Когда хочу зелени, иду косить" describes a routine actually performed.
    assertion = re.sub(r'\b(?:когда хочу|when i want)\b', '', answer, flags=re.I)
    if not (herb and dish and _MOW.search(answer)) or _UNCERTAIN.search(assertion):
        return None
    if not re.search(r'\b(?:газон\w*|грядк\w*|lawn|grass|garden)\b', answer, re.I):
        return None
    if language == 'ru':
        return f'{herb[0].capitalize()}, {dish[0]}, газонокосилка. На третьем пункте рецепта я бы позвонил повару.'
    return f'{dish[0].capitalize()} with freshly mown {herb[0].lower()}. For once the mower belongs in the recipe.'
