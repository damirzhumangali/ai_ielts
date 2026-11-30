"""Reuse the roles, consequences and constraints in a learner's account as comic material."""
import re

from conversation import _vary


_TIME_COST = re.compile(r"\b(?:wast\w*|los(?:e|ing)|lost|spen[dt]|took up|пропада\w*|трат\w*|уходи\w*|теря\w*|съеда\w*)\b"
                        r"[^.!?]{0,52}\b(?:minutes?|hours?|break|morning|evening|time|час\w*|минут\w*|перерыв\w*|вечер\w*|утро|врем\w*)\b", re.I)
_WAIT = re.compile(r"\b(?:queues?|queuing|standing in line|waiting (?:in line|for [^.,!?]{2,22})|"
                   r"очеред\w*|ожидани\w*|пробк\w*)\b", re.I)
_MEASURE = re.compile(r"\b((?:\d+|\w+(?:ty|teen)|one|two|three|four|five|six|seven|eight|nine|ten|half|"
                      r"два|две|три|четыре|пять|семь|десять|двадцать|полчаса) ?(?:minutes?|hours?|days?|"
                      r"минут\w*|час\w*|дн\w*))\b", re.I)
_GAME_RESULT = re.compile(r"\b(?P<who>(?:(?:a|the|my|our) (?:[a-z'-]+ ){0,2}[a-z'-]+|he|she|they|i|we)) "
                          r"(?P<won>beat|outplayed|defeated|overtook|outscored|won against) "
                          r"(?P<whom>(?:all of )?(?:us|me|them|everyone|both of us|the whole team))\b|"
                          r"\b(?P<who_ru>(?:[а-яё-]+ ){0,1}(?:бабушка|дедушка|сосед\w*|подруга|сестра|брат|я|мы|она|он)) "
                          r"(?:обыграл[аи]?|перегнал[аи]?|опередил[аи]?|обош[её]л|обошла) "
                          r"(?P<whom_ru>(?:нас|меня|всех|их)(?: всех)?)\b", re.I)
_FIRST = re.compile(r"\b(?P<who>(?:the|my|our) (?:[a-z'-]+ ){0,1}[a-z'-]+|[a-z]+) "
                    r"(?P<verb>guess(?:ed)?|finish(?:ed)?|solv(?:ed|e)|found|spot(?:ted)?|reach(?:ed)?|answer(?:ed)?|"
                    r"заметил[аи]?|угадал[аи]?|наш[её]л|нашла|решил[аи]?|дош[её]л|ответил[аи]?) "
                    r"(?P<object>[^.,!?;]{1,48}?) (?:first|before (?:me|us|everyone else)|перв\w*)\b", re.I)
_SENSORY = re.compile(r"\b(?:smells? (?:of|like)|tastes? (?:of|like)|is stained with|is covered in) "
                      r"(?P<en>[^.!?;]{2,40})|\bпахн[еу]т (?P<ru>[^.!?,;]{2,45})", re.I)
_ACCIDENT = re.compile(r"\b(?:leak\w*|spil(?:t|led)|soak\w*|stain\w*|flood\w*|прот[её]к\w*|разлил\w*|"
                       r"пролил\w*|намок\w*|испачка\w*|порва\w*|промок\w*)\b", re.I)
_ORDINARY_OBJECT = re.compile(r"\b(?:my |the |даже |мой |моя |мо[её] )?(notebook|journal|bag|backpack|"
                              r"shirt|coat|desk|shoes|books?|пальто|блокнот\w*|книг[ауеи]|дневник\w*|"
                              r"рюкзак\w*|сумк[ауеи]|куртк[ауеи]|тетрад\w*|рубашк[ауеи])\b", re.I)
_STORE = re.compile(r"\b(?:put|keep|pack|carry|store|stash|wrap|держу|ставлю|ношу|кладу|упаковываю|храню) "
                    r"(?:it|them|the \w+|его|е[её]|их) (?:inside|in|into|в) (?P<where>[^.!?,;]+)", re.I)
_CHANGE = re.compile(r"\b(?:now|since then|these days|after that|ever since|теперь|с тех пор|после этого)\b", re.I)
_IF = re.compile(r"^(?:if |suppose |imagine |если |представь )", re.I)
_NEGATED = re.compile(r"\b(?:never|didn't|did not|не|никогда не)\s+$", re.I)
_CAUSE = re.compile(r"\b(?:because|so that|which means|in order to|so (?:I|we) (?:can|could)|"
                   r"потому что|чтобы|так как|из-за того что)\b", re.I)
_SUBSTITUTE = re.compile(r"\b(?:instead of|rather than|вместо(?: того чтобы)?) (?P<old>[^.,;!?]{2,55}?)"
                         r"(?=,|\s+(?:я|мы|I|we)\b|[.!?;]|$)", re.I)
_TRADEOFF = (
    (r"\b(?:no room|no space|(?:flat|room|house|kitchen) is (?:tiny|too small)|won't fit|"
     r"мало места|нет места|тесно|не помеща\w*)\b",
     "С таким дефицитом места у тебя скоро даже свободный угол будет по записи.",
     "At this rate the last square metre in your place will need its own booking system."),
    (r"\b(?:cheaper|expensive|save money|costs? (?:too much|less)|дорого|дешевле|эконом\w*|"
     r"не (?:платить|тратиться)|сэконом\w*)\b",
     "Твой кошелёк, похоже, полноправный участник этого решения. У кого из вас последнее слово?",
     "Sounds like your wallet got a vote on that one. Does it always get the final say?"),
    (r"\b(?:nois[ey]|too loud|тонк\w* стен\w*|шум\w*|разбуд\w*|не мешать|wake (?:the|my)|"
     r"can hear (?:me|us)|(?:people|neighbou?rs) can hear)\b",
     "Получается, у твоего занятия есть ещё и слушатели по соседству. Абонемент им выдали автоматически?",
     "Sounds like the people next door got tickets to your activity without even booking."),
    (r"\b(?:too far|far away|farther|long commute|далеко|дальше|ближе|closer to|nearer to)\b",
     "Ты, похоже, выбираешь ещё и ногами. Какое расстояние могло бы тебя переубедить?",
     "So your feet get a say in that decision too. How far would be one trip too many?"),
)
_TRADEOFF = [(re.compile(p, re.I), ru, en) for p, ru, en in _TRADEOFF]
_ROUTINE = re.compile(r"\b(?:every (?:morning|night|day|week\w*|[a-z]+day)|each (?:morning|night|day|week\w*)|"
                      r"по (?:утрам|вечерам|выходным|[а-яё]+ам)|кажд(?:о[ею]|ую|ый) (?:утро|вечер|день|недел\w*|[а-яё]+цу))\b", re.I)
_PERSON = re.compile(r"\b(?:my |our |the )(grandmother|grandfather|mother|father|daughter|son|mum|dad|brother|sister|"
                     r"cousin|neighbou?r|colleague|roommate|teacher|manager|wife|husband|driver|passengers?|customers?)\b|"
                     r"\b(бабушк[аи]|дедушка|дед|мама|папа|дочь|сын|сосед[аи]?|сестра|брат|коллега|начальник|"
                     r"учитель|жена|муж|водитель|пассажир\w*)\b", re.I)
_AUDIENCE = re.compile(r"\b(?:clapp\w*|applaud\w*|joined in|sang along|похлопа\w*|зааплодир\w*|"
                       r"аплодир\w*|подпева\w*|подхватил\w*)\b", re.I)
_SOCIAL = re.compile(r"\b(?:invited|joined|took turns|take turns|shared|пригласи\w*|присоедини\w*|по очереди|поделил\w*)\b", re.I)
_OBLIGATION = re.compile(r"\b(?:ended up|had to|was supposed to|got stuck|в итоге|пришлось|застрял[аи]?|"
                         r"в конце концов|закончилось тем что)\s+(?P<outcome>[^.!?;]+)", re.I)
_VEHICLE = re.compile(r"\b(?:bus|tram|train|ferry|taxi|автобус|трамвай|поезд|паром|такси)\b", re.I)
_ARRIVED = re.compile(r"\b(?:pulled (?:in|up|away)|came|passed|arrived|went by|left|"
                      r"приш[её]л|под[ъь]ехал|прибыл|проехал|приехал|уехал|отош[её]л)\b", re.I)
_STAYED = re.compile(r"\b(?:я |мы |I |we )(?:(?:решил[аи]?|decided) )?(?:остал(?:ся|ась|ись)|остаться|"
                     r"пропустил[аи]?|не сел[аи]?|продолжил[аи]?|stayed|to stay|didn't (?:get on|board)|"
                     r"let it (?:go|pass)|kept (?:waiting|watching))\b", re.I)
_PASSENGER = re.compile(r"\b(?:(?:i|we) (?:(?:always|usually|still|then) )?(?:take|took|rode|boarded|get on|got on|missed|caught)|"
                        r"(?:я|мы) (?:с[её]л[аи]?|сели|езди\w*|ехал\w*|доехал\w*|поехал\w*|успел\w* на))\b", re.I)


def without_passing_vehicle(phrase):
    if _ARRIVED.search(phrase) and not _PASSENGER.search(phrase):
        return _VEHICLE.sub("", phrase)
    return phrase


def _words(fragment, limit=8):
    fragment = fragment.strip(" ,.;:!?")
    return fragment if 0 < len(fragment.split()) <= limit else ""


def _your_words(fragment):
    fragment = re.sub(r"\b(?:my|our)\b", "your", fragment, flags=re.I)
    return re.sub(r"^(?:A|An|The|Your)\b", lambda m: m[0].lower(), fragment)


def compose(answer, previous_answer, language, memory):
    """Return an independently meaningful reaction, or let another dialogue move speak."""
    text = answer.strip().replace("’", "'")
    if not text or _IF.match(text):
        return ""
    ru = language == "ru"
    def choose(key, *options):
        return _vary(memory, *options, key="IELTS story event " + language + " " + key)

    vehicle, stayed = _VEHICLE.search(text), _STAYED.search(text)
    if vehicle and stayed and _ARRIVED.search(text):
        purpose = re.sub(r"^(?:\s*[,—:.-]?\s*(?:ждать|посмотреть|to wait|to see|to watch)\b)?[, ]*",
                         "", text[stayed.end():], flags=re.I).strip(" .?!")
        if _words(purpose, 11):
            return (f"У транспорта своё расписание, а у тебя важнее «{purpose}». Чем закончилось ожидание?"
                    if ru else f"Let the {vehicle[0].lower()} do its thing. You stayed for “{purpose}”. Was it worth the wait?")
        return ("У транспорта своё расписание. Ты явно ему не подчиняешься. Что тебя задержало?"
                if ru else f"The {vehicle[0].lower()} had places to be. What made you decide to stay?")
    outcome = _GAME_RESULT.search(text) or _FIRST.search(text)
    if outcome and not _NEGATED.search(text[:outcome.start()]):
        if outcome.re is _GAME_RESULT:
            who = outcome["who_ru"] or _your_words(outcome["who"])
            if who.lower() in {"i", "we", "я", "мы"}:
                return ("Вот это заявка. Противники хотя бы успели познакомиться перед твоей победой?"
                        if ru else "I hope your opponents had time for introductions before you sent them home.")
            time = _MEASURE.search(text[outcome.end():])
            if time:
                return (f"«{time[0]}» — и всё? Похоже, вам достался мастер-класс под видом игры."
                        if ru else f"{time[0].capitalize()}? That's a masterclass disguised as a friendly game. Did {who} offer a rematch?")
            return (f"После «{outcome[0]}» я бы на твоём месте первым делом попросил реванш." if ru else
                    f"You invited competition and got a lesson from {who}. Did anybody dare ask for a rematch?")
        who, obj = outcome["who"], outcome["object"]
        if who.lower() not in {"i", "we", "you", "я", "мы", "ты"} and _words(obj):
            return ("У тебя появился соперник, пока ты даже не объявлял соревнование. Пришлось делить победу?"
                    if ru else f"Sounds like {_your_words(who)} beat you to it. Were you still working on {_your_words(obj)}?")
    wait, cost = _WAIT.search(text), _TIME_COST.search(text)
    if wait and cost:
        if ru:
            return choose("waiting", f"«{wait[0]}» — у тебя там вторая работа? Ещё и расплачиваться собственным временем.",
                          "Если за это платят минутами твоего дня, тариф грабительский. Сколько времени удаётся вернуть?")
        return choose("waiting", f"Sounds like “{wait[0]}” was billing you in minutes. I'd want an itemised receipt.",
                      "Your time was the hidden charge there. How much of your day have you won back?")
    smell = _SENSORY.search(text)
    if smell and (_ACCIDENT.search(text) or _ACCIDENT.search(previous_answer)):
        # A new smell acquired by an everyday object is the punchline. Do not
        # infer that the speaker likes the smell or that an accident hurt anyone.
        subject = _ORDINARY_OBJECT.search(text[smell.end():]) or _ORDINARY_OBJECT.search(text[smell.start():])
        if not subject:
            nearby = list(_ORDINARY_OBJECT.finditer(text[:smell.start()]))
            subject = nearby[-1] if nearby else None
        if subject:
            scent = re.split(r"\s+(?:даже|теперь|мой|моя|after|even|now|all day)\b", smell["ru"] or smell["en"], maxsplit=1, flags=re.I)[0]
            if _words(scent, 4):
                return (f"Теперь «{subject[1]}» можно узнать с закрытыми глазами. Запах авторский!"
                        if ru else f"At least you'd recognise your {subject[1]} with your eyes closed. Is {scent} its permanent signature scent now?")
    storage = _STORE.search(text)
    if storage and _CHANGE.search(text) and _ACCIDENT.search(previous_answer):
        container = re.split(r"\s+(?:и|чтобы|and|so|to keep|before|until|до)\b", storage["where"], maxsplit=1, flags=re.I)[0]
        if _words(container, 5):
            return (f"«{container}» после такого — уже штатная служба спасения. Содержимое теперь ездит под охраной."
                    if ru else f"After that mishap, {container} deserves a job title. Head of security?")
    if cause := _CAUSE.search(text):
        reason = text[cause.end():].split(".")[0]
        for pattern, russian, english in _TRADEOFF:
            if pattern.search(reason):
                return russian if ru else english
    person = _PERSON.search(text)
    if person and _AUDIENCE.search(text):
        return (f"Ну всё, «{person[0]}» — это уже твоя публика. Когда успели открыть фан-клуб?"
                if ru else f"Looks like {person[0].lower().replace('my ', 'your ')} started your fan club. Any requests for an encore?")
    if person and _SOCIAL.search(text) and _ROUTINE.search(text):
        timing = _ROUTINE.search(text)[0]
        return (f"«{timing}» и «{person[0]}» — у вас уже почти клуб по расписанию. Кто отвечает за его сбор?"
                if ru else f"{timing.capitalize()} with {person[0].lower().replace('my ', 'your ')} sounds more like a standing appointment. Who keeps it going?")
    if old := _SUBSTITUTE.search(text):
        alternative = _words(old["old"], 6)
        if alternative and not _NEGATED.search(text[:old.start()]):
            return (f"«{alternative}» у тебя теперь на скамейке запасных. Что должно случиться, чтобы ты вернулся к прежнему варианту?"
                    if ru else f"Sounds like “{alternative}” is on the substitutes' bench. What would it take for you to bring it back?")
    if result := _OBLIGATION.search(text):
        consequence = _words(result["outcome"], 11)
        if consequence:
            return (f"«{consequence}» — как тебе такое незапланированное продолжение? В следующий раз согласишься на ту же роль?"
                    if ru else f"“{consequence}” sounds like the fine print you didn't get to read first. Would you sign up for it again?")
    return ""
