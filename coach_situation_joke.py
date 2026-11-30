"""Compose a short IELTS aside when both a concrete subject and its role are evident."""
import re

from conversation import _vary


def _rx(pattern):
    return re.compile(pattern, re.I)


# Caution applies to the whole turn, even when another sentence mentions a toy or a pet.
_SERIOUS = _rx(r"\b(?:died|dying|death|dead|put (?:him|her|it|my \w+) down|put to sleep|hit by|run over|hospital\w*|surg\w*|cancer|funeral|griev\w*|abuse\w*|bully\w*|bitten|attacked|injur\w*|hurt|sick|ill|scared|afraid|mourning|grief|bereavement|evicted|laid off|lost (?:my|our|his|her) (?:job|home|father|mother)|stolen|fired|bankrupt|homeless|allerg\w*|"
               r"умер\w*|погиб\w*|усып\w*|смерт\w*|похорон\w*|больниц\w*|боле\w*|болен|забол\w*|травм\w*|болит|боюсь|страшно|напал\w*|укус\w*|украл\w*|увол\w*|аллерг\w*)\b")
_DENIAL = _rx(r"\b(?:never|no|not|nothing|without|didn't|doesn't|don't|wouldn't|couldn't|can't|hardly|hate[ds]?|dislike[ds]?|не|нет|никогда|без|ненавижу|терпеть не могу)\b")
_HYPOTHETICAL = _rx(r"\b(?:if|might|could|would|suppose|wish|если|вдруг|может быть|хотелось бы)\b")
_PET = (
    (r"(?:cats?|kitt(?:en|y|ies)s?|кот(?:ы|а|ов|у|ёнок|ята)?|кош(?:ка|ки|ку|ек|кой))", "cat", "кот"),
    (r"(?:dogs?|pupp(?:y|ies)|собак\w*|п[её]с|пса|щен\w+)", "dog", "пёс"),
    (r"(?:parrots?|budgies?|cockatiels?|попуга\w+)", "parrot", "попугай"),
    (r"(?:rabbits?|bunn(?:y|ies)|кролик\w*)", "rabbit", "кролик"),
    (r"(?:hamsters?|хомяк\w*|хомяч\w*)", "hamster", "хомяк"),
    (r"(?:sparrows?|вороб(?:е[йь]|ь[яёиую]|ь[её]в|ьям))", "sparrow", "воробей"),
    (r"(?:squirrels?|бел(?:ка|ки|ок|ку|кой))", "squirrel", "белка"),
)
_SPORT = (
    (r"boxing|box(?:er|ers)|fights?|бокс\w*|бои", "ringside tickets", "билеты к рингу", "the fights", "бои"),
    (r"(?:ice )?hockey|хокке\w+", "hockey skates", "хоккейные коньки", "hockey", "хоккей"),
    (r"(?:table )?tennis|теннис\w*", "tennis racket", "теннисную ракетку", "tennis", "теннис"),
    (r"badminton|бадминтон\w*", "shuttlecock", "волан", "badminton", "бадминтон"),
    (r"soccer|football|футбол\w*", "football boots", "бутсы", "football", "футбол"),
    (r"basketball|баскетбол\w*", "basketball", "баскетбольный мяч", "basketball", "баскетбол"),
    (r"volleyball|волейбол\w*", "volleyball net", "волейбольную сетку", "volleyball", "волейбол"),
)
_QUIT = _rx(r"\b(?:quit|gave up|stopped|lost interest in|бросил[аи]?|перестал[аи]?|разлюбил[аи]?)\b")
_FORMER = _rx(r"\b(?:used to|once (?:liked|loved|played|watched)|раньше|когда-то)\b")
_FINISHED = _rx(r"\b(?:no longer|anymore|any more|not any more|now I don't|больше не|теперь (?:уже )?не(?:т)?|сейчас (?:уже )?не(?:т)?|перестал\w*)\b")
_VIEW = _rx(r"\b(?:watche?[ds]?|watching|go (?:to|for)|смотр\w*|хож\w*|ходил\w*)\b")
_ITEM = (
    (r"coffee mugs?|tea cups?", "cup", "кружка"),
    (r"phone (?:case|cover)", "phone case", "чехол"),
    (r"keys?|ключ(?:и|ей|ом|ик)?", "keys", "ключи"),
    (r"wallet|кошел[её]к|бумажник\w*", "wallet", "кошелёк"),
    (r"(?:mobile |cell )?phone|телефон\w*", "phone", "телефон"),
    (r"(?:earbuds?|headphones|наушник\w*)", "headphones", "наушники"),
    (r"umbrella|зонт\w*", "umbrella", "зонт"),
    (r"backpack|rucksack|рюкзак\w*", "backpack", "рюкзак"),
    (r"(?:bus |train )?ticket|билет\w*", "ticket", "билет"),
    (r"mug|cup|кружк\w*|чашк\w*", "cup", "чашка"),
    (r"coffee|кофе", "coffee", "кофе"),
    (r"tea|чай", "tea", "чай"),
    (r"book|книг\w*", "book", "книга"),
    (r"notebook|блокнот\w*", "notebook", "блокнот"),
    (r"guitar|гитар\w*", "guitar", "гитара"),
    (r"bike|bicycle|велосипед\w*", "bike", "велосипед"),
)
_EVENT = _rx(r"\b(?:(?P<lost>lost|misplaced|left behind|forgot|потерял[аи]?|забыл[аи]?|посеял[аи]?)|"
             r"(?P<bought>bought|purchased|picked up at (?:a|the) shop|купил[аи]?|приобр[её]л[аи]?)|"
             r"(?P<dropped>dropped|spilled|spilt|уронил[аи]?|пролил[аи]?|разлил[аи]?))\b")
_OBJECT_PREFIX = _rx(r"\s*(?:(?:all|my|the|our|some|a|an|his|her|old|new|house|spare|car|red|blue|little|"
                     r"свои|свой|свою|мой|мою|стар\w+|нов\w+|запасн\w+|красн\w+|син\w+)\s+){0,4}$")
# The object's ordinary job provides the other half of the nickname joke.
_NAME_PROPS = (
    ("boat", "лодка", r"boat|лодк[ау]", "going out on the water", "выходить на воду"),
    ("bike", "велосипед", r"bike|bicycle|велосипед", "pumping up the tyres", "подкачивать шины"),
    ("car", "машина", r"car|машин[ау]", "filling up the tank", "заправлять бак"),
    ("guitar", "гитара", r"guitar|гитар[ау]", "tuning the strings", "настраивать струны"),
    ("plant", "растение", r"plant|растение", "getting the watering can out", "браться за лейку"),
    ("robot", "робот", r"robot|робот[а]?", "looking for the power switch", "искать кнопку включения"),
    ("kettle", "чайник", r"kettle|чайник", "putting the water on for tea", "кипятить воду для чая"),
    ("toaster", "тостер", r"toaster|тостер", "putting the bread in", "поджаривать хлеб"),
    ("chair", "стул", r"chair|стул|кресло", "taking a seat", "садиться"),
    ("printer", "принтер", r"printer|принтер", "loading the paper tray", "загружать бумагу"),
    ("vacuum", "пылесос", r"(?:robot )?vacuum|пылесос", "cleaning the floor", "собирать пыль"),
    ("cat", "кот", r"cat|кот[а]?|кошк[ау]", "filling the food bowl", "насыпать корм"),
    ("dog", "пёс", r"dog|собак[ау]|пса|п[её]с", "getting the lead out", "доставать поводок"),
    ("parrot", "попугай", r"parrot|попуга[йя]", "putting out the birdseed", "насыпать зерно"),
)
_PROP_BY_NOUN = _rx(r"\b(?:" + "|".join("(?P<p" + str(i) + ">" + row[2] + ")" for i, row in enumerate(_NAME_PROPS)) + r")\b")
_NAMING = _rx(r"\b(?:named|nicknamed|christened|dubbed|calls?|called|назвал[аи]?|"
              r"прозвал[аи]?|окрестил[аи]?|зов[её]м|называем|называют)\s+")
_NAME_MOD = _rx(r"(?:(?:the|my|our|his|her|old|noisy|little|swivel|office|pet|"
                r"наш[уиа]?|мо[йюи]|сво[йюи]|этот|эту|нашег[оа]|стар\w*|шумн\w*|маленьк\w*|офисн\w*)\s+)*")
_QUOTED_NAME = re.compile(r"""[«“"'‘]([\w][\w ‘'-]{0,54})[»”"'’]""")
_PLAIN_NAME = re.compile(r"([A-ZА-ЯЁ][\w'-]*(?: [A-ZА-ЯЁ][\w'-]*){0,3})\b")
_GRAND_NAME = _rx(r"\b(?:sir|lady|king|queen|lord|count|captain|commander|admiral|general|duke|majesty|"
                  r"капитан\w*|генерал\w*|адмирал\w*|майор\w*|корол[ььяев]\w*|лорд\w*|величеств\w*|граф\w*)\b")
_FLIGHT_NAME = _rx(r"\b(?:air|jet|flight|wings?|takeoff|force one|авиа\w*|рейс\w*|л[её]тн\w*|борт\w*)\b")


def nickname_scene(text, ru):
    """Find a naming event with a concrete referent and the actual sobriquet."""
    for verb in _NAMING.finditer(text):
        tail = text[verb.end():]
        target = _PROP_BY_NOUN.match(tail, _NAME_MOD.match(tail).end())
        if target:
            label = tail[target.end():].lstrip()
        else:
            pronoun = re.match(r"(?:it|его|е[её])\s+", tail, re.I)
            if not pronoun:
                continue
            # A single named prop as the subject of the preceding clause is
            # stronger evidence than merely being mentioned somewhere nearby.
            lead = text[:verb.start()].strip(" ,.")
            lead = re.sub(r"(?:[.,;]\s*|\s+)(?:so |и |так что )?(?:we|i|they|мы|я|они)\s*$", "", lead, flags=re.I)
            previous = re.split(r"[.!?;]\s*", lead.strip(" ,."))[-1]
            candidates = list(_PROP_BY_NOUN.finditer(previous))
            if len(candidates) != 1 or not _NAME_MOD.fullmatch(previous[:candidates[0].start()]):
                continue
            target, label = candidates[0], tail[pronoun.end():]
        named = _QUOTED_NAME.match(label) or _PLAIN_NAME.match(label)
        if not named or re.search(r"\b(?:after |in hono[u]?r of |в честь )", label, re.I):
            continue
        quoted = label[0] in "«“\"'‘"
        if not quoted and not re.match(r"(?:[,.!?;]|$|\s+(?:because|afterwards|when|потому|за то|когда)\b)", label[named.end():], re.I):
            continue
        name = named[1].strip()
        if len(name.split()) > 6 or name.casefold() in {"it", "him", "her", "the", "true", "это", "так", "его", "её"}:
            continue
        obj, noun, _, work, job = _NAME_PROPS[int(target.lastgroup[1:])]
        noun = {"кошку":"кошка", "кошка":"кошка", "собаку":"собака", "собака":"собака",
                "кресло":"кресло"}.get(target[0].casefold(), noun)
        if _GRAND_NAME.search(name):
            lines = ((f"{noun.capitalize()} «{name}»! Я бы сначала отдал честь, а уже потом стал {job}.",
                      f"{noun.capitalize()} «{name}» теперь старший по званию. Прежде чем {job}, я бы доложил о прибытии.")
                     if ru else (f"A {obj} called {name}? I'd salute before {work}.",
                                 f"Permission to start {work}, {name}? First time I've reported to a {obj}."))
        elif _FLIGHT_NAME.search(name):
            lines = ((f"{noun.capitalize()} «{name}»! Теперь без разрешения диспетчера страшно даже {job}.",
                      f"{noun.capitalize()} «{name}» явно требует посадочный талон. И это только чтобы {job}.")
                     if ru else (f"A {obj} called {name}? I'd check with air traffic control before {work}.",
                                 f"A {obj} called {name}. I didn't realise {work} required a boarding pass."))
        else:
            lines = ((f"{noun.capitalize()} «{name}»! Теперь фраза «пора {job}» звучит как вызов по спецсвязи. Позывной — «{name}».",
                      f"{noun.capitalize()} «{name}» явно ждёт команды. Перед тем как {job}, я бы передал по рации «{name}, приём».")
                     if ru else (f"A {obj} called {name}? I'd be on the radio before {work}. “Come in, {name}.”",
                                 f"Call sign {name}, standing by for {work}. That's quite a posting for a {obj}."))
        question = f"Как прижилось имя «{name}»?" if ru else f"How did the name {name} stick?"
        return "name " + obj, lines, question
    return None


def _find(table, text):
    matches = ((re.search(r"\b(?:" + row[0] + r")\b", text, re.I), row[1:]) for row in table)
    return min(((m, values) for m, values in matches if m), key=lambda entry: entry[0].start(), default=(None, ()))


_PET_ACTION = _rx(r"\b(?:wake(?:s|d)? (?:me|us|everyone) up|woke (?:me|us) up|будит (?:меня|нас)|меня будит|разбуди(?:л[аи]?|ла) меня)\b")
_PET_PREFIX = _rx(r"(?:\b(?:my|our|мой|моя|мои|наш[аи]?)|"
                  r"\b(?:like[ds]?|love[ds]?|adore[ds]?|fond of|have|had|keep|feed|fed|feeding|кормлю|кормить|подкармливаю|люблю|любил[аи]?|обожаю|нравятся|нравится|у меня (?:есть|жив[её]т)|мы завели))"
                  r"(?:\s+(?:my|our|the|a|an|all|these|those|little|old|black|маленьк\w*|сво\w*))?\s*$")
_COMPARE = _rx(r"\b(?:prefer|предпочитаю)\s+(?P<left>[^,.;!?]{1,40}?)\s+(?:to|over|а не|вместо)\s+(?P<right>[^,.;!?]{1,40})")
_TRANSPORT = ((r"bikes?|bicycles?|cycling|велосипед\w*", "bike", "велосипед"),
              (r"trains?|rail|поезд\w*|электричк\w*", "train", "поезд"),
              (r"bus(?:es)?|автобус\w*", "bus", "автобус"),
              (r"tram(?:s)?|трамва\w*", "tram", "трамвай"),
              (r"cars?|driving|машин\w*", "car", "машина"))


def _pet_affinity(text, pet):
    if not pet:
        return False
    return bool(_PET_PREFIX.search(text[:pet.start()]) or re.match(r"\s+(?:are my favou?rite|мне нравятся)", text[pet.end():], re.I))


def _comparison(text, ru):
    match = _COMPARE.search(text)
    if not match:
        return None
    _, left = _find(_TRANSPORT, match["left"])
    _, right = _find(_TRANSPORT, match["right"])
    if not left or not right or left == right or "bike" not in (left[0], right[0]):
        return None
    other_en, other_ru = right if left[0] == "bike" else left
    # The timetable joke is specific to pedal power versus scheduled public transport.
    if other_en not in ("bus", "train", "tram"):
        return None
    if ru:
        return ("bike-or-transit", (f"Велосипед хотя бы не уедет по расписанию за секунду до меня. А вот {other_ru} — вполне.",
                                    f"В дуэте «велосипед и {other_ru}» только один участник готов подождать, пока я завяжу шнурки."),
                f"Когда в твоём случае всё-таки выигрывает {right[1]}?")
    return ("bike-or-transit", (f"My bike would at least wait for me to tie my shoes. I wouldn't try that with the {other_en}.",
                                f"I could miss the {other_en} by ten seconds. Missing my own bike would take real talent."),
            f"When would you pick the {right[0]} instead?")


# The action must belong to the learner (or their group). A place name alone is
# insufficient: a library can be where someone reads, draws, or plays a game.
_ACTOR_ACTION = _rx(r"\b(?:i|we|я|мы)\s+(?:(?:usually|sometimes|often|always|mostly|really|still|"
                    r"love to|like to|enjoy|love|like|обычно|иногда|часто|люблю|любим)\s+){0,3}"
                    r"(?P<verb>play(?:ed|ing)?|read(?:ing)?|cook(?:ed|ing)?|bak(?:e[d]?|ing)|mak(?:e|ing)|made|"
                    r"eat(?:ing)?|ate|order(?:ed|ing)?|draw(?:ing)?|drew|sketch(?:ed|ing)?|paint(?:ed|ing)?|"
                    r"(?:take|took|taking) (?:photos|pictures)(?: of)?|photograph(?:ed|ing)?|writ(?:e|ing)|wrote|knit(?:ted|ting)?|"
                    r"игра(?:ю|ем|ть|ли?|ла)|чита(?:ю|ем|ть|ли?|ла)|готов(?:лю|им|ить|ил[аи]?)|пеку|печ[её]м|"
                    r"ем|едим|есть|заказыва(?:ю|ем|ть)|рису(?:ю|ем)|рисовать|фотографир(?:ую|уем|овать)|"
                    r"пишу|пишем|писать|вяжу|вяжем|вязать)\b")
_VENUES = (
    (r"librar(?:y|ies)|библиотек\w*", "library", "библиотека"),
    (r"caf[ée]s?|coffee shop|кофейн\w*|кафе", "café", "кафе"),
    (r"bookshop|bookstore|книжн\w+ магазин\w*", "bookshop", "книжный магазин"),
    (r"parks?|парк\w*", "park", "парк"),
)
_GAME = (
    (r"chess|шахмат\w*", "chess", "шахматы", "checkmate", "мат"),
    (r"cards|карты|покер\w*|poker|bridge", "cards", "карты", "shuffle", "тасовка"),
    (r"domino(?:es|s)?|домино", "dominoes", "домино", "tiles", "костяшки"),
    (r"(?:board|tabletop) games?|настол\w*(?: игр\w*)?", "board games", "настолки", "rules", "правила"),
    (r"checkers|draughts|шашк\w*", "checkers", "шашки", "pieces", "шашки"),
)
_READING = ((r"novels?|роман\w*", "novels", "романы"), (r"comic(?: book)?s?|комикс\w*", "comics", "комиксы"),
            (r"books?|книг\w*", "books", "книги"), (r"newspapers?|газет\w*", "newspapers", "газеты"),
            (r"biograph\w*|биограф\w*", "biographies", "биографии"),
            (r"poetry|poems?|стих\w*", "poetry", "стихи"), (r"stories|рассказ\w*", "stories", "рассказы"))
_KITCHEN = ((r"soups?|суп\w*", "soup", "суп"), (r"cakes?|торт\w*", "cake", "торт"),
            (r"pies?|пирог\w*", "pie", "пирог"), (r"bread|хлеб\w*", "bread", "хлеб"),
            (r"pasta|макарон\w*|паст[ау]", "pasta", "паста"), (r"pancakes?|блин\w*", "pancakes", "блины"),
            (r"dumplings?|пельмен\w*", "dumplings", "пельмени"), (r"pizzas?|пицц\w*", "pizza", "пицца"))
_INSTRUMENT = ((r"guitars?|гитар\w*", "guitar", "гитара"), (r"violins?|скрип\w*", "violin", "скрипка"),
               (r"drums?|барабан\w*", "drums", "барабаны"), (r"piano|пианино|роял\w*", "piano", "пианино"))
_ART = ((r"portraits?|портрет\w*", "portraits", "портреты"), (r"landscapes?|пейзаж\w*", "landscapes", "пейзажи"),
        (r"poems?|poetry|стих\w*", "poetry", "стихи"), (r"songs?|песн\w*", "songs", "песни"),
        (r"stories|рассказ\w*", "stories", "рассказы"), (r"socks?|носк\w*", "socks", "носки"),
        (r"scar(?:f|ves)|шарф\w*", "scarves", "шарфы"))
_SIGHT = ((r"buildings?|здани\w*", "buildings", "здания"), (r"bridges?|мост\w*", "bridges", "мосты"),
          (r"(?:street )?signs|вывес\w*", "signs", "вывески"), (r"trees|дерев\w*", "trees", "деревья"),
          (r"birds|птиц\w*", "birds", "птицы"), (r"landscapes|пейзаж\w*", "landscapes", "пейзажи"),
          (r"sunsets?|закат\w*", "sunsets", "закаты"), (r"flowers|цвет\w*", "flowers", "цветы"))
_DET = _rx(r"^(?:(?:a|an|the|my|our|some|short|little|old|new|homemade|fresh|в|на|свои|свою|наш\w*|коротк\w*|домашн\w*)\s+)*")
_BOUND = _rx(r"[,;.!?]|\b(?:with|for|from|at|in|near|by|before|after|every|on|because|while|and|but|when|"
             r"после|перед|из|для|когда|чтобы|потому|с|и|но|по|в|на|у)\b")
_AT = _rx(r"\b(?:in|at|near|inside|на|в|около)\s+(?:(?:the|an?|my|our|local|nearby|quiet|corner|school|маленьк\w*|местн\w*|школьн\w*|наш\w*)\s+){0,3}$")
_QUOTE_OR_WISH = _rx(r"[\"“«]|\b(?:said|asked|told|говорил\w*|сказал\w*|мечтаю|hope|wish)\b")


def _direct_object(tail):
    raw = _DET.sub("", tail.strip(), count=1)
    return _BOUND.split(raw, maxsplit=1)[0].strip()


def _object(table, phrase, graph_category=None):
    found, values = _find(table, phrase)
    if found and found.start() == 0 and found.end() == len(phrase):
        return values
    # Local noun taxonomy expands the English vocabulary without treating a
    # place downstream of the verb as the object of the activity.
    if graph_category and re.fullmatch(r"[a-z]+(?: [a-z]+)?", phrase, re.I):
        from lexical_reasoning import is_kind
        if is_kind(phrase, graph_category):
            return phrase, phrase
    return ()


def _venue(text):
    for pattern, en, ru in _VENUES:
        for found in re.finditer(r"\b(?:" + pattern + r")\b", text, re.I):
            if _AT.search(text[:found.start()]):
                return en, ru
    return "", ""


_PURPOSE = _rx(r"\b(?P<actor>i|we|я|мы)\s+(?:(?:often|sometimes|обычно|иногда)\s+)?"
               r"(?:go|meet|gather|head|like going|хожу|ходим|собираемся)\s+"
               r"(?P<where>(?:at|to|in|в|на)\s+(?:[\w-]+\s+){0,4}(?:caf[ée]|coffee shop|bookshop|bookstore|library|park|"
               r"кафе|кофейне|кофейню|библиотеке|библиотеку|парке|парк))[, ]+"
               r"(?:to|in order to|чтобы)\s+")
_START_LOCATION = _rx(r"^\s*(?:sometimes |usually |often |on .*?, |иногда |обычно )?(?:at|in|inside|near|на|в|около)\b")


def _activity_scene(text, ru):
    if _QUOTE_OR_WISH.search(text):
        return None
    actions = list(_ACTOR_ACTION.finditer(text))
    if len(actions) == 1:
        action = actions[0]
        tail = text[action.end():]
        preface = re.split(r"[.!?;]", text[:action.start()])[-1]
        clause_start = preface if _START_LOCATION.match(preface) else ""
    elif not actions and (purpose := _PURPOSE.search(text)):
        description = purpose["actor"] + " " + text[purpose.end():]
        action = _ACTOR_ACTION.match(description)
        if not action:
            return None
        tail = description[action.end():]
        clause_start = purpose["where"]
    else:
        return None
    clause_end = re.split(r"[.!?;]|\b(?:and (?:I|we|she|he)|who|whereas|while|котор\w*|а (?:я|мы|он|она)|пока|зато)\b",
                          tail, maxsplit=1, flags=re.I)[0]
    subject = _direct_object(clause_end)
    verb = action["verb"].lower()
    venue, place = _venue(clause_start + " " + clause_end)
    if verb.startswith(("play", "игра")):
        if game := _object(_GAME, subject):
            game_en, game_ru, prop, _ = game
            if venue in ("library", "bookshop") and game_en == "chess":
                jokes = (("Среди книг ты осваиваешь редкий шахматный приём — мат шёпотом.",
                          "В твоём варианте шахмат сказать «шах и мат» правильно мало — это надо ещё и прошептать.") if ru else
                         (f"You've invented {venue} chess, where even checkmate has an indoor voice.",
                          f"Playing chess in a {venue} adds a rule: even a brilliant checkmate has to be whispered."))
            elif venue:
                jokes = ((f"«{place}» плюс «{game_ru}» — так ты превращаешь обычный стол в турнирный.",
                          f"Твоя формула досуга — «{place}» плюс «{game_ru}». Вот как у столов появляется спортивная карьера.") if ru else
                         (f"You've turned a table at the {venue} into a tournament venue for {game_en}. That's quite a promotion for a table.",
                          f"Put you and {game_en} in the {venue} and even the furniture gets a sporting career."))
            else:
                jokes = ((f"Твой способ устроить турнир, не вставая со стула, — {game_ru}.",
                          f"У тебя {game_ru} — тот редкий спорт, где можно размяться, подвинув стул.") if ru else
                         (f"Your version of a workout is {game_en}. Maximum competition, minimum distance from your chair.",
                          f"With {game_en}, you can train hard without wearing out a single pair of trainers."))
            if prop == "checkmate":
                q = "Как выбираешь, когда атаковать?" if ru else "How do you decide when to go on the attack?"
            elif prop == "shuffle":
                q = "Ты больше полагаешься на удачу или следишь за картами?" if ru else "Do you rely on luck or keep track of the cards?"
            else:
                q = "Что тебе интереснее — подобрать ход или перехитрить соперника?" if ru else "Which is more satisfying to you, finding a good move or outsmarting an opponent?"
            return "game-" + prop, jokes, q
        if instrument := _object(_INSTRUMENT, subject, "musical instrument"):
            en, noun = instrument
            jokes = ((f"Твоя привычка «{noun}» — знатный повод назвать один и тот же кусок двадцать раз подряд репетицией.",
                      f"«{noun}» — уважительная причина застрять на одной ноте и сказать, что таков план на сегодня.") if ru else
                     (f"You've found a way to repeat yourself on the {en} and get credit for practising.",
                      f"With the {en}, playing the same two bars ten times in a row actually counts as progress."))
            return "instrument", jokes, ("Как ты выбираешь, какой кусок ещё стоит порепетировать?" if ru else "How do you decide which part deserves another run-through?")
    if verb.startswith(("read", "чита")):
        book = _object(_READING, subject)
        if not book and (subject or not venue):
            return None
        en, noun = book or ("reading", "чтение")
        if venue == "café":
            reading = "Read " + en if book else "Read"
            jokes = ((f"Твоё кафе подаёт «{noun}» с кофеином. Опасное сочетание для плана «посижу пять минут».",
                      "«Ещё одну страницу» в твоём кафе явно пора добавить в меню как единицу времени.") if ru else
                     (f"{reading} at a café and your 'five more minutes' comes with a shot of espresso.",
                      "Your café should put 'just one more page' on the menu as a unit of time."))
        else:
            jokes = ((f"«{noun}» — вот как твои «ещё пять минут» исхитряются измеряться страницами.",
                      f"С твоей привычкой «{noun}» закладка, похоже, служит предметом для переговоров.") if ru else
                     (f"With {en}, your 'five more minutes' has a habit of being measured in pages.",
                      f"Your reading clock seems to come in one unit of time — just one more page."))
        return "reading", jokes, ("По чему ты решаешь, что пора прерваться?" if ru else "How do you decide where to stop reading?")
    if verb.startswith(("cook", "bak", "mak", "made", "eat", "ate", "order", "готов", "пек", "печ", "ем", "едим", "есть", "заказыва")):
        food = _object(_KITCHEN, subject, "food")
        if not food:
            return None
        en, noun = food
        prepared = verb.startswith(("cook", "bak", "mak", "made", "готов", "пек", "печ"))
        if prepared:
            jokes = ((f"«{noun}» даёт тебе самое вкусное алиби: «Я не перекусываю, я проверяю результат».",
                      f"С блюдом «{noun}» у тебя привилегия повара: любой кусочек можно списать на контроль качества.") if ru else
                     (f"When you make {en}, 'just checking how it tastes' is an excellent excuse for a second sample.",
                      f"Making {en} puts you in charge of quality control. Conveniently, that job comes with tasting privileges."))
            q = "Как ты определяешь, что блюдо уже удалось?" if ru else f"How do you decide whether the {en} needs anything else?"
        else:
            jokes = ((f"У блюда «{noun}» уже есть собственное жюри в твоём лице. Самое приятное судейство.",
                      f"Твой выбор «{noun}» — это голосование, где бюллетень можно съесть.") if ru else
                     (f"Choosing {en} makes you a food critic whose ballot comes on a plate.",
                      f"A vote for {en} is the only kind of ballot you get to eat."))
            q = "Что в этом блюде для тебя решает всё?" if ru else f"What makes {en} worth choosing for you?"
        return "food-prepare" if prepared else "food-choose", jokes, q
    if verb.startswith(("photograph", "take ", "took ", "taking ", "фотограф")):
        sight = _object(_SIGHT, subject)
        if not sight and not (venue and not subject):
            return None
        en, noun = sight or (venue, place)
        jokes = ((f"У тебя в кадре — {noun}, а за освещение отвечает солнце. Вот у кого свой рабочий график.",
                  f"«{noun}» — и вот у обычной прогулки уже есть собственный фотограф в твоём лице.") if ru else
                 (f"You put {en} in the frame and give the sun a job in lighting. It's rather picky about its hours.",
                  f"With you photographing {en}, a walk can qualify as a location shoot."))
        return "photo", jokes, ("По чему ты решаешь, что пора нажать на кнопку?" if ru else "What makes you stop and take a shot instead of walking on?")
    art = _object(_ART, subject)
    if art:
        en, noun = art
        if verb.startswith(("writ", "wrot", "пиш", "пис")) and en in ("poetry", "songs", "stories"):
            jokes = ((f"«{noun}» — у тебя даже зачёркнутая строчка получает солидную должность: «первый черновик».",
                      f"Пока ты пишешь «{noun}», любая странная строчка может притвориться авторским замыслом.") if ru else
                     (f"Writing {en} gives all your crossed-out lines a respectable job title — first draft.",
                      f"When you write {en}, a stubborn sentence can always claim it was artistic intent."))
            q = "Как решаешь, какая строчка переживёт следующую правку?" if ru else "How do you decide which lines survive the next draft?"
        elif verb.startswith(("draw", "drew", "sketch", "paint", "рис")) and en in ("portraits", "landscapes"):
            jokes = ((f"Пока ты рисуешь «{noun}», случайная линия может притвориться твоим фирменным стилем.",
                      f"В твоих работах «{noun}» даже ластик вправе просить место в титрах.") if ru else
                     (f"When you draw {en}, a stray line can always apply for a job as your signature style.",
                      f"Drawing {en} sounds like a line of work where the eraser deserves a credit."))
            q = "Что заставляет тебя выбрать именно этот сюжет?" if ru else "What makes you choose a subject to draw?"
        elif verb.startswith(("knit", "вяж", "вяз")) and en in ("socks", "scarves"):
            jokes = ((f"Пока ты вяжешь «{noun}», один длинный клубок тихо получает новую профессию.",
                      f"Твои «{noun}» прекрасно скрывают свою первую карьеру в должности клубка.") if ru else
                     (f"Knitting {en} is quite a career change to arrange for a ball of wool.",
                      f"Thanks to you, a ball of wool can reinvent itself as {en}."))
            q = "Что ты выбираешь сначала — цвет или узор?" if ru else "Do you choose the colour or the pattern first?"
        else:
            return None
        return "creative-" + en, jokes, q
    return None


_ACTIVITY_PREFIX = _rx(r"\s*(?:(?:playing|watching|following|going to|going for|играть в|смотреть|ходить на|заниматься)\s+(?:the\s+)?)?$")
_WATCH_OR_PLAY = _rx(r"(?:watch(?:ing)?|play(?:ing)?|follow(?:ing)?|go (?:to|for)|like|love|смотр\w*|игра\w* в|ходил\w* на|занима\w*|любил\w*)\s+(?:the |a little |немного )?$")
_PERSONAL = _rx(r"\b(?:I|we|я|мы)\b")
_PET_ACTOR = _rx(r"^\s*(?:(?:usually|always|sometimes|often|every morning|вечно|обычно|постоянно|по утрам|каждое утро)\s+|"
                 r"(?:[,;.]\s*|\s+)(?:and |и )?(?:he|she|it|он|она)\s+|because (?:he|she|it)\s+)*$")


def _scene(answer, previous, ru):
    """Return a scene key, two interchangeable asides, and a grounded question."""
    text = answer.replace("’", "'").strip()
    if not text or _SERIOUS.search(text) or re.search(r"\b(?:lost (?:my|our|the) (?:cat|dog|pet)|(?:пропал[аи]?|потерял[аи]?) (?:мо[йяию] |сво[йю] )?(?:кот\w*|кошк\w*|собак\w*|пса))\b", text, re.I):
        return None
    # A first-person change needs the sport in the old activity, rather than the new one.
    transition = re.search(r"\b(?:but|whereas|а теперь|но|теперь|сейчас)\b", text, re.I)
    before = text[:transition.start()] if transition else text
    quit = _QUIT.search(before)
    activity = before[quit.end():] if quit else before
    sport, names = _find(_SPORT, activity)
    ended = False
    if sport and quit:
        ended = bool(_ACTIVITY_PREFIX.fullmatch(activity[:sport.start()]))
    elif sport and _FORMER.search(before) and _FINISHED.search(text):
        ended = bool(_WATCH_OR_PLAY.search(activity[:sport.start()]))
        if transition:
            _, newer = _find(_SPORT, text[transition.end():])
            if newer and newer != names:
                ended = False
    if ended and not _DENIAL.search(before.split(",")[0]) and not _HYPOTHETICAL.search(text):
        gear, gear_ru, sport_en, sport_ru = names
        if sport_en == "the fights" and not _VIEW.search(text) and "boxing" not in text.lower() and not re.search("бокс", text, re.I):
            return None
        if ru:
            return ("former", (f"Вычёркиваю {gear_ru} из моего воображаемого списка подарков.", f"Хорошо, что я ещё не успел заказать {gear_ru}."),
                    f"Что изменилось с тех пор, когда в твоей жизни ещё был {sport_ru}?" if sport_ru != "бои" else "Что изменилось с тех пор, когда бои ещё хотелось смотреть?")
        return ("former", (f"I'll cross the {gear} off my imaginary gift list, then.", f"Good thing I kept the receipt for those imaginary {gear}." if gear.endswith('s') else f"Good thing I kept the receipt for that imaginary {gear}."),
                f"What changed for you after those days of watching {sport_en}?" if _VIEW.search(before) else f"What made you move on from {sport_en}?")
    if _DENIAL.search(text) or _HYPOTHETICAL.search(text):
        return None
    comparison = _comparison(text, ru)
    if comparison:
        return comparison
    if named := nickname_scene(text, ru):
        return named
    for event in _EVENT.finditer(text):
        item, names = _find(_ITEM, text[event.end():])
        # Linking only a direct object avoids treating keys *inside* a lost bag as the lost thing.
        if not item or not _OBJECT_PREFIX.fullmatch(text[event.end():][:item.start()]):
            continue
        en, noun = names
        personal = bool(_PERSONAL.search(text[:event.start()]))
        if event.lastgroup == "lost":
            if ru:
                return ("lost", (f"Записал себе «{noun}». Теперь главное не потерять бумажку с подсказкой.",
                                 f"«{noun}» — вот зачем мне карта сокровищ даже в собственной квартире."), "Где начали искать в первую очередь?")
            return ("lost", (f"I'd put a tracker on the {en} and spend the morning looking for the tracker.",
                             f"Knowing me, I'd write down where the {en} went and lose the note."), f"Where did you first look for the {en}?" if personal else f"Did the {en} ever turn up?")
        if event.lastgroup == "dropped":
            if ru:
                return ("drop", (f"«{noun}» — первый кандидат на испытания моего настольного парашюта.",
                                 f"Похоже, в конкурсе «{noun} против гравитации» я бы поставил на гравитацию."), "Что произошло сразу после этого?")
            return ("drop", (f"I'd back gravity in a contest against the {en}. It does have a perfect record.",
                             f"A tiny parachute for the {en} suddenly sounds like a sensible invention."), f"What happened to the {en} afterwards?")
        if ru:
            return ("buy", (f"«{noun}» хотя бы попадает в чек. Мои воображаемые покупки до кассы не доходят.",
                            f"Ставлю себе задачу «{noun}» и торжественно выхожу из магазина с чем угодно другим."), "Чем запомнилась эта покупка?")
        return ("buy", (f"I'd go in for the {en} and come out with three things except the {en}.",
                        f"I'd need a shopping list with just 'the {en}' on it to stand a chance."), f"What made you pick that particular {en}?" if personal else f"What stood out about the {en}?")
    pet, names = _find(_PET, text)
    affinity = _pet_affinity(text, pet)
    action = _PET_ACTION.search(text)
    if pet and action and (action.start() < pet.end() or not _PET_ACTOR.fullmatch(text[pet.end():action.start()])):
        action = None
    if not pet and action and re.match(r"^(?:he|she|it|он|она)\b", text, re.I):
        last, prior_names = _find(_PET, previous)
        if last and _pet_affinity(previous, last) and not (_SERIOUS.search(previous) or _DENIAL.search(previous) or _HYPOTHETICAL.search(previous)):
            pet, names, affinity = last, prior_names, True
    if pet and re.match(r"\s+(?:food|collar|park|trainer|show|costume|photo|picture|video|toy|bed|owner|lover)\b", text[pet.end():], re.I):
        return None
    if pet and affinity and not re.search(r"\b(?:lost|missing|ran away|потерял\w*|пропа\w*)\b", text, re.I):
        pet_en, noun = names
        feeding = re.search(r"\b(?:feed|feeding|fed|кормлю|кормить|подкармливаю)\s+(?:(?:the|some|my)\s+)?$", text[:pet.start()], re.I)
        if feeding:
            if ru:
                return ("feed", (f"Представляю своё резюме: «Официант, постоянный посетитель — {noun}, оплата чаевыми пока не предусмотрена».",
                                 f"Открой я такое кафе, {noun} был бы почётным гостем, а мне бы досталась посуда."),
                        "Как животные дают понять, что заметили угощение?")
            return ("feed", (f"If I opened a café for a {pet_en}, I suspect the tips would be terrible.",
                             f"A {pet_en} would be my dream customer: no requests for separate bills."),
                    "How can you tell when they've spotted the food?")
        if action:
            if ru:
                return ("pet-wake", (f"Если {noun} возьмёт у меня смену будильника, кнопку «ещё пять минут» придётся отменить.",
                                     f"Будильник моего будущего — {noun}. Осталось выяснить, где у него настройка выходных."),
                        "А как у вас бывает по выходным?")
            return ("pet-wake", (f"With a {pet_en} as my alarm clock, I'd have to give up on the snooze button.",
                                 f"A {pet_en} alarm clock sounds reliable. I'd read the small print about weekends."),
                    "Does the same thing happen on weekends?")
        if ru:
            choices = {"cat": ("Если бы кот принимал IELTS, «открой дверь» и «закрой дверь» были бы двумя правильными ответами подряд.",
                               "Кот бы поставил мне девятку за speaking, только если бы я научился произносить «мяу» с его акцентом."),
                       "dog": ("Если бы пёс принимал IELTS, я бы на всякий случай принёс теннисный мяч.",
                               "Пёс хотя бы честно покажет хвостом, удался ли мой ответ.")}
            lines = choices.get(pet_en, (f"Если бы экзамен принимал {noun}, мне бы понадобился совсем другой разговорник.",
                                        f"Мой воображаемый экзаменатор — {noun}. Похоже, акцент придётся менять мне."))
            return ("pet-" + pet_en, lines, "Что тебе больше всего нравится в этих животных?")
        choices = {"cat": ("If a cat taught this lesson, 'open the door' and 'close the door' would both be right, ten seconds apart.",
                           "A cat would give my speaking a nine if I could just get the accent right on 'meow'."),
                   "dog": ("If a dog ran the speaking exam, I'd bring a tennis ball instead of revision notes.",
                           "At least a dog would tell me how my answer went with one wag of the tail.")}
        lines = choices.get(pet_en, (f"If a {pet_en} ran the speaking exam, I'd need a very different phrasebook.",
                                     f"A {pet_en} on the exam panel? Time for me to start working on my accent."))
        plural = {"cat":"cats", "dog":"dogs", "parrot":"parrots", "rabbit":"rabbits", "hamster":"hamsters", "sparrow":"sparrows", "squirrel":"squirrels"}[pet_en]
        return ("pet-" + pet_en, lines, f"What do you like most about {plural}?")
    return _activity_scene(text, ru)


def turn(answer, previous, language, memory):
    scene = _scene(answer, previous, language == "ru")
    if scene is None:
        return None
    key, lines, question = scene
    return _vary(memory, *lines, key="IELTS situation " + language + " " + key), question


def reaction(answer, previous, language, memory):
    result = turn(answer, previous, language, memory)
    return result[0] if result else ""
