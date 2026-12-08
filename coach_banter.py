"""Recognise a tease addressed to Sam without scoring it as an interview answer."""
import re

import coach_comebacks
import coach_language
import coach_teasing
from conversation import _vary
from ielts_support import grammar_note
from lexical_reasoning import is_kind, verb_lemma
from speaking_coach import _GOAL_LEADING, _goal_from_message


# Anchor the address so a learner can discuss a comic, a film or being bullied in an IELTS answer.
# The variants ти and билят occur in local microphone transcripts.
_LEAD = re.compile(r"^(?:(?:ну|эй|да|а|слушай|с[эе]м|hey|sam|mate|dude|well|okay)[\s,!.:–—-]+)+", re.I)
_RU_ADDRESS = (r"(?:ты|ти)(?:\s+(?:ну|и|же|прям|прямо|реально|просто|такой|тот|самый|что|че|"
               r"бл(?:я(?:ть|дь)?|ин)|билят|как|похож|на|чертов|гребаный))*\s+")
_EN_ADDRESS = (r"(?:you(?:'re| are| is)?|are you)(?:\s+(?:such|just|really|a|an|the|little|bloody|damn|fucking|"
               r"look|looks|sound|sounds|like|literally|absolute|total|bit|of))*\s+")
_NICKNAME = re.compile(rf"^(?:{_RU_ADDRESS}|{_EN_ADDRESS})(?P<name>джокер(?:а)?|joker|клоун(?:а)?|clown|"
                       r"comedian|комик|тормоз|зануда|душнила|idiot|moron|идиот|дурак|тупой)\b")
_BOT_JAB = re.compile(r"^(?:ты (?:звучишь|говоришь|шутишь) (?:прямо? )?как (?:сломанный |старый )?(?:бот|робот)|"
                      r"you (?:sound|sounds|talk|joke) like (?:a |an )?(?:broken |cheap |rusty |old )?(?:bot|robot)|"
                      r"(?:your jokes? (?:sucks?|stinks?|is terrible|are terrible)|у тебя (?:дурацкие|тупые) шутки))\b")
_EN_COMPARISON = re.compile(r"you (?:sound|sounds|talk|joke) (?:just )?like (?:a|an) "
                            r"(?P<image>(?:broken|rusty|old|cheap|squeaky|ancient|malfunctioning|out-of-tune) "
                            r"(?P<noun>[a-z]+(?: [a-z]+){0,2}))")
_RU_COMPARISON = re.compile(r"ты (?:звучишь|говоришь|шутишь) (?:прямо? )?как "
                            r"(?P<image>(?:стар|сломанн|ржав|дешев|скрипуч|расстроенн)(?:ый|ой|ая|ое) "
                            r"(?P<noun>[а-я-]+(?: [а-я-]+)?))")
# Everyday objects with an unambiguous reading in this comparison. Other English nouns
# can qualify through their local WordNet class, without a response written for that noun.
_HOUSEHOLD_OBJECTS = {
    "чайник": "kettle", "тостер": "toaster", "принтер": "printer", "микроволновка": "microwave",
    "радио": "radio", "патефон": "phonograph", "пылесос": "vacuum cleaner", "утюг": "flatiron",
    "будильник": "alarm clock", "скрипка": "violin", "пианино": "piano", "аккордеон": "accordion",
    "гитара": "guitar", "швейная машинка": "sewing machine", "магнитофон": "tape recorder",
}
_OBJECT_CLASSES = ("home appliance", "kitchen utensil", "musical instrument", "timepiece")
_COMEBACK = re.compile(r"(?:ну и где (?:же )?твоя шутка|это (?:все|лучшая шутка)|слабо|не смешно|и это все|"
                       r"(?:ну )?давай еще|продолжай|is that (?:all|your best)(?: you've got| you have)?|"
                       r"try again|that was weak|keep going|roast me again|nice try)[ .!?]*")
_SCAR_EXAMPLE = "How did you get that scar?"
_SCAR_INVITATION = f"Попробуй подколоть меня по-английски. Начни с “{_SCAR_EXAMPLE}”"
_SCAR_ATTEMPT = re.compile(r"(?:how (?:did you (?:get|got)|you got) (?:that|the|your) scar)[?!. ]*")
_RICH = re.compile(r"^(?:как(?: (?:же|бы|мне|нам|можно))* (?:разбогатеть|стать (?:очень )?(?:богатым|богатой|миллионером))|"
                   r"how (?:to|(?:can|could|do) (?:i|we)) (?:get|become) (?:rich|wealthy|a millionaire))[?!. ]*$")
_QUIP = {
    "object": (
        ("Так и запишем в резюме. Голос — «{image}», зато работает без батареек.",
         "Узнал меня! «{image}» — мой сценический псевдоним. Только в сервисный центр не звони."),
        ("Putting “{image}” on my résumé. At least I come with free English lessons.",
         "So my stage name is “{image}” now? Give me half the ticket money and we're even.")),
    "joker": (
        ("Джокер? Вот, значит, как выглядит мой карьерный рост после преподавания.",
         "Готэм меня отпустил только до конца урока.",
         "Я заказывал костюм экзаменатора. Похоже, в Готэме перепутали посылки."),
        ("The Joker? That's one hell of a promotion from English teacher.",
         "Gotham lent me out for one lesson. I'm due back by midnight.",
         "I ordered an examiner's suit. Gotham must have mixed up the parcels.")),
    "scar": (
        ("Шрам? Думаешь, я каждому встречному Бэтмену сливаю секреты Готэма?",
         "У Джокера шрам, у меня микрофон. Но на роль Бэтмена я бы тебя прослушал.",
         "Про шрам — это к гримёру. У меня по контракту только злодейский смех."),
        ("My scar? Gotham's getting desperate if Batman's sitting the speaking test.",
         "The Joker gets a scar. I get a microphone and the night shift in Gotham.",
         "The scar belongs to the makeup department. I only do the evil laugh.")),
    "clown": (
        ("Клоун на месте. Ты билетом запасся или опять зашёл через гримёрку?",
         "Ну всё, меня раскрыли. А я так старательно прятал красный нос за микрофоном.",
         "У нас с тобой уже целый цирк, а билет продать забыли."),
        ("A clown? Damn, I knew the red nose would give me away.",
         "I see the circus has started selling front-row seats to hecklers.",
         "Great, we've got a double act. Who remembered to book the tent?")),
    "bot": (
        ("Спалился. Столько лет учился моргать, и всё зря.",
         "Я даже завис на секунду, чтобы звучало убедительнее.",
         "Секунду, запишу в резюме: «слишком убедительно играет тостер»."),
        ("Damn, all those blinking lessons and you still clocked me.",
         "Give me a second. I'm installing a sense of humour.",
         "I've been practising my human impression. Back to the toaster factory, then.")),
    "jab": (
        ("Ладно, подкол засчитан. Следующий хотя бы продай мне с драматической паузой.",
         "Ничего себе рецензия. Тебя точно в жюри больше не пустят.",
         "Вижу, сегодня у микрофона сразу два комика. Чья очередь держать паузу?"),
        ("Damn, a one-star review straight to my face. At least give me a headline.",
         "A heckler in the front row! I've always wanted the full comedy-club experience.",
         "I'll give you the punchline. I'm keeping the microphone.")),
}


# Each opening gives the learner a part to play. The next line can answer the
# character directly, instead of having to address the original exam prompt.
_BUSINESS_PITCHES = (
    (("Миллион? Ладно. Сдаёшь IELTS, поступаешь в универ, открываешь фирму.",
      "Теперь самое дорогое — офис. Диван есть? Всё, штаб-квартира готова.",
      "Чем торгуем, директор?"),
     ("Так, собираем инвесторов. Я уже в пиджаке.",
      "Правда, снизу пижама, а переговорная — твой диван.",
      "Что мы им продаём?")),
    (("A million? Sure. Pass IELTS, get into uni, start a company.",
      "Now for the expensive bit. Got a sofa? Beautiful. That's headquarters sorted.",
      "What are we selling, boss?"),
     ("Right. I'll meet the investors. I've even put a jacket on.",
      "Pajamas underneath, mind you. Your sofa's our boardroom.",
      "What's the pitch?")),
)
_SOPRANOS_REQUEST = re.compile(
    r"(?:(?:пожалуйста[, ]+)?(?:(?:можешь|давай) )?(?:сыгра(?:й|ть)|разыгра(?:й|ть)|"
    r"произнес(?:и|ти)|озвуч(?:ь|ить)|прочита(?:й|ть)|скажи|сказать|повтор(?:и|ить)) (?:ту |эту )?(?:сцену|реплику|фразу|цитату)"
    r" из (?:сериала )?[«\"„“]?(?:клана? )?сопрано[»\"“”]?(?:[, ]+пожалуйста)?|"
    r"(?:(?:can|could) you )?(?:please )?(?:act out|perform|play|say|read) (?:the |that )?"
    r"(?:scene|line|quote) from (?:the )?sopranos(?:,? please)?)"
)
# The learner supplied this version of the dialogue for an acted reading.
SOPRANOS_CAPTION = "Реплика по мотивам «Сопрано»."
SOPRANOS_READING = (
    ("angry", "«Слышь, ты, сука охуевшая! Всё, беседа закончена. Кончено. "
              "Тебе повезёт, если я расхурячу твоё лицо на пятьдесят тысяч кусочков, пизда ебаное!»"),
)
_DONE = re.compile(r"(?:(?:ладно|я серьезно|ну все|окей|все)[ ,.!?]+)*(?:хватит шут(?:ить|ок)|без шуток|давай серьезно|(?:давай |вернемся |возвращаемся )?"
                   r"(?:к |обратно к )?(?:ielts|айлтс|уроку|интервью|экзамену)|погнали дальше по ielts|"
                   r"(?:ok(?:ay)?[, ]+)?(?:seriously though|enough jokes|stop (?:joking|roasting me)|back to (?:the )?(?:interview|ielts)))")
_HARDSHIP = re.compile(r"\b(?:can't afford|cannot afford|in debt|can't pay|evict\w*|lost my job|pay (?:my |the )?rent|"
                       r"бездом\w*|уволили|в долг(?:ах|у)|нечем (?:платить|кормить)|не на что жить|не могу платить|"
                       r"у меня (?:горе|беда)|умер(?:ла|ли)?|похорон\w*|боле[етю]\w*|госпита\w*|трави[лт]\w*|издевают\w*)\b")
_RICHER = re.compile(r"(?:(?:как|где)(?: мне| нам| бы| можно| быстро)* (?:заработать|достать|найти)(?: свой| первый)? миллион"
                     r"|(?:how (?:do|can|could) (?:i|we)|how to) (?:make|earn)(?: my| our| the| a| first)* million)")
_WEALTH_WORD = re.compile(r"\b(?:разбогатеть|богат\w*|миллионер\w*|rich|wealthy|millionaire)\b")
_SALE = re.compile(r"(?:(?:(?:тогда|ну|ладно|давай|давайте|лучше|я|мы|просто|теперь|хочу|буду|будем|можем|все таки) )*"
                   r"(?:продам|продадим|продаем|продаю|продавать|продать|продай|торговать|предлагаю|выставлю на продажу)|"
                   r"(?:(?:then|so|i'll|i|we'll|we|will|could|can|just|let's) )*(?:sell|selling))"
                   r" (?P<item>[\w'-]+(?: [\w'-]+){0,5})")
_SOFA = re.compile(r"\b(?:диван\w*|соф[аеуы]|sofa|couch)\b")
_PRICE = re.compile(r"(?:(?:ну |тогда |за |всего |наверное |ну пусть |около |for |about |maybe |how about |say )*"
                    r"(?P<price>(?:\d+(?:[.,]\d+)?|тысяч[ауи]|сто|двести|пятьсот|тысячу|пять|десять|двадцать|пятьдесят|"
                    r"fifty|five|ten|twenty|one|two|three|a hundred)(?: (?:тысяч\w*|миллион\w*|тенге|рубл\w*|доллар\w*|"
                    r"hundred|thousand|million|bucks|dollars|pounds|tenge)){0,3}))")
_SOFA_QUESTION = re.compile(r"\b(?:на (?:каком|чем)|на диване|где|ты сам|у тебя какой|where|which|what|your own)\b")
_NO_SOFA = re.compile(r"\b(?:нет|нету|не имею|don't (?:have|own)|haven't got|no)\b")
_PRODUCT_PROMPTS = tuple(pitch[-1] for pitches in _BUSINESS_PITCHES for pitch in pitches) + (
    "Что ты мне продашь?", "What are you selling?")
# Russian has no bundled part-of-speech dictionary. In this question instrumental
# answers ("чем?") and agreeing adjective/noun endings are evidence of a product.
_RU_PRODUCT_PHRASE = re.compile(
    r"[а-я-]{2,}(?:ами|ями)|[а-я-]+(?:ую|юю) [а-я-]+[ую]|[а-я-]+(?:ая|яя) [а-я-]+[ая]|"
    r"[а-я-]+(?:ые|ие) [а-я-]+[ыияа]|[а-я-]+(?:ыми|ими) [а-я-]+(?:ами|ями)|"
    r"[а-я-]+(?:ым|им) [а-я-]+(?:ом|ем)|[а-я-]+(?:ой|ей) [а-я-]+(?:ой|ей)|"
    r"[а-я-]+(?:ый|ой|ий) [а-я-]+[бвгджзйклмнпрстфхцчшщь]|[а-я-]+(?:ое|ее) [а-я-]+[ое]")
_RU_PLAIN_PRODUCTS = {"пицца", "пиццей", "кофе", "чай", "чаем", "диван"}
_RU_PRACTICE_NOUN = re.compile(r"\b(?:семь[яюией]|вопрос\w*|тем[ауые]|ответ\w*|город\w*|район\w*|"
                               r"друз\w*|родител\w*|язык\w*|работ[аеуы]|школ\w*|врем[яени]+|жизн\w*)\b")
_EN_NON_PRODUCT = re.compile(r"\b(?:i|we|you|he|she|they|at|in|on|from|by|with|to|is|are|am|no|not|"
                             r"don't|my|our|your|his|her|what|which|who|when|why|how|please|next)\b")
_AGREE = re.compile(r"(?:да|нет|ага|есть|конечно|легко|да ладно|и что|дальше|еще|точно|согласен|сам ты|"
                    r"да ты что|ахаха+|ха(?:[ -]?ха)+|yes|no|yep|nah|sure|obviously|and then|go on|haha+)")
_WHAT_NOW = re.compile(r"(?:(?:ну |и |а |ok |so |тогда )*(?:что (?:же |же мне |мне |нам )?(?:тогда |теперь |дальше )?"
                       r"делать|что (?:тогда|дальше|потом)|с чего (?:мне )?начать|какой (?:у нас )?план|"
                       r"what (?:should|do|can) (?:i|we) do(?: now| next| then)?|what(?:'s| is) (?:the plan|next)))")
_PET = re.compile(r"(?:мой|моя|наш|наша|my|our) (?P<actor>[\w-]+(?: [\w-]+)?) "
                  r"(?P<job>платит (?:за квартиру|аренду|ипотеку)|уволил[аи]? меня|(?:мой|наш) (?:босс|начальник)|"
                  r"требует (?:зарплату|повышения)|pays (?:my |the |our )?(?:rent|mortgage)|fired me|is my boss|"
                  r"wants a (?:pay )?raise)")
_ANIMALS = {"кот", "кошка", "котенок", "котик", "собака", "пес", "хомяк", "попугай", "черепаха", "кролик"}

def _say(parts, tone, beats):
    """Keep audio and displayed text in the same order; merge adjacent like deliveries."""
    phrasing = []
    for delivery, words in parts:
        if not words:
            continue
        if phrasing and phrasing[-1]["tone"] == delivery:
            phrasing[-1]["text"] += " " + words
        else:
            phrasing.append({"text": words, "tone": delivery})
    if beats is not None:
        beats.extend(phrasing)
    return " ".join(part["text"] for part in phrasing), tone


def _remember_scene(memory, scene, previous, image=""):
    beat = previous["beat"] + 1 if previous and previous["scene"] == scene else 1
    memory["banter"] = {"scene": scene, "beat": min(3, beat), "image": image[:70]}


def _answer_tease(intent, previous, memory, ru, style, text, prompt, beats, support_lang="ru"):
    lang = support_lang if support_lang in ("ru", "en", "kk") else ("ru" if ru else "en")
    if intent.kind == "feedback":
        if lang == "kk":
            choices = ("Бір жерде сүрініп кеттім бе? Қай сөзім күмәнді көрінді?",
                       "Кел, талдап көрейік. Қай фразаммен келіспейсің?")
        elif lang == "ru":
            choices = ("Похоже, я где-то промахнулся. Какая часть моего ответа тебя смутила?",
                       "Давай разберём. На какой моей фразе ты со мной разошёлся?")
        else:
            choices = ("Sounds like I missed something. Which part of my answer felt off?",
                       "Fair question. Which bit did you disagree with?")
        return _say((("encouraging", _vary(memory, *choices)),), "encouraging", beats)
    if style != "edgy":
        if lang == "kk":
            line = "Ағылшынша IELTS сұхбатын жалғастырайық."
        elif lang == "ru":
            line = "Продолжим интервью IELTS Speaking."
        else:
            line = "Let's continue the IELTS Speaking interview."
        return _say((("neutral", (line + " " + prompt).strip()),), "neutral", beats)
    if intent.kind == "repair":
        if lang == "kk":
            choices = ("Бейбіт келісім. Стендап микрофонын жинап қойдым.", "Келістік, брат. Келесі сұрақ менен болсын.")
        elif lang == "ru":
            choices = ("Мир. Убираю микрофон со стендап-сцены.", "Договорились. С меня следующий вопрос.")
        else:
            choices = ("Truce. Putting my comedy mic away.", "We're good. My turn to ask a question.")
        line = _vary(memory, *choices, key="IELTS truce " + lang)
        # An older chat may have recorded the preceding jab as an exam answer.
        # Never repeat a quoted fragment of that exchange after a truce.
        if any(mark in prompt for mark in ('«', '“', '"')):
            if lang == "kk":
                prompt = "Осы тақырып бойынша өз өміріңнен қандай мысал келтірер едің?"
            elif lang == "ru":
                prompt = "Какой пример из своей жизни ты бы привёл по теме урока?"
            else:
                prompt = "What example from your own life would you give for this topic?"
        return _say((("encouraging", (line + " " + prompt).strip()),), "encouraging", beats)

    # A run of friendly metaphors can continue indefinitely. A personal put-down
    # changes the delivery in an established exchange; a direct attack can do so on its own.
    exchanging = previous and previous["scene"] in {"tease", "heckle", "stage", "object", "gotham", "gadget"}
    firm = intent.kind == "severe" or (intent.kind == "hostile" and bool(exchanging))
    last_image = previous["image"] if previous and previous["scene"] in {"tease", "heckle", "object"} else ""
    friendly = intent.kind == "playful"
    image = intent.image if friendly else ""
    language = lang
    topic = "challenge" if intent.kind == "hostile" and not firm else intent.topic
    quip = coach_comebacks.reply(memory, language=language, topic=topic, image=image,
                                 previous_image=last_image, firm=firm, wording=text if firm or friendly else "",
                                 repeated_heckle=bool(previous and previous["scene"] == "heckle"))
    _remember_scene(memory, "tease" if friendly else "heckle", previous, image or last_image)
    tone = "angry" if firm else "playful"
    note = grammar_note(text, "ru" if language == "kk" else language) if friendly else ""
    return _say(((tone, quip), ("encouraging", note)), tone, beats)


def _rich_request(body):
    if _RICH.fullmatch(body) or _RICHER.fullmatch(body):
        return True
    # Reuse the tutor's paraphrase analysis, but keep earnest goals and financial hardship as personal answers.
    if not _WEALTH_WORD.search(body) or not re.match(r"(?:как|что|можешь|how|what|can|could|have you)\b", body):
        return False
    goal = _goal_from_message(body)
    return bool(goal and goal[0] == "wealth")


def _wealth_open(memory, ru, beats):
    pitches = _BUSINESS_PITCHES[0 if ru else 1]
    first = _vary(memory, *(p[0] for p in pitches), key="IELTS imaginary business " + str(ru))
    setup, turn, invitation = next(p for p in pitches if p[0] == first)
    _remember_scene(memory, "wealth", None)
    return _say((("neutral", setup), ("playful", turn), ("angry", invitation)), "playful", beats)


def _wealth_offer(body):
    sale = _SALE.fullmatch(body.rstrip(" .!?"))
    if not sale:
        return ""
    item = re.sub(r"^(?:the|a|our|my|свой|наш|мой|этот) ", "", sale["item"]).strip()
    # "I'll sell the sofa to pay rent" is a change to real life, not a comic offer.
    if len(item) > 48 or re.search(r"\b(?:because|to|when|чтобы|потому|котор\w*|что)\b", item):
        return ""
    return item


def _english_product(term):
    categories = ("artifact", "food", "commodity", "fruit", "flower")
    return any(is_kind(term, category) for category in categories) and not is_kind(term, "structure")


def _named_product(body):
    if body in _RU_PLAIN_PRODUCTS:
        return body
    if _RU_PRODUCT_PHRASE.fullmatch(body) and not _RU_PRACTICE_NOUN.fullmatch(body.split()[-1]):
        return body
    item = re.sub(r"^(?:a|an|the|some) ", "", body)
    if not re.fullmatch(r"[a-z-]+(?: [a-z-]+){0,2}", item) or _EN_NON_PRODUCT.search(item):
        return ""
    first, *rest = item.split()
    if rest and _english_product(item):
        return item
    # Keep an activity like "reading books" or "read books" as an interview answer.
    if rest and (first.endswith("ing") or verb_lemma(first)) and not is_kind(first, "material"):
        return ""
    head = rest[-1] if rest else first
    if _english_product(head):
        return item
    return ""


def _wealth_reply(body, previous, ru, memory):
    item = _wealth_offer(body)
    price = _PRICE.fullmatch(body)
    if not item and not price and memory["last"].endswith(_PRODUCT_PROMPTS):
        item = _named_product(body)
    if item:
        price = re.search(r" (?:за|for) (.+)$", item)
        if price and (amount := _PRICE.fullmatch(price[1])):
            item = item[:price.start()]
            return ((f"«{amount['price']}» за «{item}»? Я твой первый покупатель. За что я отдаю деньги?"
                     if ru else f"“{amount['price']}” for “{item}”? I'm your first customer. What makes it worth the money?"), item)
        if item in {"тебя", "you"}:
            return (("Меня уже выставили на продажу? Тогда минуточку, я сам хочу почитать отзывы покупателей."
                     if ru else "You're selling me? Hang on, I'd like to read the customer reviews first."), "")
        if _SOFA.search(item):
            line = ("Стоп. Ты только что продал наш офис! Ладно, я покупатель. Сколько просишь за диван?"
                    if ru else "Hold on. You just sold our headquarters! Fine, I'm the buyer. How much for the sofa?")
            return line, item
        return ((f"«{item}»? Отлично, первый товар уже есть. Я покупатель с пустой корзиной. За сколько отдашь?"
                 if ru else f"So we're selling “{item}”. I'm your first customer. How much are you asking?"), item)
    if _SOFA.search(body) and _NO_SOFA.search(body):
        return (("Без дивана? Первый стартап без офиса, даже выгонять нас неоткуда! Где будем встречать клиентов?"
                 if ru else "No sofa? Our startup's eviction-proof. Where should we meet our first customer?"), "")
    if _SOFA.search(body) and _SOFA_QUESTION.search(body):
        if previous["image"] and _SOFA.search(previous["image"]):
            return (("На том, который ты уже продаёшь! Дай хоть встать, пока покупатель не приехал."
                     if ru else "The very sofa you just put up for sale! Give me a second to get off before the buyer comes."), previous["image"])
        return (("На раскладном. Утром у нас офис, вечером филиал закрывается и превращается в кровать. Берёшь?"
                 if ru else "A sofa bed. The office folds up at six and I go straight to bed. Want it?"), previous["image"])
    if price:
        amount = price["price"]
        product = previous["image"]
        if _SOFA.search(product):
            line = (f"Погоди, я чуть не отдал {amount} за диван, на котором уже сижу. Как бы ты продал его мне по-английски?"
                    if ru else f"You're asking {amount} for the sofa I'm already sitting on? All right, let's hear your sales pitch.")
        elif product:
            line = (f"На вывеске «{product}», на ценнике «{amount}». Мой кошелёк захлопнулся. Уговоришь его по-английски?"
                    if ru else f"My shopping list says “{product}”. My wallet heard “{amount}” and snapped shut. What's your sales pitch?")
        else:
            line = (f"«{amount}» уже в кассе? А что мы продали? Давай одним предложением по-английски."
                    if ru else f"“{amount}” in the till already? What did we sell? Give me the pitch in one sentence.")
        return line, previous["image"]
    if _WHAT_NOW.fullmatch(body):
        if previous["image"]:
            line = ("Покупатель перед тобой. У тебя десять секунд: за что я отдаю деньги? Попробуй по-английски."
                    if ru else "You've got a customer right here. Ten seconds. Why should I hand over the cash?")
        else:
            line = ("Начни с питча. Я покупатель, у меня в кармане последняя тысяча тенге. Что ты мне продашь?"
                    if ru else "Pitch me something. I'm your customer, I've got one last tenner in my pocket. What are you selling?")
        return line, previous["image"]
    if _AGREE.fullmatch(body) or _COMEBACK.fullmatch(body):
        line = (("Под подушкой нашлось мелочи на чай. Этого хватит на кофе инвестору или пьём воду?",
                 "Я нашёл первого инвестора. Это я. Бюджет — один чай. Чем убедишь меня вложиться?")
                if ru else ("There's enough change under the cushion to buy our investor a cup of tea. What's the pitch?",
                            "I've found our first investor. It's me. I've got one pound and a lot of questions. Convince me."))
        return _vary(memory, *line), previous["image"]
    return None


def _callback(body, previous, ru, memory):
    scene, image = previous["scene"], previous["image"]
    if scene == "wealth":
        return _wealth_reply(body, previous, ru, memory)
    if scene == "gotham" and re.search(r"\b(?:бэтмен\w*|готэм\w*|брюс\w*|batman|gotham|bruce)\b", body):
        if re.match(r"(?:я (?:и есть |сам )?бэтмен|i(?: am|'m) batman|it's me[, ]+batman)\b", body):
            return (("Так это ты Бэтмен? Зря я назвал тебе адрес. Где припарковал бэтмобиль?"
                     if ru else "You're Batman? Damn. I shouldn't have given you the address. Where'd you park the Batmobile?"), image)
        return (("Скажи Бэтмену, что с фонариком у окна он уже перебарщивает. А тебя он как завербовал?"
                 if ru else "Tell Batman to quit shining that light in my window. How did he recruit you, anyway?"), image)
    if not (_COMEBACK.fullmatch(body) or _AGREE.fullmatch(body) or _WHAT_NOW.fullmatch(body)):
        return None
    if scene == "gadget":
        choices = ((f"Собеседование у вас тоже проводит {image}? Что берёте за рекомендацию, корм или наличные?",
                    "Теперь попробуй рассказать это по-английски, как будто заполняешь резюме.")
                   if ru else (f"Does the {image} interview new staff too? Should I bring cash or treats?",
                               "Give me that story in English, like you're writing the world's strangest résumé."))
    elif scene == "object":
        choices = ((f"Ладно, «{image}» выходит на бис. Звук-то хоть в обоих наушниках?",
                    f"Ещё? У «{image}» перерыв по техпаспорту. Заменишь меня у микрофона?")
                   if ru else (f"Another round for “{image}”? The warranty never mentioned show business.",
                               f"“{image}” is taking a union break. Can you cover the microphone?"))
    elif scene == "gotham":
        choices = (("Зря смеёшься. Бэтмен до сих пор пишет объяснительную за эту историю. Твоя версия какая?",
                    "Ладно, расскажу тише. Это вообще нарисовано маркером. Где теперь смывку брать?")
                   if ru else ("Don't laugh. Batman's still doing the paperwork. What's your version of the story?",
                               "Fine, here's the secret. It's permanent marker. Any idea how to get it off?"))
    else:
        choices = (("Ага, разогрев тебе не зашёл. Держи микрофон. Как бы ты меня объявил?",
                    "Ну всё, микрофон между нами. Твоя очередь меня рассмешить.")
                   if ru else ("Tough crowd. Here, take the mic. How would you introduce me?",
                               "Fine, let's swap jobs. I'm in the front row. Make me laugh."))
    return _vary(memory, *choices), image


def react(text, memory, language, style, *, prompt="", delivery_hint=None, beats=None):
    key = text.casefold().replace("’", "'").replace("ё", "е").strip()
    body = _LEAD.sub("", key).strip(" .,!?:")
    previous = memory.pop("banter", None)
    support_lang = coach_language.support_language(text, language)
    ru = support_lang == "ru"
    if style == "edgy" and _SOPRANOS_REQUEST.fullmatch(body):
        return _say((("caption", SOPRANOS_CAPTION), *SOPRANOS_READING), "angry", beats)
    if _DONE.fullmatch(body) or body in {"я серьезно, без шуток", "я серьезно без шуток", "я серьезно",
                                        "забудь шутку", "хватит шутить", "ладно, серьезно", "i'm serious", "no jokes"}:
        if previous and previous["scene"] == "wealth":
            practical = ("Хорошо. Давай про тебя. На что ты хотел бы накопить? Попробуй ответить по-английски: “I'm saving up for…”"
                         if ru else "Sure. What would you like to save up for? Start with ‘I'm saving up for’ and tell me why.")
            return _say((("encouraging", practical),), "encouraging", beats)
        practical = ("Хорошо. Попробуй ответить одним предложением и добавить одну деталь из жизни."
                     if ru else "Sure. Give me one sentence, then add one detail from your own life.")
        return _say((("encouraging", practical + " " + prompt),), "encouraging", beats)
    if _HARDSHIP.search(body) or coach_teasing.is_quoted_or_practice(text):
        return None
    if style == "edgy" and body in {"лох", "loser", "қотақбас", "мал"}:
        return _answer_tease(coach_teasing.Tease("hostile"), previous, memory, ru, style, text, prompt, beats, support_lang=support_lang)
    if ((previous and previous["scene"] == "gotham") or memory["last"].endswith(_SCAR_INVITATION)) and _SCAR_ATTEMPT.fullmatch(body):
        note = grammar_note(body, language)
        if language == "ru":
            lead = "Бритва подвела, детектив. С Бэтменом договорились говорить, что это был он." if style == "edgy" else "Я понял вопрос про шрам."
            transition = "Попробуй спросить ещё раз." if note else "Вопрос построен правильно. " + prompt
        else:
            lead = "Shaving accident, detective. Batman and I agreed he'd take the credit." if style == "edgy" else "I understood the question about the scar."
            transition = "Try asking me again." if note else "You got the question right. " + prompt
        if note and style == "edgy":
            _remember_scene(memory, "gotham", previous)
        tone = "playful" if style == "edgy" else "encouraging"
        return _say(((tone, lead), ("encouraging", note), ("encouraging", transition)), tone, beats)
    intent = coach_teasing.classify(text, in_exchange=bool(previous))
    if intent and intent.kind in {"hostile", "severe", "repair", "feedback"}:
        return _answer_tease(intent, previous, memory, ru, style, text, prompt, beats, support_lang=support_lang)
    nickname = _NICKNAME.match(re.sub(r"[,;]", " ", body))
    comparison = _EN_COMPARISON.fullmatch(body) or _RU_COMPARISON.fullmatch(body)
    image = ""
    if nickname:
        name = nickname["name"]
        if re.match(r"\s+around\b", body[nickname.end():]):
            return None
        if name.startswith(("джокер", "joker")):
            kind = "scar" if re.search(r"\b(?:scars?|шрам\w*)\b", body) else "joker"
        elif name in ("идиот", "дурак", "тупой", "idiot", "moron"):
            attack = coach_teasing.Tease("hostile", "generic", "")
            return _answer_tease(attack, previous, memory, ru, style, text, prompt, beats)
        else:
            kind = "clown" if name.startswith(("клоун", "clown", "комик", "comedian")) else "jab"
    elif _BOT_JAB.match(body):
        kind = "bot"
    elif comparison and (comparison["noun"] in _HOUSEHOLD_OBJECTS or
                         comparison["noun"] in _HOUSEHOLD_OBJECTS.values() or
                         comparison.re is _EN_COMPARISON and any(is_kind(comparison["noun"], c) for c in _OBJECT_CLASSES)):
        kind, image = "object", comparison["image"]
    elif _rich_request(_GOAL_LEADING.sub("", key).strip(" .!?")):
        kind = "wealth"
    elif intent:
        return _answer_tease(intent, previous, memory, ru, style, text, prompt, beats, support_lang=support_lang)
    else:
        actor = _PET.fullmatch(body)
        if actor and (actor["actor"] in _ANIMALS or (actor["actor"].isascii() and is_kind(actor["actor"], "animal"))):
            if style != "edgy":
                return None
            image = actor["actor"]
            if re.search(r"платит|pays", actor["job"]):
                quip = (f"То есть у тебя {image} со своим бюджетом? Теперь понятно, кто у вас выбирает квартиру."
                        if ru else f"So the {image} has a budget? That explains who gets first pick of the bedrooms.")
            else:
                quip = (f"В резюме у тебя теперь «{image}» в графе «работодатель»? Куда отправлять заявление на отпуск?"
                        if ru else f"You have to put “{image}” down as your employer? Who do I email about time off?")
            _remember_scene(memory, "gadget", previous, image)
            return _say((("neutral", "Погоди." if ru else "Hang on."), ("playful", quip)), "playful", beats)
        if style != "edgy" or not previous:
            return None
        callback = _callback(body, previous, ru, memory)
        if not callback:
            return None
        quip, image = callback
        note = grammar_note(text, "ru" if ru else "en")
        _remember_scene(memory, previous["scene"], previous, image)
        return _say((("playful", quip), ("encouraging", note)), "playful", beats)

    if style != "edgy":
        line = ("Ағылшынша IELTS сұхбатын жалғастырайық." if support_lang == "kk"
                else ("Продолжим интервью IELTS Speaking." if ru else "Let's continue the IELTS Speaking interview."))
        return _say((("neutral", (line + " " + prompt).strip()),), "neutral", beats)
    if kind == "wealth":
        return _wealth_open(memory, ru, beats)
    choices = _QUIP[kind][0 if (ru or support_lang == "kk") else 1]
    if image:
        choices = tuple(remark.format(image=image) for remark in choices)
    if delivery_hint == "animated":
        choices = choices[1:] + choices[:1]
    quip = _vary(memory, *choices, key="IELTS banter " + kind + str(ru))
    if memory["last"].startswith(quip):
        quip = _vary(memory, *choices, key="IELTS banter " + kind + str(ru))
    note = grammar_note(text, "ru" if ru else "en")
    scene = "gotham" if kind in ("joker", "scar") else "object" if kind == "object" else "stage"
    _remember_scene(memory, scene, previous, image or kind)
    if note:
        follow = "Попробуешь ещё раз?" if ru else "Want to try that line again?"
    elif kind == "scar" and ru and previous and previous["scene"] == "gotham" and previous["beat"] >= 2:
        follow = _SCAR_INVITATION
    elif kind == "joker" and not quip.endswith("?"):
        follow = "Ты в Готэме вообще за кого играешь?" if ru else "Whose side are you on in Gotham, anyway?"
    else:
        follow = ""
    return _say((("playful", quip), ("encouraging", note), ("encouraging" if note or follow == _SCAR_INVITATION else "playful", follow)), "playful", beats)
