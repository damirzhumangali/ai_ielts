"""Ground a conversational IELTS follow-up in the learner's own account."""
import re
import story_reply
import story_time
import story_context

from conversation import _vary
from english_rephrase import verb_form
from coach_situation_joke import turn as situation_joke
from coach_event_reply import compose as event_reply, without_passing_vehicle

# Boundaries delimit events, not a vocabulary of permitted objects or activities.
_CORRECTION = re.compile(r"^(?:no[, ]+(?:actually[, ]+)?|нет[, ]+|поправка[, :]+|"
                         r"(?:сорри|прости|извини)[, ]+я (?:имел[аи]? в виду|оговорил(?:ся|ась))[, ]*|"
                         r"(?:sorry[, ]+)?i (?:meant|misspoke)[, ]+|на самом деле[, ]+(?=не\b))", re.I)
_REPAIR = re.compile(r"\b(?:or rather|(?:sorry,? )?i meant|sorry,? i mean|to be precise|точнее|вернее|я имел[аи]? в виду)"
                     r"\b[ ,:—-]*", re.I)
_CAUSE = re.compile(r"\b(?:because(?: of)?|so that|in order to|so i (?:can|could)|"
                    r"потому что|так как|поскольку|чтобы|из-за того[,]? что)\b[, ]*", re.I)
_CONTRAST = re.compile(r"\b(?:but(?: now)?|whereas|instead of|rather than|но(?: теперь| сейчас)?|"
                        r"зато|вместо того чтобы|а (?:теперь|сейчас))\b[, ]*", re.I)
_NEGATIVE = re.compile(r"\b(?:not|never|don't|didn't|can't|couldn't|isn't|wasn't|hardly|"
                       r"не|никогда|нет|ни разу)\b", re.I)
_NEGATED_CLAIM = re.compile(r"^(?:(?:actually|на самом деле|вообще-то)[, ]+)?"
                            r"(?:(?:i|we|my \w+|я|мы|мне|у меня)\s+)?"
                            r"(?:(?:really|usually|вообще|совсем|обычно)\s+)?"
                            r"(?:not |never |don't |didn't |haven't |couldn't |can't |wasn't |am not |"
                            r"did not |do not |не |никогда |нет\b)", re.I)
_SENSITIVE = re.compile(r"\b(?:died|dying|mourning|bereavement|grief|bullied|abused|evicted|"
                        r"buried (?:my|our)|funeral|lost (?:my|our|his|her) job|couldn't afford|can't afford|cancer|lonely|"
                        r"умер\w*|похорон\w*|утрат\w*|онколог\w*|буллинг\w*|издевал\w*|"
                        r"потерял[аи]? (?:отца|мать|маму|папу|друга|сына|дочь|жену|мужа)|"
                        r"тяжело (?:говорить|рассказывать)|уволили|лишил(?:ся|ась) работы|одинок\w*|денег не (?:было|хват\w*))\b", re.I)
_REVISION = re.compile(r"^(?:(?:вообще[- ]то|на самом деле|actually|in fact)[, ]+)?(?:не\b.{1,65}?,? а\b|"
                       r"not\b.{1,65}?,? but\b|(?:я |мы |i |we )(?:не |don't |didn't |did not |do not ).{1,75}?[,.;]"
                       r"\s*(?:это |я |мы |мой |моя |мои |i |we |he |she |my |it was ))", re.I)
_COMPANY = re.compile(
    r"\b(?:with (?:my|our) (?P<en>(?:[\w-]+ ){0,2}(?:friend|mum|mom|dad|mother|father|parent|sister|brother|"
    r"cousin|grandmother|grandfather|aunt|uncle|neighbou?r|partner|wife|husband|child|colleague|teammate|roommate|"
    r"classmate|daughter|son|grandma|grandpa|dog|cat)s?)|"
    r"(?P<ru>с(?:о)? (?:(?:моим|моей|нашим|нашей|своим|своей|младшим|старшим|лучшим|лучшей) )*"
    r"(?:друзьями|другом|подругой|отцом|папой|мамой|матерью|дедом|дедушкой|бабушкой|братом|сестрой|семь[её]й|"
    r"коллегами|сыном|дочерью|соседом|женой|мужем|собакой|детьми)))\b", re.I)
_ROUTINE = re.compile(r"\b(?:every (?:other )?(?:[a-z]+(?:day|night)|day|week|morning|night|evening|weekend|month)|"
                      r"(?:on )?(?:mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays|weekends)|"
                      r"(?:once|twice|three times) a (?:day|week|month)|after (?:work|school|my shift)|"
                      r"по (?:[а-яё-]+ам|[а-яё-]+ям)|кажд(?:ое|ую|ый|ые) (?:утро|вечер|день|выходные|неделю|субботу|воскресенье)|"
                      r"после (?:работы|уроков|смены|занятий))\b", re.I)
_AMOUNT = re.compile(r"(?:[$£€₸]\s*\d+(?:[.,]\d+)?|\b(?:\d+(?:[.,]\d+)?|five|ten|fifteen|twenty|thirty|fifty|"
                     r"hundred|пять|десять|сто|двести|тысячу)\s+(?:тысяч\w*\s+)?(?:dollars?|pounds?|euros?|tenge|"
                     r"тенге|рубл\w*|доллар\w*|евро))\b", re.I)
_UNIT = re.compile(r"\b(?:\d+(?:[.,]\d+)?|five|ten|fifteen|twenty|thirty|forty|two|three|"
                   r"два|две|три|пять|десять|сорок|полчаса)\s+(?:hours?|minutes?|kilomet(?:er|re)s?|miles?|"
                   r"час\w*|минут\w*|километр\w*)\b", re.I)
_PLACE = re.compile(r"\b(?:i(?:'m| am| come) (?:originally )?from|(?:i|we) (?:grew up|live|lived|was born) in|"
                    r"я (?:родом из|из|вырос(?:ла)? в|живу в|родил(?:ся|ась) в))\s+([^,.!?;]+)", re.I)
_PLACE_CUT = re.compile(r"\s+(?:and|but|because|with|near|when|и|но|потому|рядом|недалеко|где)\b", re.I)
_GIFT = re.compile(r"\b(?P<who>(?:my|our|мой|моя|наша?|мо[яи]|мои) [\w'-]+(?: [\w'-]+)?) "
                   r"(?P<verb>taught|showed|lent|gave|sent|recommended|научил[аи]?|показал[аи]?|подарил[аи]?|прислал[аи]?|одолжил[аи]?) "
                   r"(?:me |us |мне |меня |нам |нас )(?P<what>[^.,!?;]+)", re.I)
_PLAN = re.compile(r"\b(?:i (?:would like|want|hope|plan|intend|aim) to|i'd (?:love|like) to|"
                   r"i(?:'m| am) (?:hoping|planning|saving up) (?:to|for)|я (?:хочу|планирую|мечтаю|надеюсь|собираюсь))\s+(.+)", re.I)
_ACTION = re.compile(r"^(?:(?:on .+?|each .+?|every .+?|after .+?),?\s+)?(?:i|we) "
                     r"(?:(?:often|really|usually|sometimes|also|still|mostly|always|occasionally) )*"
                     r"(?P<verb>[a-z'-]+) (?P<object>.+)", re.I)
_RU_ACTION = re.compile(
    r"\b(?:я|мы) (?:(?:чаще всего|часто|обычно|иногда|всё ещё|каждый день|сейчас|вместе|недавно|вчера|сегодня) )*"
    r"(?:[а-яё-]+(?:юсь|емся|аю|яю|лю|жу|шу|чу|им|ем|ём|ую|ил[аи]?|ал[аи]?|ял[аи]?|ел[аи]?)|"
    r"пеку|хожу|езжу|делаю|строю|собираю|учу|смотрю) (?P<object>.+)",
    re.I,
)
_MODIFIER = re.compile(r"\s+(?:because|every|after work|before work|on (?:weekends|[a-z]+days)|"
                       r"потому что|кажд\w+|после работы|по (?:выходным|будням))\b", re.I)
# A domain supplies the comic angle. The referent and the question come from
# this particular utterance, so two people can tell very different stories in it.
_DOMAINS = (
    ("art", r"paint(?:ed|ing|ings)?|draw(?:ing|ings)?|sketch\w*|photograph\w*|drew|sculpt\w*|"
            r"рису\w*|рисова\w*|фотографир\w*|леплю|лепи\w*",
     ("Я бы прикрепил красный ценник ещё до того, как высохнет краска. Художественный вкус у меня смелый.",
      "Записываюсь в мастерскую. Для начала могу торжественно стоять в стороне и не мешать."),
     ("I should probably stick to being your assistant. I can do a very convincing impression of someone holding still.",
      "I'll take the assistant's job. I can stand very still and pretend I'm part of the exhibition."),
     ("Как ты решаешь, что пора остановиться и работа готова?", "С чего ты начинаешь новую работу?"),
     ("How do you decide a piece is finished?", "What makes you want to start a new one?")),
    ("books", r"books?|novels?|poems?|книг\w*|книж\w*|роман\w*|стих\w*",
     ("Я бы пришёл на минутку и вышел с целой стопкой. Так себе план для свободной полки.",
      "Записываю в список для чтения. Моей закладке явно пора брать помощника."),
     ("I'd go in for one minute and come out with a stack. My bookshelf would lodge a complaint.",
      "It's going on my reading list. My bookmark may need an assistant."),
     ("Что из прочитанного тебе хотелось с кем-нибудь обсудить?", "Какая история тебе особенно запомнилась?"),
     ("What have you read that made you want to talk to someone about it?", "Which story has stayed with you?")),
    ("collection", r"collect(?:ed|ing|ion|ions)?|собираю|коллекц\w*",
     ("Я бы выделил для этого целую полку. Потом честно удивлялся бы, куда делась свободная стена.",
      "Места хватит ещё ровно на один экспонат. Говорят, с этой фразы начинается вторая полка."),
     ("I'd set aside one shelf. Then act surprised when I needed the whole wall.",
      "There's room for exactly one more. I've heard that's how people end up buying a second shelf."),
     ("Какой экспонат ты бы показал мне первым?", "Что должно попасться, чтобы ты захотел добавить это в коллекцию?"),
     ("Which piece would you show me first?", "What makes something worth adding to your collection?")),
    ("craft", r"repair\w*|restor\w*|fix(?:ed|ing)?|knit\w*|sew(?:ing|ed)?|build\w*|potter\w*|"
              r"чиню|чини\w*|ремонтир\w*|реставр\w*|мастерю|вяжу|шью|сшил\w*|леплю",
     ("Я бы напросился в подмастерья. Пока моё главное умение — вовремя подать не тот инструмент.",
      "Если я приду помогать, мне наверняка доверят самую ответственную работу — ничего не трогать."),
     ("I'd volunteer as an apprentice. My main skill is handing over exactly the wrong tool.",
      "I'd start as the apprentice in charge of keeping my hands in my pockets."),
     ("Какую часть работы мне можно доверить в первый день?", "Что у новичка обычно получается с третьей попытки?"),
     ("Which part could you trust a beginner with on day one?", "Which bit takes more practice than it looks?")),
    ("food", r"cook\w*|bak(?:e|ed|es|ing)|bread|recipes?|chef|dumplings?|"
             r"готовлю|готовим|испеч\w*|пеку|печ[её]м|выпеч\w*|рецепт\w*|блюд\w*|повар\w*|хлеб\w*",
     ("Я могу помочь на кухне. По части «попробовать ещё раз» у меня большой опыт.",
      "Записываюсь помощником. Если что, за дегустацию готов отвечать лично."),
     ("I can be useful in a kitchen. I've had plenty of practice asking for another taste.",
      "I'll volunteer for quality control. It's a fancy way of asking for a bite."),
     ("Что ты в следующий раз попробуешь сделать по-другому?", "Какую часть ты точно не доверишь мне?"),
     ("What would you try differently next time?", "Which part would you absolutely refuse to leave to me?")),
    ("walk", r"walk(?:ed|ing)?|hik(?:e|ed|ing)|пешком|гуля\w*|за грибами|в поход|походы",
     ("Я бы пошёл с тобой. Судя по моему чувству направления, прогулка могла бы стать чуть длиннее.",
      "Готов присоединиться. Компас лучше выдать кому-нибудь другому."),
     ("I'd come along. With my sense of direction you'd get a slightly longer walk than planned.",
      "Count me in. Just let someone else hold the compass."),
     ("Что заставляет тебя остановиться по дороге?", "Что мне следовало бы высматривать по пути?"),
     ("What makes you stop along the way?", "What should I keep an eye out for along the path?")),
    ("travel", r"commut\w*|cycle\w*|cycl(?:ed|ing)|rid(?:e|ing)|rode|tram|train|bus(?:es)?|"
               r"bike|ferr(?:y|ies)|поезд\w*|трамва\w*|метро|велосипед\w*|автобус\w*|добира\w*|езжу",
     ("Я бы попросился попутчиком. Торжественно обещаю не спрашивать каждые две минуты, скоро ли приедем.",
      "Кажется, пора оставить путеводитель дома и идти за тобой."),
     ("Mind if I tag along? I promise not to ask if we're there yet every two minutes.",
      "I'd leave the guidebook at home and let you choose the route."),
     ("Что я пропущу на этом маршруте, если всю дорогу смотреть в телефон?", "Какая часть дороги тебе запоминается больше всего?"),
     ("What would I miss along the way if I kept looking at my phone?", "Which part of the journey stays with you?")),
    ("music", r"sing(?:s|ing)?|sang|guitar\w*|piano\w*|drum\w*|rehears\w*|concert\w*|"
              r"play(?:s|ed|ing)? (?:the )?(?:bass|cello|violin|trumpet|flute|saxophone)|оркестр\w*|гитар\w*|"
              r"барабан\w*|пианино|концерт\w*|репетиц\w*|пою|по[её]м",
     ("Если освободится место в группе, я виртуозно играю на кнопке повтора.", "Я бы уже стоял в первом ряду. Билет для преподавателя почём?"),
     ("If there's room for one more, I'm a virtuoso on the replay button.", "I'd be in the front row. Is there a discount for English teachers?"),
     ("Что мне стоит послушать в первую очередь?", "Какой момент тебе хочется повторить?"),
     ("What should I listen to first?", "Which part would you put on repeat?")),
    ("work", r"work(?:s|ed|ing)?|shift\w*|colleague\w*|business|customer\w*|job|"
             r"работ(?:аю|аюсь|аем|ал|ала|а|е|у)|смен[ауые]|заказчик\w*|клиент\w*|коллег\w*",
     ("Я бы заглянул за кулисы рабочего дня. На всякий случай приду и с галстуком, и с кофе.",
      "Если зайду на один рабочий день, начну с должности «старается не мешать»."),
     ("I'd like a backstage pass to that working day. I'd bring both a tie and coffee, just in case.",
      "If I joined you for a day, my official job title would be ‘trying to stay out of the way’."),
     ("Что в таком дне меня бы удивило?", "За какую часть рабочего дня ты отвечаешь лично?"),
     ("What about that day would surprise me?", "Which part of the day is yours to run?")),
    ("game", r"play(?:ed|ing)?|board[- ]?games?|cards?|games?|basketball|football|chess|puzzles?|volleyball|"
             r"игр(?:а\w*|у|ы|ам|ами)|настол\w*|шахмат\w*|спорт\w*|трениру\w*|футбол\w*|баскетбол\w*",
     ("Я бы присоединился. У тебя хоть дают фору тем, кто пока читает правила?",
      "Думаю, нашёл своё место в команде — убедительно кивать, пока объясняют правила."),
     ("I'd play you, provided I get a head start while I'm still reading the rules.",
      "I've found my position on the team. I nod convincingly while someone explains the rules."),
     ("Как бы ты посоветовал мне начать?", "Что отличает удачную попытку от провальной?"),
     ("How would you get a beginner started?", "What makes the difference between a good attempt and a bad one?")),
    ("tech", r"cod(?:e|ed|ing)|program(?:m(?:ed|ing))?|debug(?:ged|ging)?|script(?:s|ed|ing)?|server(?:s)?|software|developer(?:s)?|"
             r"программир\w*|код(?:ю|им|ить)|пиш(?:у|ем)\s+код|питон\w*|сервер\w*|нейросет\w*",
     ("Я уже заготовил кофе и мантру «у меня на компьютере всё работало».",
      "Обещаю смотреть в экран с умным видом и вовремя кивать на слове «баг»."),
     ("I've already got coffee ready and my best ‘it worked on my machine’ face.",
      "I promise to look thoughtful at the screen and nod whenever you say ‘bug’."),
     ("Какой мелкий баг дольше всего притворялся безобидным?", "Какую часть хочется автоматизировать первой?"),
     ("Which tiny bug took the longest to confess?", "Which part would you automate first?")),
    ("cinema", r"movies?|films?|cinema|series|documentar(?:y|ies)|фильм\w*|кино|сериал\w*",
     ("Спойлерное эмбарго включаю прямо сейчас. Даже титры не обсуждаю без предупреждения.",
      "Я тот зритель, который на пятой минуте спрашивает, кто этот человек в синей куртке."),
     ("Spoiler embargo starts right now. Not a word about the ending without a warning.",
      "I'm ready with popcorn and zero self-control around cliffhangers."),
     ("Чем тебя зацепила эта история с первых минут?", "Кому бы ты точно это посоветовал посмотреть?"),
     ("What hooked you in the first ten minutes?", "Who would you immediately recommend it to?")),
    ("sport", r"gym|work(?:ing)?\s+out|workout\w*|jog(?:ging|ged)?|swim(?:ming)?|swam|yoga|fitness|"
              r"спортзал\w*|качалк\w*|тренаж[её]р\w*|бега\w*|пробежк\w*|плава\w*|бассейн\w*|йог\w*",
     ("Моя любимая разминка — уверенно открыть приложение зала и сделать вид, что я уже позанимался.",
      "Почётное место на скамейке болельщиков уже бронирую за собой."),
     ("My favourite warm-up is checking the gym hours and going back to sleep.",
      "I'll happily take the cheering-from-the-sidelines role for this one."),
     ("Что помогает не бросить после первой бодрой недели?", "После какого момента чувствуешь настоящий заряд?"),
     ("What keeps you going past the keen first week?", "When does the good kind of tiredness kick in?")),
    ("pets", r"puppy|puppies|kitten\w*|dogs?|cats?|pets?|щен\w*|кот(?:ик|ёнок|а|у|ом)?|кошк\w*|собак\w*|питом\w*",
     ("Подозреваю, что главный в доме давно уже не ты, а этот хвостатый руководитель.",
      "Официально претендую на должность человека, которому доверяют почесать за ухом."),
     ("I suspect the furry one actually owns the place and lets you pay the bills.",
      "I'm officially applying for the role of person allowed to hand out treats."),
     ("Какая выходка у него самая коронная?", "Как он ясно даёт понять, что пора обратить на него внимание?"),
     ("What's their signature move when they want something?", "How do they let you know they're in charge?")),
)
_DOMAINS = [(name, re.compile(r"\b(?:" + words + r")\b", re.I), ru_lines, en_lines, ru_q, en_q)
            for name, words, ru_lines, en_lines, ru_q, en_q in _DOMAINS]
_DOMAIN_BY_NAME = {row[0]: row for row in _DOMAINS}
_PURSUIT = {
    "art": r"paint(?:s|ed|ing)?|draw(?:s|ing)?|drew|sculpt(?:s|ed|ing)?|рису\w+|рисовал\w*",
    "collection": r"collect(?:s|ed|ing)?|коллекциониру\w*|собираю коллекцию",
    "food": r"cook(?:s|ed|ing)?|bak(?:e|es|ed|ing)|варю|готов(?:лю|им|ил[аи]?)|пек(?:у|ли)|печ[её]м",
    "craft": r"repair(?:ed|s|ing)?|restor(?:e|ed|es|ing)|knit(?:s|ted|ting)?|чин(?:ю|или|им)|мастер\w*",
    "books": r"read(?:s|ing)? (?:a |the |my )?(?:novels?|books?|poems?)|чита\w*",
    "tech": r"cod(?:e|es|ed|ing)|program(?:m(?:s|ed|ing))?|debug(?:s|ged|ging)?|программир\w*|код(?:ю|им|ить)|пиш(?:у|ем)\s+код",
    "cinema": r"(?:watch(?:es|ed|ing)?|saw)\s+(?:a |the |some )?(?:movies?|films?|series)|смотр(?:ю|им|ел[аи]?)\s+(?:фильм\w*|кино|сериал\w*)",
    "music": r"rehears(?:e|es|ed|ing)|sing(?:s|ing)?|sang|(?:игра\w* на |play(?:s|ed|ing)? (?:the )?)(?:гитар\w*|скрипк\w*|пианино|флейт\w*|барабан\w*|саксофон\w*|труб[аеу]|бас\w*|drums?|bass|guitar|piano|cello|violin|flute|trumpet)",
    "game": r"(?:play(?:s|ed|ing)? |игра\w* в )(?:(?:an?|the) )?(?:[\w-]+ )?(?:games?|cards|chess|sports?|football|tennis|настол\w*|шахмат\w*|карты|футбол\w*)",
    "sport": r"jog(?:s|ged|ging)?|swim(?:s|ming)?|swam|work(?:s|ed|ing)?\s+out|бега\w+|плава\w+",
    "walk": r"walk(?:s|ed|ing)?|hik(?:e|es|ed|ing)|гуля\w*|пешком",
    "travel": r"commut(?:e|es|ed|ing)|cycl(?:e|es|ed|ing)|добира\w*|езжу",
}
_PURSUIT = {name: re.compile(r"\b(?:" + verbs + r")\b", re.I) for name, verbs in _PURSUIT.items()}
_SETTING = re.compile(r"\b(?:in|at|near|inside|outside|from|behind|next to|by|в|на|у|около|возле|рядом с)\s+"
                      r"(?:(?:the|an?|my|our|your|local|public|old|new|city|town|school|моей|наш\w*|сво\w*|городск\w*|стар\w*|нов\w*)\s+){0,3}"
                      r"(?:librar(?:y|ies)|kitchens?|work|markets?|offices?|school|galleries|concert halls?|bookshops?|"
                      r"библиотек\w*|кухн\w*|работ[уеы]|рынк\w*|офис\w*|школ\w*|галере\w*)\b", re.I)


def _clean(text):
    return " ".join(text.replace("’", "'").split()).strip(" .!?,;:—–")


def _selection(answer, previous):
    from coach_focus_model import select
    return _clean(select(answer, previous) or answer)


def _sentences(answer):
    return [_clean(part) for part in re.split(r"(?<=[.!?;])\s+", answer) if _clean(part)]


def _said(phrase, ru):
    return f"«{phrase}»" if ru else f"“{phrase}”"


_PERSON = re.compile(r"\b(?:i(?:'m|'ve|'d|'ll)?|me|myself|mine|my|we(?:'re|'ve|'d|'ll)?|us|ourselves|ours|our)\b", re.I)
_YOU = dict(zip("i i'm i've i'd i'll me myself mine my we we're we've we'd we'll us ourselves ours our".split(),
                "you you're you've you'd you'll you yourself yours your you you're you've you'd you'll you yourselves yours your".split()))


def _address(phrase):
    # Match a restricted first-person statement. Reported speech, conditions and
    # unrelated second-person pronouns retain their original perspective in quotes.
    if (not re.match(r"^(?:I|we|my|our)\b", phrase, re.I) or
            re.search(r"[\"«“]|\b(?:you|your|said|asked|told)\b", phrase, re.I)):
        return ""
    phrase = re.sub(r"\bI am\b", "you're", phrase, flags=re.I)
    phrase = re.sub(r"\bI was\b", "you were", phrase, flags=re.I)
    phrase = _PERSON.sub(lambda m: _YOU[m[0].lower()], phrase)
    return phrase[:1].upper() + phrase[1:]


def _intro(phrase, ru):
    if not ru and (reflected := _address(phrase)):
        return reflected + "."
    return _said(phrase, ru) + "."


def _domain(phrase):
    content = _SETTING.sub("", without_passing_vehicle(phrase))
    content = re.sub(r"\b(?:after|before|to) work\b|\b(?:после|до) работы\b", "", content, flags=re.I)
    actions = [(hit.start(), name) for name, verbs in _PURSUIT.items() if (hit := verbs.search(content))]
    if actions:
        return _DOMAIN_BY_NAME[min(actions)[1]]
    # An activity with a direct object outranks an incidental setting. If the
    # prefix has no activity (e.g. “in the library”), keep the setting as evidence.
    main = re.split(r"\s+(?:at|in|inside|outside|near|while|after|before|в|на|около|возле|после|перед)\s+",
                    content, maxsplit=1, flags=re.I)[0]
    if main != content and any(row[1].search(main) for row in _DOMAINS):
        content = main
    return next((row for row in _DOMAINS if row[1].search(content)), None)


def _vary_pair(memory, language, key, choices):
    return _vary(memory, *choices, key="IELTS conversation " + language + " " + key)


def _brief(phrase, maximum=12):
    return phrase if 0 < len(phrase.split()) <= maximum and len(phrase) <= 105 else ""


def _excerpt(phrase):
    # Use a bounded verb phrase first. If the syntax is unfamiliar, preserve a
    # marked extract of the speaker's own words without claiming it is a sentence.
    for part in re.split(r"[,;:]|\s+(?:to (?=[a-z])|before|when|while|even though|когда|перед тем|пока|чтобы)\s*", phrase, flags=re.I):
        if len(part.split()) >= 3 and _brief(part):
            return _clean(part)
    words = phrase.split()
    return " ".join(words[:9]) + "…" if words else ""


def _action(phrase):
    if re.match(r"^(?:at|in|outside|during|on|near|after|before)\b", phrase, re.I):
        phrase = re.sub(r"^[^.!?;]{1,45}?\b(?=(?:I|we)\s)", "", phrase, count=1, flags=re.I)
    match = _ACTION.fullmatch(phrase)
    if match:
        verb = verb_form(match["verb"].lower())
        if (verb and verb[0] not in {"be", "do", "have", "know", "think", "say", "feel", "hope", "live",
                                     "love", "prefer", "dislike", "want", "like", "need", "wish", "enjoy"}):
            obj = _MODIFIER.split(match["object"], maxsplit=1)[0].strip(" ,")
            if _brief(obj, 8) and not re.search(r"[,;]|\b(?:that|who|as|if|not|even though)\b", obj, re.I):
                return verb[0], _PERSON.sub(lambda m: _YOU[m[0].lower()], obj)
    match = _RU_ACTION.search(phrase)
    if match:
        obj = _MODIFIER.split(match["object"], maxsplit=1)[0].strip(" ,")
        if _brief(obj, 8) and not re.search(r"[,;]|\b(?:что|как|когда|но|не)\b", obj, re.I):
            return "", obj
    return "", ""


_EXPLICIT_OBJECT = re.compile(
    r"\b(?:bought|found|lost|built|borrowed|carried|brought|adopted|planted|picked|chose|"
    r"packed|made|kept|fixed|designed|repaired|opened|closed|ordered|wear|wore|painted|saved|use|used|collect(?:ed)?|"
    r"наш[ёе]л|нашла|нашли|купил[аи]?|сшил[аи]?|достал[аи]?|выбрал[аи]?|взял[аи]?|"
    r"прин[её]с(?:ла|ли)?|посадил[аи]?|построил[аи]?|починил[аи]?|заказал[аи]?|придумал[аи]?)\s+"
    r"(?P<obj>[^?!;,.]+)", re.I)
_OBJECT_EDGE = re.compile(r"\s+(?:who|and|but|when|with|since|because|to|from|at|in|into|by|over|for|"
                          r"after|before|on|чтобы|котор\w*|но|когда|дома|из|около|для|на|в|и|за|у)\b", re.I)
_PRONOUN = re.compile(r"\b(?:it|them|they|его|е[ёе]|их|это|он[аои]?)\b", re.I)
_EVENT_NOUN = re.compile(r"\b(?:organized?|held|attended|hosted|entered|ran|put on|took part in|entered|joined) "
                         r"(?P<en>(?:(?:a|the|our|my|an) )?(?:[\w'-]+ ){0,3}(?:contest|race|festival|concert|show|match|game|debate|"
                         r"lesson|rehearsal|ceremony|tournament|auction|class|meeting|trip|tour|interview|performance))\b|"
                         r"\b(?P<ru>(?:(?:нашу?|нов\w+|перв\w+|школьн\w+|сво\w+) )?(?:конкурс\w*|соревновани\w*|выступлени\w*|спектакл\w*|"
                         r"матч\w*|концерт\w*|встреч[ауи]|поездк\w*|турнир\w*|собеседовани\w*|урок\w*|репетиц\w*))\b", re.I)
_DURATION = re.compile(r"^(?:it|that|the whole thing|это|вс[её]|он[ао]?)\s+(?:only |actually |всего )?"
                       r"(?:took|lasted|was over in|finished in|занял\w*|продолжал\w*|длил\w*)\b", re.I)


def _object_reference(previous, pronoun):
    candidates = set()
    for sentence in _sentences(previous):
        objects = [m["obj"] for m in _EXPLICIT_OBJECT.finditer(sentence)]
        if not objects and (simple := _ACTION.fullmatch(sentence)) and verb_form(simple["verb"].lower()):
            if re.match(r"^(?:my|our|the|a|an|some)\b", simple["object"], re.I) and not _NEGATED_CLAIM.match(sentence):
                objects.append(simple["object"])
        for tail in objects:
            obj = _clean(_OBJECT_EDGE.split(tail, maxsplit=1)[0])
            if not _brief(obj, 5) or _PRONOUN.search(obj) or re.match(r"^(?:up|out|of|to|back|me|somebody|myself|мы|себе)(?:\s|$)", obj, re.I):
                continue
            if re.search(r"\b(?:and|or|и|или)\b", tail[:len(obj) + 5], re.I):
                continue
            if pronoun.lower() in {"it", "them", "they"}:
                if bool(re.search(r"\b(?:two|three|some|several|both)\s|(?<!s)s$", obj, re.I)) != (pronoun.lower() != "it"):
                    continue
                obj = re.sub(r"^(?:a|an|some)\s+", "the ", obj, flags=re.I)
                obj = _PERSON.sub(lambda m: _YOU[m[0].lower()], obj)
            elif pronoun.lower() in {"он", "она", "оно", "они"}:
                ending = {"он": r"[бвгджзклмнпрстфхцчшщй]$", "она": r"[ауюя]$", "оно": r"[ое]$", "они": r"[ыи]$"}
                if not re.search(ending[pronoun.lower()], obj, re.I):
                    continue
            candidates.add(obj)
    return candidates.pop() if len(candidates) == 1 else ""


def _contextual_detail(chosen, previous, ru):
    pronoun = _PRONOUN.search(chosen)
    if not pronoun or not previous or re.search(r"\b(?:if|would|might|если бы)\b", chosen, re.I):
        return ""
    # A subordinate 'it' in a statement about another named object is ambiguous.
    if pronoun.start() > 0 and (len(chosen[:pronoun.start()].split()) > 6 or re.search(r"[,;.!?]", chosen[:pronoun.start()])):
        return ""
    obj = _object_reference(previous, pronoun[0])
    if not obj:
        return ""
    if ru:
        return f"Про «{obj}» теперь есть ещё одна подробность — «{chosen}»."
    if pronoun[0].lower() not in {"it", "they", "them"} or not re.match(r"^(?:(?:even|now|then) )?(?:I|we|it|they|my|our)\b", chosen, re.I):
        return ""
    fragment = chosen[:pronoun.start()] + obj + chosen[pronoun.end():]
    reflected = _address(fragment) or _PERSON.sub(lambda m: _YOU[m[0].lower()], fragment)
    return reflected[:1].upper() + reflected[1:] + "."


def _duration_followup(chosen, context, ru):
    if not context or not _DURATION.match(chosen) or not (duration := _UNIT.search(chosen)):
        return ""
    events = {(event["en"] or event["ru"]).strip() for event in _EVENT_NOUN.finditer(context)}
    if len(events) != 1:
        return ""
    event = events.pop()
    value = duration[0]
    if ru:
        return f"Значит, на «{event}» ушло {value}. Какой момент запомнился?"
    item = re.sub(r"^(?:a|an|my|our)\s+", "the ", event, flags=re.I)
    return f"{item[:1].upper() + item[1:]} lasted {value}. What was the moment you'd replay from it?"


def _pick_up(phrase, ru):
    """Pick up an object the learner actually named, keeping its modifiers."""
    _, obj = _action(phrase)
    if obj and not re.match(r"^(?:it|them|это|этим|их|его|ей)\b", obj, re.I):
        return obj[:1].upper() + obj[1:] + "?"
    return _intro(phrase, ru)


def _is_fragment(phrase):
    return (len(phrase.split()) <= 4 and not re.match(r"^(?:я|мы|он[аи]?|it|that|he|she|they|i|we)\b", phrase, re.I)
            and not re.search(r"\b(?:was|went|is|are|бы[лт]\w*|живу|люблю)\b", phrase, re.I))


_IDENTITY = re.compile(r"^(?:(?P<prefix>actually|in fact|вообще[- ]то|на самом деле)[, ]+)?"
                       r"(?:it (?:was|wasn't|is)|это (?:был[аио]? |были )?)\s*(?P<person>[^.;,!?]{2,54}?)"
                       r"(?:(?:,?\s+(?P<suffix>actually|in fact|вообще[- ]то|на самом деле))|(?=[.!?]|$))"
                       r"\s*(?:[.;!?]\s*|$)(?P<detail>.*)$", re.I)


def _identity_revision(clean):
    match = _IDENTITY.fullmatch(clean)
    if match and (match["prefix"] or match["suffix"]) and _brief(match["person"], 6):
        return match
    return None


def _story_correction(clean, previous):
    if corrected := _corrected(clean, previous):
        return corrected
    sentences = _sentences(clean)
    for i in range(1, len(sentences)):
        # A correction in sentence two can reverse the whole first sentence.
        update = ". ".join(sentences[i:])
        if corrected := _corrected(update, sentences[i - 1]):
            return corrected
    return ""


def _corrected(clean, previous):
    if previous and (repair := story_time.correction(clean)):
        return repair.value
    if previous and _identity_revision(clean):
        return clean
    repair = _REPAIR.search(clean)
    prefix = _CORRECTION.match(clean)
    if repair:
        return _clean(clean[repair.end():])
    if _REVISION.match(clean):
        return clean
    if previous and re.match(r"^(?:not|не)\s", clean, re.I):
        parts = re.split(r"[,.;!]\s*", clean, maxsplit=1)
        if len(parts) == 2 and (re.search(r"\b(?:sorry|rather|actually|перепутал\w*|оговорил\w*|точнее)\b", clean, re.I)
                                or re.match(r"^(?:а |из |в |на |from |in |by |at |on )", parts[1], re.I)):
            return clean
    updated = re.match(r"^(?:actually|in fact|вообще[- ]то|на самом деле)\b[, ]+(.+)", clean, re.I)
    if updated and previous and (_changed_actor(updated[1], previous) or _NEGATED_CLAIM.match(updated[1])):
        return updated[1]
    if prefix and (previous or _NEGATIVE.search(clean)):
        return _clean(clean[prefix.end():])
    return ""


def _changed_actor(phrase, previous):
    match = re.match(r"(?P<actor>my [\w'-]+) (?P<verb>[a-z]+) (?:it|that|them)\b", phrase, re.I)
    old = re.search(r"\b(?P<actor>my [\w'-]+|i|we) (?P<verb>[a-z]+) (?P<object>[^.!?;,]+)", previous, re.I)
    if not match or not old or old["actor"].casefold() == match["actor"].casefold():
        return None
    verb = verb_form(match["verb"].lower())
    if not verb or verb != verb_form(old["verb"].lower()):
        return None
    return match, old


def _accept_correction(detail, previous, ru):
    # An answer such as "My sister did" can correct the actor of the previous
    # event. Restore its object only when the learner repeats the same verb.
    if update := _identity_revision(detail):
        person = update["person"]
        detail = _clean(update["detail"])
        if ru:
            return f"Тогда поправлюсь — «{person}»." + (f" И важная подробность — «{detail}»." if _brief(detail, 15) else "")
        corrected = _PERSON.sub(lambda m: _YOU[m[0].lower()], person)
        if re.search(r"\bit wasn't\b", update[0], re.I):
            return f"Right, it wasn't {corrected}." + (f" {detail}." if _brief(detail, 15) else "")
        return f"Ah, it was {corrected}." + (f" {detail}." if _brief(detail, 15) else "")
    contrast = re.match(r"^(?:не|not)\s+([^.,!?;]+)[,.]\s*(?:(?:sorry|точнее|вернее)[., ]+)?(.+)$", detail, re.I)
    if contrast:
        corrected = re.split(r"(?<=[.!?])\s+", contrast[2].strip(), maxsplit=1)[0].strip(" .!")
        corrected = re.sub(r"^(?:а|but)\s+", "", corrected, flags=re.I)
        if ru:
            return f"Тогда верно — «{corrected}»."
        return f"Right, {_said(corrected, False)}."
    if not ru:
        if reassigned := _changed_actor(detail, previous):
            new, old = reassigned
            actor = _PERSON.sub(lambda m: _YOU[m[0].lower()], new["actor"]).capitalize()
            obj = re.sub(r"^(?:me|us) ", "", old["object"], flags=re.I)
            obj = re.split(r"\b(?:because|when|so that)\b", obj, maxsplit=1, flags=re.I)[0].strip()
            obj = _PERSON.sub(lambda m: _YOU[m[0].lower()], obj)
            if _brief(obj):
                return f"{actor} {new['verb']} {obj}. I had the wrong person."
        actors = re.search(r"\bI (?:didn't|did not) ([a-z]+) (?:it|that)[.,;!]\s*"
                           r"(my [a-z][a-z '-]{0,24}?) did\b", detail, re.I)
        if actors:
            actor = _PERSON.sub(lambda m: _YOU[m[0].lower()], actors[2])
            prior = re.search(r"\b(?:I|we) ([a-z]+) (.+?)(?=[.,;!?]|\s+(?:because|when|and then)\b|$)", previous, re.I)
            form = verb_form(prior[1].lower()) if prior else None
            if form and form[0] == actors[1].lower() and _brief(prior[2], 8):
                return f"Right, it was {actor} who {prior[1]} {prior[2]}. I had the wrong person."
            return f"Right, it was {actor} who did that. I had the wrong person."
    return (f"Тогда поправлюсь — «{detail}»." if ru else f"Right, let me put that correctly. “{detail}”.")


def _why(reason, ru):
    if re.search(r"\b(?:never (?:been|visited|seen)|никогда не (?:был\w*|видел\w*|ездил\w*))\b", reason, re.I):
        return ("Путешествие уже началось, а билет ещё покупать не пришлось. Что хотелось бы увидеть вживую?"
                if ru else "The trip has started and you haven't even bought a ticket. What would you most like to see in person?")
    if re.search(r"\b(?:витрин\w*|дорог(?:о|ая|ой|ие)|дешев\w*|деньг\w*|денег|цен[ауые]|эконом\w*|"
                 r"cheaper|expensive|money|save up|saves? me|affordable|free of charge|costs?)\b", reason, re.I):
        return ("Мой внутренний бухгалтер одобряет. На что лучше потратить то, что удалось сэкономить?"
                if ru else "My inner accountant approves. What would you rather spend that money on?")
    if re.search(r"\b(?:relax\w*|quiet\w*|peaceful|switch off|clear my head|calm\w*|"
                 r"тишин\w*|тише|спокой\w*|отдохн\w*|расслаб\w*|отвлеч\w*)\b", reason, re.I):
        return ("Ладно, режим «не беспокоить» включён даже у преподавателя. А когда ты замечаешь, что уже отдохнул?"
                if ru else "Even the English teacher can go on silent mode for that. When do you notice yourself starting to unwind?")
    if re.search(r"\b(?:remind\w*|memor(?:y|ies)|childhood|ностальг\w*|вспомина\w*|напомина\w*|детств\w*)\b", reason, re.I):
        return ("Получается ещё и машина времени. Какое воспоминание всплывает первым?"
                if ru else "So it doubles as a time machine. Which memory comes back first?")
    return ""


_CLOCK = re.compile(r"\b(?:before (?:dawn|sunrise|the sun (?:rises|comes up))|night[- ]?shifts?|overnight|at dawn|"
                    r"в ночн\w+ смен\w*|ночн\w+ смен\w*|до рассвета|на рассвете|по ночам)\b", re.I)
_MATERIAL = re.compile(r"\b(?:made|built|fashioned|folded|cut) (?P<object>[^,.!?;]{2,40}?) (?:out of|from) "
                       r"(?P<substance>[^,.!?;]{2,45})|(?P<ru_object>[а-яё-]+) (?:мы |я |он[аи]? )?"
                       r"(?:сделал[аи]?|смастерил[аи]?|согнул[аи]?|вырезал[аи]?) из (?P<ru_substance>[^,.!?;]{2,45})", re.I)
_INVITE = re.compile(r"\b(?:invited|called over|позвал[аи]?|пригласил[аи]?) (?P<company>[\w' -]{2,54}?) "
                     r"(?P<purpose>to [a-z][^.,!?;]+|[а-яё]+(?:ть|ться)\b[^.,!?;]*)", re.I)
_BREAKS = re.compile(r"^(?P<device>(?:my|our|the) (?:(?!keeps?\b|kept\b)[a-z'-]+ ){0,2}?(?!keeps?\b|kept\b)[a-z'-]+) "
                     r"(?:(?:keeps? |kept )?(?:break(?:s|ing)? down|jam(?:s|ming)?|stall(?:s|ing)?)"
                     r"|(?:doesn't|didn't|wouldn't) (?:work|start))\b", re.I)
_AVOID = re.compile(r"\b(?:to avoid|so (?:i|we) (?:don't|didn't|wouldn't) (?:have to )?|"
                    r"чтобы не )\s*(?P<avoid>[^,.!?;]{3,85})", re.I)
_CONDITIONS = re.compile(r"\b(?:when it (?:rains|snows|freezes)|in (?:the )?(?:rain|snow|heat)|"
                         r"в (?:дождь|снег|жару|мороз)|(?:когда ид[её]т|если ид[её]т) (?:снег|дождь))\b", re.I)
_LANGUAGE = re.compile(r"\b(?:count(?:ing)?|sing(?:ing)?|read(?:ing)?|write|writing|name|spell(?:ing)?)"
                       r"\b[^.!?]{0,32}\bin (?P<lang>[A-Z][a-z]{2,14})\b")
_BREAKTIME = re.compile(r"\b(?:bring(?:s)?|brought|прин[её]с\w*|принос\w*)\b[^.,!?;]{0,45}?"
                        r"\b(?P<drink>(?:coffee|tea|sandwiches|breakfast|lunch|кофе|чай|бутерброды|обед|завтрак))\b", re.I)
_RESTORE = re.compile(r"\b(?:repair(?:ed|ing|s)?|fix(?:ed|ing|es)?|restor(?:e|ed|es|ing)|"
                      r"чин(?:ю|им|ил[аи]?)|ремонтир(?:ую|уем|овал[аи]?)|реставрир(?:ую|уем|овал[аи]?)) (?P<item>[^.;,!?]+)", re.I)
_ITEM_END = re.compile(r"\s+(?:and (?:I|we)|in |at |with |for |because|every|on |after|before|когда|в |на |у |по |с |чтобы|котор\w*)\b", re.I)


def _specific_turn(clean, chosen, prior, previous_question, memory, language):
    """Combine the actor, prop, constraint or consequence named in an account."""
    ru = language == "ru"
    pair = lambda a, b: a if ru else b
    def choose(key, *pairs):
        return _vary_pair(memory, language, key, tuple(pair(*p) for p in pairs))

    # Only use an asserted event. Conditional weather itself is explicitly
    # introduced as a condition below and does not imply it happened today.
    if _CONDITIONS.search(clean) and (len(re.split(r"[.;!]\s+", clean)) > 1 or _CONTRAST.search(clean) or prior):
        weather = _CONDITIONS.search(clean)
        variant = _clean(re.split(r"[.!?;]", clean[weather.start():], maxsplit=1)[0])
        if _brief(variant) and len(variant.split()) > len(weather[0].split()):
            line = pair(f"«{variant}». Получается, вашим расписанием заведует прогноз погоды.",
                        f"“{variant}”. So the forecast gets the casting vote on your routine.")
            if prior:
                return line + pair(" Довольно строгий у вас диспетчер.", " That's a pretty demanding dispatcher."), "playful"
            return line + pair(" А какой вариант ты выбрал бы сам?", " Which version would you choose for yourself?"), "playful"
    if _NEGATED_CLAIM.match(clean) or re.match(r"^(?:если бы|if I|if we|suppose we)\b", clean, re.I):
        return None
    if repair := _RESTORE.search(chosen):
        item = _clean(_ITEM_END.split(repair["item"], maxsplit=1)[0])
        if _brief(item, 5) and not re.match(r"^(?:it|them|его|её|их|это)$", item, re.I):
            same_team = _COMPANY.search(chosen)
            opener = pair(f"«{item}» — у тебя, похоже, даже у поломок есть шанс на помилование.",
                          f"Apparently “{item}” can appeal to you for a stay of execution.")
            if same_team:
                team = same_team["ru"] or same_team[0]
                question = pair(f"Кто у вас {team} первым решает, что вещь ещё можно спасти?",
                                "Which of you usually decides something is still worth saving?")
            else:
                question = pair("Как ты решаешь, что вещь ещё можно спасти?", "How do you decide something is still worth saving?")
            if motivation := _CAUSE.search(chosen):
                reason = _brief(_clean(chosen[motivation.end():]))
                if reason:
                    return opener + pair(f" А у твоего решения есть вполне конкретная причина — «{reason}».",
                                         f" And you've given me your reason, “{reason}”."), "playful"
            return opener + " " + question, "playful"
    instrument = re.search(r"\b(?:I|we) (?:use|used|carry|carried|bring|brought) ([^,.;!?]{2,65}?) (?:to|for) ([^,.;!?]+)|"
                           r"\b(?:я|мы) (?:использу\w+|бер[ёе]м|беру|ношу|носим) ([^,.;!?]{2,55}?),? чтобы ([^,.;!?]+)", clean, re.I)
    if instrument:
        obj = _clean(instrument[1] or instrument[3])
        purpose = _clean(re.split(r"\b(?:before|while|when|перед тем|пока|когда)\b", instrument[2] or instrument[4], maxsplit=1, flags=re.I)[0])
        if _brief(obj, 7) and _brief(purpose, 12):
            return pair(f"«{obj}» для задачи «{purpose}»? Если делать по-твоему, в списке снаряжения будет отдельный раздел с инструкцией.",
                        f"“{obj}” just to “{purpose}”? Remind me never to show up for your version of this empty-handed."), "playful"
    if made := _MATERIAL.search(clean):
        substance = _clean(made["ru_substance"] or made["substance"])
        product = _clean(made["ru_object"] or made["object"])
        if _brief(product, 5) and _brief(substance, 6):
            line = pair(f"{product.capitalize()} — из {substance}! С вами даже у обычных вещей внезапно начинается вторая карьера.",
                        f"{product[:1].upper() + product[1:]} out of {substance}! Even ordinary objects change careers around you.")
            return line + pair(" Как вы догадались попробовать именно такой материал?", " What made you try that particular material?"), "playful"
    if event := _INVITE.search(clean):
        purpose, people = _clean(event["purpose"]), _clean(event["company"])
        if _brief(purpose, 8) and _brief(people, 4):
            line = pair(f"«{people} {purpose}» — у вашей истории уже появилась публика. Билеты хоть пока бесплатные?",
                        f"“{people} {purpose}” — your story has an audience now. Are tickets still free?")
            return line, "playful"
    why = _CAUSE.search(clean)
    if why and (machine := _BREAKS.match(_clean(clean[why.end():]))):
        device = _PERSON.sub(lambda m: _YOU[m[0].lower()], machine["device"])
        first = _clean(clean[:why.start()])
        line = pair(f"«{device}» нашёл способ переложить свою работу на тебя.",
                    f"{device.capitalize()} has found a way to outsource its job to you.")
        return line + " " + (_intro(first, ru) if _brief(first) else "") + pair(
            " Что ты выберешь, если на этой неделе всё будет работать?", " What would you choose if everything actually worked this week?"), "playful"
    if avoid := _AVOID.search(clean):
        reason = _clean(avoid["avoid"])
        if _brief(reason, 8):
            main = re.split(r"\s+(?:чтобы|so|to avoid)\b", clean, maxsplit=1, flags=re.I)[0].strip(" ,.")
            if _brief(main, 14):
                return (pair(f"«{main}» — вот твой рецепт, как не {reason}. Похоже, тебя трудно застать в очереди на что бы то ни было.",
                             f"“{main}” — your workaround for “{reason}”. Remind me to let you choose the route when we're running late."),
                        "playful")
    clock = _CLOCK.search(clean)
    if clock:
        phrase = next((_clean(p) for p in re.split(r"[.,;!?]|\s+(?:but|because|потому что|но)\s+", clean, flags=re.I)
                       if _CLOCK.search(p)), "")
        if _brief(phrase, 15):
            question = choose("clock questions", ("У тебя завтрак считается по часам или по ощущению?", "Does breakfast go by the clock or by how it feels?"),
                              ("В какой момент ты решаешь, что рабочий день закончился?", "When does the day finally feel over for you?"))
            addition = _clean(clean[why.end():]) if why else ""
            punch = choose("early hours",
                           ("Твоему будильнику самому нужен будильник.", "Even your alarm clock needs an alarm clock."),
                           ("Похоже, сначала встаёшь ты, а уже потом солнце спрашивает, можно ли ему начинать.",
                            "Sounds like the sun checks with you before it clocks in."))
            if addition and _brief(addition, 12):
                question = pair(f"С таким условием, как «{addition}», поспать ему точно не дадут.",
                                f"With a deadline like “{addition}”, it doesn't get to hit snooze either.")
            return " ".join((_intro(phrase, ru), punch, question)), "playful"
    if ritual := _BREAKTIME.search(clean):
        cause = _clean(clean[:ritual.start()])
        actor = re.search(r"\b((?:my|our|мой|моя|наш|наша) [\w-]+)\s*$", cause, re.I)
        if actor:
            who = _PERSON.sub(lambda m: _YOU[m[0].lower()], actor[1])
            drink = ritual["drink"]
            return (pair(f"«{actor[1]}» и {drink} — вот кто у вас заведует самой важной частью перерыва. Мне можно к вам со своей кружкой?",
                         f"{who.capitalize()} brings the {drink}? You clearly know exactly who to keep on your team. Have you saved a seat for me?"),
                    "playful")
    learned = _LANGUAGE.search(clean)
    if learned and prior:
        phrase = _clean(learned[0])
        return (pair(f"«{phrase}» — ухитрился превратить обычное дело в бесплатный урок языка. Мне уже пора переживать за свою работу?",
                     f"You've turned “{phrase}” into a free language lesson on the move. Should I be worried about my job?"),
                "playful")
    if (not ru and re.match(r"^(?:at last |yesterday |today |finally )?(?:i|we) (?:finally )?(?:got|reached|managed|finished|made)\b", chosen, re.I)
            and re.search(r"for the first time\b", chosen, re.I)):
        return f"{_intro(chosen, False)} That's one ‘I can't’ you can cross off the list.", "playful"
    return None


def _joke_turn(answer, language, style, previous_question):
    from sam_qwen import instant_joke_reply
    hist = [{"role": "assistant", "text": previous_question}] if previous_question else None
    return instant_joke_reply(answer, language=language, style=style, history=hist)


def followup(answer, memory, language, *, previous_answer="", previous_question="", story_history=None):
    """Respond to a learner answer. Let the caller handle lesson commands and sensitive scenes."""
    ru = language == "ru"
    pair = lambda a, b: a if ru else b
    clean = _clean(answer)
    if not clean:
        return None
    if _SENSITIVE.search(clean):
        return pair("Понимаю. Расскажи столько, сколько тебе удобно.", "I hear you. Tell me as much or as little as you like."), "encouraging"
    if joke := _joke_turn(answer, language, "edgy", previous_question):
        return joke
    chosen = _selection(clean, previous_answer + " " + previous_question)
    correction = _story_correction(clean, previous_answer)
    if correction:
        detail = _clean(correction)
        if not _identity_revision(detail) and not _brief(detail, 24):
            detail = _selection(detail, previous_question)
        return _accept_correction(detail, previous_answer, ru), "encouraging"

    prior = _selection(previous_answer, previous_question) if previous_answer else ""
    context = story_context.resolve(answer, story_history, language) if story_history is not None else None
    if context:
        linked = story_reply.respond(answer, story_history, language, memory, playful=True, context=context)
        if linked:
            return linked
    if specific := _specific_turn(clean, chosen, prior, previous_question, memory, language):
        return specific
    if scene := situation_joke(clean, previous_answer, language, memory):
        joke, question = scene
        # A developed answer may already give the reason for this choice.
        if cause_in_scene := _CAUSE.search(chosen):
            reason = _brief(_clean(chosen[cause_in_scene.end():]), 16)
            if reason:
                reflection = pair(f"Теперь понятно, откуда это взялось — «{reason}».",
                                  f"That part about “{reason}” puts it in perspective.")
                return joke + " " + reflection, "playful"
        return joke + " " + question, "playful"
    if story := event_reply(clean, previous_answer, language, memory):
        return story, "playful"
    if context:
        single = story_reply.single_event(context, language)
        if single:
            return single
    sentences = _sentences(clean)
    context = previous_answer
    # Look beyond the ranked clause for an outcome that refers back to an event
    # in this same turn. A standalone "It still works" is weak evidence. "I
    # bought a compass. It still works" has a clear object and tells a story.
    for i in reversed(range(1, len(sentences))):
        earlier = ". ".join(sentences[:i])
        if _contextual_detail(sentences[i], earlier, ru) or _duration_followup(sentences[i], earlier, ru):
            chosen = sentences[i]
            break
    for i, sentence in enumerate(sentences):
        if sentence == chosen and i:
            context = ". ".join(sentences[:i])
            break
    if timed_event := _duration_followup(chosen, context, ru):
        return timed_event, "neutral"
    reference = _contextual_detail(chosen, context, ru) if story_history is None else ""
    if reference:
        # A pronoun with a single explicit antecedent carries more meaning than
        # repeating the action without its object or switching to an adjacent noun.
        later = next((s for s in reversed(sentences) if s != chosen and s not in context and _brief(s, 9)), "")
        if later:
            return reference + " " + _intro(later, ru), "neutral"
        choices = pair(("И что ты в итоге решил с этим делать?", "Ты бы второй раз поступил так же?", ""),
                       ("What did you decide to do next?", "Would you do it the same way a second time?", ""))
        follow = _vary_pair(memory, language, "reference", choices)
        return " ".join(p for p in (reference, follow) if p), "neutral"
    plan = _PLAN.search(chosen)
    if plan and (aim := _brief(_CAUSE.split(plan[1], maxsplit=1)[0], 13)):
        lines = pair((f"«{aim}» — уже цель. Я пока полезен на должности группы поддержки.",
                      f"«{aim}». Записываю твою заявку и освобождаю место для истории о первой попытке."),
                     (f"You've got “{aim}” in mind. I'll apply for the cheerleading job.",
                      f"“{aim}” goes on the wish list. I'll save a space for the story of your first attempt."))
        qs = pair(("Какой первый шаг кажется реальным?", "Что приблизило бы тебя к этому прямо сейчас?"),
                  ("What would be a realistic first step?", "What would get that plan a little closer right now?"))
        return _vary_pair(memory, language, "plan", lines) + " " + _vary_pair(memory, language, "plan question", qs), "playful"
    cause = _CAUSE.search(chosen)
    contrast = _CONTRAST.search(chosen)
    # Keep both sides of a correction or contrast together if they fit, so a
    # prior preference is never attributed to the speaker as a current one.
    if contrast and not cause and _brief(chosen, 19):
        left, right = _clean(chosen[:contrast.start()]), _clean(chosen[contrast.end():])
        if left and right:
            if _AMOUNT.search(chosen) or re.search(r"\b(?:costs?|price|стоит|цен[ауые])\b", chosen, re.I):
                qs = pair(("Что ещё приходится закладывать в цену?", "Как ты решаешь, когда цена справедливая?"),
                          ("What else goes into the price?", "How do you decide if the price is fair?"))
            else:
                qs = pair(("Что склонило тебя ко второму варианту?", "Какой из этих вариантов больше на тебя похож?"),
                          ("What tipped the balance for you?", "Which side of that sounds more like you?"))
            line = pair(f"«{left}» и «{right}» — про тебя, оказывается, надо дослушивать историю до конца.",
                        f"“{left}” and “{right}”. You're a risky person to write a one-line introduction for.")
            return line + " " + _vary_pair(memory, language, "contrast question", qs), "playful"

    main = _clean(chosen[:cause.start()]) if cause else chosen
    reason = _clean(chosen[cause.end():]) if cause else ""
    if cause and not main and prior:
        main = _clean(_CAUSE.split(prior, maxsplit=1)[0])
    domain = _domain(main) or _domain(chosen)
    lead = _brief(main)
    if not lead:
        clauses = re.split(r"\s*[,;:]\s*|\s+(?:and then|and I|and we|а потом|и потом|и я|а ещё)\s+", main, flags=re.I)
        lead = next((_brief(c) for c in clauses if _brief(c) and len(c.split()) >= 2), "")
    if not lead:
        lead = _excerpt(main or chosen)
    # Never turn a negative, conditional or quoted preference into a positive fact.
    negative = bool(_NEGATED_CLAIM.match(main))
    if negative:
        if not _brief(chosen, 17):
            return None
        prompt = pair("Что тебе подошло бы лучше?", "What would suit you better?")
        if re.search(r"\b(?:couldn't|can't|wasn't able|не (?:смог\w*|получилось))\b", chosen, re.I):
            prompt = pair("Как ты тогда вышел из положения?", "What did you do instead?")
        return _intro(chosen, ru) + " " + prompt, "encouraging"

    company = _COMPANY.search(chosen)
    place = _PLACE.search(chosen)
    gift = _GIFT.search(chosen)
    if gift and not reason and _brief(chosen, 18):
        learning = re.search(r"taught|showed|науч|показа", gift["verb"], re.I)
        jokes = (pair(("Мне бы тоже такого наставника. Обещаю быть тем учеником, который хотя бы помнит, где оставил блокнот.",
                       "Я уже готов поменяться с тобой местами у доски."),
                      ("I could use a teacher like that. I'd be the pupil who at least remembers where he left his notebook.",
                       "Looks like I could swap seats with you and take a lesson myself."))
                 if learning else pair(("Такие истории в магазине в комплект не кладут.", "Вот зачем у вещей должна быть графа «биография»."),
                                      ("You don't get a backstory like that off a shop shelf.", "Some things deserve a biography of their own.")))
        qs = (pair(("Что стало понятно только после показа?", "Что у тебя впервые получилось самостоятельно?"),
                   ("What only clicked once you saw it done?", "What was the first part you managed by yourself?"))
              if learning else pair(("Что ты с этим сделал первым делом?", "Как эта вещь пригодилась тебе потом?"),
                                    ("What did you do with it first?", "How did you end up using it?")))
        return (_intro(chosen, ru) + " " + _vary_pair(memory, language, "mentor", jokes)
                + " " + _vary_pair(memory, language, "mentor question", qs)), "playful"
    if place:
        area = _PLACE_CUT.split(place[1], maxsplit=1)[0].strip()
        if _brief(area, 4) and not domain and not company:
            lines = pair((f"Представь, что я впервые слышу «{area}», а экскурсовод из меня так себе.",
                          f"«{area}» уже есть у меня в маршруте. Теперь нужен местный знаток."),
                         (f"I've got {area} on my map. It's a terrible guide to the good bits, though.",
                          f"If I showed up in {area} with a guidebook from the airport, I'd need rescuing."))
            qs = pair(("С какого места ты бы начал мою экскурсию?", "Что я пропущу, если проведу там только час?"),
                      ("Where would you start my tour?", "What would I miss if I only had an hour there?"))
            if not reason:
                return _vary_pair(memory, language, "place", lines) + " " + _vary_pair(memory, language, "place question", qs), "playful"

    prompt = ""
    reason_detail = ""
    if reason and _brief(reason, 18):
        reason_detail = _said(reason, ru)
        if why := _why(reason, ru):
            content = _pick_up(lead, ru) if lead else ""
            return " ".join(p for p in (content, reason_detail + "?", why) if p), "playful"
        # In a developed answer the learner has already joined the action to its
        # reason. Acknowledging both gives them space instead of another question.
        if (domain or company) and len(clean.split()) >= 10:
            first = _pick_up(lead, ru) if lead else ""
            last = pair(f"И вот зачем это всё — «{reason}». Теперь понятно.",
                        f"And the part that makes it matter is “{reason}”. That makes sense.")
            if domain:
                name, _, ru_lines, en_lines, _, _ = domain
                joke = _vary_pair(memory, language, name, pair(ru_lines, en_lines))
            else:
                joke = ""
            return " ".join(p for p in (first, last, joke) if p), "playful" if joke else "neutral"
        prompt = pair(f"Что для тебя изменилось бы без вот этой детали — «{reason}»?",
                      f"Would your choice change without that part about “{reason}”?")
    elif company:
        if ru:
            person = company["ru"] or company[0]
            prompt = "Кто из вас за что отвечает, когда вы вместе?" if not company["ru"] else (
                f"А когда ты {person}, кто из вас обычно берёт инициативу?")
        else:
            person = "your " + company["en"] if company["en"] else _said(company[0], False)
            prompt = f"When you're with {person}, which part usually falls to you?"
    else:
        amount = _AMOUNT.search(chosen)
        routine = _ROUTINE.search(chosen)
        measure = _UNIT.search(chosen)
        if amount:
            value = amount[0]
            if re.search(r"\b(?:costs?|price|paid|charged|sold|bought|fee|стоит|цен[ауые]|заплат\w*|купил\w*|продал\w*)\b", chosen, re.I):
                prompt = pair(f"{value} — достойная цена, как тебе кажется?", f"Does {value} sound like a fair price to you?")
        elif measure:
            value = measure[0]
            if re.search(r"\b(?:minute|hour|минут|час)", value, re.I):
                if re.search(r"\b(?:lasted|took|managed|finished|complete\w*|in only|длил\w*|уложи\w*|успел\w*|закончи\w*|продолжал\w*|заня\w*)\b", chosen, re.I):
                    prompt = pair(f"Что за эти {value} оказалось самым трудным?" if not re.match(r"^(?:1\s+|один\s+|пол)", value, re.I)
                                  else f"Что за {value} оказалось самым трудным?",
                                  f"What was the trickiest part of those {value}?")
                elif routine:
                    prompt = pair(f"Каждый раз выходит примерно {value}?", f"Does it usually take about {value}?")
        elif routine:
            value = routine[0]
            prompt = pair(f"Ты упомянул «{value}». Что могло бы нарушить этот ритм?",
                          f"You mentioned “{value}”. What would make you break that routine?")

    if domain:
        name, _, ru_lines, en_lines, ru_q, en_q = domain
        joke = _vary_pair(memory, language, name, pair(ru_lines, en_lines))
        complete = previous_answer and not prompt and len(clean.split()) >= 14 and re.search(r"[.!;]\s+\w", clean)
        follow = "" if complete else prompt or _vary_pair(memory, language, name + " question", pair(ru_q, en_q))
        return " ".join(p for p in (_pick_up(lead, ru) if lead else "", joke, follow) if p), "playful"

    verb, obj = _action(lead)
    if obj and not prompt and not re.match(r"^(?:it|them|that|this|это|этим|их|его|её|ей)\b", obj, re.I):
        if verb and not ru:
            choices = (f"If I tried to {verb} {obj}, what's the first thing you'd have to stop me doing?",
                       f"I've volunteered to {verb} {obj}. What do I need to know before I make a complete mess of it?",
                       f"Imagine teaching me to {verb} {obj} in a minute. What's the one thing I have to get right?")
            return _vary_pair(memory, language, "learner action", choices), "playful"
        if ru and _brief(obj, 6):
            choices = (f"Если я тоже за это возьмусь — «{obj}» — на чём я первым делом проколюсь?",
                       f"«{obj}» звучит как дело с хитринкой. Что новичку там важно не перепутать?",
                       f"Допустим, я напросился в помощники с «{obj}». Что бы ты мне доверил в первый день?")
            return _vary_pair(memory, language, "learner action ru", choices), "playful"
    if _is_fragment(lead) and prior and not cause:
        # A short fragment can be the missing person, time or place in the last
        # question, but "yes"/"no" alone is not evidence of which fact changed.
        if re.match(r"^(?:yes|no|not really|sure|да|нет|не знаю)$", lead, re.I):
            return None
        if not re.search(r"\b(?:what|who|where|when|how|which|кто|где|когда|как|како\w*|что|с кем)\b", previous_question, re.I):
            prior = ""
        if prior:
            if re.search(r"\b(?:where|где|куда)\b", previous_question, re.I):
                return pair(f"«{lead}» — что выделяет это место среди остальных?", f"“{lead}” — what makes that place stand out?"), "neutral"
            if re.search(r"\b(?:who|кто|с кем)\b", previous_question, re.I):
                return pair(f"«{lead}» — а как вы в это ввязались вместе?", f"“{lead}” — how did the two of you get involved together?"), "neutral"
            if re.search(r"\b(?:when|когда)\b", previous_question, re.I):
                return pair(f"А почему именно «{lead}»?", f"What made “{lead}” the right time?"), "neutral"
    if prompt:
        return _intro(lead, ru) + " " + prompt, "neutral"
    if prior and len(sentences) > 1:
        extra = next((s for s in reversed(sentences) if s != chosen and _brief(s, 10)), "")
        if extra:
            options = pair((f"Теперь понятнее, к чему ты вёл. Особенно запомнилось «{extra}».",
                            f"После «{lead}» я бы не сразу ожидал продолжения «{extra}».",
                            f"В твоём рассказе рядом оказались «{lead}» и «{extra}». Как они связаны для тебя?"),
                           (f"I see where you were going with that. The detail that stuck with me was “{extra}”.",
                            f"After “{lead}”, I wouldn't have predicted “{extra}”.",
                            f"You put “{lead}” and “{extra}” together. What's the link for you?"))
            return _vary_pair(memory, language, "second detail", options), "neutral"
    anchor = _said(lead, ru)
    options = pair((f"Если представить «{lead}», что в этой картине я упускаю?", f"«{lead}». Что в этом для тебя самое важное?",
                    f"{anchor}. Как тебе самому такой поворот?", f"Мне любопытно вот это — {anchor}. Как так вышло?"),
                   (f"If I pictured “{lead}”, what would I be missing?", f"“{lead}”. What matters most to you about that detail?",
                    f"{anchor}. How did you feel about that?", f"Tell me the backstory to “{lead}”."))
    return _vary_pair(memory, language, "unfamiliar story", options), "neutral"


def calm_followup(answer, memory, language, *, previous_answer="", previous_question="", story_history=None):
    """Keep the same grounding when a learner asks for a calmer interview."""
    clean = _clean(answer)
    ru = language == "ru"
    if not clean:
        return None
    if _SENSITIVE.search(clean):
        return ("Можно продолжить эту историю в своём темпе." if ru else "You can take your time with that story."), "encouraging"
    if joke := _joke_turn(answer, language, "standard", previous_question):
        return joke
    if detail := _story_correction(clean, previous_answer):
        return _accept_correction(detail, previous_answer, ru), "encouraging"
    if story_history is not None:
        linked = story_reply.respond(answer, story_history, language, memory, playful=False, include_single=True)
        if linked:
            return linked
    chosen = _selection(clean, previous_answer + " " + previous_question)
    if re.search(r"\b(?:for the first time|впервые|в первый раз)\b", chosen, re.I) and _brief(chosen, 20):
        return (_intro(chosen, ru) + (" Тут уже есть конкретный результат. Как ты себя чувствовал после этого?"
                                      if ru else " That's a real change from your earlier attempts. How did it feel when you finished?")), "encouraging"
    cause = _CAUSE.search(chosen)
    if cause:
        main, reason = _clean(chosen[:cause.start()]), _clean(chosen[cause.end():])
        if not main and previous_answer:
            main = _selection(previous_answer, previous_question)
        if _brief(main, 15) and _brief(reason, 16):
            link = (f"Теперь понятна и причина — «{reason}»." if ru else f"That makes sense given the reason you gave, “{reason}”.")
            return _intro(main, ru) + " " + link, "neutral"
    anchor = _brief(chosen, 20)
    if not anchor:
        segments = [_clean(part) for part in re.split(r"[,;]|\s+(?:and then|а потом|и потом)\s+", chosen, flags=re.I)]
        anchor = next((part for part in segments if _brief(part) and len(part.split()) >= 3), "")
    if not anchor:
        return ("Какую часть рассказа ты хотел бы раскрыть подробнее?" if ru else "Which part of that story would you like to expand on?"), "encouraging"
    domain = _domain(chosen)
    if _NEGATED_CLAIM.match(chosen):
        question = "Что тебе подошло бы лучше?" if ru else "What would suit you better?"
    elif _CONTRAST.search(chosen):
        question = "Как это отразилось на тебе?" if ru else "What difference has that made for you?"
    elif domain:
        name, _, _, _, ru_q, en_q = domain
        question = _vary_pair(memory, language, name + " calm question", ru_q if ru else en_q)
    else:
        choices = (("Как бы ты объяснил это человеку, который впервые об этом слышит?", "Что здесь важно для тебя лично?")
                   if ru else ("How would you describe this to someone new to it?", "What matters most to you about that?"))
        question = _vary_pair(memory, language, "calm question", choices)
    return _intro(anchor, ru) + " " + question, "neutral"
