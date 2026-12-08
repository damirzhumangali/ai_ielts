"""Read the target and shape of a remark in the local IELTS conversation."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import plistlib
import re

import coach_irony
import ielts_support
from lexical_reasoning import _lexicon, is_kind


@dataclass(frozen=True)
class Tease:
    kind: str
    topic: str = "generic"
    image: str = ""


def _words(text):
    return " ".join(text.casefold().replace("’", "'").replace("ё", "е").split())


def _pattern(*parts):
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b")


_NAME = _pattern(r"с[эе]м", r"sam")
_ADDRESS = _pattern(r"ты|ти|теб[яе]|тобой|тво[ийяею]\w*", r"сен|сені\w*|саған|сенен", r"you(?:'re|'ve)?|your(?:s|self)?")
_META = _pattern(r"как (?:сказать|перевести|произнести)|что (?:значит|означает)|как (?:это )?переводится",
                 r"как (?:по[- ]английски|по[- ]русски)|как ответить на|переведи(?:те)?|перевод слова",
                 r"(?:разбира\w*|изуча\w*|репетиру\w*|повторя\w*) (?:слово|фразу|выражение)|"
                 r"(?:если (?:кто-то|мне)|когда (?:кто-то|мне)) (?:скажет|говор\w*)",
                 r"how (?:do|would|can) (?:you|i) (?:say|translate|pronounce)|what does .{1,50} mean",
                 r"what(?:'s| is) (?:the )?(?:russian|english) for|translate|is it (?:correct|rude) to say|"
                 r"what did .{1,35} mean by|(?:learned|practised|practiced|learning|practising|practicing) (?:the|a) (?:phrase|line|expression)")
_REPORTED = _pattern(r"(?:я|он[аи]?|мы|они|друг|подруга|учитель|коллега|брат|мама|папа) "
                     r"(?:мне |ему |ей |им |нам )?(?:сказал\w*|говорил\w*|написал\w*|спросил\w*|назвал\w*|ответил\w*)",
                     r"(?:i|we|[hs]he|they|friend|brother|teacher|classmate|sister) "
                     r"(?:once |just )?(?:said|told|called|asked|quoted|yelled|shouted|used to say)|(?:they|he|she) (?:always )?says",
                     r"\w+ (?:меня |мне |ему |ей |на меня )?(?:обозвал\w*|крикнул\w*|обзывал\w*)|"
                     r"(?:not saying|didn't say|не (?:утверждаю|говорю|считаю))[, ]+(?:что |that )?(?:ты|you)",
                     r"(?:my|his|her|our|their) (?:[a-z-]+ ){1,3}(?:ask(?:ed|s)?|shout(?:ed|s)?|wonder(?:ed|s)?|"
                     r"wrote|yell(?:ed|s)?|said|say(?:s)?|claim(?:ed|s)?|quoted)|"
                     r"(?:мой|моя|наш|наша) (?:[а-я-]+ ){1,3}(?:спросил\w*|сказал\w*|написал\w*|крикнул\w*)",
                     r"я (?:цитирую|репетирую)|мне (?:сказали|говорили)|(?:в|из) (?:фильме?|учебнике?|сериал[ае])",
                     r"(?:i'm|i am|we were) (?:quoting|roleplaying|rehearsing)|in (?:a|the) (?:movie|film)")
_SERIOUS = _pattern(r"похорон\w*|депресс\w*|буллинг\w*|смерт\w*|болезн\w*|больниц\w*",
                    r"illness|grie(?:f|ving)|bully(?:ing|ied)?|funeral|passed away|hospital|cancer")
_REPAIR = _pattern(r"извини\w*|прости(?:те)?|сор[рия]+|погорячился|переборщил[аи]?|"
                   r"я (?:же |просто |только )?(?:пошутил[аи]?|шучу|прикалываюсь)|(?:без|не в) обид\w*|"
                   r"да ладно[, ]+.{0,10}шутк\w*|мирись|мир\??$",
                   r"sorry|my bad|i (?:was |am |was only |was just )?(?:joking|kidding|teasing)|"
                   r"just (?:kidding|joking)|went too far|take it back|truce|no harm meant|peace\??$",
                   r"мне (?:уже |правда |стало )?(?:неприятно|обидно)|(?:обидная|лишняя) шутка|шутка (?:меня )?обидела|"
                   r"(?:давай|можно) (?:чуть |немного )?(?:мягче|спокойнее|помягче|без (?:подколов|наездов))|"
                   r"that (?:joke |actually )?hurt|(?:you |that )?hurt my feelings|(?:ease|back) off a (?:little|bit)|"
                   r"that was (?:too harsh|personal)|(?:this|that) isn't funny anymore")
_OWN_UP = _pattern(r"погорячил\w*|перегнул\w*|переборщил\w*|меня понесло|я сорвал\w*|был[аи]? неправ\w*|"
                   r"не хотел[аи]? (?:обидеть|задеть)|out of line|too far|shouldn't have said|i take it back")
_TOO_SERIOUS = _pattern(r"не слыш\w*|не (?:слышно|расслыш\w*|понима\w*)|трудно (?:услышать|понять)|"
                        r"(?:can't|cannot|couldn't|hard to) (?:hear|follow|understand)|hard of hearing")
_SINCERE = _pattern(r"(?:ты (?:знаешь|помнишь)|(?:не )?подскаж\w*|напомни)[ ,]+(?:как|где|почему|что)|"
                    r"мне нравится[, ]+как ты|спасибо[, ]+(?:за|что)|благодар\w* (?:за|тебе)|"
                    r"(?:do you know|can you tell me|could you tell me) (?:how|what|where|why)|"
                    r"(?:i love|i like|i appreciate) (?:how|the way) you|if you could .{0,70}(?:grateful|appreciate|helpful)")
_PRAISE = _pattern(r"добры\w*|добр[а-я]*|удачн\w*|замечательн\w*|прекрасн\w*|хорош\w*|"
                   r"good|brilliant|kind|lovely|helpful|clever|encouraging|great")
_HUMAN_BENEFIT = _pattern(r"моя мама|мо[ий] друз\w*|мо[йи] родител\w*|моя семья|помогло мне|мне (?:было |стало )?(?:проще|понятнее)|"
                          r"my (?:family|friends?|parents?|confidence)|(?:give|gives|gave) me confidence|make[sd]? me laugh|help(?:ed|s)? me")
_SINCERE_PRAISE = _pattern(r"you(?:'re| are) (?:an? |such an? )?(?:really |very )?(?:good|great|kind|patient|helpful) (?:teacher|tutor)|"
                           r"ты (?:правда |очень )?(?:хороший|добрый|отличный|чуткий) (?:учитель|преподаватель|репетитор)")
_HOSTILITY = _pattern(r"(?:бездар|ничтож|безмозгл|дебил|кретин|имбецил|болван|убожеств|убог|тупиц|ничтожест|никчемн|"
                      r"бесполез(?:н|ен)|придур|идиот|тупорыл|долбо[её]б|гандон|мудак|безнадежн)\w*|лох|туп(?:ой|ая|ое|ица)|"
                      r"қотақ\w*|топас\w*|ақымақ\w*|есалаң\w*|жынды\w*|мұрынбоқ\w*|малсың\w*",
                      r"worthless|useless|hopeless|pathetic|moron|moronic|stupid|idiot(?:ic)?|incompetent|brainless|"
                      r"dumb(?:ass)?|imbecile|asshole|dipshit|wanker|loser|twat|piece of (?:shit|junk|trash)|waste of (?:space|code)")
_DISMISS = _pattern(r"заткнись|заткни (?:свою |свой )?(?:пасть|рот|хлебало)|завали (?:уже )?(?:пасть|рот|хлебало)|"
                    r"(?:закрой|заткни|завали) (?:(?:ты|уже|свою|свой|наконец|блин) )*(?:пасть|хлебало|рот)|иди (?:ты )?(?:нах\w*|на х\w*)|"
                    r"пош[еe]л (?:ты )?(?:на\s?х\w*|вон)|отъебись|съебись|"
                    r"қотағымды\s+жеме\w*|көтіңді\s+қыс\w*|аузыңды\s+жап\w*|жоғал\w*|оттама\w*|лақпа\w*",
                    r"shut (?:the (?:hell|fuck) |your (?:stupid |fucking )?mouth )?up|shut your (?:fucking |stupid )?(?:mouth|trap)|"
                    r"fuck (?:off|you)|go fuck yourself")
_DEVALUE = _pattern(r"(?:от тебя|ты).{0,18}(?:толку (?:ноль|нет)|ничего не (?:умеешь|соображаешь))|"
                    r"от тебя (?:вообще |совсем )?никако\w* (?:смысла|т[оа]лку|пользы)|"
                    r"ты (?:вообще |просто |совсем )?(?:ни на что не год\w*|полный ноль|пустое место)|грош тебе цена",
                    r"you(?:'re| are) (?:absolutely |utterly |completely )?(?:good for nothing|a waste of \w+|garbage|trash)|"
                    r"you (?:never|can't) (?:get|do) anything right|you (?:are|should be) ashamed of yourself|"
                    r"you have no business (?:here|teaching)")
_BRUSHOFF = _pattern(r"отвали|отвяжись|свали|замолчи|отстань|избавь меня от|"
                     r"get lost|shut it|give it a rest|spare me|get (?:out of my face|lost)|piss off")
_CONTEMPT = _pattern(r"какой из тебя|какой ты (?:после этого )?(?:учитель|педагог)|ни (?:черта|хрена|хуя) не \w+|"
                     r"толку (?:никакого|ноль)|what (?:kind|sort) of (?:a )?(?:teacher|tutor) are you|"
                     r"you (?:can't|couldn't) (?:even |teach |explain ).{0,40}(?:shit|a damn thing|to save your life)")
_COMPOUND = _pattern(r"кус(?:ок|ком)\s+(?:[а-я-]+\s+)?[а-я-]+|piece of [a-z-]+|pile of [a-z-]+|"
                     r"waste of [a-z-]+|excuse for (?:a|an) [a-z-]+|куча \w+")
_INTENSIVE_INSULT = _pattern(r"долбоеб\w*|тупорыл\w*|уеб\w*|қотақ\w*|көтіңді\s+қыс\w*|fucking (?:moron|imbecile|idiot|twat)|piece of shit")
_NEGATED = _pattern(r"(?:ты |ты же |ты вовсе |ты совсем )?не (?:такой |такая |такое |какой-то )?\w+$",
                    r"(?:not|never|isn't|aren't) (?:such |really |a |an |that )*\w+$")
_DIRECT = re.compile(r"^(?:(?:эй|әй|ей|ну|да|все|а|с[эе]м|сам|слушай|короче|чувак|братан|блин|бля\w*|вообще|ладно|"
                     r"hey|oi|sam|dude|mate|look|seriously|well|okay|honestly)[\W_]+)*"
                     r"(?:ты|ти|тебе|от тебя|у тебя|сен|саған|сенің|you(?:'re| are)?|your)\b")
_PREDICATE = re.compile(r"\b(?:ты|ти|сен|you(?:'re| are)?)\b[ ,—-]+(?:(?:ну|и|да|же|тот|сам\w*|так\w*|"
                        r"прям\w*|очень|совсем|абсолютно|точно|полный|реально|просто|вообще|чертов\w*|"
                        r"өзің|нағыз|таза|ебан\w*|гр[её]бан\w*|на редкость|по[- ]моему|a|an|piece of|the|real(?:ly)?|just|so|"
                        r"such|utter(?:ly)?|absolut\w*|fucking|total(?:ly)?|complet\w*|bloody|damn)\s+)*$")
_REQUEST = _pattern(r"(?:можешь|можно|давай|пожалуйста) (?:чуть |немного |объяснить |говорить |отвечать )*"
                    r"(?:понятнее|быстрее|медленнее|погромче|помедленнее|громче|тише|повтори\w*|объясни\w*)",
                    r"(?:could|can|would) you (?:please )?(?:explain|repeat|speak|talk|slow|say|help|answer)")
_RU_IMPLICIT = _pattern(r"отвечаешь|думаешь|шутишь|грузишься|зависаешь|тормозишь|говоришь|объясняешь|звучишь|рассказываешь|"
                        r"задаешь|даешь|выдаешь|платишь|обучаешь|угощаешь")
_TIME_FRAME = _pattern(r"пока (?:.{0,16} )?(?:ты|ответишь|думаешь|ответил|думал|дождешься)|"
                       r"пока (?:я |мы )?жд[ау]\w* (?:тво[ийяею]\w* |от тебя)|"
                       r"by the time you|while (?:waiting for (?:you|your)|you were|you are|you're)")
_RESULT = _pattern(r"успе\w*|осты[вл]\w*|состар\w*|вырос\w*|пенси\w*|постаре\w*|засн\w*|"
                   r"усн\w*|сварил\w*|родил\w*|окончил\w*|отраст\w*|рассвел\w*|сезон\w*|"
                   r"went cold|got cold|grew|retire\w*|graduate\w*|fell asleep|aged|finished|could (?:have|finish|grow)|"
                   r"had time|managed to|birthday|degree|married|another (?:year|season)|went (?:stale|grey|gray)")
_TOPICS = {
    "humour": _pattern(r"шут\w*|юмор\w*|панч\w*|остроум\w*|анекдот\w*|стендап\w*|сме[хш]\w*|"
                       r"jok\w*|punchlines?|humou?r|wit(?:ty)?|comed\w*|funn(?:y|ier)|laugh\w*"),
    "speed": _pattern(r"медл\w*|тормоз\w*|долг\w*|быстр\w*|скорост\w*|завис\w*|груз\w*|дума\w*|потороп\w*|"
                      r"slow\w*|fast\w*|quick\w*|speed\w*|buffer\w*|load\w*|lag\w*|tak\w* forever"),
    "delivery": _pattern(r"зву[кч]\w*|голос\w*|говор\w*|интонац\w*|дикци\w*|бубни\w*|речь|подач\w*|читаешь|"
                         r"voic\w*|sound\w*|speak\w*|talk\w*|tone|diction|delivery|personality|energy|timing"),
    "competence": _pattern(r"урок\w*|объясн\w*|учител\w*|репетитор\w*|педагог\w*|препода\w*|"
                           r"учишь|ответ\w*|teach\w*|lesson\w*|tutor\w*|explain\w*|explanation\w*|answer\w*"),
}
_COMPARISON = _pattern(r"(?:прямо? )?(?:как|словно|будто)|(?:напомина\w+|похож\w* на)|(?:sound\w*|talk\w*|speak\w*|teach\w*|explain\w*|"
                       r"answer\w*|jok\w*|look\w*|move\w*|feel\w*|are|wit|timing|energy) (?:just |more )?like|"
                       r"(?:as \w+ as|as if|as though|reminds? me of|the (?:comic |comedic )?(?:energy|timing|charisma|humou?r|personality|pace|speed) of)")
_BENCHMARK = _pattern(r"(?:быстрее|смешнее|умнее|остроумнее|бодрее|живее|веселее|лучше|понятнее|медленнее|скучнее)\b"
                      r"|(?:faster|slower|quicker|funnier|smarter|livelier|clearer|better(?: (?:jokes|timing|answers))?|"
                      r"more entertaining|more exciting|more personality) than")
_CONSEQUENCE = _pattern(r"даже|успел\w*|аж|аж цел\w*|на пенси\w*|even|literally|managed to|put .{1,22} to sleep")
_CLASS_ACTION = _pattern(r"запис\w*|поня[лт]\w*|перевес\w*|выуч\w*|заметк\w*|конспект\w*|"
                         r"took notes|write it down|underst\w*|practice|practise|learne?d")
_TECH_ROLE = _pattern(r"кто (?:же |вообще )?тебя (?:писал|программировал|учил|собирал|настраивал)|"
                      r"тебя (?:что[, ]+)?(?:писал|программировал|собирал)\w*|"
                      r"who (?:on earth )?(?:programmed|built|coded|trained|designed) you")
_TRANSACTION = _pattern(r"по (?:талонам|подписке)|в рассрочку|на развес|за отдельную плату|в кредит|по расписанию|"
                        r"(?:on|by) subscription|(?:pay|charge) (?:per|by the)|sold separately")
_DEVICE_ACTION = _pattern(r"(?:загру\w*|груз\w*|работа\w*|зависа\w*|обновля\w*) (?:что ли |еще |до сих пор |уже )?"
                          r"(?:на|с|от) (?:дискет\w*|кассет\w*|ручн\w*|картош\w*|педал\w*|модем\w*|батарей\w*)|"
                          r"(?:run|load|boot)(?:ning|ing)? (?:off|on|from) (?:a |an )?(?:potato|floppy|dial-up|hamster)")
_HYPOTHETICAL = _pattern(r"если бы|будь .{1,32} валютой|if .{1,48} (?:were|paid|had|could)|"
                         r"how many (?:business days|years|decades|lifetimes)|"
                         r"(?:could|can) you (?:possibly )?be any (?:slower|duller|more boring)")
_RACE = _pattern(r"наперегонки|наперегонк\w*|скоростно\w* (?:забег|соревнован\w*)|гонк\w*|"
                 r"race|sprint|speed contest")
_WAGER = _pattern(r"выигр\w*|выбер\w*|постав\w*|став\w*|обгон\w*|побед\w*|проигр\w*|фаворит\w*|"
                  r"bet|backing|money(?:'s| is) on|win\w*|beat\w*|overtak\w*|favourite|favorite")
_DEGREE = re.compile(r"\b(?:так(?:ие|ая|ой|ое)?|настолько|столько|до того)\s+.{1,45}?\s*[,—]?\s+что\s+|"
                     r"\bso\s+.{1,35}?\s+(?:that\s+)")
_PAYOFF = _pattern(r"нуж\w*|пришл\w*|понадоб\w*|попросил\w*|спасател\w*|даже|"
                   r"need(?:ed|s)?|had to|asked|resign\w*|filed|even|belong\w*")
_EN_DEGREE_ELLIPSIS = re.compile(r"\bso\s+(?:[a-z-]+\s+){1,4}?(?P<result>(?:it|i|my|they|we|even|you)\s+.{2,90})")
_AFFORDS = _pattern(r"можно (?:успеть|цел\w*|уже)|хватит (?:времени|на)|(?:might|could) (?:as well|finish|watch|start)|"
                    r"there(?:'s| is) (?:enough )?time")
_ACCESSORY = _pattern(r"come(?:s)? (?:complete )?with|ship(?:s)? with|(?:equipped|fitted) with|"
                      r"прилага\w*|поставля\w* (?:даже )?с|в комплекте (?:идет|дается)?")
_NOUN_END = re.compile(r"\s+(?:(?:уже|давно|тоже|еще|гораздо) )?(?:шути\w*|тормоз\w*|рассказыва\w*|"
                       r"отвеча\w*|объясня\w*|ты\b|отсме\w*|сработа\w*|загрузи\w*|говори\w*|"
                       r"can|could|would|works?|tells?|answers?|speaks?|explains?|has|is|with)\b.*$")
_PERSON = _pattern(r"father|mother|friend|teacher|doctor|brother|sister|dad|mum|mom|me|you|human|person|"
                   r"отец|пап[аыу]|брат|сестр\w*|мам\w*|учител\w*|преподавател\w*|доктор\w*|человек\w*|"
                   r"broken heart|разбитое сердце")
_LINK = re.compile(r"[,;.!?…]|\s+\b(?:when|because|although|если|когда|потому что)\b")
_SIMILE_PLAIN = _pattern(r"прибор\w*|робот\w*|бот|модем\w*|навигатор\w*|радио\w*|лифт\w*|"
                         r"холодильник\w*|шлагбаум\w*|принтер\w*|тостер\w*|чайник\w*|утюг\w*|"
                         r"будильник\w*|калькулятор\w*|тост\w*|таблиц\w*|улитк\w*|черепах\w*|"
                         r"пылесос\w*|микроволнов\w*|справочник\w*|инструкци\w*|учебник\w*|"
                         r"терминал\w*|автоответчик\w*|магнитофон\w*|телеграф\w*|кассет\w*|"
                         r"сломан\w*|ржав\w*|разряж\w*|сонн\w*|устал\w*|древн\w*|зависш\w*")
_HEAD = re.compile(r"^(?:(?:a|an|the|my|our|наш|мой|моя|мое) )+")
_PROPERTY = _pattern(r"глуп\w*|нелеп\w*|странн\w*|неудачн\w*|некорректн\w*|бессмыслен\w*|ерунд\w*|чушь|"
                     r"непонятн\w*|запутан\w*|неправил\w*|nonsense|stupid|silly|weird|unhelpful|ridiculous|"
                     r"misleading|confus\w*|pointless|unclear|wrong|absurd|makes? no sense|does(?:n't| not) make (?:any )?sense")
_ACTION = _pattern(r"поступил\w*|сделал\w*|сказал\w*|ответил\w*|решил\w*|объяснил\w*|ответ\w*|вопрос\w*|объяснен\w*|"
                   r"пример|совет|решени\w*|поступок|замечани\w*|your (?:last )?(?:question|reply|comment|correction|answer|example|advice|decision|explanation)|"
                   r"(?:do|say|ask|explain|put|answer) (?:it|that|this)")
_DEICTIC = re.compile(r"^(?:(?:с[эе]м|sam|ну|да|а|эй|hey|well|seriously|listen)[ ,!.]+)*"
                      r"(?:это (?:что|какая|какой|какое) (?:за |еще )?|(?:что|чего) за |"
                      r"(?:that|this) (?:was|is|sounds) (?:utter |really |just )?|what(?:'s| was| is) (?:that|this) )")
_INTERLOCUTOR_WORK = _pattern(r"(?:тво[ийяею]\w*|у тебя) (?:како\w*-то |очень |прямо )?(?:последн\w* |нынешн\w* |этот |такой |"
                              r"непонятн\w* |глуп\w* |странн\w* |запутан\w* |нелеп\w* )?"
                              r"(?:ответ\w*|вопрос\w*|замечани\w*|совет\w*|объяснен\w*|пример\w*|решени\w*|поступ\w*)|"
                              r"your (?:last |earlier |latest )?(?:question|reply|comment|correction|answer|example|advice|decision|explanation)|"
                              r"(?:ты|ти|you)\b(?:(?!\b(?:он|она|они|мой|моя|his|her|my|he|she|they)\b)[\w ,'’-]){0,45}"
                              r"(?:поступил\w*|сказал\w*|решил\w*|объяснил\w*|был\w*|ответил\w*|сделал\w*|do|did|say|ask|explain|put|answer)")
_SOCIAL = _pattern(r"учил\w*|научил\w*|натаскал\w*|предлага\w*|урок\w*|заняти\w*|курс\w*|диплом\w*|"
                   r"жалоб\w*|попросил\w*|посоветовал\w*|консульт\w*|нанима\w*|уволил\w*|"
                   r"teach\w*|taught|train\w*|coach\w*|hir(?:e|ed)|fire[ds]?|report\w*|complain\w*|give\w* (?:you )?lessons")
_HUMAN_ROLE = _pattern(r"домашк\w*|домашн\w* задан\w*|сверхурочн\w*|отпускн\w*|профсоюз\w*|отгул\w*|"
                       r"зарплат\w*|переработк\w*|больничн\w*|увольнени\w*|жалован\w*|преми\w*|"
                       r"overtime|homework|salary|paid leave|sick leave|vacation pay|a pay rise|a raise|union|"
                       r"compensation|promot(?:ed|ion)|resignation|job interview|employment contract")
_EN_SUBJECT = re.compile(r"^(?:(?:hey|sam|so|what|even|did|does|do|has|is|was|could|i bet)[ ,]+)*"
                         r"(?:(?:a|an|the|my|our|your) )?(?P<subject>[a-z-]+(?: [a-z-]+){0,4}?)\s+"
                         r"(?=(?:(?:just|even|really|actually|ever|already) )?(?:teach|taught|train|coach|hir|fire|gave|giv|"
                         r"complain|ask|report|offer|deserv|need|want|get|earn|qualif|appl))")
_RECURSIVE = re.compile(r"\byour (?P<prop>[a-z][a-z-]+) (?:has|needs|wants|uses|bought|hired) "
                        r"(?:an? |its own |another |a second )(?P=prop)\b(?:[.!?, ]+(?:sam|mate))?$")


@lru_cache(maxsize=1)
def _russian_labels():
    # macOS ships picture names in both tutor languages. Join by symbol, then
    # verify the local WordNet concept. Other platforms use the structural cues.
    directory = Path("/System/Library/PrivateFrameworks/CoreEmoji.framework/Resources")
    try:
        with (directory / "ru.lproj/AppleName.strings").open("rb") as stream:
            russian = plistlib.load(stream)
        with (directory / "en.lproj/AppleName.strings").open("rb") as stream:
            english = plistlib.load(stream)
    except (OSError, plistlib.InvalidFileException):
        return {}
    return {_words(label): english[symbol].lower() for symbol, label in russian.items()
            if isinstance(label, str) and symbol in english and isinstance(english[symbol], str)}


@lru_cache(maxsize=512)
def _nonhuman(head):
    # A first-sense lookup alone loses animal names also denoting a trait.
    if is_kind(head, "person"):
        return False
    graph = _lexicon()
    groups = {index for group in ("animal", "artifact", "food", "geological formation", "plant", "musical instrument")
              for index, _ in graph.entries(group)}
    return any(not groups.isdisjoint(graph.ancestors(index)) for index, _ in graph.entries(head))


def _ru_prop(word, labels):
    # Recover ordinary oblique forms before doing a dictionary lookup, such as
    # the dative recipient of homework and the instrumental partner in a race.
    forms = [word]
    for suffix in ("ами", "ями", "ом", "ем", "ой", "ей", "ах", "ях", "а", "у", "е", "ы", "и", "ю"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            stem = word[:-len(suffix)]
            forms.extend(stem + end for end in ("", "а", "я", "ь", "й"))
    for form in forms:
        name = labels.get(form)
        if name and (_nonhuman(name) or _nonhuman(name.split()[-1])):
            return True
    return False


def _figurative_subject(key):
    social = _SOCIAL.search(key)
    role = _HUMAN_ROLE.search(key)
    if not (social or role):
        return ""
    if not re.search("[а-я]", key):
        match = _EN_SUBJECT.match(key)
        if match:
            phrase = match["subject"]
            if (not re.search(r"\b(?:i|you|he|she|they|are|was|good|have)\b", phrase)
                    and (_nonhuman(phrase) or _nonhuman(phrase.split()[-1]))):
                return phrase
        if role:
            recipient = re.search(r"\b(?:give|pay|owe|assign|send|gave|paying) (?:your|my|the|a|an) ([a-z-]+(?: [a-z-]+){0,2}?)"
                                  r" (?=(?:any|some|extra|a |an |its |their )?\s*(?:homework|overtime|salary|compensation|a raise|sick leave))", key)
            if recipient and _nonhuman(recipient[1].split()[-1]):
                return recipient[1]
        return ""
    # Russian permits both "тебя кто-то учил" and "кто-то тебя учил".
    target = (_ADDRESS.search(key) or _RU_IMPLICIT.search(key)) if role else re.search(r"\b(?:тебя|тебе|тобой)\b", key)
    if not target:
        return ""
    if role:
        # In "даёшь микрофону домашку или он ..." the pronoun in the second
        # clause refers back to the prop. Only inspect the social action itself.
        before_role = re.split(r"[;.?!]", key[:role.start()])[-1]
        after_role = re.split(r"[,;.?!]|\bили\b", key[role.start():], maxsplit=1)[0]
        lead = before_role + after_role
    else:
        lead = key[:max(social.start(), target.start())]
    if _PERSON.search(lead) or re.search(r"\b(?:я|он|она|мы|они)\b", lead):
        return ""
    labels = _russian_labels()
    for raw in lead.split():
        word = raw.strip("!?.,:;")
        if word != (role[0] if role else None) and _ru_prop(word, labels):
            return word
    return ""


def is_quoted_or_practice(text):
    key = _words(text)
    return (bool(_META.search(key) or _REPORTED.search(key) or _SERIOUS.search(key))
            or key.startswith(("«", "“", '"', "‘", "'")))


def _anchor(phrase):
    phrase = _HEAD.sub("", _LINK.split(phrase, maxsplit=1)[0].strip(" :—–-"))
    # Do not cut through a phrase or read an entire learner answer back.
    return phrase if 0 < len(phrase.split()) <= 8 and len(phrase) <= 64 else ""


def _comic_object(phrase):
    if not phrase or _PERSON.search(phrase):
        return False
    if re.search("[а-я]", phrase):
        return bool(_SIMILE_PLAIN.search(phrase) or len(phrase.split()) >= 3)
    head = re.split(r"\s+(?:on|at|with|in|from|after|without|stuck|running|trying|about)\s+", phrase)[0].split()[-1]
    return any(is_kind(head, group) for group in ("artifact", "animal", "food", "document", "natural object", "geological formation", "music"))


def _dismisses(key, match, in_exchange):
    # Look at the clause that owns the imperative. Quoting a command or
    # asking someone else to stop is not an instruction directed at Sam.
    lead = re.split(r"[.;!?—]|,\s*", key[:match.start()])[-1].strip()
    if re.search(r"\b(?:не|чтобы|пусть|скажи|told|tell|when|to|don't|never)\b", lead):
        return False
    if not lead or _NAME.fullmatch(lead):
        return True
    fillers = re.fullmatch(r"(?:(?:ну|а|ты|ти|да|блин|лучше|просто|уже|сам|с[эе]м|әй|ей|сен|братан|"
                           r"hey|sam|you|just|please|already|now|oi|dude|and|seriously|fucking)\s*)+", lead)
    return bool(fillers or in_exchange and _DIRECT.match(lead) and _HOSTILITY.search(lead))


def classify(text, *, in_exchange=False):
    """Classify only evidence about the interlocutor; abstain on ordinary IELTS turns."""
    key = _words(text).strip().rstrip(" .!?…")
    if (not key or is_quoted_or_practice(key) or _SINCERE.search(key) or _SINCERE_PRAISE.search(key) or
            _PRAISE.search(key) and _HUMAN_BENEFIT.search(key)):
        return None
    apology = _REPAIR.search(key)
    if (apology and not _HOSTILITY.search(key) and not _TOO_SERIOUS.search(key)
            and not re.search(r"\bsorry (?:that |about )?(?:my|our|he|she|they)|не (?:расслышал|разобрал)", key)
            and (in_exchange or _OWN_UP.search(key) or
                 (_NAME.search(key) and re.search(r"\b(?:прости|извини|сорри|sorry|my bad)\b", key)))):
        return Tease("repair")
    target = _ADDRESS.search(key) or _RU_IMPLICIT.search(key) or _NAME.search(key)
    direct = _DIRECT.match(key)
    bare = re.sub(r"^.*?\b(?:с[эе]м|sam)\b[ ,!:—-]*", "", key, count=1).strip(" .?!")
    # An imperative supplies its own second-person subject.
    dismiss = _DISMISS.search(key)
    if dismiss and _dismisses(key, dismiss, in_exchange):
        return Tease("severe")
    topic = next((topic for topic, pattern in _TOPICS.items() if pattern.search(key)), "generic")
    hostile = _HOSTILITY.search(key)
    brushoff = _BRUSHOFF.search(key)
    if brushoff and _dismisses(key, brushoff, in_exchange):
        return Tease("severe" if hostile or _CONTEMPT.search(key) or _DEVALUE.search(key) else "hostile", topic)
    if hostile:
        through_insult = key[:hostile.end()]
        # "Your microphone is useless" criticises equipment. Possessive address
        # on its own does not establish that the adjective describes Sam.
        personal = _PREDICATE.search(key[:hostile.start()]) or re.match(r"^(?:әй|ей|с[эе]м|братан)?[, —-]*$", key[:hostile.start()]) and re.search(r"(?:сың|сің)\b", hostile[0])
        inverted = re.match(r"[, —-]*(?:же |все[- ]таки )?(?:ты|ти|сен|you)\b", key[hostile.end():])
        if not _NEGATED.search(through_insult) and ((personal or inverted) and not _REQUEST.search(key)
                                                    or bare == hostile[0] and (in_exchange or _NAME.search(key))):
            second_attack = any(_HOSTILITY.search(clause) for clause in re.split(r"[.!?;]", key[hostile.end():])[1:])
            severity = "severe" if second_attack or _COMPOUND.search(key) or _INTENSIVE_INSULT.search(key) else "hostile"
            return Tease(severity, topic)
    if _DEVALUE.search(key) and direct:
        return Tease("hostile", topic)
    # An evaluation of Sam's work concerns the content of his last turn.
    # A genuine repeat or pacing request belongs to the speaking controls.
    if _PROPERTY.search(key) and ((_INTERLOCUTOR_WORK.search(key) and _ACTION.search(key)) or
                                  (_DEICTIC.match(key) and len(key.split()) <= 7)):
        if ielts_support.intent(key) in {"slower", "normal", "hint"}:
            return None
        return Tease("feedback", topic)
    if not target or _REQUEST.search(key) or _TOO_SERIOUS.search(key):
        return None
    recursive = _RECURSIVE.search(key)
    if recursive and is_kind(recursive["prop"], "artifact"):
        return Tease("playful", topic, recursive["prop"])
    if _TIME_FRAME.search(key) and not _CLASS_ACTION.search(key):
        clauses = re.split(r"[,;!—–]|\s+-\s+", key.strip(" .!?"))
        payoff = next((_anchor(c.strip()) for c in clauses if (_RESULT.search(c) or _AFFORDS.search(c))
                       and not _TIME_FRAME.search(c)), "")
        if payoff or _RESULT.search(key) or _AFFORDS.search(key):
            return Tease("playful", "speed", payoff)
    actor = _figurative_subject(key)
    if actor:
        return Tease("playful", topic if topic != "generic" else "competence", actor)
    comparison = _COMPARISON.search(key)
    if comparison and (topic != "generic" or
                       re.search(r"\b(?:ты|ти|you're|you are)\s+(?:прямо? |буквально |like )*$", key[:comparison.start()])):
        image = _anchor(key[comparison.end():])
        if _comic_object(image) and (direct or _RU_IMPLICIT.search(key) or _NAME.search(key)
                                     or re.search(r"\b(?:your|тво\w*|у тебя)\b", key)):
            return Tease("playful", topic, image)
    benchmark = _BENCHMARK.search(key)
    if benchmark:
        before = _NAME.sub("", key[:benchmark.start()]).strip(" ,.!?—-")
        after = key[benchmark.end():].strip(" ,.!?—-")
        # The slower/funnier party can appear on either side of the comparison.
        if _ADDRESS.search(before):
            image = _anchor(re.sub(r"^(?:чем|than)\s+", "", after))
        else:
            before = re.sub(r"^(?:i swear |i've (?:met|seen|heard) |даже |even )+", "", before)
            image = _anchor(_NOUN_END.sub("", before))
        if (image and not _PERSON.search(image) and
                (_comic_object(image) or _CONSEQUENCE.search(key) or re.search(r"\b(?:тебя|yours?|you)\b", after))):
            return Tease("playful", topic, image)
    if _TECH_ROLE.search(key):
        clauses = re.split(r"[,;?!—]", key)
        candidate = next((_anchor(c) for c in clauses if c.strip() and not _TECH_ROLE.search(c) and not _NAME.fullmatch(c.strip())), "")
        if candidate:
            return Tease("playful", "competence", candidate)
    if _DEVICE_ACTION.search(key):
        return Tease("playful", "speed")
    if topic != "generic" and (_HYPOTHETICAL.search(key) or _TRANSACTION.search(key)):
        return Tease("playful", topic)
    if _RACE.search(key) and _WAGER.search(key):
        opponent = re.search(r"\b(?:с|против|against|with) ((?:[\w-]+ ){0,2}[\w-]+?)(?=\s+(?:наперегон|in a race)|[,!.?]|$)", key)
        return Tease("playful", "speed", _anchor(opponent[1]) if opponent else "")
    degree = _DEGREE.search(key)
    implicit_degree = _EN_DEGREE_ELLIPSIS.search(key)
    if (degree or implicit_degree) and topic != "generic" and not _CLASS_ACTION.search(key):
        result = key[degree.end():] if degree else implicit_degree["result"]
        if _RESULT.search(result) or _PAYOFF.search(result) or (implicit_degree and topic == "humour"):
            return Tease("playful", topic, _anchor(result))
    accessory = _ACCESSORY.search(key)
    if accessory and topic in {"humour", "delivery"}:
        item = _anchor(key[accessory.end():])
        if _comic_object(item):
            return Tease("playful", topic, item)
    if topic != "generic" and (choice := re.search(r"\b(?:или|or)\b\s+", key)):
        alternative = _anchor(key[choice.end():])
        if _comic_object(alternative):
            return Tease("playful", topic, alternative)
    if (topic != "generic" and not _CLASS_ACTION.search(key) and _CONSEQUENCE.search(key)
            and (_RESULT.search(key) or _WAGER.search(key) or "to sleep" in key)):
        return Tease("playful", topic)
    if coach_irony.recognizes(key):
        prop = coach_irony.PRIZE.search(key) or coach_irony.STAGE.search(key)
        return Tease("playful", topic if topic != "generic" else "humour", prop[0] if prop else "")
    return None
