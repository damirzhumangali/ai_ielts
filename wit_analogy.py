"""Fit an alternate role and its participant from bilingual event and participant labels.

Training data contains stories, role ids and a marked participant. Role names
are a bilingual noun vocabulary. Neither complete replies nor retrieval rows
are kept in the runtime model.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from zlib import crc32

import numpy as np

from humor_grounding import _SENSITIVE, _WORD, _normal
from lexical_reasoning import _lexicon
from story_context import _AREAS, _PERSON_VARIANTS, _SKIP, _object_labels, _verb, resolve

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/wit_analogy.tsv"
MODEL = ROOT / "models/wit_analogy.npz"
NAMES = {
    "none": ("", ""),
    "witness": ("an eyewitness with a degree in fiction", "очевидец с дипломом фантаста"),
    "understudy": ("an understudy who skipped the audition", "дублёр без кастинга"),
    "literalist": ("the reason instructions need footnotes", "причина писать сноски к инструкциям"),
    "enforcer": ("the entire red-tape department", "министерство лишних справок"),
    "recruit": ("the volunteer nobody warned", "доброволец, которого забыли спросить"),
    "beneficiary": ("the VIP who never booked", "VIP-гость без брони"),
    "tenant": ("a rent-free tenant", "жилец без арендной платы"),
    "critic": ("the chief taste tester", "главный дегустатор"),
    "gatekeeper": ("the head of security", "начальник охраны"),
    "courier": ("an express courier", "курьер экспресс-доставки"),
    "publicist": ("a one-member publicity department", "рекламный отдел в одном лице"),
    "headliner": ("the headline act", "звезда вечера"),
    "timekeeper": ("a freelance timekeeper", "внештатный хронометрист"),
    "instructor": ("the visiting professor", "приглашённый профессор"),
    "treasurer": ("the head of collections", "начальник отдела сборов"),
}
LABELS = tuple(NAMES)

# These features describe events on either side. Their associations with roles,
# combinations and order are estimated by the role classifier.
SEMES = {
    "occupy": r"moved? in|curled up|claimed|occup\w*|nest\w*|settle\w*|commandeer\w*|sle(?:pt|ep\w*)|nap\w*|took over|asleep|заня\w*|посел\w*|облюб\w*|гнезд\w*|свил\w*|улег\w*|устроил\w*|спал\w*|заснул\w*|уснул\w*",
    "food": r"food|pie|pies|pastr\w*|bread|cheese|cak\w*|muffin\w*|jam|dinner|lunch|grill|plate\w*|biscuit\w*|кухн\w*|блюд\w*|ужин\w*|пирог\w*|обед\w*|пищ\w*|ед[ауые]|сыр\w*|глазур\w*|салат\w*|печень\w*",
    "sample": r"sampl\w*|ate|eat\w*|tast\w*|lick\w*|nibbl\w*|bit[et]\w*|bit|inspect\w*|mouthful|polished off|devour\w*|попроб\w*|дегуст\w*|продегуст\w*|на вкус|облиз\w*|надкус\w*|откус\w*|съел\w*|пробовал\w*|сожрал\w*|слизал\w*",
    "access": r"gate\w*|gate|entrance|door\w*|admi\w*|block\w*|password|turned away|let \w+ in|wouldn't budge|refus\w* to let|barr\w*|вход\w*|двер\w*|заблок\w*|перегор\w*|пропус\w*|пуска\w*|парол\w*|турникет\w*|преград\w*",
    "transfer": r"drag\w*|deliver\w*|carri\w*|carry\w*|distribut\w*|forward\w*|ferr\w*|brought \w+ to|drop\w* off|mail\w*|postcard\w*|letter\w*|разнес\w*|разнос\w*|отнес\w*|доста(?:в|л)\w*|отправ\w*|утащ\w*|унес\w*|уволок\w*|перетас\w*|перенес\w*|отвез\w*|открытк\w*|письм\w*",
    "publicity": r"adver\w*|poster\w*|publici\w*|sign|publicis\w*|promot\w*|реклам\w*|афиш\w*|объявл\w*|листов\w*|плакат\w*|опублик\w*",
    "draw": r"attract\w*|drew|brought the|announc\w*|crowd\w*|queue\w*|visitors?|customers?|привл\w*|привел\w*|привод\w*|созва\w*|зазыва\w*|толп\w*|слушател\w*|покупател\w*",
    "stage": r"stage|festival|gallery|show|performance|rehears\w*|costume\w*|speech|perform\w*|concert|спектакл\w*|премьер\w*|сеанс\w*|роль|сцен\w*|номер|репет\w*|снима\w*|концерт\w*",
    "admire": r"applau\w*|clap\w*|encore|cheere?d?|autograph\w*|selfie\w*|cameras?|photos?|portraits?|fans|аплод\w*|автограф\w*|на бис|снимали|фотографир\w*|селфи|хлопали|поклонник\w*|популярн\w*",
    "time": r"time\w*|clock\w*|alarm\w*|hour\w*|dawn|early|precisely|exactly|wake\w*|woke|bell|schedule\w*|таймер\w*|секундомер\w*|ровно|буди\w*|будил\w*|разбуд\w*|час\w*|просну\w*|рассвет\w*|расписан\w*|звонк\w*",
    "learn": r"novice|new|beg[ia]n\w*|first|barely|apprentice|lear[nr]\w*|lesson\w*|study\w*|watch|нович\w*|впервые|ученик\w*|стажер\w*|перв\w*|поучиться|учиться|узнать|урок\w*|инструкци\w*",
    "teach": r"teach\w*|taught|coach\w*|advi[sc]\w*|training|demonstrat\w*|showing|workshop\w*|supervis\w*|преподав\w*|совет\w*|науч\w*|обуч\w*|учил\w*|объясн\w*|мастер.класс|тренер\w*",
    "money": r"price\w*|pay\w*|paid|fees?|free|coin\w*|cash\w*|rent|charg\w*|change|revenue|currency|toll|budget|плат\w*|оплат\w*|монет\w*|рубл\w*|цен[уаые]\w*|мелоч\w*|выруч\w*|деньг\w*|денег|плат[ау]\w*|бесплат\w*|сбор\w*",
    "repeat": r"all|whole|each|every\w*|first|only|until|still|instead|before|already|longest|anyway|no one|nobody|even|вс[еюяь]|всех|кажд\w*|только|единственн\w*|ровно|заранее|вместо|уже|раньше|даже|пока|перв\w*",
    "spectator": r"audience|fan\w*|visitor\w*|crowd\w*|зрител\w*|публик\w*|посетител\w*",
    "spotlight": r"only|instead|longest|more than|behind|spare|even|just for|just the|главн\w*|только|почему.то|заднем плане|вместо|лишь|больше всего|все .* снимали",
    "awaken": r"wak(?:e|es|ing)|woke|rouse\w*|whistl\w*|chirp\w*|announc\w*|demands? dinner|будит|будил\w*|разбуд\w*|свист\w*|сигнал\w*|звал\w*",
    "block": r"block\w*|stopped|turned away|refused entry|wouldn.t budge|barring|пуска\w*|пропус\w*|заблок\w*|перегород\w*|преград\w*|потреб\w* пароль",
    "measurement": r"sensor\w*|watch|monitor\w*|track\w*|camera\w*|app|device\w*|scale\w*|recorder\w*|scanner\w*|reader|screen|display|map|counter|microphone|thermometer|датчик\w*|колонк\w*|камер\w*|час[ыа]|шкала|прибор\w*|счетчик\w*|весы|весах|навигатор\w*|экран\w*|термометр\w*|приложени\w*|трекер\w*|микрофон\w*|спидометр\w*|монитор\w*|компас\w*|барометр\w*|регистратор\w*|фитнес.браслет\w*|видеорадар\w*|антенн\w*",
    "report": r"claim\w*|insist\w*|award\w*|credit\w*|count\w*|measur\w*|identif\w*|classif\w*|label\w*|record\w*|detect\w*|read(?:ing)?|predict\w*|report\w*|register\w*|said|say\w*|found|thinks?|decided|показ\w*|сообщ\w*|уверя\w*|насчит\w*|признал\w*|счит[ауы]\w*|засчит\w*|определ\w*|присво\w*|записа\w*|поздрав\w*|объяв\w*|обнаруж\w*|рапорт\w*|решил\w*|посчит\w*|видит|замет\w*",
    "reality": r"actually|turned out|in reality|really|only|instead|was just|nothing|empty|hadn't|had not|never|without|still|sat|sitting|chair|lift|reflection|creak\w*|sleeve|shadow|dark|on foot|parked|imaginary|молча|на самом деле|всего лишь|на деле|просто|никого|пуст\w*|просид\w*|сидел\w*|стоит|лежал\w*|сухо|оказал\w*|вместо|тень|отраж\w*|стоял\w*|без|ни разу|хотя|замер\w*",
    "displace": r"empty|emptied|absent|missing|short|spare|someone else|left \w+ place|vacant|отсутств\w*|отош\w*|пуст\w*|свободн\w*|чуж\w*|потер\w*|освобод\w*|остав\w* место|вместо",
    "substitute": r"sat in|s[ui]t(?:s|ting)? in|took (?:\w+ ){0,2}place|took (?:over|the seat)|in (?:her|his|my|their) place|stood in|filled (?:in|the gap)|mistook|mistaken|represent\w*|taking over|treated \w+ as|assum\w*|instead|replac\w*|substitut\w*|принял\w* .{0,28}за|приняли .{0,28}за|занял\w* .{0,15}место|на .{0,15}месте|замен\w*|вместо|повел\w* за собой|перепут\w*|дубл\w*",
    "instruction": r"tell\w*|told|said|sign|word\w*|banner|ask\w*|instruction\w*|message|invitation|reading|wrote|written|попрос\w*|написа\w*|таблич\w*|сказа\w*|надпис\w*|посовет\w*|выражени\w*|правил\w*|письм\w*|поруч\w*|велел\w*|прочита\w*",
    "material": r"draw\w*|drew|wooden|paint\w*|pinned|picked up|carried|cut|fold\w*|glue\w*|stuck|put|took|turn\w* up|actually|followed|brought|set|держ\w*|взял\w*|унес\w*|постав\w*|понес\w*|удар\w*|попыта\w*|лопн\w*|принес\w*|нарис\w*|прикле\w*|разрез\w*|закле\w*|ходил\w*|прикреп\w*|полож\w*|разверн\w*|прикрут\w*|согну\w*|свернул\w*|согнул\w*|разобрал\w*",
    "rules": r"rule\w*|require\w*|allow\w*|permit\w*|pass(?:es)?|admission|badge\w*|member\w*|registr\w*|every person|everyone|had to|must|fee\w*|charge\w*|ticket\w*|document\w*|paperwork|положен\w*|правил\w*|пропуск\w*|документ\w*|следовал\w*|обяз\w*|по записи|регист\w*|кажд\w*|огранич\w*|только по|всем|билет\w*|справк\w*|протокол\w*|пошлин\w*",
    "enforce": r"demand\w*|refus\w*|fine[ds]?|requir\w*|insist\w*|ticketed|ask\w*|made the|made us|потреб\w*|застав\w*|настаив\w*|выдал\w*|оштраф\w*|попрос\w*|не пуска\w*|предъяв\w*|пододвин\w*|должн\w*",
    "onlooker": r"watch\w*|audience|fan\w*|spectator\w*|visitor\w*|ticket\w*|tour(?:s|ist\w*)?|listen\w*|onlooker\w*|наблюда\w*|зрител\w*|посмотр\w*|экскурси\w*|поболеть|послуша\w*|публик\w*|погости\w*|посетител\w*|гост\w*",
    "performer": r"work\w*|play\w*|sing\w*|sang|wearing|modelled|act(?:ed|ing)|pack\w*|vot\w*|cook\w*|on stage|skates|broom|microphone|put .{0,15} in|taking the minutes|handed|sent .{0,10} onto|direct\w*|hired|роли|массовк\w*|основн\w* состав|оркестр\w*|пели|спел\w*|работ\w*|готовил\w*|танцева\w*|снимал\w*|провел\w*|вручил\w*|выдал\w*|сыграл\w*|микрофон\w*",
    "benefit": r"to (?:\w+self|themselves)|only (?:one|person|winner)|entire|whole|best|only passenger|to collect|for free|got the .{0,18}(?:room|seat|place)|enjoy\w*|ему достал\w*|достал(?:ся|ась|ось)|единственн\w*|лучш\w*|самом просторном|только|первым|в сухости|удобн\w* мест\w*",
    "yield": r"offe\w*|argu\w*|debate\w*|who deserved|who should|give up|insisted the other|nobody|everyone|both|vacant|each other|by turns|друг другу|друг для друга|уступ\w*|отказ\w*|спор\w*|отодвин\w*|вдвоем|никто|оба|кажд\w*|выбира\w*",
    "ordinary": r"as planned|as expected|normally|routine|usual|as intended|as it should|специально для|как обычно|по плану|по расписанию|так и задумано|как мы и|по указанному",
    "official": r"postma[sn]\w*|mail carrier|postal worker|teacher|instructor|soloist|pastry chef|cashier|performer|lecturer|caretaker|почталь\w*|курьер\w*|преподавател\w*|лектор\w*|дежурн\w*|казначе\w*|повар\w*|солист\w*",
    "intention": r"wanted|meant|for|supposed|planned|promised|in order to|hoped|tried|хотел\w*|договор\w*|для|чтобы|решил\w*|планир\w*|приготовил\w*",
}
RX = {k: re.compile(r"\b(?:" + v + r")\b") for k, v in SEMES.items()}
WIDTH = 3072
STOP = frozenset("""
a an the i our we it its me my your on in as since at so this that then all only and but by with through when before from
into for until first each any every two they them he she his their were is had has are have there already who now will was would
could though never once one someone us back out however no to of or even how very later little whole everyone didn't couldn't
я у и из в во его ее он она как только так их вы ты до мы они от после потом не но все бы мой наш моя мои наша всех всем
за по на новый еще тоже ли это уже когда к со а через чуть даже на то все мне ни перед почему при теперь затем просто там
для вместо что который которую этом этом снова очень между чуть прямо ровно один два три первый самое всю сам самый самый
""".split())


@lru_cache(maxsize=8192)
def english_type(token):
    graph = _lexicon()
    entries = graph.entries(token)
    if not entries:
        return ""
    return str(graph.nodes[entries[0][0]][1])


@dataclass(frozen=True)
class Analogy:
    domain: str
    anchor: str
    concept: str
    confidence: float


def tokens(text):
    return _WORD.findall(_normal(text))


@lru_cache(maxsize=4096)
def hits(text):
    normal = _normal(text)
    return frozenset(key for key, pattern in RX.items() if pattern.search(normal))


def add(x, name, weight=1.0):
    key = crc32(name.encode("utf-8"))
    x[key % WIDTH] += weight if key >> 31 else -weight


def event(a, b):
    x = np.zeros(WIDTH)
    for side, phrase in (("s", a), ("p", b)):
        cues = hits(re.sub(r"\bnext door\b", " nearby ", phrase, flags=re.I))
        for key in cues:
            add(x, side + key, 2.1)
        for w in set(tokens(phrase)) - STOP:
            add(x, side + w[:5], .28)
    overlap = {w[:4] for w in tokens(a) if len(w) >= 4 and w not in STOP} & {w[:4] for w in tokens(b) if len(w) >= 4 and w not in STOP}
    if overlap:
        add(x, "same-participant-or-object", .8)
    if "spotlight" in hits(b) and "admire" in hits(b):
        add(x, "focused-attention", 3)
    if "occupy" in hits(b):
        animals = {w for w in tokens(b) if w.isascii() and w not in STOP and english_type(w) == "5"}
        if animals:
            add(x, "animal-taking-space", 1.8)
            add(x, "same-animal:" + str(bool(animals & set(tokens(a)))), 1.8)
    for s in hits(a):
        for p in hits(b):
            add(x, s + "/" + p, .8)
    x[-1] = 1
    return x


def anchor_options(a, b, label):
    for side, phrase in enumerate((a, b)):
        words = tokens(phrase)
        for i, w in enumerate(words):
            if w in STOP or w in _SKIP or w in _AREAS or len(w) < 2 or w.isdigit():
                continue
            prev = words[i-1] if i else "^"
            next_w = words[i+1] if i + 1 < len(words) else "$"
            if re.search(r"(?:ая|ое|ые|ую|ого|ский|цкий|нький|сенький)$", w):
                continue
            typ = english_type(w) if w.isascii() else ""
            before = " ".join(words[max(0, i-4):i])
            after = " ".join(words[i+1:i+5])
            keys = ["s" + str(side), "i" + str(min(i, 7)), "previous:" + prev, "class:" + typ,
                    "next:" + next_w[:4], "immediate:" + str(i == 0), "ending:" + w[-2:],
                    "nounframe:" + str(prev in {"the","a","my","our","an","your","another","two","with","у","наш","соседский","мой"}),
                    "pronoun:" + str(w in {"people", "everyone", "гости", "зрители", "посетители"})]
            if label in {"instructor", "witness", "understudy", "recruit", "literalist", "enforcer", "beneficiary"}:
                keys.extend("within:" + c for c in hits(phrase))
            keys += ["before:" + h for h in hits(before)]
            keys += ["after:" + h for h in hits(after)]
            keys += ["self:" + h for h in hits(w)]
            x = np.zeros(WIDTH)
            for key in keys:
                add(x, key)
                add(x, label + "|" + key, .65)
            yield side, i, w, x


def rows(split):
    with DATA.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            partition, label, a, b = line.rstrip("\n").split("\t")
            if partition == split:
                m = re.findall(r"@([^\W_]+)", a + " " + b)
                if len(m) != int(label != "none"):
                    raise ValueError("A role needs exactly one marked participant")
                yield label, a.replace("@",""), b.replace("@",""), _normal(m[0]) if m else ""


def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def train():
    samples = list(rows("train"))
    x = np.stack([event(a,b) for _,a,b,_ in samples])
    y = np.eye(len(LABELS))[[LABELS.index(l) for l,_,_,_ in samples]]
    w = np.zeros((WIDTH, len(LABELS)))
    for _ in range(440):
        w += .5 * (x.T @ (y - softmax(x @ w)) / len(x) - .004 * w)
    # Every gold participant competes with the distractors in the same story.
    diffs = []
    for label, a, b, gold in samples:
        if not gold:
            continue
        candidates = list(anchor_options(a, b, label))
        positives = [v for _,_,token,v in candidates if token == gold]
        if not positives:
            raise ValueError(gold)
        diffs.extend(positives[0] - v for _,_,token,v in candidates if token != gold)
    d = np.stack(diffs)
    rank = np.zeros(WIDTH)
    for _ in range(300):
        error = 1 / (1 + np.exp(np.clip(d @ rank, -40, 40)))
        rank += .45 * (d.T @ error / len(d) - .008 * rank)
    np.savez_compressed(MODEL, role=w.astype("f4"), rank=rank.astype("f4"), labels=LABELS)
    weights.cache_clear()


@lru_cache(maxsize=1)
def weights():
    if MODEL.is_file():
        with np.load(MODEL, allow_pickle=False) as f:
            if tuple(f["labels"]) != LABELS:
                raise ValueError("Rebuild the wit analogy model after changing its role inventory")
            return f["role"], f["rank"]
    return None


def diagnose(setup, payoff):
    w, rank = weights()
    probs = softmax(event(setup, payoff) @ w)
    idx = int(np.argmax(probs))
    label = LABELS[idx]
    candidates = list(anchor_options(setup, payoff, label)) if label != "none" else []
    # Prefer syntactically marked argument positions. The taker is the object
    # of "mistook X for Y", whereas the teller is the instrument that reports.
    if label in {"witness", "understudy", "beneficiary"} and candidates:
        strong = []
        for c in candidates:
            side, i, word, _ = c
            left = " ".join(tokens((setup, payoff)[side])[:i])
            governed = (
                label == "witness" and "measurement" in hits(word) or
                label == "understudy" and re.search(r"(?:принял[аи]?|перепутал[аи]?|mistook|mistaken)(?: (?:a|an|the|your|my|нашего|нашу|этого|эту))?$", left) or
                label == "beneficiary" and re.search(r"(?:достал(?:ся|ась|ось|ись)|отошл[оаи])(?: (?:нашему|моему|нашей|нашим))?$", left)
            )
            if governed:
                strong.append(c)
        candidates = strong or candidates
    best = max(candidates, key=lambda c: c[-1] @ rank, default=None)
    return label, float(probs[idx]), best[:3] if best else None


# A role must actually be enacted in the payoff. Mentions of a gate, a bed
# or a ticket alone are insufficient even if the classifier is confident.
PERFORM = {
    "witness": ("report", "reality"), "understudy": ("substitute",), "literalist": ("material",),
    "enforcer": ("enforce",), "recruit": ("performer",), "beneficiary": ("benefit",),
    "tenant": ("occupy",), "critic": ("sample",), "courier": ("transfer",),
    "publicist": ("draw",), "gatekeeper": ("access",), "headliner": ("admire",),
    "timekeeper": ("time",), "instructor": ("teach", "learn"), "treasurer": ("money",),
}
DENIAL = re.compile(r"(?:\bnever|\bnot|n.t|\bне|\bникто не)(?:\s+(?:even|really|actually|yet|даже|вообще|разок|успел[аи]?))*\s*$")
_OPEN_DECISION = re.compile(
    r"\b(?:haven.t decided|have not decided|hadn.t decided|had not decided|still deciding|"
    r"not (?:yet )?sure|undecided) (?:yet )?(?:if|whether)\b|"
    r"\b(?:не решил[аи]?|не зна[юе]\w*|пока дума\w*)[, ]+[^.!?;]{1,35}\sли\b", re.I)
GATE_ACTION = re.compile(r"block\w*|stop\w*|stand\w*|stood|turn\w* away|admit\w*|wouldn.t|refus\w*|allow\w*|let |guard\w*|hold\w*|held|пуска\w*|пропус\w*|заблок\w*|перегород\w*|преград\w*|потреб\w*|останов\w*")
FAMILY_VISIT = re.compile(r"\b(?:family|relative\w*|guests?|visiting|гост\w*|родствен\w*)\b")
HOUSEHOLD = re.compile(r"^(?:grand\w*|uncle|aunt|nephew|niece|parent\w*|sister|brother|дяд\w*|тет\w*|брат\w*|сестр\w*|бабуш\w*|дедуш\w*|гост\w*)$")


DATIVE_OBJECTS = {
    "ведру": "ведро", "креслу": "кресло", "письму": "письмо", "пальто": "пальто",
    "чемодану": "чемодан", "рюкзаку": "рюкзак", "зонту": "зонт", "пакету": "пакет",
    "самовару": "самовар", "ноутбуку": "ноутбук", "роботу": "робот", "телефону": "телефон",
}

ACTOR_PRONOUN = re.compile(r"^(?:(?:а |и |потом |теперь |но |and |but |then |now )*)(он[аои]?|они|she|he|they|it)\b", re.I)


def _subject_reference(setup, payoff, language):
    context = resolve(payoff, [setup], language)
    if context.ambiguous:
        return None
    if context.resolved and context.events:
        phrase = context.events[0].actor.casefold()
        if language == "en":
            phrase = re.sub(r"^(?:my|our) ", "your ", phrase)
        if phrase and not ACTOR_PRONOUN.fullmatch(phrase) and len(phrase.split()) <= 4:
            return phrase
    # Local parser may keep "во двор" on a direct object. Extract the first
    # inflectable noun from a single personal statement before a location.
    if language != "ru" or len(context.previous) != 1:
        return None
    event = context.previous[0]
    if event.actor.casefold() not in {"я", "мы"}:
        return None
    obj = re.split(r"\s+(?:в|во|на|для|из|под|за|через)\s+", event.object.casefold())[0]
    if not obj or len(obj.split()) > 2 or re.search(r"\b(?:и|или)\b", setup, re.I):
        return None
    entity = _object_labels(obj, True)
    agreement = {"она": "f", "он": "m", "оно": "n", "они": "p"}
    pronoun = ACTOR_PRONOUN.match(payoff.strip()).group(1).casefold()
    return entity[1] if entity and agreement.get(pronoun) == entity[0] else None


def infer(setup: str, payoff: str, language: str):
    if not setup or not payoff or not weights() or _SENSITIVE.search(setup + " " + payoff) or _OPEN_DECISION.search(payoff):
        return None
    label, confidence, candidate = diagnose(setup, payoff)
    if not candidate or confidence < .46 or not set(PERFORM[label]) & hits(payoff):
        return None
    src, dst = hits(setup), hits(payoff)
    if "ordinary" in dst:
        return None
    # Wanting a lesson is not evidence that anyone in the setup taught it.
    # A reversed teacher/student role needs instruction, advice or an
    # attested learner who actually took someone else's lead.
    if label == "instructor" and "teach" not in dst and not re.search(
            r"\b(?:learn(?:s|ed|t)? from|comes? to (?:him|her|them) to learn|tak(?:es?|ing) lessons from|"
            r"practis(?:e[ds]?|ing) (?:his|her|their)|(?:учились|учился|училась|учатся) у)\b",
            _normal(payoff)):
        return None
    if label == "recruit" and "onlooker" not in src:
        return None
    if label == "witness" and ("measurement" not in (src | dst) or "report" not in (src | dst)):
        return None
    if label == "literalist":
        if "instruction" not in src:
            return None
        # An ordinary instruction followed using the same clearly named
        # implement or object is weak evidence for a figurative misunderstanding.
        shared = set(tokens(setup)).intersection(tokens(payoff)) - STOP
        if any(w.isascii() and english_type(w) in {"6", "13"} for w in shared):
            return None
        if re.search(r"\\b(?:как (?:просили|велели)|as (?:asked|instructed)|по инструкции)\\b", _normal(payoff)):
            return None
    if label == "enforcer" and "rules" not in src:
        return None
    if label == "beneficiary" and "yield" not in src:
        return None
    # Gatekeeping itself is often expressed as a refusal to admit someone.
    # For other roles a denied action cannot support the proposed title.
    if label not in {"gatekeeper", "witness", "enforcer"}:
        normal = _normal(payoff)
        predicate_matches = [match for key in PERFORM[label] for match in RX[key].finditer(normal)]
        if predicate_matches and all(DENIAL.search(normal[max(0, m.start()-40):m.start()]) for m in predicate_matches):
            return None
    if label == "gatekeeper" and not GATE_ACTION.search(_normal(payoff)):
        return None
    if label == "headliner" and "spotlight" not in hits(payoff):
        return None
    if label == "timekeeper" and "awaken" not in hits(payoff):
        return None
    if label == "tenant" and FAMILY_VISIT.search(_normal(setup)) and HOUSEHOLD.fullmatch(candidate[2]):
        return None
    side, pos, word = candidate
    phrase = (setup, payoff)[side]
    words = tokens(phrase)
    # Keep original orthography (ё etc.) and correct case-governed Russian names
    # when the public applauds an object. Otherwise use the verb's actual subject.
    original = _WORD.findall(phrase)[pos]
    pronoun = ACTOR_PRONOUN.match(payoff.strip())
    if pronoun and label not in {"instructor", "headliner", "witness", "recruit", "literalist", "understudy", "beneficiary"}:
        subject = _subject_reference(setup, payoff, language)
        if subject:
            return Analogy(label, subject, NAMES[label][int(language.startswith("ru"))], confidence)
        return None
    if word in STOP or word in _SKIP or word in _AREAS:
        return None
    if language.startswith("ru") and _verb(word, True):
        # Some noun endings are homographs of past tense (шиншилла).
        # Accept them only as a complete parsed subject with a separate verb.
        events = resolve(phrase, [], language).events
        if not any(_normal(e.actor) == word and word not in tokens(e.action) for e in events):
            return None
    if not language.startswith("ru") and not english_type(word):
        return None
    if language.startswith("ru"):
        form = _PERSON_VARIANTS.get(original.lower(), original.lower())
        if label in {"headliner", "understudy", "beneficiary"}:
            if form.endswith(("ника", "щика", "чика", "иста", "лога")):
                form = form[:-1]
            elif form.endswith(("нику", "щику", "чику", "исту", "логу")):
                form = form[:-1]
        anchor = form
    else:
        left = pos
        # Preserve lexical compounds when one token (e.g. guinea) can name
        # something quite different in isolation. Only use attested compounds.
        for start in (pos - 1, pos):
            if start < 0 or start + 1 >= len(words):
                continue
            pair = " ".join(words[start:start+2])
            if not (set(words[start:start+2]) & STOP) and pair in _lexicon().lookup and english_type(pair):
                word, left = pair, start
                break
        anchor = "the " + word
        if left and words[left-1] in {"my","our"}:
            anchor = "your " + word
    return Analogy(label, anchor, NAMES[label][int(language.startswith("ru"))], confidence)


def evaluate(split):
    correct = neutral = total = 0
    for expected, a, b, gold in rows(split):
        language = "ru" if re.search("[а-яё]", a, re.I) else "en"
        actual = infer(a, b, language)
        _, _, candidate = diagnose(a, b)
        passed = (actual is None if expected == "none" else
                  bool(actual and actual.domain == expected and candidate[2] == gold))
        neutral += int(expected == "none" and passed)
        correct += int(passed)
        total += 1
        print("+" if passed else "-", expected, gold, actual)
    print(f"{split} role and participant: {correct}/{total}, including {neutral} correct abstentions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", choices=("train", "dev", "test"))
    args = parser.parse_args()
    if args.train:
        train()
    if args.eval:
        evaluate(args.eval)
