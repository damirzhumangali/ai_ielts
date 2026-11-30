"""Learn which event changes the scene and which verb/participant realizes it.

The marked corpus contains stories rather than dialogue. Role, verb and pivot
are inferred separately. The selected action and its local object determine an
imagined consequence before the normal dialogue decoder writes a sentence.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from english_rephrase import verb_form
from humor_grounding import _SENSITIVE, _WORD, _normal, _topic_roots
import wit_analogy as wa

DATA = Path(__file__).with_name("data") / "wit_outcome.tsv"
MODEL = Path(__file__).with_name("models") / "wit_outcome.npz"
WIDTH = wa.WIDTH
LABELS = ("none", "leak", "backfire", "upset", "trade")
CLUES = {
    "secret": r"secret\w*|privat\w*|surpris\w*|hidden|hid(?:e|ing)?|conceal\w*|anonymous|under wraps|disguis\w*|nobody .{0,16} know|silent\w*|тих\w*|сюрприз\w*|тайн\w*|тайник\w*|секрет\w*|скры\w*|прят\w*|спрят\w*|не раскрыва\w*|инкогнито|не выда\w*|незаметн\w*",
    "write": r"print\w*|post(?:ed|ing)|emailed|label\w*|list(?:ed|ing)|wrote|published|draw\w*|drew|намалев\w*|нарис\w*|вывес\w*|поставил\w*|распеча\w*|напечат\w*|опубликов\w*|написа\w*|разосла\w*",
    "tell": r"announc\w*|broadcast\w*|share[ds]?|reveal\w*|blurt\w*|told|advertis\w*|forward\w*|shout\w*|yell\w*|раскры\w*|рассказ\w*|сообщ\w*|проговор\w*|объяв\w*|прокрич\w*|прошепта\w*|выболта\w*|выдал\w*",
    "trace": r"clue\w*|arrow\w*|map\w*|trail\w*|signpost\w*|стрелк\w*|указател\w*|след\w*|маршрут\w*|карт[уаые]\w*",
    "audible": r"noise|everyone heard|echo\w*|rattl\w*|crackl\w*|boom\w*|r[iua]ng|гром\w*|шум\w*|затрещ\w*|загрем\w*|зазвон\w*|услыша\w*",
    "remedy": r"blow .{0,20} off|wipe .{0,20} off|keep .{0,15} away|clean\w*|remove\w*|repair\w*|fix\w*|protect\w*|prevent\w*|stop|hold|together|avoid\w*|keep \w+ (?:off|safe|out|from)|help\w*|решил\w*|почин\w*|чист\w*|очист\w*|убра\w*|не скользить|защит\w*|избав\w*|отмы\w*|закреп\w*|быстр\w*|уменьш\w*|собра\w*|исправ\w*|предотврат\w*",
    "disperse": r"spread\w*|scatter\w*|coat(?:ed|ing)|smear\w*|splash\w*|flung|shower\w*|spilled|drenched|spray\w*|раздул\w*|разброс\w*|рассып\w*|раскид\w*|размаз\w*|разлил\w*|обсып\w*|залил\w*|забрызг\w*",
    "damage": r"broke\w*|crack\w*|pulled|fell|knock\w*|scratch\w*|snapp\w*|ripped|tear\w*|torn|made .{0,22} worse|lost|forgot|trapp\w*|block\w*|scrap\w*|слом\w*|разбил\w*|поцарап\w*|добав\w*|забыл\w*|завел\w*|увел\w*|сорвал\w*|снес\w*|поехал\w*|оторв\w*|застр\w*|опозд\w*|ухудш\w*",
    "compete": r"win|won|first|beat|raced?|fastest|train\w*|practi[cs]\w*|hurr\w*|sprint\w*|раньше|перв\w*|скорее|быстр\w*|забег\w*|гонк\w*|выигра\w*|трениров\w*|соревнов\w*|успеть",
    "rank": r"first|before|already|earl\w*|beat|without even|night before|overnight|only one|раньше|до нас|перед нами|уже|перв\w*|дольше всех|со вчерашн\w*|прежде",
    "finish": r"arriv\w*|beat|beat[se]n?|cross\w*|reach\w*|finish\w*|landed|won|got there|was there|got to|took|стоял\w*|ждал\w*|пересек\w*|оперед\w*|финишир\w*|при[ебш]\w*|добрал\w*|успел\w*|лежал\w*|оказал\w*",
    "narrow": r"just|one|single|for my|for myself|our own|чтобы|одн\w*|свой|свою|своего|только|себе",
    "expanded": r"every\w*|entire|the whole|half the|all the other|dozens?|five courses|each|все\w*|всех|кажд\w*|весь|десять|цел\w*|полдня|всю|всем",
    "turn": r"ended up|by (?:noon|closing time|lunchtime)|spent .{0,12} (?:day|morning|evening)|turned out|instead|before .{0,12} even|instead of|в итоге|вместо|оказал\w*|весь (?:день|вечер)|к вечер\w*|к конц\w*",
}
RX = {k: re.compile(r"\b(?:" + v + r")\b") for k, v in CLUES.items()}
NEG = re.compile(r"(?:\bnever|\bnot|n['’]t|\bне)(?:\s+(?:even|really|даже))*\s*$", re.I)
DEIC = re.compile(r"\b(?:it|them|its|that|those|their|this|same|my own|his own|her own|сам[аио]?|его|е[её]|он[аои]?|они|туда|ту|эт[оиау]|том|их|обратно)\b", re.I)
UNRELATED = re.compile(r"\b(?:unrelated|separately|different (?:event|project)|а в другом|независимо|к слову|другая история)\b", re.I)


@dataclass(frozen=True)
class Projection:
    domain: str
    anchor: str
    concept: str
    confidence: float


@lru_cache(maxsize=4096)
def cues(text):
    return frozenset(k for k, rx in RX.items() if rx.search(_normal(text)))


def read(split):
    with DATA.open(encoding="utf-8") as source:
        for line in source:
            if line.startswith("#"):
                continue
            part, label, a, b = line.rstrip().split("|")
            if part != split:
                continue
            anchor = re.findall(r"@([^\W_]+)", a + " " + b)
            action = re.findall(r"\^([^\W_]+)", b)
            if len(anchor) != int(label != "none") or len(action) != len(anchor):
                raise ValueError(line)
            yield label, a.replace("@",""), b.replace("@","").replace("^",""), _normal(anchor[0]) if anchor else "", _normal(action[0]) if action else ""


def scene(a, b):
    x = np.zeros(WIDTH)
    left, right = cues(a), cues(b)
    for side, features, text in (("s", left, a), ("p", right, b)):
        for key in features:
            wa.add(x, side + key, 2.5)
        for w in _topic_roots(text):
            wa.add(x, side + w, .22)
    for s in left:
        for p in right:
            wa.add(x, s + "/" + p, 1.2)
    wa.add(x, "linked:" + str(bool(_topic_roots(a) & _topic_roots(b)) or bool(DEIC.search(b))), 1.2)
    x[-1] = 1
    return x


def terms(a, b, domain, mode):
    for side, clause in enumerate((a, b)):
        if mode == "action" and not side:
            continue
        original = _WORD.findall(clause)
        words = list(map(_normal, original))
        for i, w in enumerate(words):
            prev = words[i-1] if i else "^"
            nxt = words[i+1] if i + 1 < len(words) else "$"
            if w in wa.STOP or w in wa._SKIP or w in wa._AREAS or len(w) < 2:
                continue
            en = w.isascii()
            noun = wa.english_type(w) if en else ""
            verb = bool(verb_form(w)) if en else wa._verb(w, True)
            if mode == "anchor" and en and not noun:
                continue
            if mode == "anchor" and not en and re.search(r"(?:ая|ого|ыми|ую|алось|алась|ал[аи]?|ил[аи]?|ывал[аи]?)$", w):
                continue
            tags = ["side:" + str(side), "idx:" + str(min(i,7)), "first:" + str(i < 3),
                    "type:" + noun, "verb:" + str(verb), "prev:" + prev, "after:" + nxt[:4],
                    "suffix:" + w[-2:], "lex:" + w[:4], "cap:" + str(original[i][:1].isupper()),
                    "subject:" + str(prev in {"my","our","the","his","her","мой","наш","этот","его","мой","сам"})]
            tags += ["left:" + c for c in cues(" ".join(words[max(0,i-4):i]))]
            tags += ["right:" + c for c in cues(" ".join(words[i+1:i+5]))]
            tags += ["self:" + c for c in cues(w)]
            x = np.zeros(WIDTH)
            for tag in tags:
                wa.add(x, tag)
                wa.add(x, domain + "|" + tag, .8)
            yield side, i, w, x


def fit():
    rows = list(read("train"))
    X = np.stack([scene(a,b) for label,a,b,_,_ in rows])
    Y = np.eye(len(LABELS))[[LABELS.index(r[0]) for r in rows]]
    w = np.zeros((WIDTH,len(LABELS)))
    for _ in range(340):
        w += .45 * (X.T @ (Y-wa.softmax(X @ w))/len(X) - .005*w)
    output = {"role": w.astype("f4")}
    for mode, gold_i in (("anchor",3),("action",4)):
        deltas=[]
        for row in rows:
            label,a,b = row[:3]
            if label == "none":
                continue
            choices = list(terms(a,b,label,mode))
            positive = next((x for _,_,token,x in choices if token==row[gold_i]),None)
            if positive is None:
                raise ValueError((label,mode,row[gold_i],a,b))
            deltas.extend(positive-x for _,_,token,x in choices if token!=row[gold_i])
        D=np.stack(deltas)
        rank=np.zeros(WIDTH)
        for _ in range(245):
            err=1/(1+np.exp(np.clip(D @ rank,-40,40)))
            rank += .48*(D.T @ err / len(D) - .008*rank)
        output[mode]=rank.astype("f4")
    np.savez_compressed(MODEL,**output)
    weights.cache_clear()


@lru_cache(maxsize=1)
def weights():
    if MODEL.exists():
        with np.load(MODEL, allow_pickle=False) as f:
            return tuple(f[k] for k in ("role","anchor","action"))


def pick(a,b,label,mode,rank):
    choices=list(terms(a,b,label,mode))
    return max(choices,key=lambda c:c[3] @ rank,default=None)


def patient(words, pos, ru):
    """Return the first short direct object after the realized verb if usable."""
    if ru:
        for i in range(pos+1,min(pos+4,len(words))):
            w=words[i]
            if w in {"на","в","к","по","за","до","из","со","при","под","от","у","над","с"}:
                break
            if w not in wa.STOP and w not in wa._SKIP and not wa._verb(w, True):
                return w
    else:
        for i in range(pos+1,min(pos+5,len(words))):
            w=words[i]
            if w in {"in","into","over","under","with","through","for","at","to","from","by","across","all","until","before","after","everyone","everybody"}:
                break
            if w.endswith(("'s","’s")) or w in {"entire","whole","single","fresh","little","other","loose","large","tiny","few","many","half"}:
                continue
            if w not in wa.STOP and wa.english_type(w) in {"5","6","13","14","15","20","27"}:
                return w
    return ""


def actor_name(word, original, prev, ru):
    if ru:
        lower = original.lower()
        if lower in wa._PERSON_VARIANTS:
            return wa._PERSON_VARIANTS[lower]
        if prev not in {"к","ко","по","за","на","с","у","для","от"} and lower.endswith(("ку","цу","шу","жу","ту","лю")):
            return lower[:-1] + ("я" if lower.endswith("лю") else "а")
        return lower
    return ("your " if prev in {"our","my"} else "the ") + word


def derive(label, kind, anchor, obj, ru):
    # Object slots are productive. A different material, tool or prop changes
    # both the source of the inference and the service imagined for next time.
    if label == "leak":
        if "trace" in kind:
            return "продавать экскурсии к тайнику" if ru else "sell guided tours to the hideout"
        if "write" in kind:
            return "продавать рекламные места в следующем тираже" if ru else "sell advertising space in the next edition"
        if "audible" in kind:
            return "раздавать беруши допущенным к тайне" if ru else "issue earplugs with the confidentiality agreement"
        return "продать права на прямой эфир" if ru else "auction the broadcasting rights"
    if label == "backfire":
        if "disperse" in kind:
            if obj:
                return ("доставлять " + obj + " по подписке" if ru else
                        "offer express delivery of " + obj)
            return "выписывать счёт за доставку беспорядка" if ru else "charge for redistributing the mess"
        return "страховаться от самого ремонта" if ru else "take out insurance against the repair"
    if label == "upset":
        return "проверять чемпиона на допинг" if ru else "put the new champion through doping control"
    if obj:
        if ru:
            return "принимать " + obj + " только оптовыми партиями"
        stem = obj[:-1] if len(obj) > 3 and obj.endswith("s") and not obj.endswith(("ss","us")) else obj
        return "start charging per " + stem
    return "выставлять счета по оптовому тарифу" if ru else "set a wholesale rate for overtime"


def infer(setup,payoff,language):
    if not setup or not payoff or _SENSITIVE.search(setup+" "+payoff) or UNRELATED.search(payoff):
        return None
    network=weights()
    if network is None:
        return None
    probs=wa.softmax(scene(setup,payoff) @ network[0])
    index=int(np.argmax(probs)); label=LABELS[index]
    confidence=float(probs[index])
    if label=="none" or confidence<.49:
        return None
    left,right=cues(setup),cues(payoff)
    required={"leak":({"secret"},{"tell","write","trace","audible"}),
              "backfire":({"remedy"},{"disperse","damage"}),
              "upset":({"compete"},{"rank"}), "trade":({"narrow"},{"expanded","turn"})}
    needed,actual=required[label]
    if not left&needed or not right&actual:
        return None
    action=pick(setup,payoff,label,"action",network[2])
    owner=pick(setup,payoff,label,"anchor",network[1])
    if not action or not owner:
        return None
    side,i,word,_=owner
    _,v,verb,_=action
    raw=_WORD.findall((setup,payoff)[side])
    words=wa.tokens(payoff)
    if not 0 <= v < len(words) or NEG.search(" ".join(words[max(0,v-2):v])+" "):
        return None
    if label in {"leak","backfire"}:
        # A possessive on a newly introduced actor ("the neighbours knocked
        # over their own bin") cannot link it to a previous repair elsewhere.
        carry = re.search(r"^(?:(?:then|instead|а|но|теперь|в итоге) )*(?:it|he|she|they|он[аио]?|сам[аио]?|его|её|ее)\b|\b(?:straight to it|обратно|к нему|к ней|об этом|with it|their location|its location)\b", _normal(payoff))
        linked=bool(_topic_roots(setup)&_topic_roots(payoff)) or bool(carry)
        if not linked and ("turn" not in right or label=="leak" and not right&{"trace","tell"}):
            return None
    ru=language.startswith("ru")
    if ru and wa._verb(word,True):
        return None
    actor=actor_name(word,raw[i],_normal(raw[i-1]) if i else "",ru)
    obj=patient(words,v,ru)
    kind=cues(verb)|right
    concept=derive(label,kind,actor,obj,ru)
    return Projection("outcome_"+label,actor,concept,confidence)


if __name__=="__main__":
    import sys
    if "--train" in sys.argv:
        fit()
    if "--eval" in sys.argv:
        for label,a,b,anchor,verb in read("dev"):
            language="ru" if re.search("[а-яё]", a,re.I) else "en"
            print(label, anchor, verb, infer(a,b,language))
