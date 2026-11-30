"""Identify the two source spans that make a learner's anecdote incongruous.

Train from local labelled evidence pairs (no response text). Word and character
features handle lexical cues, shared bilingual features describe relationships.
The candidate scorer and the abstention threshold are fit on different topics.
"""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zlib import crc32

import numpy as np
from english_rephrase import PAST
from tutor_search import _stem as russian_stem


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/humor_grounding.tsv"
CONTEXT = ROOT / "data/humor_grounding_context.tsv"
MODEL = ROOT / "models/humor_grounding.npz"
KINDS = ("none", "reversal", "misplaced_role", "unintended_result", "disproportion")
LEXICAL_SIZE = 512
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.U)
_SENSITIVE = re.compile(
    r"\b(?:grie(?:f|ving)|funeral|bereave\w*|had cancer|has cancer|died|passed away|mourning|"
    r"surgery|injur\w*|ambulance|panic attack|depress\w*|was bullied|were bullied|"
    r"humiliated|lost (?:my|our) (?:job|home|mother|father)|no jokes|please don't joke|"
    r"похорон\w*|траур\w*|трагеди\w*|тревожно|депресси\w*|паническ\w+ атак\w*|"
    r"умер(?:ла|ли)?|гибел\w*|травм\w*|больниц\w*|болеет раком|остал\w* без работы|"
    r"без шуток|не шути|мне (?:очень |сейчас )?(?:тяжело|страшно|стыдно))\b", re.I)
_CONTINUATION = re.compile(
    r"^(?:и |а |но |потом |теперь |в итоге |оказалось|он[аои]? |его |её |тогда |там |"
    r"then |and |so |but |turns out|it |he |she |they |that |now |the next|in the end|instead )", re.I)
_BOUNDARIES = re.compile(
    r"[.!?;]+(?:[”»\"](?=\s|$))?(?:\s+|$)|\n+|\s+[—–]\s+|:\s+(?=[«“\"A-ZА-ЯЁ])|"
    r",\s*(?=(?:но|а|зато|в итоге|так что|теперь|вместо|хотя|и (?:теперь|тут|он[аои]?|мы|я|на деле)|"
    r"but|yet|so|instead|and (?:then|now|the|it|he|she|they|I|we)|only (?:to|for)|which meant)\b)|"
    r"\s+(?=(?:but (?:then|the|my|our|it|nobody|only|all|he|she|we|I|they)|"
    r"и в итоге|а потом|но в итоге|только чтобы|only to|only for the|except (?:that|the|my)|"
    r"turns out|and (?:it turned out|all I got)|а оказалось|как вдруг|а в результате)\b)", re.I)
_METHOD = re.compile(r"[,;]\s*|\s+(?=(?:in order to|so (?:that|i could|we could)|to (?:avoid|stop|prevent|save|keep|get|ask|read)|"
                     r"by (?=[\w'-]+ing\b)|for (?:just|only) |чтобы|для того чтобы|ради того чтобы|при помощи|"
                     r"с помощью|пут[её]м|только ради|(?:мне |нам )?пришлось|(?:i|we) had to)\b)", re.I)
_GOAL = re.compile(r"\b(?:to avoid|to (?:stop|prevent|reduce|leave|remove|unsubscribe|cancel|keep|avoid)|"
                   r"in order to|so (?:that|i could|we could)|wanted to|чтобы|избежать|обойти|отказаться|отменить)\b", re.I)
_MEANS = re.compile(r"\b(?:by|had to|needed to|required|first|through|another|пришлось|нужно|сначала|через|путем|нов\w*|еще од\w*)\b", re.I)
_OPPOSITES = tuple((re.compile(r"\b(?:" + a + r")\b"), re.compile(r"\b(?:" + b + r")\b")) for a, b in (
    ("quiet\w*|silent|silence|тишин\w*|тих\w*|бесшум\w*", "loud\w*|noisy|noise|звуч\w*|громк\w*|шум\w*"),
    ("cancel\w*|unsubscrib\w*|отмен\w*|отпис\w*", "subscribe\w*|sign(?:ed)? up|create\w*|подпис\w*|созда\w*"),
    ("avoid\w*|skip\w*|bypass\w*|обойти|обход\w*|избеж\w*", "join\w*|queue\w*|wait\w*|вста\w*|стоя\w*|очеред\w*"),
    ("offline|без интернета|выключ\w*", "online|connect\w*|интернет\w*|включ\w*"),
    ("hid|hidin\w*|hidden|hide|спрят\w*|скры\w*", "reveal\w*|display\w*|show\w*|увид\w*|видн\w*|показа\w*"),
    ("less|short\w*|small\w*|fewer|мало|меньше|коротк\w*", "long\w*|more|whole|giant|длин\w*|больше|цел\w*"),
))
_STOP = set("""
a an the as from had was were has have is are it to of this that with then there into for so because who only all he she i
my our on and at two some мы я на ни не мой эта это так что она они его как над нас мне был была зато весь всю одна все
хотя один всё его его нее моя под оно при без во для или из тот три той до её их по за со про там чем ведь сразу
""".split())


def _normal(text):
    return text.lower().replace("ё", "е").replace("’", "'")


# These cues encode how facts relate. They contain neither known jokes nor responses.
_PROPERTIES = {
    "intention": r"so (?:that |i|we|he|she|it|they)|to (?:keep|make|avoid|stop|save|ensure|help|prevent|protect|get|find)|want\w*|plan\w*|hop(?:e|ed|ing)|aim\w*|чтобы|хотел\w*|собирал\w*|планир\w*|для того|решил\w*",
    "prepare": r"prepar\w*|pack\w*|wore|wear\w*|bought|trained|learnt|built|hid|ordered|install\w*|fitted|practis\w*|dress\w*|подготов\w*|надел\w*|сделал\w*|выуч\w*|установ\w*|купил\w*|спрят\w*|взял\w*|достал\w*|записа\w*",
    "pivot": r"but|yet|except|instead|turns? out|turned out|ended up|unfortunately|actually|luckily|of course|after all|at last|only to|as it happened|но|зато|оказал\w*|вместо|в итоге|на деле|на самом деле|вообще-то|в конце концов|внезапно|однако",
    "negation": r"\w+n't|never|nobody|nobody's|no one|nothing|without|no|not|не|никто|ничего|нельзя|ни разу|без|так и не",
    "limited": r"only|just|merely|single|exactly|barely|one|half|first|только|всего|ровно|один|одна|одну|перв\w*|единствен\w*|чуть",
    "excess": r"all|every\w*|whole|enormous|huge|entire|everyone|biggest|big|several|endless|giant|огромн\w*|цел\w*|несколько|все|всю|кажд\w*|весь|гигант\w*",
    "tiny": r"tiny|little|mini\w*|small\w*|minute|second|крош\w*|маленьк\w*|кратк\w*|секунд\w*|полминуты",
    "quantity": r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|hundred|\w+ty|одн\w*|один|дв[аеи]\w*|тр[ие]\w*|четыр\w*|пят\w*|сто|пол\w*|десят\w*|сорок|сем\w*|шест\w*|восем\w*",
    "cost": r"spent|paid|cost|took|queue\w*|wait\w*|effort|hours?|days?|weeks?|months?|years?|minut\w*|minutes?|час\w*|минут\w*|секунд\w*|день|дня|год\w*|недел\w*|месяц\w*|понадоб\w*|потрат\w*|ушло|пришл\w*|ждал\w*|вынужден\w*",
    "failure": r"forgot\w*|lost|empty|missed|wrong|broke\w*|stopped|off|switched off|stayed off|left behind|failed|spilled|stuck|closed|late|burnt|burned|перепут\w*|забыл\w*|слом\w*|закры\w*|пуст\w*|промок\w*|переверн\w*|потер\w*|застр\w*|опозд\w*|сгор\w*|выключ\w*",
    "achievement": r"finish\w*|succeed\w*|helped|managed to|fixed|improv\w*|won|got better|work(?:ed|s)? again|получи\w*|удал\w*|смог\w*|помог\w*|закончил\w*|успе\w*|справил\w*|вышло",
    "innocuous": r"as usual|normally|normally again|as planned|because|so we|returned|returning|went home|later|afterwards|обычно|по плану|спокойно|потому что|домой|как раз|потом|затем|вовремя",
    "interpretation": r"mistook|mistaken|assum\w*|convinced|believ\w*|apparently|thought|pretend\w*|look(?:ed|s)? like|seemed|accepted|decided|treat\w* as|behav\w* as|подум\w*|решил\w*|приня\w*|думал\w*|вообраз\w*|заподозр\w*|перепут\w*|счел|сочл\w*|счита\w*|как будто|будто",
    "question": r"asked|ask\w*|wanted to know|wondered|could i|could he|whether|offered|спрос\w*|попрос\w*|предлож\w*|поинтерес\w*|просьб\w*|зачем|почему",
    "reuse": r"used it|uses? (?:one|it|them)|as (?:a|an|the)|serves? as|doubles? as|instead of|turned \w+ into|calls? it|renamed|named|look\w* like|as if|преврат\w*|вместо|использ\w*|выдели\w*|прозва\w*|назва\w*|в роли|в качестве|замен\w*",
    "reaction": r"started|began|kept|applau\w*|clapp\w*|laughed|someone|everybody|took it|handed|salut\w*|noticed|стали|стал[аои]?|начал\w*|увидел\w*|хлопа\w*|засме\w*|аплодир\w*|удиви\w*|потреб\w*|кто-то|замет\w*|вручил\w*",
    "ownership": r"myself|itself|himself|herself|own|each other|the other|себ[ея]|собствен\w*|сама?|самому|сво[юияйё]\w*|друг друга",
    "comparison": r"than|more|less|longer|bigger|faster|before|rather|even|сам\w+|лучше|хуже|дольше|быстрее|больше|меньше|даже|раньше",
    "inanimate_agent": r"it (?:decided|wanted|thanked|agreed|refused|demanded)|tried to charge|не пожелал\w*|заявил\w*|отказал\w*|потребовал\w*",
    "routine_shift": r"now|ever since|from then|since then|every morning|every day|whenever|already|уже|теперь|с тех пор|кажд\w*|снова|опять|до сих пор",
    "label": r"label\w*|sign|switched|marked|quote\w*|said|say\w*|printed|tag|note|written|called|назва\w*|подпис\w*|записк\w*|таблич\w*|инструкци\w*|напис\w*|зовут|назва\w*",
    "feeling": r"terrified|afraid|scared|anxious|worried|thankful|miss \w+|lonel\w*|sick|hospital|ill|cough|hurt|upset|боя\w*|страш\w*|пережива\w*|скучал\w*|болезн\w*|заболе\w*|расстро\w*|перепуг\w*",
    "iteration": r"again|still|always|throughout|kept|start over|until|every time|the whole time|ещ[её] раз|опять|снова|так и|до конца|как всегда|вс[её] время",
    "third_person": r"my (?:brother|sister|mum|mom|dad|friend|neighbou?r|teacher|boss)|he|she|they|people|everyone|somebody|somebody's|child\w*|someone|visitors?|audience|гост\w*|прохож\w*|дети|сосед\w*|коллег\w*|мама|папа|брат|сестр\w*|он|она|они|кто-то|зрител\w*",
    "reported": r"as though|like|as if|supposed to|apparently|literally|technically|actually|вроде|будто|словно|буквально|понял\w*|по ошибке",
    "make": r"made|built|baked|painted|sketched|practi[cs]ed|wrote|composed|designed|carved|crafted|prepared|created|dressed|repai\w*|испе\w*|спе[кч]\w*|собра\w*|мастер\w*|нарис\w*|связа\w*|сочини\w*|сня\w*|репет\w*|работа\w*|настро\w*|готов\w*|старал\w*|сдела\w*",
    "record": r"film\w*|record\w*|portrait\w*|photograph\w*|pictures?|cameras?|videos?|footage|close-up|took photos|снять|сним\w*|сфотограф\w*|запис\w*|пленк\w*|фотограф\w*|кадр\w*|экра\w*|снимать",
    "appraise": r"praise\w*|like[ds]?|prefer\w*|admire\w*|noticed|compliment\w*|applau\w*|award\w*|recognis\w*|asked for|wanted|only saw|оцен\w*|понрав\w*|обсужд\w*|награ\w*|похвал\w*|заинтерес\w*|обратил\w*|увидел\w*|замети\w*",
    "offtarget": r"only thing|all (?:we|i|they) (?:saw|got|recorded|could see)|sole|nothing but|showed only|only .* (?:showed|survived|mattered)|more .* than|instead of|stayed off|the other|not even|только|одн[аоиу]|больше .* чем|вместо|попал\w*|единствен\w*|не оказалось|так и остал\w*",
    "beneficiary": r"\w+ for (?:us|me|our|my|the)|to impress|to show|as a gift|для|в подарок|подар\w*|попросил\w*|на память|специально",
}
_PATTERNS = tuple(re.compile(r"\b(?:" + s + r")\b") for s in _PROPERTIES.values())
_DIM = len(_PATTERNS)
_EXTRA = 14
_WIDTH = 1 + _DIM * 2 + _DIM * _DIM + _EXTRA + LEXICAL_SIZE


@dataclass(frozen=True)
class Cue:
    setup: str
    payoff: str
    kind: str
    confidence: float


@lru_cache(maxsize=900)
def _cues(phrase):
    normal = _normal(phrase)
    tokens = _WORD.findall(normal)
    roots = {word[:5] for word in tokens if len(word) >= 3 and word not in _STOP}
    indicators = np.array([bool(rx.search(normal)) for rx in _PATTERNS], dtype=np.float64)
    return roots, indicators


@lru_cache(maxsize=1024)
def _topic_roots(phrase):
    roots = set()
    for word in _WORD.findall(_normal(phrase)):
        if (len(word) < 4 or word in _STOP or word in
                {"again", "really", "wanted", "went", "asked", "then", "after", "before", "family", "friend",
                 "yesterday", "недели", "вчера", "затем", "должен", "работы", "хотел", "хотела", "стали", "снова"}):
            continue
        if re.fullmatch("[а-я]+", word):
            root = russian_stem(word)
        else:
            root = PAST.get(word, word)
            root = re.sub(r"(?:ies|ied)$", "y", root)
            root = re.sub(r"(?:ing|ed|s)$", "", root)
            root = re.sub(r"^(?:un|re|dis)(?=.{5})", "", root)
        if len(root) >= 3:
            roots.add(root[:6])
    return roots


def _features(setup, payoff):
    a, x = _cues(setup)
    b, y = _cues(payoff)
    shared = a & b
    both = np.outer(x, y).ravel()
    tail = np.zeros(LEXICAL_SIZE)
    # Hash the position together with the root. "Only" in a setup has a
    # different role than "only" in a payoff. Shared features mark callbacks.
    for side, names in (("s", a), ("p", b), ("b", shared)):
        for word in names:
            h = crc32((side + word).encode())
            tail[h % LEXICAL_SIZE] += (1 if h >> 31 else -1) * .19
    extra = [bool(shared), len(shared) / max(1, min(len(a), len(b))),
             bool(re.search(r"[«“'\"‘]", setup)), bool(re.search(r"[«“‘\"]", payoff)),
             min(len(a), 10) / 10, min(len(b), 10) / 10, bool(_CONTINUATION.match(payoff))]
    left, right = _normal(setup), _normal(payoff)
    echoes = _topic_roots(setup) & _topic_roots(payoff)
    goal_a, goal_b = bool(_GOAL.search(left)), bool(_GOAL.search(right))
    opposition = any((a.search(left) and b.search(right)) or (b.search(left) and a.search(right))
                     for a, b in _OPPOSITES)
    extra.extend((min(len(echoes), 2), opposition, goal_a and bool(echoes), goal_b and bool(echoes),
                  bool(echoes) and bool(_MEANS.search(right)), goal_a and bool(_MEANS.search(right)),
                  opposition and (goal_a or goal_b)))
    return np.concatenate(([1], x, y, both, extra, tail))


def _read():
    with DATA.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if any(r["kind"] not in KINDS or not all(r.values()) for r in rows):
        raise ValueError("Every pair needs a split, a topic, a known label and both evidence spans.")
    splits = {s: {r["topic"] for r in rows if r["split"] == s} for s in ("train", "dev", "test")}
    if splits["train"] & splits["dev"] or splits["test"] & (splits["train"] | splits["dev"]):
        raise ValueError("Stories about the same topic must remain in the same split.")
    return rows


def _contexts(rows):
    with CONTEXT.open(encoding="utf-8") as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    for record in records:
        matched = [r for r in rows if r["setup"].startswith(record["setup_start"])]
        if not matched:
            continue  # other split
        if len(matched) != 1:
            raise ValueError("A context cue must identify exactly one labelled story.")
        row = matched[0]
        spans = [row["setup"], row["payoff"]]
        spans.insert({"before": 0, "middle": 1, "after": 2}[record["position"]], record["distractor"])
        yield row, spans


def _fit_rank(rows):
    # Within a single three-clause scene, compare the annotated evidence with
    # the other ordered pairs. A plausible payoff alone cannot solve this task.
    differences = []
    for row, spans in _contexts(rows):
        correct = _features(row["setup"], row["payoff"])
        for right in range(1, len(spans)):
            for left in range(right):
                if (spans[left], spans[right]) != (row["setup"], row["payoff"]):
                    differences.append(correct - _features(spans[left], spans[right]))
    x = np.stack(differences)
    weights = np.zeros(_WIDTH)
    for _ in range(400):
        residual = 1 / (1 + np.exp(np.clip(x @ weights, -45, 45)))
        weights += .55 * (x.T @ residual / len(x) - .01 * weights)
    return weights


def _probs(x, w):
    logits = x @ w
    values = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def train(output=MODEL):
    rows = _read()
    def matrix(split):
        subset = [r for r in rows if r["split"] == split]
        return (np.stack([_features(r["setup"], r["payoff"]) for r in subset]),
                np.array([KINDS.index(r["kind"]) for r in subset]))
    x, y = matrix("train")
    weights = np.zeros((_WIDTH, len(KINDS)))
    targets = np.eye(len(KINDS))[y]
    rank = _fit_rank([r for r in rows if r["split"] == "train"])
    # Project small bilingual cue interactions into the five logits. L2 keeps
    # a word that occurred once from becoming a rule for a whole topic.
    for _ in range(500):
        delta = _probs(x, weights) - targets
        weights -= .7 * (x.T @ delta / len(x) + .003 * weights)
    dev_x, dev_y = matrix("dev")
    p = _probs(dev_x, weights)
    def utility(t):
        out = np.where(1 - p[:, 0] >= t, 1 + p[:, 1:].argmax(axis=1), 0)
        # Evidence accepted for a sober story costs more than an uncertain kind.
        return (np.sum((out > 0) & (dev_y > 0)) + np.sum(out == dev_y)
                - 2 * np.sum((out > 0) & (dev_y == 0)), t)
    cutoff = max((.40, .45, .50, .55, .60, .65, .70, .75), key=utility)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, weights=weights.astype("float32"), rank=rank.astype("float32"), cutoff=cutoff,
                            labels=np.array(KINDS), properties=np.array(list(_PROPERTIES)))
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    _load.cache_clear()


@lru_cache(maxsize=1)
def _load():
    if not MODEL.is_file():
        return None
    with np.load(MODEL, allow_pickle=False) as d:
        if tuple(d["labels"]) != KINDS or tuple(d["properties"]) != tuple(_PROPERTIES):
            raise ValueError("The humor model's feature or label specification has changed. Retrain the model.")
        return d["weights"].astype("float64"), d["rank"].astype("float64"), float(d["cutoff"])


def evidence_spans(text):
    spans = []
    start = 0
    for match in _BOUNDARIES.finditer(text):
        spans.append(text[start:match.start()].strip(" ,.!?;—–"))
        start = match.end()
    spans.append(text[start:].strip(" ,.!?;—–"))
    spans = [s for s in spans if s]
    # A fronted goal or time clause may be the entire setup. A comma inside
    # an ordinary list of people or props is not a second event.
    expanded = []
    for span in spans:
        parts = span.split(',', 1)
        if (len(parts) == 2 and re.match(r'^(?:when|while|once|after|before|although|as soon as|to avoid|to save|'
                                         r'когда|пока|как только|едва|чтобы|хотя|после того как)\b', span, re.I)
                and all(len(part.split()) >= 3 for part in parts)):
            expanded.extend(part.strip() for part in parts)
        else:
            expanded.append(span)
    spans = expanded
    if len(spans) == 1:
        sentence = spans[0]
        for mark in _METHOD.finditer(sentence):
            a, b = sentence[:mark.start()].strip(), sentence[mark.end():].strip()
            if min(len(a.split()), len(b.split())) >= 3 and (_GOAL.search(sentence) or _MEANS.search(b)):
                return [a, b]
    return spans


def is_narrative_turn(text, history=()):
    """A narrated event can be a single sentence with no usable contrast."""
    if len(evidence_spans(text)) >= 2 or history and _CONTINUATION.match(text.lstrip()):
        return True
    return bool(re.search(r"\b(?:yesterday|однажды|вчера|на днях|last (?:week|night|month)|"
                          r"[а-яё]{3,}л(?:а|и|о)?(?:сь|ся)?|[a-z]{3,}ed|bought|found|went|made|came|got|ate|"
                          r"taught|told|took|met|put|wrote|heard|saw|gave|wore|broke|lost|won|brought)\b", text, re.I))


def serious_turn(text, history=()):
    return bool(_SENSITIVE.search(text) or
                (history and _CONTINUATION.match(text.lstrip()) and _SENSITIVE.search(history[-1])))


def story_pairs(text, history=()):
    """Bound both rankers to the same story, with the outcome in the current turn."""
    if not isinstance(text, str) or not text.strip() or serious_turn(text, history):
        return []
    spans = evidence_spans(text)[-12:]
    earlier = [h for h in (history or ()) if isinstance(h, str) and h.strip()]
    first_live = 0
    # A repeated concrete topic (including an inflected noun) can continue
    # the same story without a leading pronoun or an explicit "and then".
    topical = earlier and _topic_roots(text) & _topic_roots(earlier[-1])
    if earlier and (_CONTINUATION.match(text.lstrip()) or topical) and not _SENSITIVE.search(earlier[-1]):
        old = evidence_spans(earlier[-1])[-2:]
        spans = old + spans
        first_live = len(old)
    pairs = []
    for right in range(max(1, first_live), len(spans)):
        for left in range(max(0, right - 3), right):
            a, b = spans[left], spans[right]
            if left < first_live:
                # A returning setting can connect two turns without linking
                # all their events. Ground the selected pair itself, or use
                # the immediate handoff for an explicit continuation.
                handoff = left == first_live - 1 and right == first_live and _CONTINUATION.match(b)
                if not handoff and not _topic_roots(a).intersection(_topic_roots(b)):
                    continue
            wa, wb = len(a.split()), len(b.split())
            if not (2 <= wa <= 38 and 2 <= wb <= 38) or _normal(a) == _normal(b):
                continue
            pairs.append((a, b, left, right))
    return pairs


def linked_pairs(text):
    """Keep the middle event when it resolves who caused the last event."""
    spans = evidence_spans(text)[-9:]
    positions = []
    cursor = 0
    for span in spans:
        start = text.find(span, cursor)
        if start < 0:
            return []
        cursor = start + len(span)
        positions.append((start, cursor))
    pairs = []
    for i in range(2, len(spans)):
        first, middle, last = spans[i-2:i+1]
        # Require local continuity. A previous story cannot supply someone's
        # unknown action simply because another story is in the chat history.
        if (len((first + ' ' + middle + ' ' + last).split()) > 52
                or not (_CONTINUATION.match(middle) or _CONTINUATION.match(last)
                        or _topic_roots(first) & _topic_roots(middle) or _topic_roots(middle) & _topic_roots(last))):
            continue
        pairs.extend(((text[positions[i-2][0]:positions[i-1][1]], last, i-2, i),
                      (first, text[positions[i-1][0]:positions[i][1]], i-2, i)))
    return pairs


def select(text, history=(), *, pairs=None):
    """Pick an ordered pair grounded in the active story; abstain on weak evidence."""
    pairs = story_pairs(text, history) if pairs is None else pairs
    if not pairs:
        return None
    model = _load()
    if model is None:
        return None
    w, rank_weights, cutoff = model
    matrix = np.stack([_features(a, b) for a, b, _, _ in pairs])
    probabilities = _probs(matrix, w)
    # Apply the learned abstention decision to each pair; choose among
    # accepted pairs using their learnt evidence ranking.
    score = 1 - probabilities[:, 0]
    candidates = [i for i, likelihood in enumerate(score) if likelihood >= cutoff]
    if not candidates:
        return None
    relative = 1 / (1 + np.exp(-np.clip(matrix @ rank_weights, -45, 45)))
    def rank(i):
        a, b, left, right = pairs[i]
        return .45 * score[i] + .55 * relative[i] + .017 * right - .02 * (right - left - 1)
    winner = max(candidates, key=rank)
    a, b, _, _ = pairs[winner]
    kind = KINDS[1 + int(np.argmax(probabilities[winner, 1:]))]
    return Cue(a, b, kind, float(score[winner]))


def evaluate(split):
    rows = [r for r in _read() if r["split"] == split]
    correct = hits = positive = false_pos = neutral = 0
    for row in rows:
        cue = select(row["setup"] + ". " + row["payoff"] + ".")
        expected = row["kind"]
        correct += (cue.kind if cue else "none") == expected
        if expected == "none":
            neutral += 1
            false_pos += cue is not None
        else:
            positive += 1
            hits += cue is not None and cue.setup == row["setup"] and cue.payoff == row["payoff"]
    contexts = list(_contexts(rows))
    ranked = 0
    for row, spans in contexts:
        cue = select(". ".join(spans) + ".")
        ranked += cue is not None and (cue.setup, cue.payoff) == (row["setup"], row["payoff"])
    return {"stories": len(rows), "exact_kind": int(correct), "humorous": positive,
            "accepted_with_gold_spans": int(hits), "neutral": neutral, "false_jokes": int(false_pos),
            "context_stories": len(contexts), "context_gold_pairs": int(ranked)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", choices=("train", "dev", "test"))
    args = parser.parse_args()
    if args.train:
        train()
    if args.eval:
        print(evaluate(args.eval))
