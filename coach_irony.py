"""Local classifier for indirect irony aimed at the tutor."""
import json
from pathlib import Path
import re

import dialog


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "coach_irony.npz"
DATA = ROOT / "data" / "coach_irony.json"
STAGE = re.compile(r"\b(?:афиш\w*|гастрол\w*|билет\w*|аншлаг\w*|разогрев\w*|"
                    r"автограф\w*|жюри|оваци\w*|бис|аплодисмент\w*|публика|концерт\w*|"
                    r"encores?|tickets?|tour(?:ing)?|posters?|autographs?|applause|ovation|debut|headlin\w*)\b")
PRIZE = re.compile(r"\b(?:кубок|кубк\w*|орден\w*|преми\w*|номинаци\w*|медал\w*|гран-при|"
                    r"пьедестал\w*|оскар\w*|prizes?|medals?|troph(?:y|ies)|awards?|oscar\w*|podium)\b")
_ABOUT_SAM = re.compile(r"\b(?:ты|теб[ея]|тво\w*|тобой|с[эе]м|шутишь|звучишь|говоришь|"
                        r"sam|you(?:'re)?|your|yours)\b")
_NONCOMIC = re.compile(r"\b(?:переведи|научи|помо[гж]\w*|объясни|посоветуй|"
                       r"translate|recommend|help|thank\w*|спасибо|нравится|молодец)\b")
_ROLES = {
    "show": STAGE, "award": PRIZE,
    "joke": re.compile(r"(?:шут\w*|сме[шх]\w*|юмор\w*|панч\w*|прикол\w*|"
                       r"jok\w*|punchline\w*|funn\w*|laugh\w*|humou?r|comedy|wit)"),
    "voice": re.compile(r"(?:голос\w*|интонаци\w*|произно\w*|дикци\w*|диктор\w*|"
                        r"voic\w*|speak\w*|sound\w*|tone|accent|delivery)"),
    "waiting": re.compile(r"(?:жд\w*|дожида\w*|дожд\w*|медл\w*|быстр\w*|скорост\w*|"
                          r"пауз\w*|темп\w*|slow\w*|wait\w*|speed\w*|fast\w*|pace|pause\w*)"),
    "lesson": re.compile(r"(?:урок\w*|ответ\w*|вопрос\w*|учител\w*|объясн\w*|"
                         r"lesson\w*|answer\w*|question\w*|teach\w*|explanation\w*)"),
    "boredom": re.compile(r"(?:зев\w*|сонн\w*|спя\w*|дрем\w*|скуч\w*|усн\w*|засн\w*|"
                          r"sleep\w*|yawn\w*|boring|bored|snooz\w*|nap\w*)"),
    "machine": re.compile(r"(?:робот\w*|автомат\w*|завод\w*|батаре\w*|инструкц\w*|гаранти\w*|"
                           r"robot\w*|machin\w*|batter\w*|remote|manual|warranty|factory)"),
    "market": re.compile(r"(?:куп\w*|прод\w*|цен\w*|опла\w*|вернут\w*|"
                          r"buy|bought|sell\w*|sold|refund\w*|charg\w*|pay\w*|price)"),
}


def _role(word):
    return next((name for name, pattern in _ROLES.items() if pattern.fullmatch(word)), "")


def features(text):
    tokens = [w.casefold().replace("ё", "е") for w in dialog._words(text)]
    roles = [_role(w) for w in tokens]
    canonical = ["@" + role if role else word for word, role in zip(tokens, roles)]
    result = {"w:" + w[:5] for w in canonical}
    result.update("pair:" + a[:5] + "_" + b[:5] for a, b in zip(canonical, canonical[1:]))
    # Retain combinations such as a punchline and a warranty in either order.
    # Literal remarks about the same subjects also appear among the contrasts.
    present = sorted(set(roles) - {""})
    for index, first in enumerate(present):
        result.update("roles:" + first + "+" + second for second in present[index + 1:])
    return result


def recognizes(text):
    text = text.casefold().replace("ё", "е")
    if (not MODEL.is_file() or len(text.split()) > 32 or _NONCOMIC.search(text)
            or not _ABOUT_SAM.search(text) or not any(_role(w) for w in dialog._words(text))):
        return False
    return dialog._intent(text, MODEL, features) == "tease"


if __name__ == "__main__":
    dialog._fit_intents(json.loads(DATA.read_text(encoding="utf-8")), MODEL, features)
