"""Structured English and IELTS training curriculum, dictation grader, and writing evaluator."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
import sys

import ielts_practice
import ielts_support
from neural_tts import is_test_runner
import sam_qwen

_ROOT = Path(__file__).resolve().parent / "knowledge_base"

_TOPIC_TITLES = {
    "home_city": ("Город и дом", "B2–C1"),
    "travel_tourism": ("Путешествия", "B2–C1"),
    "work_study": ("Работа и учёба", "B2–C1"),
    "hobbies_leisure": ("Хобби и отдых", "B2–C1"),
    "technology_future": ("Технологии", "C1"),
    "environment_nature": ("Природа и экология", "C1"),
    "daily_phrasal": ("Повседневные фразовые глаголы", "A2–B2"),
    "opinions_linking": ("Связки речи для эссе и Speaking", "B2–C1"),
}

_EXTRA_VOCAB = {
    "daily_phrasal": {
        "collocations": [
            {"phrase": "figure out", "meaning": "разобраться, понять", "upgrade_from": "understand how to solve"},
            {"phrase": "catch up with", "meaning": "наверстать упущенное / пообщаться", "upgrade_from": "meet old friend or finish late work"},
            {"phrase": "put off", "meaning": "отложить на потом", "upgrade_from": "delay doing something"},
            {"phrase": "come across", "meaning": "случайно наткнуться", "upgrade_from": "find by chance"},
            {"phrase": "turn down", "meaning": "вежливо отказать", "upgrade_from": "say no to an offer"},
            {"phrase": "keep up with", "meaning": "не отставать, быть в курсе", "upgrade_from": "stay at the same level"},
        ],
        "grammar_structures": [
            "It took me a couple of days to figure out why the script was failing.",
            "Let's meet for coffee this weekend so we can catch up properly.",
        ],
    },
    "opinions_linking": {
        "collocations": [
            {"phrase": "from my perspective", "meaning": "с моей точки зрения", "upgrade_from": "I think"},
            {"phrase": "on the other hand", "meaning": "с другой стороны", "upgrade_from": "but"},
            {"phrase": "it is worth noting that", "meaning": "стоит отметить, что", "upgrade_from": "also remember"},
            {"phrase": "as a consequence", "meaning": "вследствие этого", "upgrade_from": "so"},
            {"phrase": "broadly speaking", "meaning": "в широком смысле / в целом", "upgrade_from": "generally"},
            {"phrase": "to a large extent", "meaning": "в значительной степени", "upgrade_from": "very much"},
        ],
        "grammar_structures": [
            "From my perspective, consistency matters far more than studying for hours once a week.",
            "Broadly speaking, remote work offers flexibility, though it demands strong self-discipline.",
        ],
    },
}

_GRAMMAR_TOPICS = (
    {
        "id": "tenses_past_perfect",
        "title": "Past Simple vs Present Perfect",
        "level": "A2–B2",
        "summary": "Если время в прошлом закрыто и указано (yesterday, in 2022, last week) — нужен Past Simple. Если важен результат к настоящему моменту или время ещё не закончилось (already, yet, ever, since) — Present Perfect.",
        "examples": [
            {"good": "I went to London last summer.", "bad": "I have gone to London last summer.", "note": "last summer — завершённое время, только Past Simple."},
            {"good": "Did you get my message?", "bad": "Did you got my message?", "note": "После did всегда используется начальная форма глагола (get)."},
            {"good": "I have lived here for three years.", "bad": "I am living here for three years.", "note": "Длительность до настоящего момента — Present Perfect."},
        ],
        "quiz": [
            {"prompt": "___ you ___ that new film yesterday?", "options": ["Did / see", "Have / seen", "Did / saw"], "answer": 0, "explain": "Слово yesterday указывает на точное время в прошлом — нужен Past Simple с начальной формой see."},
            {"prompt": "She ___ in Almaty since 2021.", "options": ["lives", "has lived", "lived"], "answer": 1, "explain": "Предлог since показывает действие, начавшееся в прошлом и продолжающееся сейчас → Present Perfect."},
            {"prompt": "I haven't finished my essay ___.", "options": ["already", "yesterday", "yet"], "answer": 2, "explain": "В отрицаниях и вопросах в конце фразы используется yet."},
        ],
    },
    {
        "id": "articles_prepositions",
        "title": "Артикли и частые предлоги",
        "level": "A2–B2",
        "summary": "Устойчивые связки в английском не переводятся дословно с русского: depend ON, listen TO, arrive IN/AT, discuss (без about!), agree (глагол без am).",
        "examples": [
            {"good": "It depends on the weather.", "bad": "It depends of the weather.", "note": "После depend всегда идёт предлог on."},
            {"good": "Let's discuss our plan.", "bad": "Let's discuss about our plan.", "note": "Discuss переводится «обсуждать что-то», без about."},
            {"good": "I completely agree with you.", "bad": "I am agree with you.", "note": "Agree — это уже глагол, связка am не нужна."},
        ],
        "quiz": [
            {"prompt": "The price will depend ___ the season.", "options": ["of", "on", "from"], "answer": 1, "explain": "Запоминаем связку: depend on."},
            {"prompt": "I usually listen ___ podcasts while walking.", "options": ["to", "—", "for"], "answer": 0, "explain": "После listen перед объектом всегда нужен предлог to."},
            {"prompt": "We need to ___ this issue tomorrow.", "options": ["discuss about", "discuss", "explain me"], "answer": 1, "explain": "Глагол discuss требует прямого дополнения без предлога about."},
        ],
    },
    {
        "id": "conditionals_band8",
        "title": "Условные предложения (1st / 2nd / 3rd + Инверсия)",
        "level": "B1–C1",
        "summary": "Реальное будущее: If + Present, will. Воображаемое настоящее (Band 7+): If + Past Simple, would. Упущенное прошлое / инверсия для Band 8–9: Had I known..., Were I to choose...",
        "examples": [
            {"good": "If I had more free time, I would learn Japanese.", "bad": "If I would have more free time, I learn Japanese.", "note": "Внутри if-части во 2-м типе ставится Past Simple, без would."},
            {"good": "Had I not taken that course, I wouldn't have changed jobs.", "bad": "If I didn't take that course, I wouldn't have changed.", "note": "3-й тип + инверсия без if — сильный маркер уровня C1 / IELTS Band 8."},
        ],
        "quiz": [
            {"prompt": "If she ___ earlier, she wouldn't have missed the flight.", "options": ["left", "had left", "would leave"], "answer": 1, "explain": "Речь о нереальном прошлом (3rd Conditional): в условии нужен Past Perfect (had left)."},
            {"prompt": "___ I to start over, I would focus on speaking daily.", "options": ["Were", "Was", "If were"], "answer": 0, "explain": "Формальная инверсия 2-го типа без if строится через Were I to..."},
            {"prompt": "If it rains tomorrow, we ___ at home.", "options": ["would stay", "will stay", "stayed"], "answer": 1, "explain": "Реальное условие в будущем (1st Conditional): Present Simple → will + глагол."},
        ],
    },
    {
        "id": "passive_complex",
        "title": "Пассивный залог и сложные конструкции (C1)",
        "level": "B1–C1",
        "summary": "В IELTS Speaking Part 3 и Writing Task 2 важно показывать объективный стиль (be + V3) и эмфатические обороты вроде Not only..., but also / What strikes me most is...",
        "examples": [
            {"good": "Not only is it affordable, but it also saves hours every week.", "bad": "Not only it is affordable, but also saves hours.", "note": "После Not only в начале предложения ставится инверсия: is it, а не it is."},
            {"good": "Public transport should be expanded in crowded areas.", "bad": "Public transport should expand in crowded areas.", "note": "Транспорт расширяют люди → нужен пассив should be expanded."},
        ],
        "quiz": [
            {"prompt": "Not only ___ clean, but it is also remarkably quiet.", "options": ["this park is", "is this park", "does this park"], "answer": 1, "explain": "Начало с Not only требует вопросительного порядка слов: is this park."},
            {"prompt": "More green spaces should ___ in modern cities.", "options": ["create", "be created", "created"], "answer": 1, "explain": "После модального should в пассиве ставится be + V3 (be created)."},
            {"prompt": "What I find most appealing ___ the calm atmosphere.", "options": ["is", "are", "being"], "answer": 0, "explain": "Подлежащее-придаточное What I find... всегда согласуется с глаголом в единственном числе (is)."},
        ],
    },
)

_LISTENING_ITEMS = (
    {"id": "l1", "level": "A2", "text": "Could you tell me how to get to the train station?", "ru": "Не подскажете, как добраться до вокзала?"},
    {"id": "l2", "level": "B1", "text": "I usually unwind after work by going for a quiet walk in the park.", "ru": "Я обычно расслабляюсь после работы на спокойной прогулке в парке."},
    {"id": "l3", "level": "B2", "text": "Despite the steep learning curve, the project proved remarkably rewarding.", "ru": "Несмотря на сложный старт, проект оказался на редкость полезным."},
    {"id": "l4", "level": "C1", "text": "Not only does remote work save commuting time, but it also improves focus.", "ru": "Удалённая работа не только экономит время на дорогу, но и улучшает концентрацию."},
    {"id": "l5", "level": "C1", "text": "From my perspective, governments should invest more in sustainable public transit.", "ru": "На мой взгляд, государствам стоит больше вкладываться в устойчивый общественный транспорт."},
)

_READING_PASSAGES = (
    {
        "id": "r_habits",
        "title": "Why Short Daily Practice Beats Weekend Marathons",
        "level": "B1–B2",
        "passage": (
            "Many language learners believe that studying for three hours every Sunday is enough to become fluent. "
            "However, cognitive research consistently shows that the brain consolidates new vocabulary much better during sleep "
            "after brief, focused sessions. Spending twenty minutes a day speaking aloud or recalling collocations creates "
            "stronger neural pathways than cramming grammar tables once a week. In fact, learners who practise daily report "
            "higher confidence during spontaneous conversations even when their total study hours are identical."
        ),
        "questions": [
            {
                "q": "Studying for three hours on Sunday builds stronger memory than twenty minutes a day.",
                "options": ["True", "False", "Not Given"],
                "answer": 1,
                "explain": "False: в тексте прямо сказано, что 20 минут в день формируют более прочные связи, чем зубрёжка раз в неделю.",
            },
            {
                "q": "Sleep plays a role in consolidating newly learned words.",
                "options": ["True", "False", "Not Given"],
                "answer": 0,
                "explain": "True: указано «consolidates new vocabulary much better during sleep».",
            },
            {
                "q": "Morning study sessions are twice as effective as evening study sessions.",
                "options": ["True", "False", "Not Given"],
                "answer": 2,
                "explain": "Not Given: в тексте вообще не сравнивается утреннее и вечернее время занятий.",
            },
        ],
    },
    {
        "id": "r_cities",
        "title": "Walkable Neighbourhoods and Urban Wellbeing",
        "level": "B2–C1",
        "passage": (
            "Modern urban planners increasingly argue that designing cities around pedestrians rather than private cars "
            "transforms public health. When shops, clinics, and parks sit within walking distance of residential buildings, "
            "residents naturally spend less time stuck in traffic and interact more frequently with neighbours. "
            "Although building wide pedestrian zones can initially worry local business owners who fear losing driving customers, "
            "studies across European cities reveal that retail foot traffic typically rises once streets become safer and quieter."
        ),
        "questions": [
            {
                "q": "Placing everyday amenities near homes encourages more neighbourly interaction.",
                "options": ["True", "False", "Not Given"],
                "answer": 0,
                "explain": "True: в тексте сказано «interact more frequently with neighbours».",
            },
            {
                "q": "Local shop owners universally welcome new pedestrian zones from day one.",
                "options": ["True", "False", "Not Given"],
                "answer": 1,
                "explain": "False: владельцы бизнеса поначалу переживают («initially worry local business owners»).",
            },
            {
                "q": "Pedestrian zones completely eliminate air pollution in every city.",
                "options": ["True", "False", "Not Given"],
                "answer": 2,
                "explain": "Not Given: про полное исчезновение загрязнения воздуха в тексте не говорится.",
            },
        ],
    },
)

_WRITING_PROMPTS = (
    {
        "id": "w_translate_1",
        "mode": "translation",
        "level": "B1",
        "title": "Перевод RU → EN: Привычки и работа",
        "prompt": "Переведи на естественный английский:\n«Мне потребовалось несколько недель, чтобы разобраться с этой задачей, но теперь я чувствую себя гораздо увереннее и экономлю пару часов каждый день».",
        "reference": "It took me a few weeks to figure out this task, but now I feel much more confident and save a couple of hours every day.",
    },
    {
        "id": "w_ielts_part2",
        "mode": "writing",
        "level": "B2–C1",
        "title": "IELTS Part 2 / Мини-монолог (PPF)",
        "prompt": "Напиши короткий ответ (4–6 предложений) по шаблону Past–Present–Future:\nDescribe a skill you learned outside school, how you learned it, and how you use it now.",
        "reference": "I'd like to talk about learning to code outside school. To provide some background, I started three years ago by building small scripts at night. Although the steep learning curve felt overwhelming at first, practising consistently helped me figure things out. Today I rely on those skills daily, and in the future I plan to automate even more of my workflow.",
    },
    {
        "id": "w_ielts_task2",
        "mode": "writing",
        "level": "B2–C1",
        "title": "IELTS Writing Task 2: Абзац аргументации",
        "prompt": "Напиши 1 сильный абзац (60–110 слов) в поддержку или против удалённой работы, используя минимум 2 связки речи или коллокации C1.",
        "reference": "From my perspective, remote work allows professionals to strike a healthier work-life balance while eliminating exhausting daily commutes. Not only do employees save valuable hours, but companies also gain access to talent beyond a single city. Broadly speaking, provided teams communicate clearly, flexible work strengthens both productivity and wellbeing.",
    },
)

_SPEAKING_CARDS = (
    {
        "id": "card_skill",
        "title": "Полезный навык (Skill)",
        "prompt": "Describe a practical skill you learned outside school.",
        "bullets": [
            "what the skill is and why you decided to learn it",
            "how difficult it was at the beginning (steep learning curve)",
            "how long it took to become confident",
            "how you apply this skill today and plan to improve it",
        ],
        "part3": "How has self-directed online learning changed what skills employers value most today?",
    },
    {
        "id": "card_place",
        "title": "Любимое место в городе (City & Nature)",
        "prompt": "Describe a peaceful or inspiring place you like to visit in your city.",
        "bullets": [
            "where this place is located and what it looks like",
            "what you usually do when you go there",
            "what atmosphere or amenities make it special",
            "why places like this matter for urban residents",
        ],
        "part3": "Should city governments prioritise pedestrian zones and green parks even if it restricts private cars?",
    },
    {
        "id": "card_tech",
        "title": "Технология, изменившая работу (Tech & AI)",
        "prompt": "Describe a piece of software or technology that saves you time.",
        "bullets": [
            "what it does and how you first discovered it",
            "how it changed your daily routine or workflow",
            "any drawbacks or double-edged effects it might have",
            "how you expect this technology to evolve over the next few years",
        ],
        "part3": "To what extent can artificial intelligence replace human creativity versus merely augmenting it?",
    },
)

_PART1_DEFAULTS = {
    "card_skill": [
        "What kinds of practical skills are most useful in your daily work?",
        "Did you enjoy learning hands-on skills when you were at school?",
    ],
    "card_place": [
        "Do you like living in a big busy city or a quieter town?",
        "How do you usually spend a free afternoon near your home?",
    ],
    "card_tech": [
        "Which apps or tools do you rely on most on a normal workday?",
        "Could you manage a full week without your smartphone?",
    ],
}

_SPEAKING_CRITERIA_META = (
    ("fluencyCoherence", "Fluency & Coherence"),
    ("lexicalResource", "Lexical Resource"),
    ("grammarAccuracy", "Grammar & Accuracy"),
    ("pronunciation", "Pronunciation"),
)


def _criteria_schema(meta):
    return {
        "type": "object",
        "properties": {
            key: {
                "type": "object",
                "properties": {"band": {"type": "number"}, "note": {"type": "string"}},
                "required": ["band", "note"],
            }
            for key, _ in meta
        },
    }


_CRITERIA_META = (
    ("taskResponse", "Task Response"),
    ("coherence", "Coherence & Cohesion"),
    ("lexicalResource", "Lexical Resource"),
    ("grammarAccuracy", "Grammar & Accuracy"),
)

_EVAL_FORMAT = {
    "type": "object",
    "properties": {
        "scoreLabel": {"type": "string"},
        "summary": {"type": "string"},
        "corrections": {"type": "array", "items": {"type": "string"}},
        "improvedVersion": {"type": "string"},
        "criteria": _criteria_schema(_CRITERIA_META),
    },
    "required": ["scoreLabel", "summary", "corrections", "improvedVersion"],
}

_SPEAKING_FORMAT = {
    "type": "object",
    "properties": {
        "scoreLabel": {"type": "string"},
        "summary": {"type": "string"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "corrections": {"type": "array", "items": {"type": "string"}},
        "improvedVersion": {"type": "string"},
        "criteria": _criteria_schema(_SPEAKING_CRITERIA_META),
    },
    "required": ["scoreLabel", "summary", "corrections", "improvedVersion"],
}


@lru_cache(maxsize=1)
def _load_bank():
    bank_path = _ROOT / "ielts_bank.json"
    if not bank_path.is_file():
        return {}
    try:
        data = json.loads(bank_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def _all_grammar_topics():
    return list(_GRAMMAR_TOPICS) + list(_load_bank().get("grammarTopics") or ())


def _all_listening_items():
    return list(_LISTENING_ITEMS) + list(_load_bank().get("listeningItems") or ())


def _all_reading_passages():
    return list(_READING_PASSAGES) + list(_load_bank().get("readingPassages") or ())


def _all_writing_prompts():
    return list(_WRITING_PROMPTS) + list(_load_bank().get("writingPrompts") or ())


def _all_speaking_cards():
    cards = []
    for raw in (*_SPEAKING_CARDS, *(_load_bank().get("speakingCards") or ())):
        card = dict(raw)
        if not card.get("part1"):
            card["part1"] = _PART1_DEFAULTS.get(card.get("id"), [
                "Could you introduce your topic briefly?",
                "How often does this come up in your daily routine?",
            ])
        cards.append(card)
    return cards


def _example_for_collocation(topic_id, phrase, upgrade_from):
    return {
        "home_city": f"Living in a {phrase} makes daily errands effortless.",
        "travel_tourism": f"Exploring places {phrase} turned out to be unforgettable.",
        "work_study": f"There was a {phrase}, yet the skills proved invaluable.",
        "hobbies_leisure": f"Evening walks are {phrase} after long study sessions.",
        "technology_future": f"Modern AI is a {phrase} depending on how people use it.",
        "environment_nature": f"Protecting local parks helps address a {phrase}.",
    }.get(topic_id, f"Try using «{phrase}» instead of «{upgrade_from}».")


@lru_cache(maxsize=1)
def load_curriculum():
    """Return all vocabulary, grammar, listening, reading, writing, and IELTS reference materials."""
    collocations_data = json.loads((_ROOT / "c1_c2_collocations.json").read_text(encoding="utf-8"))
    merged_vocab = {**collocations_data, **_EXTRA_VOCAB}
    vocab_cards = []
    topics = []
    for topic_id, payload in merged_vocab.items():
        ru_title, level = _TOPIC_TITLES.get(topic_id, (topic_id.replace("_", " ").title(), "B2"))
        topics.append({"id": topic_id, "title": ru_title, "level": level, "structures": payload.get("grammar_structures", [])})
        for idx, item in enumerate(payload.get("collocations", []), 1):
            phrase = item["phrase"]
            vocab_cards.append({
                "id": f"{topic_id}_{idx}",
                "topic": topic_id,
                "topicTitle": ru_title,
                "level": level,
                "phrase": phrase,
                "meaning": item["meaning"],
                "upgradeFrom": item["upgrade_from"],
                "example": _example_for_collocation(topic_id, phrase, item["upgrade_from"]),
            })
    rubrics = json.loads((_ROOT / "cambridge_rubrics.json").read_text(encoding="utf-8"))
    band9 = json.loads((_ROOT / "band9_model_answers.json").read_text(encoding="utf-8"))
    return {
        "vocabTopics": topics,
        "vocabCards": vocab_cards,
        "grammarTopics": _all_grammar_topics(),
        "listeningItems": _all_listening_items(),
        "readingPassages": _all_reading_passages(),
        "writingPrompts": _all_writing_prompts(),
        "speakingCards": _all_speaking_cards(),
        "rubrics": rubrics,
        "band9Template": band9.get("monologue_structure_model", {}),
    }


def _tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", (text or "").lower().replace("’", "'"))


def grade_dictation(item_id, typed):
    """Compare learner dictation against the target English sentence word by word."""
    items = {item["id"]: item for item in _all_listening_items()}
    item = items.get(item_id)
    if not item:
        raise ValueError("Неизвестное аудиозадание.")
    clean_typed = (typed or "").strip()
    if not clean_typed:
        raise ValueError("Сначала введи услышанный текст по-английски.")
    expected_words = _tokens(item["text"])
    typed_words = _tokens(clean_typed)
    matched = []
    missed = []
    remaining = list(typed_words)
    for word in expected_words:
        if word in remaining:
            matched.append(word)
            remaining.remove(word)
        else:
            missed.append(word)
    accuracy = round(100 * len(matched) / max(1, len(expected_words)))
    if len(typed_words) > len(expected_words):
        accuracy = max(0, accuracy - 5 * (len(typed_words) - len(expected_words)))
    return {
        "accuracy": accuracy,
        "exact": expected_words == typed_words,
        "expected": item["text"],
        "translation": item["ru"],
        "missed": missed,
        "extra": remaining,
    }


_CLAUSE_RE = re.compile(
    r"\b(because|since|although|though|however|while|whereas|if|unless|which|that|who|when|would|could|have been|has been)\b",
    re.I,
)
_LINKER_RE = re.compile(
    r"\b(however|although|moreover|furthermore|therefore|consequently|because|since|firstly|secondly|finally|meanwhile|"
    r"instead|overall|broadly speaking|in addition|on the other hand|not only|for example|for instance|such as|to begin with)\b",
    re.I,
)


def _round_band(value):
    return max(4.0, min(9.0, round(float(value) * 2.0) / 2.0))


def _estimate_criteria(answer_text, mode, words, grammar_fix, lexical_tip):
    word_count = len(words)
    linkers = len({m.lower() for m in _LINKER_RE.findall(answer_text)})
    clauses = len(_CLAUSE_RE.findall(answer_text))
    long_unique = len({w.lower() for w in words if len(w) >= 6})

    if mode == "translation":
        if word_count >= 12 and not grammar_fix:
            tr_band, tr_note = 7.0, "Смысл передан полно и близко к естественному английскому"
        elif word_count >= 8:
            tr_band, tr_note = 6.5, "Основная мысль передана; проверь нюансы формулировок"
        else:
            tr_band, tr_note = 5.5, "Короткий перевод — перепроверь, все ли детали исходника вошли"
    else:
        if word_count >= 55 and clauses >= 1:
            tr_band, tr_note = 7.5, "Развёрнутая позиция с аргументом и пояснением"
        elif word_count >= 30:
            tr_band, tr_note = 6.5, "Мысль раскрыта; для 7.5+ добавь конкретный пример (for example)"
        elif word_count >= 15:
            tr_band, tr_note = 6.0, "Базовый ответ по теме; раскрой причину и итог по схеме PPF"
        else:
            tr_band, tr_note = 5.0, "Слишком коротко — раскрой мысль минимум в 3–5 предложениях"

    if linkers >= 2 and word_count >= 25:
        cc_band, cc_note = 7.5, "Чёткие логические связки между идеями"
    elif linkers >= 1 and word_count >= 12:
        cc_band, cc_note = 6.5, "Есть базовая связность; добавь контраст (however / although)"
    else:
        cc_band, cc_note = 5.5, "Не хватает связок причины и контраста (because, however, for instance)"

    if not lexical_tip and word_count >= 25 and long_unique >= 5:
        lr_band, lr_note = 7.5, "Уверенный запас лексики без очевидных B1-штампов"
    elif lexical_tip:
        lr_band, lr_note = 6.0, lexical_tip
    elif word_count >= 15:
        lr_band, lr_note = 6.5, "Хорошая база; замени общие слова на точные коллокации C1"
    else:
        lr_band, lr_note = 5.5, "Добавь точные прилагательные и коллокации (уровень B2–C1)"

    if grammar_fix:
        gr_band, gr_note = 5.5, grammar_fix
    elif clauses >= 2 and word_count >= 20:
        gr_band, gr_note = 7.5, "Грамматика чистая, используются сложные придаточные"
    else:
        gr_band, gr_note = 6.5, "Грубых грамматических сбоев не найдено; добавь сложные обороты"

    criteria = {
        "taskResponse": {"label": "Task Response", "band": tr_band, "note": tr_note},
        "coherence": {"label": "Coherence & Cohesion", "band": cc_band, "note": cc_note},
        "lexicalResource": {"label": "Lexical Resource", "band": lr_band, "note": lr_note},
        "grammarAccuracy": {"label": "Grammar & Accuracy", "band": gr_band, "note": gr_note},
    }
    return criteria, _round_band(sum(c["band"] for c in criteria.values()) / 4.0)


def _normalize_criteria(raw_criteria, fallback_criteria, meta=_CRITERIA_META):
    normalized = {}
    src = raw_criteria if isinstance(raw_criteria, dict) else {}
    for key, label in meta:
        base = fallback_criteria[key]
        entry = src.get(key)
        band = base["band"]
        note = base["note"]
        if isinstance(entry, dict):
            raw_band = entry.get("band")
            if isinstance(raw_band, (int, float)) and not isinstance(raw_band, bool):
                band = _round_band(raw_band)
            raw_note = entry.get("note")
            if isinstance(raw_note, str) and raw_note.strip():
                note = raw_note.strip()[:180]
        normalized[key] = {"label": label, "band": band, "note": note}
    overall = _round_band(sum(c["band"] for c in normalized.values()) / 4.0)
    return normalized, overall


def _deterministic_evaluation(answer_text, mode):
    words = re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", answer_text)
    word_count = len(words)
    corrections = []
    if grammar_fix := ielts_support.grammar_note(answer_text, "ru"):
        corrections.append(grammar_fix)
    if lexical_tip := ielts_practice._lexical_upgrade(answer_text, "ru"):
        corrections.append(lexical_tip)
    if word_count < 8 and mode == "writing":
        corrections.append("Ответ слишком короткий для связного монолога/абзаца — раскрой мысль через причину (because) и конкретный пример (for example).")
    if not corrections:
        corrections.append("Грамматически текст выглядит ровно. Для ещё более высокого балла добавь C1-коллокацию или сложную связку (например, Not only... / Broadly speaking).")
    criteria, band_estimate = _estimate_criteria(answer_text, mode, words, grammar_fix, lexical_tip)
    if word_count >= 55 and not grammar_fix:
        level = "B2–C1 · Band ~7.0–7.5"
    elif word_count >= 25 and not grammar_fix:
        level = "B1–B2 · Band ~6.0–6.5"
    else:
        level = "A2–B1 · Базовая проверка"
    summary = ielts_practice.feedback_for_answer(answer_text, "ru")
    return {
        "scoreLabel": level,
        "bandEstimate": band_estimate,
        "criteria": criteria,
        "summary": summary,
        "corrections": corrections,
        "improvedVersion": "",
        "wordCount": word_count,
        "engine": "deterministic",
    }


def evaluate_writing(prompt_text, answer_text, *, mode="writing", post_fn=None):
    """Evaluate English writing or RU->EN translation using deterministic checks + local LLM."""
    clean_answer = (answer_text or "").strip()
    if not 1 <= len(clean_answer) <= 4000:
        raise ValueError("Введи текст на английском от 1 до 4000 символов.")
    clean_prompt = (prompt_text or "").strip()[:1000]
    fallback = _deterministic_evaluation(clean_answer, mode)

    caller = post_fn
    if caller is None and not is_test_runner():
        caller = sam_qwen._post
    if caller is None:
        return fallback

    sys_prompt = (
        "Ты строгий и доброжелательный преподаватель английского и эксперт IELTS (объясняй разбор на русском, примеры давай на английском).\n"
        "Оцени ответ ученика на задание по 4 критериям IELTS.\n"
        f"Уже найденные точные замечания (учти их обязательно): {fallback['corrections']}\n"
        "Верни JSON с полями:\n"
        "- scoreLabel: ориентир уровня CEFR / IELTS Band (например 'B2 · Band ~6.5');\n"
        "- summary: 1–2 чётких предложения на русском о сильных и слабых сторонах ответа;\n"
        "- corrections: массив до 4 конкретных правок формата 'было -> стало (почему)' или пустой список, если ошибок нет;\n"
        "- improvedVersion: переписанный естественный вариант ответа уровня B2–C1 на английском;\n"
        "- criteria: объект с ключами taskResponse, coherence, lexicalResource, grammarAccuracy; в каждом {\"band\": число 4.5..9.0 с шагом 0.5, \"note\": короткий комментарий по-русски}."
    )
    user_msg = f"Режим: {mode}\nЗадание: {clean_prompt}\n\nОтвет ученика:\n{clean_answer}"
    body = caller(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        timeout=24, response_format=_EVAL_FORMAT, temperature=0.2, num_ctx=3072, num_predict=560,
    )
    if not body or not isinstance(body.get("message"), dict):
        return fallback
    raw = (body["message"].get("content") or "").strip()
    try:
        parsed = json.loads(raw)
    except ValueError:
        return fallback
    if not isinstance(parsed, dict) or not isinstance(parsed.get("summary"), str):
        return fallback
    criteria, band_estimate = _normalize_criteria(parsed.get("criteria"), fallback["criteria"])
    return {
        "scoreLabel": str(parsed.get("scoreLabel") or fallback["scoreLabel"])[:60],
        "bandEstimate": band_estimate,
        "criteria": criteria,
        "summary": parsed["summary"].strip() or fallback["summary"],
        "corrections": [str(item).strip() for item in (parsed.get("corrections") or []) if str(item).strip()][:5] or fallback["corrections"],
        "improvedVersion": str(parsed.get("improvedVersion") or "").strip(),
        "wordCount": fallback["wordCount"],
        "engine": sam_qwen.MODEL,
    }


def evaluate_speaking_session(turns, *, target_band="7.5", post_fn=None, deterministic_only=False):
    """Evaluate an IELTS Speaking session (1-3 parts) across all 4 official Speaking criteria."""
    if not isinstance(turns, list) or not turns:
        raise ValueError("Добавь хотя бы один ответ на английском для оценки Speaking.")
    clean_turns = []
    voice_scores = []
    wpms = []
    pause_counts = []
    weak_words = []
    voice_tips = []
    for raw in turns[:12]:
        if not isinstance(raw, dict):
            continue
        ans = " ".join(str(raw.get("answer") or "").split())[:2000]
        if not re.search(r"[A-Za-z]", ans):
            continue
        q = " ".join(str(raw.get("question") or "").split())[:400]
        part = str(raw.get("part") or "part1")[:24]
        rep = raw.get("pronunciationReport") if isinstance(raw.get("pronunciationReport"), dict) else None
        if rep:
            sc = rep.get("overallScore")
            if isinstance(sc, (int, float)) and not isinstance(sc, bool):
                voice_scores.append(float(sc))
            wpm = rep.get("wpm")
            if isinstance(wpm, (int, float)) and not isinstance(wpm, bool) and wpm > 0:
                wpms.append(float(wpm))
            pc = rep.get("pauseCount")
            if isinstance(pc, (int, float)) and not isinstance(pc, bool):
                pause_counts.append(int(pc))
            for ww in rep.get("weakWords") or ():
                if isinstance(ww, dict) and ww.get("word") and len(weak_words) < 4:
                    weak_words.append(str(ww["word"]))
            if isinstance(rep.get("tip"), str) and rep["tip"].strip():
                voice_tips.append(rep["tip"].strip())
        clean_turns.append({"part": part, "question": q, "answer": ans})
    if not clean_turns:
        raise ValueError("Нужен минимум один осмысленный ответ на английском.")

    combined = " ".join(t["answer"] for t in clean_turns)
    words = re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", combined)
    word_count = len(words)
    avg_words = word_count / len(clean_turns)
    linkers = len({m.lower() for m in _LINKER_RE.findall(combined)})
    clauses = len(_CLAUSE_RE.findall(combined))
    long_unique = len({w.lower() for w in words if len(w) >= 6})

    corrections = []
    lexical_tips = []
    for t in clean_turns:
        if fix := ielts_support.grammar_note(t["answer"], "ru"):
            if fix not in corrections:
                corrections.append(fix)
        if lex := ielts_practice._lexical_upgrade(t["answer"], "ru"):
            if lex not in lexical_tips:
                lexical_tips.append(lex)

    avg_wpm = sum(wpms) / len(wpms) if wpms else 0.0
    total_pauses = sum(pause_counts)
    if avg_words >= 32 and linkers >= 2 and (not wpms or (avg_wpm >= 105 and total_pauses <= len(clean_turns) * 2)):
        fc_band = 7.5
        fc_note = "Развёрнутые связные ответы с хорошим темпом и логическими переходами"
    elif avg_words >= 18 and (linkers >= 1 or len(clean_turns) >= 2):
        fc_band = 6.5
        fc_note = "Мысль держится; для 7.5+ расширяй ответы примером (for instance) и связкой итога"
    elif avg_words >= 10:
        fc_band = 6.0
        fc_note = "Ответы коротковаты для экзаменационного потока — добавь причину и детали PPF"
    else:
        fc_band = 5.0
        fc_note = "Слишком краткие реплики — старайся говорить 3–6 предложений на каждый вопрос"
    if wpms:
        fc_note += f" (темп ~{round(avg_wpm)} слов/мин)"

    if not lexical_tips and long_unique >= 7 and word_count >= 35:
        lr_band, lr_note = 7.5, "Разнообразная естественная лексика без частых повторов"
    elif lexical_tips:
        lr_band, lr_note = 6.0, lexical_tips[0]
        corrections.append(lexical_tips[0])
    elif long_unique >= 4:
        lr_band, lr_note = 6.5, "Хороший рабочий словарь; добавь 1–2 идиоматичные коллокации уровня C1"
    else:
        lr_band, lr_note = 5.5, "Пока преобладает базовая лексика — заменяй общие слова на точные связки"

    if len(corrections) >= 2:
        gr_band, gr_note = 5.5, corrections[0]
    elif corrections:
        gr_band, gr_note = 6.0, corrections[0]
    elif clauses >= 2 and word_count >= 25:
        gr_band, gr_note = 7.5, "Чистая грамматика со сложными придаточными предложениями"
    else:
        gr_band, gr_note = 6.5, "Грамматика аккуратная; добавь условные или инверсию (Had I..., Not only...)"

    has_voice_metrics = bool(voice_scores)
    if has_voice_metrics:
        mean_acoustic = sum(voice_scores) / len(voice_scores)
        pr_band = _round_band(4.5 + 4.5 * (mean_acoustic / 100.0))
        weak_part = f" Проверь слова: {', '.join(weak_words)}." if weak_words else ""
        base_tip = voice_tips[0] if voice_tips else "Хорошая чёткость звучания."
        pr_note = f"Акустическая чёткость {round(mean_acoustic)}/100.{weak_part} {base_tip}".strip()[:180]
    else:
        pr_band = 6.5 if word_count >= 25 else 6.0
        pr_note = "Ориентир по тексту; запиши ответ с микрофона для точной акустической оценки звуков"

    criteria = {
        "fluencyCoherence": {"label": "Fluency & Coherence", "band": fc_band, "note": fc_note},
        "lexicalResource": {"label": "Lexical Resource", "band": lr_band, "note": lr_note},
        "grammarAccuracy": {"label": "Grammar & Accuracy", "band": gr_band, "note": gr_note},
        "pronunciation": {"label": "Pronunciation", "band": pr_band, "note": pr_note},
    }
    overall_band = _round_band(sum(c["band"] for c in criteria.values()) / 4.0)
    if not corrections:
        corrections.append("Грубых ошибок в ответах не найдено — усили интонацию и добавь 1–2 C1-связки (Broadly speaking / What strikes me is...).")
    summary = (
        f"Проверено реплик: {len(clean_turns)} ({word_count} слов), ориентир IELTS Speaking — Band {overall_band:.1f}."
    )
    fallback = {
        "scoreLabel": f"IELTS Speaking · Band ~{overall_band:.1f}",
        "bandEstimate": overall_band,
        "overallBand": overall_band,
        "hasVoiceMetrics": has_voice_metrics,
        "criteria": criteria,
        "strengths": [item["note"] for item in criteria.values() if item["band"] >= 6.5][:2],
        "summary": summary,
        "corrections": corrections[:4],
        "improvedVersion": "",
        "turnCount": len(clean_turns),
        "wordCount": word_count,
        "engine": "deterministic",
    }

    caller = None if deterministic_only else post_fn
    if caller is None and not deterministic_only and not is_test_runner():
        caller = sam_qwen._post
    if caller is None:
        return fallback

    transcript = "\n".join(
        f"[{t['part']}] Examiner: {t['question'] or 'Open response'}\nCandidate: {t['answer']}"
        for t in clean_turns
    )
    sys_prompt = (
        "Ты сертифицированный экзаменатор IELTS Speaking (объясняй разбор на русском, примеры давай на английском).\n"
        f"Целевой уровень ученика: Band {target_band}. Точные замечания из анализа (учти обязательно): {fallback['corrections']}\n"
        "Оцени устную сессию по 4 критериям IELTS Speaking и верни JSON:\n"
        "- scoreLabel: строка вида 'IELTS Speaking · Band ~7.0';\n"
        "- summary: 2 чётких предложения по-русски с главным выводом;\n"
        "- strengths: до 3 сильных сторон ответа на русском;\n"
        "- corrections: до 4 конкретных правок 'было -> стало (почему)';\n"
        "- improvedVersion: переписанный ответ уровня Band 8–9 по главному вопросу сессии;\n"
        "- criteria: объект с fluencyCoherence, lexicalResource, grammarAccuracy, pronunciation (в каждом band 4.5..9.0 и note по-русски)."
    )
    body = caller(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": transcript}],
        timeout=26, response_format=_SPEAKING_FORMAT, temperature=0.2, num_ctx=3584, num_predict=600,
    )
    if not body or not isinstance(body.get("message"), dict):
        return fallback
    try:
        parsed = json.loads((body["message"].get("content") or "").strip())
    except ValueError:
        return fallback
    if not isinstance(parsed, dict) or not isinstance(parsed.get("summary"), str):
        return fallback
    merged_criteria, merged_band = _normalize_criteria(parsed.get("criteria"), criteria, meta=_SPEAKING_CRITERIA_META)
    if has_voice_metrics:
        # Preserve measured acoustic pronunciation band and diagnostic note when real microphone data was supplied.
        merged_criteria["pronunciation"] = dict(criteria["pronunciation"])
        merged_band = _round_band(sum(c["band"] for c in merged_criteria.values()) / 4.0)
    return {
        "scoreLabel": str(parsed.get("scoreLabel") or f"IELTS Speaking · Band ~{merged_band:.1f}")[:60],
        "bandEstimate": merged_band,
        "overallBand": merged_band,
        "hasVoiceMetrics": has_voice_metrics,
        "criteria": merged_criteria,
        "strengths": [str(x).strip() for x in (parsed.get("strengths") or []) if str(x).strip()][:3] or fallback["strengths"],
        "summary": parsed["summary"].strip() or fallback["summary"],
        "corrections": [str(x).strip() for x in (parsed.get("corrections") or []) if str(x).strip()][:5] or fallback["corrections"],
        "improvedVersion": str(parsed.get("improvedVersion") or "").strip(),
        "turnCount": len(clean_turns),
        "wordCount": word_count,
        "engine": sam_qwen.MODEL,
    }


def _clip_label(text, limit=82):
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rsplit(" ", 1)[0].rstrip(",.;:-") + "…"


def _topic_for_mistake(mistake):
    text = " ".join(str(mistake.get(k) or "") for k in ("rule", "wrong", "right")).lower()
    topics = _all_grammar_topics()
    if any(k in text for k in ("if ", "conditional", "услов", "had i", "were i")):
        target = "conditionals_band8"
    elif any(k in text for k in ("passive", "пассив", "not only", "инверс", "inversion")):
        target = "passive_complex"
    elif any(k in text for k in ("should have", "must have", "tend to", "likely to", "hedging", "модаль")):
        target = "modals_hedging"
    elif any(k in text for k in ("which", "who", "thereby", "relative", "придаточ")):
        target = "relative_clauses_linking"
    elif any(k in text for k in ("didn't", "did not", "past", "perfect", "tense", "времен", "v1", "v2", "went", "глагол")):
        target = "tenses_past_perfect"
    else:
        target = "articles_prepositions"
    return next((t for t in topics if t["id"] == target), topics[0])


def daily_study_plan(profile=None):
    """Build a 3-step adaptive daily IELTS plan from the learner's profile and active weak spots."""
    prof = profile if isinstance(profile, dict) else {}
    cefr = str(prof.get("cefrLevel") or "B1").upper()
    target_band = str(prof.get("targetBand") or "7.5")
    try:
        target_num = float(target_band)
    except (ValueError, TypeError):
        target_num = 7.5
    stats = prof.get("stats") if isinstance(prof.get("stats"), dict) else {}
    turns = int(stats.get("turns") or 0)
    mastered_count = int(stats.get("masteredCount") or 0)
    raw_mistakes = prof.get("topMistakes") if isinstance(prof.get("topMistakes"), list) else []
    active_mistakes = [
        m for m in raw_mistakes
        if isinstance(m, dict) and int(m.get("masteredStreak") or 0) < 3
    ]

    tasks = []
    if active_mistakes:
        top = active_mistakes[0]
        topic = _topic_for_mistake(top)
        wrong = str(top.get("wrong") or "").strip()
        right = str(top.get("right") or "").strip()
        rule = str(top.get("rule") or "").strip()
        hits = int(top.get("hits") or 1)
        snippet = f"«{wrong}» → «{right}»" if wrong and right else (rule or wrong or topic["title"])
        tasks.append({
            "id": "plan_weak_spot",
            "title": _clip_label(f"Закрой слабое место: {rule or topic['title']}"),
            "detail": f"Частый промах ({hits}×): {snippet}. Пройди разбор и тест «{topic['title']}».",
            "tab": "grammar",
            "topicId": topic["id"],
            "priority": "high",
        })
        focus_summary = f"Упор на тему «{topic['title']}» и практику к Band {target_band}."
    else:
        topics = _all_grammar_topics()
        starter_topic = topics[1] if target_num >= 7.5 and len(topics) > 1 else topics[0]
        tasks.append({
            "id": "plan_grammar_core",
            "title": f"Грамматический фокус ({cefr} → Band {target_band})",
            "detail": f"Пройди тему «{starter_topic['title']}» и реши 3 мини-теста без подсказок.",
            "tab": "grammar",
            "topicId": starter_topic["id"],
            "priority": "medium",
        })
        focus_summary = f"Сбалансированная сессия ({cefr} → Band {target_band}): устная практика, письмо и C1-лексика."

    if turns < 3:
        tasks.append({
            "id": "plan_speaking",
            "title": "Живой Speaking: старт с Сэмом (10 мин)",
            "detail": f"Ответь на 3 вопроса IELTS Part 1 на английском, раскрывая каждую мысль через because и пример.",
            "tab": "speaking",
            "priority": "high",
        })
    else:
        tasks.append({
            "id": "plan_speaking",
            "title": f"IELTS Part 2–3 к цели Band {target_band}",
            "detail": "Собери монолог по схеме PPF (Past → Present → Future) и удерживай темп на 2 уточнениях Сэма.",
            "tab": "speaking",
            "priority": "high" if not active_mistakes else "medium",
        })

    prompts = _all_writing_prompts()
    prompt_item = prompts[2] if (target_num >= 7.5 or cefr in ("B2", "C1", "C2")) and len(prompts) > 2 else prompts[0]
    tasks.append({
        "id": "plan_writing_rubric",
        "title": _clip_label(f"Проверка по 4 критериям: {prompt_item['title']}"),
        "detail": "Напиши ответ на английском и проверь Task Response, Coherence, Lexical Resource и Grammar.",
        "tab": "writing",
        "promptId": prompt_item["id"],
        "priority": "medium",
    })

    weak_sounds = [
        s for s in (prof.get("weakSounds") or [])
        if isinstance(s, dict) and int(s.get("masteredStreak") or 0) < 2 and s.get("word")
    ]
    if weak_sounds:
        top_s = weak_sounds[0]
        guide = f" ({top_s['ipa']} · [{top_s['ruGuide']}])" if top_s.get("ipa") else ""
        tasks.append({
            "id": "plan_pronunciation",
            "title": _clip_label(f"Произношение: слово «{top_s['word']}»"),
            "detail": f"Проблемное слово из речи{guide}. Отработай на 0.72x и повтори с Сэмом до 82+.",
            "tab": "speaking",
            "priority": "high",
        })

    return {
        "cefrLevel": cefr,
        "targetBand": target_band,
        "focusSummary": focus_summary,
        "weakSpotsCount": len(active_mistakes),
        "weakSoundsCount": len(weak_sounds),
        "masteredCount": mastered_count,
        "tasks": tasks,
    }
