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

_EVAL_FORMAT = {
    "type": "object",
    "properties": {
        "scoreLabel": {"type": "string"},
        "summary": {"type": "string"},
        "corrections": {"type": "array", "items": {"type": "string"}},
        "improvedVersion": {"type": "string"},
    },
    "required": ["scoreLabel", "summary", "corrections", "improvedVersion"],
}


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
        "grammarTopics": list(_GRAMMAR_TOPICS),
        "listeningItems": list(_LISTENING_ITEMS),
        "readingPassages": list(_READING_PASSAGES),
        "writingPrompts": list(_WRITING_PROMPTS),
        "speakingCards": list(_SPEAKING_CARDS),
        "rubrics": rubrics,
        "band9Template": band9.get("monologue_structure_model", {}),
    }


def _tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", (text or "").lower().replace("’", "'"))


def grade_dictation(item_id, typed):
    """Compare learner dictation against the target English sentence word by word."""
    items = {item["id"]: item for item in _LISTENING_ITEMS}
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
    if word_count >= 55 and not grammar_fix:
        level = "B2–C1 · Band ~7.0–7.5"
    elif word_count >= 25 and not grammar_fix:
        level = "B1–B2 · Band ~6.0–6.5"
    else:
        level = "A2–B1 · Базовая проверка"
    summary = ielts_practice.feedback_for_answer(answer_text, "ru")
    return {
        "scoreLabel": level,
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
        "Оцени ответ ученика на задание.\n"
        f"Уже найденные точные замечания (учти их обязательно): {fallback['corrections']}\n"
        "Верни JSON с полями:\n"
        "- scoreLabel: ориентир уровня CEFR / IELTS Band (например 'B2 · Band ~6.5');\n"
        "- summary: 1–2 чётких предложения на русском о сильных и слабых сторонах ответа;\n"
        "- corrections: массив до 4 конкретных правок формата 'было -> стало (почему)' или пустой список, если ошибок нет;\n"
        "- improvedVersion: переписанный естественный вариант ответа уровня B2–C1 на английском."
    )
    user_msg = f"Режим: {mode}\nЗадание: {clean_prompt}\n\nОтвет ученика:\n{clean_answer}"
    body = caller(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        timeout=24, response_format=_EVAL_FORMAT, temperature=0.2, num_ctx=3072, num_predict=460,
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
    return {
        "scoreLabel": str(parsed.get("scoreLabel") or fallback["scoreLabel"])[:60],
        "summary": parsed["summary"].strip() or fallback["summary"],
        "corrections": [str(item).strip() for item in (parsed.get("corrections") or []) if str(item).strip()][:5] or fallback["corrections"],
        "improvedVersion": str(parsed.get("improvedVersion") or "").strip(),
        "wordCount": fallback["wordCount"],
        "engine": sam_qwen.MODEL,
    }
