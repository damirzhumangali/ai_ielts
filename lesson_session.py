"""Guest English lessons. Each accepted answer is one reversible progress event."""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing

import coach_language
import english_trainer
import sam_qwen

DB = Path(__file__).parent / "data" / "sam_guest_lessons.db"
LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")
START = {"A1": "Where do you live?", "A2": "What did you do yesterday?",
         "B1": "Tell me about a plan that changed unexpectedly.",
         "B2": "How would you improve public transport in your city?",
         "C1": "Should remote work be a right? Defend your position.",
         "C2": "When can a well-intentioned policy have the opposite effect? Give a nuanced example."}

_SCENARIO_TOPICS = {
    "daily_coffee": {
        "kind": "roleplay",
        "title": {"ru": "Кофейня в Лондоне", "kk": "Лондондағы кофехана", "en": "London Café Order"},
        "badge": {"ru": "Ситуация", "kk": "Жағдаят", "en": "Roleplay"},
        "topic": "Ordering at a London coffee shop",
        "brief": {
            "ru": "Мы в кофейне в Лондоне — я бариста. Твоя задача: заказать большой латте на овсяном молоке и попросить сделать его не слишком горячим.",
            "kk": "Біз Лондондағы кофеханадамыз — мен баристамын. Мақсатың: сұлы сүтімен үлкен латте тапсырыс беріп, тым ыстық қылмауын сұрау.",
            "en": "We're in a London café and I'm your barista. Your goal: order a large oat-milk latte and ask for it not too hot.",
        },
        "task_easy": "Hi! Welcome in. What can I get for you to drink today?",
        "task": "Hey there! What can I get started for you today?",
        "scenario": "Roleplay at a specialty coffee shop in London. Stay in character as a friendly barista, react naturally, then ask one realistic follow-up (milk choice, pastry, card/cash, to stay or takeaway).",
    },
    "personal_weekend": {
        "kind": "conversation",
        "title": {"ru": "Выходные и кино", "kk": "Демалыс пен кино", "en": "Weekend & Movies"},
        "badge": {"ru": "Личное", "kk": "Еркін", "en": "Real Talk"},
        "topic": "Weekend plans & favourite films",
        "brief": {
            "ru": "Живой разговор без зубрёжки: расскажи в 2–3 фразах о планах на выходные или о фильме, который недавно зацепил.",
            "kk": "Жаттандысыз еркін әңгіме: демалыс жоспарың не жақында көрген қызық фильмің туралы 2–3 сөйлеммен айтып бер.",
            "en": "Natural conversation: share your weekend plans or a film that recently caught your attention in 2–3 sentences.",
        },
        "task_easy": "What do you want to do this weekend?",
        "task": "What's one thing you're looking forward to this weekend, or a film you'd recommend lately?",
        "scenario": "Casual real-life dialogue about weekend plans, movies, or personal routines. Ask curious natural follow-ups.",
    },
}
VOCAB = re.compile(r"[A-Za-z]+(?:[ ’'-][A-Za-z]+){0,4}$")
_LESSON_FORMAT = {
    "type": "object",
    "properties": {
        "reaction": {"type": "string"},
        "task": {"type": "string"},
        "topic": {"type": "string"},
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"wrong": {"type": "string"}, "right": {"type": "string"}, "rule": {"type": "string"}},
                "required": ["wrong", "right", "rule"],
            },
        },
        "words": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"term": {"type": "string"}, "meaning": {"type": "string"}},
                "required": ["term", "meaning"],
            },
        },
        "casual": {"type": "string"},
        "advanced": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["reaction", "task", "topic", "corrections", "words", "casual", "advanced", "note"],
}


def _id(body, name):
    value = body.get(name)
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9-]{32,64}", value):
        raise ValueError("Неверный идентификатор урока.")
    return value


def _progress(db, guest):
    rows = db.execute("SELECT session, result FROM turns WHERE guest=? AND disputed=0 ORDER BY rowid", (guest,))
    sessions, words, errors = set(), {}, {}
    turns = 0
    for session, data in rows:
        item = json.loads(data)
        sessions.add(session)
        turns += 1
        for word in item["words"]:
            words[word["term"].casefold()] = word
        for fix in item["corrections"]:
            key = (fix["wrong"].casefold(), fix["right"].casefold())
            errors[key] = {**fix, "count": errors.get(key, {}).get("count", 0) + 1}
    return {"lessons": len(sessions), "answers": turns, "words": list(words.values()),
            "mistakes": sorted(errors.values(), key=lambda x: -x["count"])}


def _sanitize_pronunciation(raw):
    if not isinstance(raw, dict):
        return None
    score = raw.get("overallScore")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 100:
        return None
    wpm_raw = raw.get("wpm")
    pauses_raw = raw.get("pauseCount")
    weak = []
    for item in (raw.get("weakWords") or ())[:5]:
        if not isinstance(item, dict) or not isinstance(item.get("word"), str) or not item["word"].strip():
            continue
        entry = {"word": item["word"].strip()[:40]}
        if isinstance(item.get("score"), (int, float)) and not isinstance(item["score"], bool):
            entry["score"] = int(max(0, min(100, round(item["score"]))))
        for key, limit in (("tip", 180), ("phonemeHint", 80), ("ruGuide", 100), ("ipa", 40)):
            if isinstance(item.get(key), str) and item[key].strip():
                entry[key] = item[key].strip()[:limit]
        weak.append(entry)
    return {
        "overallScore": int(round(score)),
        "wpm": int(max(0, min(260, round(wpm_raw)))) if isinstance(wpm_raw, (int, float)) and not isinstance(wpm_raw, bool) else 0,
        "pauseCount": int(max(0, min(50, round(pauses_raw)))) if isinstance(pauses_raw, (int, float)) and not isinstance(pauses_raw, bool) else 0,
        "weakWords": weak[:3],
        "tip": str(raw.get("tip") or "").strip()[:200],
    }


def _pronunciation_note(pron, support_lang="ru"):
    if not isinstance(pron, dict):
        return "", ""
    score = pron.get("overallScore")
    weak = pron.get("weakWords") or []
    wpm = pron.get("wpm") or 0
    if support_lang == "en":
        if weak:
            line = f'Pronunciation ({score}/100): practise saying “{weak[0]["word"]}” clearly.'
        elif 0 < wpm < 75:
            line = f"Try connecting your words a little more. Your pace was {wpm} words per minute."
        else:
            line = ""
        return line, line
    if support_lang == "kk":
        if weak:
            top = weak[0]
            extra = f" (және «{weak[1]['word']}»)" if len(weak) > 1 and weak[1].get("word") else ""
            display = f'Айтылымы ({score}/100): «{top["word"]}»{extra} сөзін анық айтып жаттықтыр.'
            spoken = f'Айтылуы бойынша: «{top["word"]}» сөзіне назар аудар.'
            return display, spoken
        if 0 < wpm < 75:
            msg = f"Айтылымы ({score}/100): дыбыстар анық, бірақ қарқыны сәл баяу ({wpm} сөз/мин)."
            return msg, msg
        if isinstance(score, int) and score < 75 and pron.get("tip"):
            msg = f"Айтылымы ({score}/100): {pron['tip']}"
            return msg, msg
        return "", ""
    if weak:
        top = weak[0]
        extra = f" (и «{weak[1]['word']}»)" if len(weak) > 1 and weak[1].get("word") else ""
        guide = top.get("ruGuide") or top.get("tip") or ""
        tip = top.get("tip") or guide
        display = f'Произношение ({score}/100): обрати внимание на слово «{top["word"]}»{extra}' + (f" — {guide}" if guide else ".")
        spoken = f'По произношению: потренируй слово «{top["word"]}»' + (f" — {tip}" if tip else ".")
        return display, spoken
    if 0 < wpm < 75:
        msg = f"Произношение ({score}/100): звуки чистые, но темп неспешный ({wpm} слов/мин) — старайся говорить чуть слитнее."
        return msg, msg
    if isinstance(score, int) and score < 75 and pron.get("tip"):
        msg = f"Произношение ({score}/100): {pron['tip']}"
        return msg, msg
    return "", ""


def _memory_cue(progress, pronunciation=None):
    parts = []
    if isinstance(progress, dict):
        mistakes = sorted(
            (m for m in (progress.get("mistakes") or ()) if isinstance(m, dict) and m.get("wrong") and m.get("right")),
            key=lambda m: (-int(m.get("count") or 1), str(m.get("wrong"))),
        )[:3]
        if mistakes:
            items = "; ".join(f"{m['wrong']} -> {m['right']}" for m in mistakes)
            parts.append(
                "Student's recurring past mistakes (steer your follow-up question to let them practice these, "
                f"and praise briefly if they used one cleanly): {items}."
            )
        words = [w.get("term") for w in (progress.get("words") or ()) if isinstance(w, dict) and w.get("term")][:5]
        if words:
            parts.append(
                "Recently studied vocabulary (encourage natural reuse and pick NEW words rather than repeating these): "
                f"{', '.join(words)}."
            )
    if isinstance(pronunciation, dict) and pronunciation.get("weakWords"):
        weak_terms = [w["word"] for w in pronunciation["weakWords"] if w.get("word")][:3]
        if weak_terms:
            parts.append(f"Words to reinforce in speech clarity: {', '.join(weak_terms)}.")
    return (" " + " ".join(parts)) if parts else ""


def _teach(text, history, level, progress=None, pronunciation=None, support_lang="ru", scenario_ctx=""):
    explain_lang = support_lang
    known = [] if explain_lang == "en" else sam_qwen.find_english_corrections(text, explain_lang=explain_lang)
    if explain_lang == "kk":
        lang_desc = "a Kazakh speaker at CEFR " + level
        explain_spec = (
            "Explain grammar rules and notes strictly in clean natural Kazakh (zero Russian words), using accurate Kazakh grammar terms. "
            + sam_qwen._KAZAKH_GRAMMAR_GLOSSARY + " "
        )
        lang_labels = "meaning/rule/note in Kazakh"
    elif explain_lang == "en":
        lang_desc = "an English learner at CEFR " + level
        explain_spec = "Explain in clear English appropriate to this CEFR level. "
        lang_labels = "meaning/rule/note in English"
    else:
        lang_desc = "a Russian speaker at CEFR " + level
        explain_spec = "Explain grammar briefly in Russian. "
        lang_labels = "meaning/rule/note in Russian"
    scenario_line = f" Active lesson topic & scenario guide: {scenario_ctx}" if scenario_ctx else ""
    system = ("You are Sam, an English tutor for " + lang_desc +
              ". Respond to the meaning in English, then give ONE natural, complete English follow-up question about the student's answer. No blanks, worksheets or placeholders. "
              + explain_spec + "Keep reaction, task and topic strictly in English (only rule, meaning and note are in the student's language). Correct actual errors only, never mark an acceptable variant wrong. "
              "Return JSON with fields reaction (brief reply strictly in English), task (the next English follow-up question strictly in English), topic (in English), "
              "corrections (array of {wrong,right,rule}; wrong must be an exact quote from THIS student answer, "
              f"rule concise), words (0 to 2 useful English terms used in this lesson, {{term,meaning}}; {lang_labels}), "
              "casual (how a native speaker says THIS student answer naturally in everyday speech, fixing all errors), "
              "advanced (how a C1/IELTS Band 8+ speaker phrases THIS answer naturally), "
              f"note (1 short sentence explaining what was improved or upgraded; {lang_labels}). "
              "Keep each field concise and use single quotes or «» inside strings instead of double quotes. "
              "Do not repeat the correction or vocabulary list inside reaction or task." + scenario_line + _memory_cue(progress, pronunciation=pronunciation))
    messages = [{"role": "system", "content": system}]
    for item in history[-10:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant") or not isinstance(item.get("text"), str):
            raise ValueError("Некорректная история.")
        messages.append({"role": item["role"], "content": item["text"][:800]})
    messages.append({"role": "user", "content": text})
    response = sam_qwen._post(messages, 80, response_format=_LESSON_FORMAT, num_ctx=4096, num_predict=850, temperature=.2)
    raw = response.get("message", {}).get("content") if isinstance(response, dict) and isinstance(response.get("message"), dict) else None
    item = sam_qwen._parse_json_lenient(raw) if isinstance(raw, str) else None
    if item is None and isinstance(raw, str) and raw.strip():
        retry = sam_qwen._post(messages, 80, response_format="json", num_ctx=4096, num_predict=850, temperature=.1)
        retry_raw = retry.get("message", {}).get("content") if isinstance(retry, dict) and isinstance(retry.get("message"), dict) else None
        if isinstance(retry_raw, str):
            item = sam_qwen._parse_json_lenient(retry_raw)
    try:
        if not isinstance(item, dict):
            raise ValueError()
        task, reaction = item["task"].strip(), item["reaction"].strip()
        if not task or not reaction:
            raise ValueError()
    except (TypeError, AttributeError, KeyError, ValueError) as exc:
        raise RuntimeError("Не удалось подготовить задание. Попробуй ещё раз.") from exc
    if "__" in task:
        task = "What else can you tell me about that?"
    fixes, words = [], []
    for fix in [*known, *(item.get("corrections") or [])]:
        if not isinstance(fix, dict) or not all(isinstance(fix.get(k), str) and fix[k].strip() for k in ("wrong", "right", "rule")):
            continue
        wrong = fix["wrong"].strip()
        if (re.search(r"(?<!\w)" + re.escape(wrong) + r"(?!\w)", text, re.I) and wrong.casefold() != fix["right"].strip().casefold()
                and not any(wrong.casefold() in f["wrong"].casefold() or f["wrong"].casefold() in wrong.casefold() for f in fixes)):
            fixes.append({k: fix[k].strip()[:240] for k in ("wrong", "right", "rule")})
    for word in (item.get("words") or []):
        if (isinstance(word, dict) and isinstance(word.get("term"), str) and VOCAB.fullmatch(word["term"])
                and isinstance(word.get("meaning"), str) and word["meaning"].strip()):
            words.append({"term": word["term"], "meaning": word["meaning"].strip()[:160]})
    native_up = sam_qwen.build_lesson_upgrade(
        text,
        fixes[:3],
        casual=item.get("casual"),
        advanced=item.get("advanced"),
        note=item.get("note"),
        allow_llm=False,
    )
    out = {"reaction": reaction, "task": task, "topic": str(item.get("topic") or "")[:90],
           "words": words[:2], "corrections": fixes[:3]}
    if native_up:
        out["nativeUpgrade"] = native_up
    return out


def _mini_session_summary(db, guest, latest_original, latest_lesson, answers_count, support_lang="ru"):
    prev_rows = list(db.execute(
        "SELECT original, result FROM turns WHERE guest=? AND disputed=0 ORDER BY rowid DESC LIMIT 4",
        (guest,),
    ))
    window = [(orig, json.loads(data)) for orig, data in reversed(prev_rows)]
    window.append((latest_original, latest_lesson))
    eval_turns = []
    window_fixes = 0
    window_words = []
    seen_words = set()
    for orig, item in window:
        window_fixes += len(item.get("corrections") or ())
        for w in item.get("words") or ():
            term = str(w.get("term") or "").strip() if isinstance(w, dict) else ""
            if term and term.casefold() not in seen_words:
                seen_words.add(term.casefold())
                window_words.append(term)
        if re.search(r"[A-Za-z]", orig):
            turn_entry = {"part": "lesson", "question": str(item.get("task") or ""), "answer": orig}
            if isinstance(item.get("pronunciation"), dict):
                turn_entry["pronunciationReport"] = item["pronunciation"]
            eval_turns.append(turn_entry)
    if not eval_turns:
        return None
    scored = english_trainer.evaluate_speaking_session(eval_turns, deterministic_only=True)
    raw_criteria = scored["criteria"]
    fc = dict(raw_criteria["fluencyCoherence"])
    lr = dict(raw_criteria["lexicalResource"])
    gr = dict(raw_criteria["grammarAccuracy"])
    pr = dict(raw_criteria["pronunciation"])
    overall = scored["overallBand"]
    if support_lang == "kk":
        fc["label"] = "Ағын"
        lr["label"] = "Сөздік қоры"
        if window_words:
            lr["note"] = f"{lr['note'].rstrip('.')} Жаңа сөздер: {', '.join(window_words[:4])}."[:190]
        gr["label"] = "Грамматика"
        gr["note"] = (
            "Соңғы 5 жауап грамматика жағынан таза."
            if window_fixes == 0
            else f"Түзетілген грамматикалық жайттар: {window_fixes}."
        )
        pr["label"] = "Айтылым"
        summary = (
            f"Мини-сессия қорытындысы ({answers_count} жауап) · бағдар Band ~{overall:.1f}:\n"
            f"• Ағын ({fc['band']:.1f})\n• Сөздік қоры ({lr['band']:.1f})\n"
            f"• Грамматика ({gr['band']:.1f}): {gr['note']}\n• Айтылым ({pr['band']:.1f})"
        )
        voice_summary = f"Бес жауаптың қысқаша қорытындысы: қазіргі деңгейің шамамен Band {overall:.1f}."
    elif support_lang == "en":
        for criterion, label in ((fc, "Fluency"), (lr, "Vocabulary"), (gr, "Grammar"), (pr, "Pronunciation")):
            criterion.update(label=label, note="")
        gr["note"] = f"Grammar corrections in the last five answers: {window_fixes}."
        lr["note"] = ", ".join(window_words[:4])
        voice_summary = f"Your estimated band for the last five answers is {overall:.1f}."
        summary = voice_summary + "\n" + "\n".join(f"• {c['label']}: {c['band']:.1f}" for c in (fc, lr, gr, pr))
    else:
        fc["label"] = "Беглость"
        lr["label"] = "Лексика"
        if window_words:
            lr["note"] = f"{lr['note'].rstrip('.')} Новые слова: {', '.join(window_words[:4])}."[:190]
        gr["label"] = "Грамматика"
        if window_fixes == 0:
            gr["note"] = f"{gr['note'].rstrip('.')} За серию ответов ошибок не зафиксировано."[:190]
        else:
            gr["note"] = f"{gr['note'].rstrip('.')} Разобрано правок: {window_fixes}."[:190]
        pr["label"] = "Произношение"
        summary = (
            f"Итоги мини-сессии ({answers_count} ответов) · ориентир Band ~{overall:.1f}:\n"
            f"• Беглость ({fc['band']:.1f}): {fc['note']}\n"
            f"• Лексика ({lr['band']:.1f}): {lr['note']}\n"
            f"• Грамматика ({gr['band']:.1f}): {gr['note']}\n"
            f"• Произношение ({pr['band']:.1f}): {pr['note']}"
        )
        voice_summary = f"Короткий итог за {len(window)} ответов: твой текущий ориентир примерно Band {overall:.1f}. Подробная сводка по четырём критериям на экране."
    criteria = {
        "fluencyCoherence": fc,
        "lexicalResource": lr,
        "grammarAccuracy": gr,
        "pronunciation": pr,
    }
    return {
        "answersCount": answers_count,
        "overallBand": overall,
        "summary": summary,
        "voiceSummary": voice_summary,
        "criteria": criteria,
    }


def _pick_ielts_card(card_index=0):
    cards = english_trainer.load_curriculum().get("speakingCards") or ()
    if not cards:
        return None
    idx = card_index if isinstance(card_index, int) and card_index >= 0 else 0
    return cards[idx % len(cards)]


def _suggested_topics(level, support_lang, progress, card_index=None):
    """Build 4 quick topic cards for the lesson opener (roleplay, personal, weak-spot review, IELTS.gg track)."""
    lang = support_lang if support_lang in ("ru", "kk", "en") else "ru"
    easy = level in ("A1", "A2")
    cards = []
    for key in ("daily_coffee", "personal_weekend"):
        spec = _SCENARIO_TOPICS[key]
        cards.append({
            "id": key,
            "kind": spec["kind"],
            "title": spec["title"][lang],
            "badge": spec["badge"][lang],
            "brief": spec["brief"][lang],
            "task": spec["task_easy"] if easy else spec["task"],
            "topic": spec["topic"],
            "scenarioPrompt": spec["scenario"],
        })
    weak_words = [w["term"] for w in (progress.get("words") or ())[:3] if isinstance(w, dict) and w.get("term")]
    top_fix = next((m for m in (progress.get("mistakes") or ()) if isinstance(m, dict) and m.get("wrong")), None)
    if weak_words or top_fix:
        weak_label = ", ".join(weak_words) if weak_words else top_fix.get("right", "")
        cards.append({
            "id": "weak_review",
            "kind": "review",
            "title": {"ru": "Повторение слабых мест", "kk": "Әлсіз тұстарды бекіту", "en": "Weak-Spot Practice"}[lang],
            "badge": {"ru": "Твой фокус", "kk": "Сенің фокусың", "en": "Personal Focus"}[lang],
            "brief": {
                "ru": f"Закрепим проблемные места и слова из прошлых уроков ({weak_label}). Попробуй использовать их в ответе:",
                "kk": f"Алдыңғы сабақтардағы сөздер мен қателерді ({weak_label}) жаңа жауапта қолданып көр:",
                "en": f"Let's reinforce your recent vocabulary and grammar focus ({weak_label}). Try using it in your reply:",
            }[lang],
            "task": f"Tell me about a real day this week — try to naturally use: {weak_words[0] if weak_words else 'the past tense'}.",
            "topic": "Targeted vocabulary & accuracy practice",
            "scenarioPrompt": f"Encourage the student to practice these target items naturally: {weak_label}.",
        })
    else:
        cards.append({
            "id": "work_study",
            "kind": "conversation",
            "title": {"ru": "Учёба, работа и цели", "kk": "Жұмыс, оқу және мақсат", "en": "Work & Daily Goals"}[lang],
            "badge": {"ru": "Повседневное", "kk": "Күнделікті", "en": "Everyday"}[lang],
            "brief": {
                "ru": "Короткая разминка про твои дела и планы — учимся отвечать связно и естественно:",
                "kk": "Күнделікті істерің мен мақсаттарың туралы қысқа жаттығу:",
                "en": "Quick warm-up about your projects and routines — practice answering smoothly:",
            }[lang],
            "task": "What has been taking up most of your time at work or in your studies lately?",
            "topic": "Work, studies & personal goals",
            "scenarioPrompt": "Keep a lively, practical dialogue about work, tech, or study habits and ask concrete follow-up questions.",
        })
    ielts_idx = progress.get("lessons", 0) if card_index is None else card_index
    card = _pick_ielts_card(ielts_idx)
    if card:
        part1_q = (card.get("part1") or [card["prompt"]])[0]
        cards.append({
            "id": "ielts_mock",
            "kind": "ielts",
            "title": card["title"],
            "badge": "IELTS Part 1–3",
            "brief": {
                "ru": f"Мини-симулятор IELTS Speaking по теме «{card['title']}»: сначала разминка Part 1, потом карточка Part 2 и дискуссия Part 3.",
                "kk": f"«{card['title']}» тақырыбындағы шағын IELTS симуляторы: алдымен Part 1 сұрағы, кейін Part 2 және Part 3.",
                "en": f"IELTS Speaking mini-track on «{card['title']}»: start with a quick Part 1 warm-up before the Part 2 Cue Card & Part 3.",
            }[lang],
            "task": part1_q,
            "topic": f"IELTS · {card['title']}",
            "scenarioPrompt": f"Act as an IELTS Speaking examiner on '{card['title']}'. Start with Part 1, then invite a 1-2 minute Part 2 response on: {card['prompt']} and finish with Part 3: {card['part3']}",
            "ieltsCard": card,
        })
    return cards


def handle(action, body, db_path=None):
    from server import start_coach

    if not isinstance(body, dict):
        raise ValueError("Неверное тело запроса.")
    guest = hashlib.sha256(_id(body, "guestId").encode()).hexdigest()
    level = body.get("level", "A2")
    if level not in LEVELS:
        raise ValueError("Неизвестный уровень.")
    raw_lang = body.get("supportLanguage") or body.get("lang")
    support_lang = raw_lang if raw_lang in ("kk", "ru", "en") else "ru"
    with closing(sqlite3.connect(db_path or DB, timeout=8)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS turns (guest TEXT, id TEXT, session TEXT NOT NULL,
                   original TEXT NOT NULL, spoken INTEGER NOT NULL, result TEXT NOT NULL,
                   disputed INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (guest,id))""")
        if action == "progress":
            return _progress(db, guest)
        prior_progress = _progress(db, guest)
        raw_card_idx = body.get("cardIndex")
        card_idx = raw_card_idx if isinstance(raw_card_idx, int) and not isinstance(raw_card_idx, bool) else None
        suggested = _suggested_topics(level, support_lang, prior_progress, card_index=card_idx)
        task = START[level]
        lesson = {"task": task, "topic": "English conversation", "words": [], "corrections": [],
                  "suggestedTopics": suggested}
        intro_prefix = "Ағылшын тілінде қысқа жауаптан бастайық. " if support_lang == "kk" else "Начнём с короткого ответа на английском. "
        if support_lang == "en":
            intro_prefix = "Start with a short answer. "
        text = intro_prefix + task
        if action == "open":
            topic_id = str(body.get("topicId") or "").strip()
            custom_topic = " ".join(str(body.get("customTopic") or "").split())[:120]
            if custom_topic:
                custom_task = f"Let's dive right in: what's your experience with {custom_topic}, or why did you pick this topic today?"
                custom_brief = (
                    f"Тамаша! «{custom_topic}» тақырыбын талқылаймыз. 2–3 сөйлеммен ағылшынша бастап көр:"
                    if support_lang == "kk" else
                    f"Great choice! Let's practice «{custom_topic}» in English — jump right in:"
                    if support_lang == "en" else
                    f"Отличный выбор! Потренируем тему «{custom_topic}» на живом английском. Стартуем:"
                )
                lesson.update(
                    task=custom_task,
                    topic=custom_topic[:90],
                    topicId="custom",
                    scenarioPrompt=f"Custom topic chosen by student: {custom_topic}. Keep a lively, practical dialogue around this topic.",
                )
                text = f"{custom_brief} {custom_task}"
            elif topic_id:
                chosen = next((item for item in suggested if item["id"] == topic_id), None)
                if chosen:
                    lesson.update(
                        task=chosen["task"],
                        topic=chosen["topic"][:90],
                        topicId=chosen["id"],
                        scenarioPrompt=chosen["scenarioPrompt"],
                        **({"ieltsCard": chosen["ieltsCard"]} if chosen.get("ieltsCard") else {}),
                    )
                    text = f"{chosen['brief']} {chosen['task']}"
        if action in ("turn", "dispute"):
            turn = _id(body, "turnId")
            if action == "dispute":
                with db:
                    row = db.execute("UPDATE turns SET disputed=1 WHERE guest=? AND id=? AND spoken=1", (guest, turn))
                    if not row.rowcount:
                        raise ValueError("Голосовая реплика не найдена.")
                return _progress(db, guest)
            session = _id(body, "sessionId")
            original = body.get("text")
            history = body.get("history", [])
            if not isinstance(original, str) or not 0 < len(original.strip()) <= 4000 or not isinstance(history, list):
                raise ValueError("Проверь ответ.")
            support_lang = coach_language.support_language(original, support_lang)
            def existing():
                return db.execute("SELECT original,session,result,disputed FROM turns WHERE guest=? AND id=?", (guest, turn)).fetchone()
            pron = _sanitize_pronunciation(body.get("pronunciationReport"))
            topic_ctx_parts = [
                " ".join(str(body.get(k) or "").split())[:220]
                for k in ("topic", "scenarioPrompt")
                if isinstance(body.get(k), str) and body.get(k).strip()
            ]
            scenario_ctx = " · ".join(topic_ctx_parts)[:320]
            row = existing()
            if not row:
                prior = prior_progress
                teach_kw = {"support_lang": support_lang} if support_lang != "ru" else {}
                if scenario_ctx:
                    teach_kw["scenario_ctx"] = scenario_ctx
                lesson = _teach(original, history, level, progress=prior, pronunciation=pron, **teach_kw)
                lesson = dict(lesson, supportLanguage=support_lang)
                if scenario_ctx and not lesson.get("scenarioPrompt"):
                    lesson["scenarioPrompt"] = scenario_ctx
                if pron and "pronunciation" not in lesson:
                    lesson["pronunciation"] = pron
                if not lesson.get("nativeUpgrade"):
                    fallback_up = sam_qwen.build_lesson_upgrade(
                        original,
                        lesson.get("corrections") or (),
                        allow_llm=False,
                    )
                    if fallback_up:
                        lesson["nativeUpgrade"] = fallback_up
                next_count = prior["answers"] + 1
                if next_count > 0 and next_count % 5 == 0:
                    summary_block = _mini_session_summary(db, guest, original, lesson, next_count, support_lang=support_lang)
                    if summary_block:
                        lesson["sessionSummary"] = summary_block
                with db:
                    db.execute("INSERT OR IGNORE INTO turns(guest,id,session,original,spoken,result) VALUES(?,?,?,?,?,?)",
                               (guest, turn, session, original, int(body.get("microphone") is True), json.dumps(lesson, ensure_ascii=False)))
                row = existing()
            if row[0] != original or row[1] != session or row[3]:
                raise ValueError("Эта реплика уже изменена.")
            lesson = json.loads(row[2])
            support_lang = lesson.get("supportLanguage", support_lang)
            native_up = lesson.get("nativeUpgrade")
            pron_display, pron_spoken = _pronunciation_note(lesson.get("pronunciation"), support_lang=support_lang)
            summary_block = lesson.get("sessionSummary")
            fix_lines = [f'«{f["wrong"]}» → «{f["right"]}». {f["rule"]}' for f in lesson["corrections"]]
            lines = [lesson["reaction"], *fix_lines]
            spoken_lines = [lesson["reaction"], *fix_lines]
            if pron_display:
                lines.append(pron_display)
                spoken_lines.append(pron_spoken)
            if (not fix_lines and isinstance(native_up, dict) and native_up.get("casual")
                    and native_up["casual"].rstrip(".!?").casefold() != original.strip().rstrip(".!?").casefold()):
                nat_label = {"kk": "Табиғи айтылуы", "en": "Natural phrasing", "ru": "Как сказать естественнее"}[support_lang]
                lines.append(f'{nat_label}: «{native_up["casual"]}» · C1: «{native_up.get("advanced", "")}»'.rstrip(" · C1: «»"))
            if isinstance(summary_block, dict) and summary_block.get("summary"):
                lines.append(summary_block["summary"])
                spoken_lines.append(summary_block.get("voiceSummary") or summary_block["summary"])
            lines.append(lesson["task"])
            spoken_lines.append(lesson["task"])
            text = "\n\n".join(lines)
            voice_text = "\n\n".join(spoken_lines).replace("→", " — ")
        elif action != "open":
            raise ValueError("Неизвестное действие урока.")
        style = "edgy" if body.get("coachStyle") == "edgy" else "standard"
        reply = start_coach(support_lang, "assistant", coach_style=style)
        extra_reply = {}
        if action == "turn":
            if lesson.get("nativeUpgrade"):
                extra_reply["nativeUpgrade"] = lesson["nativeUpgrade"]
            if lesson.get("pronunciation"):
                extra_reply["pronunciationReport"] = lesson["pronunciation"]
            if isinstance(lesson.get("sessionSummary"), dict):
                extra_reply["sessionSummary"] = lesson["sessionSummary"]
                extra_reply["criteria"] = lesson["sessionSummary"]["criteria"]
        reply.update(text=text, voiceText=(voice_text if action == "turn" else text.replace("→", " — ")),
                     language=support_lang, voicePhrases=[], lesson=lesson, progress=_progress(db, guest),
                     dialogueEngine=sam_qwen.MODEL, **extra_reply)
        return reply
