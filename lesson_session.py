"""Guest English lessons. Each accepted answer is one reversible progress event."""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing

import sam_qwen

DB = Path(__file__).parent / "data" / "sam_guest_lessons.db"
LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")
START = {"A1": "Where do you live?", "A2": "What did you do yesterday?",
         "B1": "Tell me about a plan that changed unexpectedly.",
         "B2": "How would you improve public transport in your city?",
         "C1": "Should remote work be a right? Defend your position.",
         "C2": "When can a well-intentioned policy have the opposite effect? Give a nuanced example."}
VOCAB = re.compile(r"[A-Za-z]+(?:[ ’'-][A-Za-z]+){0,4}$")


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


def _teach(text, history, level):
    known = sam_qwen.find_english_corrections(text)
    system = ("You are Sam, an English tutor for a Russian speaker at CEFR " + level +
              ". Respond to the meaning in English, then give ONE natural, complete English follow-up question about the student's answer. No blanks, worksheets or placeholders. "
              "Explain grammar briefly in Russian. Correct actual errors only, never mark an acceptable variant wrong. "
              "Return JSON with fields reaction (brief reply), task (the next question), topic (in English), "
              "corrections (array of {wrong,right,rule}; wrong must be an exact quote from THIS student answer, "
              "rule in Russian), words (0 to 2 useful English terms used in this lesson with Russian meanings, {term,meaning}). "
              "Do not repeat the correction or vocabulary list inside reaction or task.")
    messages = [{"role": "system", "content": system}]
    for item in history[-10:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant") or not isinstance(item.get("text"), str):
            raise ValueError("Некорректная история.")
        messages.append({"role": item["role"], "content": item["text"][:800]})
    messages.append({"role": "user", "content": text})
    response = sam_qwen._post(messages, 80, response_format="json", num_ctx=4096, num_predict=450, temperature=.2)
    try:
        item = json.loads(response["message"]["content"])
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
    return {"reaction": reaction, "task": task, "topic": str(item.get("topic") or "")[:90],
            "words": words[:2], "corrections": fixes[:3]}


def handle(action, body, db_path=None):
    from server import start_coach

    if not isinstance(body, dict):
        raise ValueError("Неверное тело запроса.")
    guest = hashlib.sha256(_id(body, "guestId").encode()).hexdigest()
    level = body.get("level", "A2")
    if level not in LEVELS:
        raise ValueError("Неизвестный уровень.")
    with closing(sqlite3.connect(db_path or DB, timeout=8)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS turns (guest TEXT, id TEXT, session TEXT NOT NULL,
                   original TEXT NOT NULL, spoken INTEGER NOT NULL, result TEXT NOT NULL,
                   disputed INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (guest,id))""")
        if action == "progress":
            return _progress(db, guest)
        task = START[level]
        lesson = {"task": task, "topic": "English conversation", "words": [], "corrections": []}
        text = "Начнём с короткого ответа на английском. " + task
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
            def existing():
                return db.execute("SELECT original,session,result,disputed FROM turns WHERE guest=? AND id=?", (guest, turn)).fetchone()
            row = existing()
            if not row:
                lesson = _teach(original, history, level)
                with db:
                    db.execute("INSERT OR IGNORE INTO turns(guest,id,session,original,spoken,result) VALUES(?,?,?,?,?,?)",
                               (guest, turn, session, original, int(body.get("microphone") is True), json.dumps(lesson, ensure_ascii=False)))
                row = existing()
            if row[0] != original or row[1] != session or row[3]:
                raise ValueError("Эта реплика уже изменена.")
            lesson = json.loads(row[2])
            lines = [lesson["reaction"], *(f'«{f["wrong"]}» → «{f["right"]}». {f["rule"]}' for f in lesson["corrections"]), lesson["task"]]
            text = "\n\n".join(lines)
        elif action != "open":
            raise ValueError("Неизвестное действие урока.")
        style = "edgy" if body.get("coachStyle") == "edgy" else "standard"
        reply = start_coach("ru", "assistant", coach_style=style)
        reply.update(text=text, voiceText=text.replace("→", " — "), language="en", voicePhrases=[], lesson=lesson, progress=_progress(db, guest),
                     dialogueEngine=sam_qwen.MODEL)
        return reply
