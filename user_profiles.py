"""Persistent learner profiles, error bank, and long-term memory backed by SQLite (ready for Google OAuth)."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import urllib.parse


ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "data" / "sam_users.db"
DEFAULT_USER_ID = "local_default"

_DB_LOCK = threading.Lock()
_SECRET = os.environ.get("SAM_SESSION_SECRET", "").strip() or hashlib.sha256(
    (str(ROOT) + ":sam-local-session-key").encode("utf-8")
).hexdigest()

_VALID_CEFR = ("A1", "A2", "B1", "B2", "C1", "C2")
_VALID_BANDS = ("5.0", "5.5", "6.0", "6.5", "7.0", "7.5", "8.0", "8.5", "9.0")

_FACT_PATTERNS = (
    # English personal facts
    (re.compile(r"\bmy\s+name\s+is\s+([A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё-]{1,24})\b", re.I),
     lambda m: f"Name: {m[1].capitalize()}"),
    (re.compile(r"\bi(?:'m|\s+am)\s+an?\s+((?:[a-z][a-z-]{1,20}\s+){0,2}(?:developer|engineer|designer|manager|student|teacher|doctor|analyst|founder|entrepreneur|architect|programmer))\b", re.I),
     lambda m: f"Role: {m[1].strip()}"),
    (re.compile(r"\bi\s+work\s+as\s+(?:an?\s+)?((?:[a-z][a-z-]{1,20}\s+){0,2}(?:developer|engineer|designer|manager|student|teacher|doctor|analyst|founder|entrepreneur|architect|programmer))\b", re.I),
     lambda m: f"Role: {m[1].strip()}"),
    (re.compile(r"\bi\s+work\s+(?:at|for|in)\s+([A-Za-z0-9][A-Za-z0-9\s.&-]{1,28}?)(?=(?:[.,!?](?!\d))|$|\s+(?:and|as|since|for|because))", re.I),
     lambda m: f"Workplace: {m[1].strip()}"),
    (re.compile(r"\bi\s+live\s+in\s+([A-Za-z][A-Za-z\s-]{1,26}?)(?=(?:[.,!?](?!\d))|$|\s+(?:and|now|since))", re.I),
     lambda m: f"City: {m[1].strip()}"),
    (re.compile(r"\bi(?:'m|\s+am)?\s+prepar(?:ing|e)\s+for\s+([A-Za-z0-9.\s+-]{2,28}?)(?=(?:[.,!?](?!\d))|$)", re.I),
     lambda m: f"Goal: preparing for {m[1].strip()}"),
    # Russian personal facts
    (re.compile(r"\bменя\s+зовут\s+([А-ЯЁA-Z][а-яёa-z-]{1,24})\b", re.I),
     lambda m: f"Name: {m[1].capitalize()}"),
    (re.compile(r"\bя\s+работаю\s+([а-яёa-z][а-яёa-z\s-]{2,32}?)(?=(?:[.,!?](?!\d))|$|\s+(?:и|в|уже|потому))", re.I),
     lambda m: f"Role: {m[1].strip()}"),
    (re.compile(r"\bя\s+живу\s+в\s+([А-ЯЁA-Z][а-яёa-z\s-]{2,26})(?=(?:[.,!?](?!\d))|$|\s+(?:и|уже))", re.I),
     lambda m: f"City: {m[1].strip()}"),
    (re.compile(r"\bготовлюсь\s+к\s+([а-яёa-z0-9.\s+-]{2,34}?)(?=(?:[.,!?](?!\d))|$)", re.I),
     lambda m: f"Goal: {m[1].strip()}"),
)


def resolve_db_path(db_path=None):
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("SAM_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


@contextmanager
def _connect(db_path=None):
    target = resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK:
        conn = sqlite3.connect(str(target), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            _ensure_schema(conn)
            yield conn
            conn.commit()
        finally:
            conn.close()


def _ensure_schema(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            google_sub TEXT UNIQUE,
            email TEXT NOT NULL DEFAULT '',
            name TEXT NOT NULL DEFAULT '',
            avatar_url TEXT NOT NULL DEFAULT '',
            plan TEXT NOT NULL DEFAULT 'free',
            cefr_level TEXT NOT NULL DEFAULT 'B1',
            target_band TEXT NOT NULL DEFAULT '7.0',
            goal TEXT NOT NULL DEFAULT '',
            facts_json TEXT NOT NULL DEFAULT '[]',
            stats_json TEXT NOT NULL DEFAULT '{"turns":0,"mistakesCaught":0,"masteredCount":0}',
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mistake_bank (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            rule_key TEXT NOT NULL,
            wrong_example TEXT NOT NULL DEFAULT '',
            right_example TEXT NOT NULL DEFAULT '',
            rule_text TEXT NOT NULL DEFAULT '',
            hits INTEGER NOT NULL DEFAULT 1,
            mastered_streak INTEGER NOT NULL DEFAULT 0,
            last_seen_at INTEGER NOT NULL,
            UNIQUE(user_id, rule_key)
        );

        CREATE TABLE IF NOT EXISTS session_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            session_id TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL,
            text TEXT NOT NULL,
            corrections_json TEXT NOT NULL DEFAULT '[]',
            pronunciation_json TEXT NOT NULL DEFAULT 'null',
            created_at INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS pronunciation_bank (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            word TEXT NOT NULL,
            ipa TEXT NOT NULL DEFAULT '',
            ru_guide TEXT NOT NULL DEFAULT '',
            issue_type TEXT NOT NULL DEFAULT '',
            hits INTEGER NOT NULL DEFAULT 1,
            best_score INTEGER NOT NULL DEFAULT 0,
            mastered_streak INTEGER NOT NULL DEFAULT 0,
            last_seen_at INTEGER NOT NULL,
            UNIQUE(user_id, word)
        );

        CREATE INDEX IF NOT EXISTS idx_mistake_bank_user ON mistake_bank(user_id, hits DESC, last_seen_at DESC);
        CREATE INDEX IF NOT EXISTS idx_turns_user_session ON session_turns(user_id, session_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_pron_bank_user ON pronunciation_bank(user_id, hits DESC, last_seen_at DESC);
        """
    )


def _normalize_user_id(user_id):
    clean = re.sub(r"[^a-zA-Z0-9._:@-]", "_", str(user_id or "").strip())
    return clean[:96] or DEFAULT_USER_ID


def _ensure_user_row(conn, user_id):
    uid = _normalize_user_id(user_id)
    now = int(time.time())
    conn.execute(
        "INSERT OR IGNORE INTO users (user_id, created_at, updated_at) VALUES (?, ?, ?)",
        (uid, now, now),
    )
    return conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()


def _parse_json_list(raw):
    try:
        data = json.loads(raw or "[]")
    except (ValueError, TypeError):
        return []
    return [str(x).strip() for x in data if isinstance(x, str) and str(x).strip()] if isinstance(data, list) else []


def _parse_stats(raw):
    defaults = {"turns": 0, "mistakesCaught": 0, "masteredCount": 0, "grammarSolved": 0, "mockCompleted": 0}
    try:
        data = json.loads(raw or "{}")
    except (ValueError, TypeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    parsed = {k: int(data.get(k, defaults[k]) or 0) for k in defaults}
    try:
        band = float(data.get("lastSpeakingBand") or 0.0)
    except (ValueError, TypeError):
        band = 0.0
    parsed["lastSpeakingBand"] = round(band, 1) if 4.0 <= band <= 9.0 else 0.0
    return parsed


def _row_to_profile(conn, row):
    uid = row["user_id"]
    mistakes = conn.execute(
        """
        SELECT rule_key, wrong_example, right_example, rule_text, hits, mastered_streak, last_seen_at
        FROM mistake_bank
        WHERE user_id = ?
        ORDER BY (mastered_streak >= 3) ASC, hits DESC, last_seen_at DESC
        LIMIT 12
        """,
        (uid,),
    ).fetchall()
    weak_sounds = conn.execute(
        """
        SELECT word, ipa, ru_guide, issue_type, hits, best_score, mastered_streak, last_seen_at
        FROM pronunciation_bank
        WHERE user_id = ?
        ORDER BY (mastered_streak >= 2) ASC, hits DESC, last_seen_at DESC
        LIMIT 8
        """,
        (uid,),
    ).fetchall()
    return {
        "userId": uid,
        "googleLinked": bool(row["google_sub"]),
        "email": row["email"],
        "name": row["name"],
        "avatarUrl": row["avatar_url"],
        "plan": row["plan"],
        "cefrLevel": row["cefr_level"],
        "targetBand": row["target_band"],
        "goal": row["goal"],
        "facts": _parse_json_list(row["facts_json"]),
        "stats": _parse_stats(row["stats_json"]),
        "topMistakes": [
            {
                "ruleKey": m["rule_key"],
                "wrong": m["wrong_example"],
                "right": m["right_example"],
                "rule": m["rule_text"],
                "hits": int(m["hits"]),
                "masteredStreak": int(m["mastered_streak"]),
                "lastSeenAt": int(m["last_seen_at"]),
            }
            for m in mistakes
        ],
        "weakSounds": [
            {
                "word": s["word"],
                "ipa": s["ipa"],
                "ruGuide": s["ru_guide"],
                "issueType": s["issue_type"],
                "hits": int(s["hits"]),
                "bestScore": int(s["best_score"]),
                "masteredStreak": int(s["mastered_streak"]),
                "lastSeenAt": int(s["last_seen_at"]),
            }
            for s in weak_sounds
        ],
    }


def get_profile(user_id=DEFAULT_USER_ID, *, db_path=None):
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        return _row_to_profile(conn, row)


def update_profile(
    user_id=DEFAULT_USER_ID,
    *,
    name=None,
    goal=None,
    cefr_level=None,
    target_band=None,
    facts=None,
    add_fact=None,
    email=None,
    google_sub=None,
    avatar_url=None,
    plan=None,
    db_path=None,
):
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        uid = row["user_id"]
        current_facts = _parse_json_list(row["facts_json"])

        if facts is not None:
            current_facts = [str(f).strip()[:120] for f in facts if isinstance(f, str) and str(f).strip()][:15]
        if add_fact and isinstance(add_fact, str) and add_fact.strip():
            candidate = add_fact.strip()[:120]
            prefix = candidate.split(":", 1)[0].lower() if ":" in candidate else ""
            current_facts = [
                f for f in current_facts
                if f.lower() != candidate.lower() and (not prefix or not f.lower().startswith(prefix + ":"))
            ]
            current_facts.append(candidate)
            current_facts = current_facts[-15:]

        clean_name = row["name"] if name is None else str(name).strip()[:80]
        clean_goal = row["goal"] if goal is None else str(goal).strip()[:200]
        clean_cefr = str(cefr_level).strip().upper() if cefr_level is not None else row["cefr_level"]
        if clean_cefr not in _VALID_CEFR:
            clean_cefr = row["cefr_level"]
        clean_band = str(target_band).strip() if target_band is not None else row["target_band"]
        if clean_band not in _VALID_BANDS:
            clean_band = row["target_band"]
        clean_email = row["email"] if email is None else str(email).strip()[:160]
        clean_avatar = row["avatar_url"] if avatar_url is None else str(avatar_url).strip()[:300]
        clean_plan = str(plan).strip().lower() if plan is not None else row["plan"]
        if clean_plan not in ("free", "pro"):
            clean_plan = row["plan"]
        clean_sub = row["google_sub"] if google_sub is None else (str(google_sub).strip()[:128] or None)

        conn.execute(
            """
            UPDATE users
            SET name = ?, goal = ?, cefr_level = ?, target_band = ?, facts_json = ?,
                email = ?, avatar_url = ?, plan = ?, google_sub = ?, updated_at = ?
            WHERE user_id = ?
            """,
            (
                clean_name, clean_goal, clean_cefr, clean_band, json.dumps(current_facts, ensure_ascii=False),
                clean_email, clean_avatar, clean_plan, clean_sub, int(time.time()), uid,
            ),
        )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return _row_to_profile(conn, updated)


def _rule_matches_topic(rule_text, wrong_text, right_text, topic_id):
    text = f"{rule_text} {wrong_text} {right_text}".lower()
    keywords = {
        "tenses_past_perfect": ("didn't", "did not", "past", "perfect", "tense", "времен", "v1", "v2", "went", "глагол"),
        "articles_prepositions": ("article", "артикль", "preposition", "предлог", "depend", "discuss", "agree", "listen", "in ", "on ", "at ", "morning"),
        "conditionals_band8": ("if ", "conditional", "услов", "had i", "were i"),
        "passive_complex": ("passive", "пассив", "not only", "инверс", "inversion"),
        "modals_hedging": ("should have", "must have", "tend to", "likely to", "hedging", "модаль"),
        "relative_clauses_linking": ("which", "who", "thereby", "relative", "придаточ"),
    }
    return any(k in text for k in keywords.get(topic_id, ()))


def record_trainer_progress(
    user_id=DEFAULT_USER_ID,
    *,
    kind="grammar",
    topic_id="",
    item_id="",
    passed=True,
    band=None,
    db_path=None,
):
    """Sync completed trainer exercises back into learner stats and active mistake mastery."""
    clean_kind = str(kind or "grammar").strip()[:32]
    clean_topic = str(topic_id or "").strip()[:64]
    clean_item = str(item_id or "").strip()[:80]
    marker = f"trainer:{clean_kind}:{clean_topic}:{clean_item}"[:180]
    now = int(time.time())
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        uid = row["user_id"]
        stats = _parse_stats(row["stats_json"])
        already = False
        if clean_item:
            already = bool(conn.execute(
                "SELECT 1 FROM session_turns WHERE user_id = ? AND session_id = 'trainer_progress' AND text = ? LIMIT 1",
                (uid, marker),
            ).fetchone())

        if passed and not already:
            if clean_item:
                conn.execute(
                    "INSERT INTO session_turns (user_id, session_id, role, text, created_at) VALUES (?, 'trainer_progress', 'system', ?, ?)",
                    (uid, marker, now),
                )
            if clean_kind == "grammar":
                stats["grammarSolved"] += 1
            else:
                stats["mockCompleted"] += 1

            active_rows = conn.execute(
                "SELECT id, rule_text, wrong_example, right_example FROM mistake_bank WHERE user_id = ? AND mastered_streak < 3 ORDER BY hits DESC, last_seen_at DESC",
                (uid,),
            ).fetchall()
            matched_ids = [
                r["id"] for r in active_rows
                if clean_topic and _rule_matches_topic(r["rule_text"], r["wrong_example"], r["right_example"], clean_topic)
            ]
            if not matched_ids and clean_kind in ("speaking_mock", "writing") and active_rows:
                matched_ids = [active_rows[0]["id"]]
            for mid in matched_ids[:3]:
                conn.execute(
                    "UPDATE mistake_bank SET mastered_streak = mastered_streak + 1 WHERE id = ? AND mastered_streak < 5",
                    (mid,),
                )
        elif passed and already and clean_kind == "speaking_mock":
            stats["mockCompleted"] += 1

        if isinstance(band, (int, float)) and not isinstance(band, bool) and 4.0 <= float(band) <= 9.0:
            stats["lastSpeakingBand"] = round(float(band) * 2.0) / 2.0

        mastered = conn.execute(
            "SELECT COUNT(*) FROM mistake_bank WHERE user_id = ? AND mastered_streak >= 3",
            (uid,),
        ).fetchone()[0]
        stats["masteredCount"] = int(mastered)

        conn.execute(
            "UPDATE users SET stats_json = ?, updated_at = ? WHERE user_id = ?",
            (json.dumps(stats), now, uid),
        )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return _row_to_profile(conn, updated)


def extract_user_facts(text):
    """Deterministically extract explicit biographical/goal facts stated by the user."""
    clean = " ".join((text or "").split())
    if not clean or len(clean) > 600:
        return []
    found = []
    seen_prefixes = set()
    for pattern, formatter in _FACT_PATTERNS:
        if match := pattern.search(clean):
            fact = formatter(match).strip()[:120]
            prefix = fact.split(":", 1)[0].lower()
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                found.append(fact)
    return found


def _mistake_key(corr):
    rule = re.sub(r"\s+", " ", (corr.get("rule") or "").strip()).lower()
    wrong = re.sub(r"\s+", " ", (corr.get("wrong") or "").strip()).lower()
    src = rule or wrong or "grammar"
    return hashlib.sha1(src.encode("utf-8")).hexdigest()[:16]


def record_turn(
    user_id=DEFAULT_USER_ID,
    user_text="",
    corrections=(),
    *,
    session_id="",
    reply_text="",
    pronunciation=None,
    db_path=None,
):
    """Record a dialogue turn, detected grammar corrections, and verified facts for the learner."""
    clean_text = (user_text or "").strip()
    if not clean_text:
        return get_profile(user_id, db_path=db_path)

    extracted = extract_user_facts(clean_text)
    now = int(time.time())
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        uid = row["user_id"]
        stats = _parse_stats(row["stats_json"])
        stats["turns"] += 1

        facts = _parse_json_list(row["facts_json"])
        learned_name = row["name"]
        learned_goal = row["goal"]
        for fact in extracted:
            if fact.startswith("Name:") and not learned_name:
                learned_name = fact.split(":", 1)[1].strip()[:80]
            elif fact.startswith("Goal:") and not learned_goal:
                learned_goal = fact.split(":", 1)[1].strip()[:200]
            else:
                prefix = fact.split(":", 1)[0].lower()
                facts = [f for f in facts if not f.lower().startswith(prefix + ":") and f.lower() != fact.lower()]
                facts.append(fact)
        facts = facts[-15:]

        valid_corrs = [c for c in (corrections or ()) if isinstance(c, dict) and (c.get("wrong") or c.get("rule"))]
        seen_keys = set()
        for corr in valid_corrs[:5]:
            rkey = _mistake_key(corr)
            seen_keys.add(rkey)
            stats["mistakesCaught"] += 1
            conn.execute(
                """
                INSERT INTO mistake_bank (user_id, rule_key, wrong_example, right_example, rule_text, hits, mastered_streak, last_seen_at)
                VALUES (?, ?, ?, ?, ?, 1, 0, ?)
                ON CONFLICT(user_id, rule_key) DO UPDATE SET
                    wrong_example = COALESCE(NULLIF(excluded.wrong_example, ''), mistake_bank.wrong_example),
                    right_example = COALESCE(NULLIF(excluded.right_example, ''), mistake_bank.right_example),
                    rule_text = COALESCE(NULLIF(excluded.rule_text, ''), mistake_bank.rule_text),
                    hits = mistake_bank.hits + 1,
                    mastered_streak = 0,
                    last_seen_at = excluded.last_seen_at
                """,
                (
                    uid,
                    rkey,
                    str(corr.get("wrong") or "")[:140],
                    str(corr.get("right") or "")[:140],
                    str(corr.get("rule") or "")[:200],
                    now,
                ),
            )

        # Reward clean substantial English turns (4+ Latin words with zero errors).
        if not valid_corrs and len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", clean_text)) >= 4:
            conn.execute(
                "UPDATE mistake_bank SET mastered_streak = mastered_streak + 1 WHERE user_id = ? AND mastered_streak < 5",
                (uid,),
            )

        mastered = conn.execute(
            "SELECT COUNT(*) FROM mistake_bank WHERE user_id = ? AND mastered_streak >= 3", (uid,)
        ).fetchone()[0]
        stats["masteredCount"] = int(mastered)

        if isinstance(pronunciation, dict):
            for w in (pronunciation.get("weakWords") or ())[:5]:
                if not isinstance(w, dict) or not w.get("word"):
                    continue
                low_w = re.sub(r"[^a-z']", "", str(w["word"]).lower())[:48]
                if len(low_w) < 2:
                    continue
                score_val = int(w.get("score") or 0)
                conn.execute(
                    """
                    INSERT INTO pronunciation_bank (user_id, word, ipa, ru_guide, issue_type, hits, best_score, mastered_streak, last_seen_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?, 0, ?)
                    ON CONFLICT(user_id, word) DO UPDATE SET
                        ipa = COALESCE(NULLIF(excluded.ipa, ''), pronunciation_bank.ipa),
                        ru_guide = COALESCE(NULLIF(excluded.ru_guide, ''), pronunciation_bank.ru_guide),
                        issue_type = COALESCE(NULLIF(excluded.issue_type, ''), pronunciation_bank.issue_type),
                        hits = pronunciation_bank.hits + 1,
                        best_score = MAX(pronunciation_bank.best_score, excluded.best_score),
                        mastered_streak = 0,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        uid,
                        low_w,
                        str(w.get("ipa") or "")[:64],
                        str(w.get("ruGuide") or "")[:64],
                        str(w.get("issueType") or "")[:24],
                        score_val,
                        now,
                    ),
                )

        conn.execute(
            """
            UPDATE users SET name = ?, goal = ?, facts_json = ?, stats_json = ?, updated_at = ?
            WHERE user_id = ?
            """,
            (learned_name, learned_goal, json.dumps(facts, ensure_ascii=False), json.dumps(stats), now, uid),
        )

        if session_id:
            conn.execute(
                "INSERT INTO session_turns (user_id, session_id, role, text, corrections_json, pronunciation_json, created_at) VALUES (?, ?, 'user', ?, ?, ?, ?)",
                (uid, str(session_id)[:96], clean_text[:2000], json.dumps(valid_corrs, ensure_ascii=False),
                 json.dumps(pronunciation, ensure_ascii=False) if pronunciation else "null", now),
            )
            if reply_text:
                conn.execute(
                    "INSERT INTO session_turns (user_id, session_id, role, text, created_at) VALUES (?, ?, 'assistant', ?, ?)",
                    (uid, str(session_id)[:96], str(reply_text)[:3000], now),
                )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return _row_to_profile(conn, updated)


def _rule_matches_topic(rule_text, wrong_text, right_text, topic_id):
    text = f"{rule_text} {wrong_text} {right_text}".lower()
    keywords = {
        "tenses_past_perfect": ("didn't", "did not", "past", "perfect", "tense", "времен", "v1", "v2", "went", "глагол"),
        "articles_prepositions": ("article", "артикль", "preposition", "предлог", "depend", "discuss", "agree", "listen", "in ", "on ", "at ", "morning"),
        "conditionals_band8": ("if ", "conditional", "услов", "had i", "were i"),
        "passive_complex": ("passive", "пассив", "not only", "инверс", "inversion"),
        "modals_hedging": ("should have", "must have", "tend to", "likely to", "hedging", "модаль"),
        "relative_clauses_linking": ("which", "who", "thereby", "relative", "придаточ"),
    }
    return any(k in text for k in keywords.get(topic_id, ()))


def record_trainer_progress(
    user_id=DEFAULT_USER_ID,
    *,
    kind="grammar",
    topic_id="",
    item_id="",
    passed=True,
    band=None,
    db_path=None,
):
    """Sync completed trainer exercises back into learner stats and active mistake mastery."""
    clean_kind = str(kind or "grammar").strip()[:32]
    clean_topic = str(topic_id or "").strip()[:64]
    clean_item = str(item_id or "").strip()[:80]
    marker = f"trainer:{clean_kind}:{clean_topic}:{clean_item}"[:180]
    now = int(time.time())
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        uid = row["user_id"]
        stats = _parse_stats(row["stats_json"])
        already = False
        if clean_item:
            already = bool(conn.execute(
                "SELECT 1 FROM session_turns WHERE user_id = ? AND session_id = 'trainer_progress' AND text = ? LIMIT 1",
                (uid, marker),
            ).fetchone())

        if passed and not already:
            if clean_item:
                conn.execute(
                    "INSERT INTO session_turns (user_id, session_id, role, text, created_at) VALUES (?, 'trainer_progress', 'system', ?, ?)",
                    (uid, marker, now),
                )
            if clean_kind == "grammar":
                stats["grammarSolved"] += 1
            else:
                stats["mockCompleted"] += 1

            active_rows = conn.execute(
                "SELECT id, rule_text, wrong_example, right_example FROM mistake_bank WHERE user_id = ? AND mastered_streak < 3 ORDER BY hits DESC, last_seen_at DESC",
                (uid,),
            ).fetchall()
            matched_ids = [
                r["id"] for r in active_rows
                if clean_topic and _rule_matches_topic(r["rule_text"], r["wrong_example"], r["right_example"], clean_topic)
            ]
            if not matched_ids and clean_kind in ("speaking_mock", "writing") and active_rows:
                matched_ids = [active_rows[0]["id"]]
            for mid in matched_ids[:3]:
                conn.execute(
                    "UPDATE mistake_bank SET mastered_streak = mastered_streak + 1 WHERE id = ? AND mastered_streak < 5",
                    (mid,),
                )
        elif passed and already and clean_kind == "speaking_mock":
            stats["mockCompleted"] += 1

        if isinstance(band, (int, float)) and not isinstance(band, bool) and 4.0 <= float(band) <= 9.0:
            stats["lastSpeakingBand"] = round(float(band) * 2.0) / 2.0

        mastered = conn.execute(
            "SELECT COUNT(*) FROM mistake_bank WHERE user_id = ? AND mastered_streak >= 3",
            (uid,),
        ).fetchone()[0]
        stats["masteredCount"] = int(mastered)

        conn.execute(
            "UPDATE users SET stats_json = ?, updated_at = ? WHERE user_id = ?",
            (json.dumps(stats), now, uid),
        )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return _row_to_profile(conn, updated)


def record_pronunciation_practice(
    user_id=DEFAULT_USER_ID,
    word="",
    score=0,
    *,
    ipa="",
    ru_guide="",
    issue_type="",
    db_path=None,
):
    """Record a spoken drill attempt on a word and advance mastery streak when score >= 82."""
    low_w = re.sub(r"[^a-z']", "", str(word or "").lower())[:48]
    if len(low_w) < 2:
        return get_profile(user_id, db_path=db_path)
    clean_score = max(0, min(100, int(score or 0)))
    streak_inc = 1 if clean_score >= 82 else 0
    now = int(time.time())
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        uid = row["user_id"]
        conn.execute(
            """
            INSERT INTO pronunciation_bank (user_id, word, ipa, ru_guide, issue_type, hits, best_score, mastered_streak, last_seen_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
            ON CONFLICT(user_id, word) DO UPDATE SET
                ipa = COALESCE(NULLIF(excluded.ipa, ''), pronunciation_bank.ipa),
                ru_guide = COALESCE(NULLIF(excluded.ru_guide, ''), pronunciation_bank.ru_guide),
                issue_type = COALESCE(NULLIF(excluded.issue_type, ''), pronunciation_bank.issue_type),
                best_score = MAX(pronunciation_bank.best_score, excluded.best_score),
                mastered_streak = CASE
                    WHEN excluded.mastered_streak > 0 THEN MIN(5, pronunciation_bank.mastered_streak + 1)
                    ELSE pronunciation_bank.mastered_streak
                END,
                last_seen_at = excluded.last_seen_at
            """,
            (uid, low_w, str(ipa or "")[:64], str(ru_guide or "")[:64], str(issue_type or "")[:24], clean_score, streak_inc, now),
        )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return _row_to_profile(conn, updated)


def forget_memory(user_id=DEFAULT_USER_ID, *, rule_key=None, fact=None, sound_word=None, db_path=None):
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        uid = row["user_id"]
        if rule_key:
            conn.execute("DELETE FROM mistake_bank WHERE user_id = ? AND rule_key = ?", (uid, str(rule_key)))
        if sound_word:
            conn.execute("DELETE FROM pronunciation_bank WHERE user_id = ? AND word = ?", (uid, str(sound_word).lower()))
        if fact:
            facts = [f for f in _parse_json_list(row["facts_json"]) if f != fact]
            conn.execute(
                "UPDATE users SET facts_json = ?, updated_at = ? WHERE user_id = ?",
                (json.dumps(facts, ensure_ascii=False), int(time.time()), uid),
            )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return _row_to_profile(conn, updated)


def _rule_matches_topic(rule_text, wrong_text, right_text, topic_id):
    text = f"{rule_text} {wrong_text} {right_text}".lower()
    keywords = {
        "tenses_past_perfect": ("didn't", "did not", "past", "perfect", "tense", "времен", "v1", "v2", "went", "глагол"),
        "articles_prepositions": ("article", "артикль", "preposition", "предлог", "depend", "discuss", "agree", "listen", "in ", "on ", "at ", "morning"),
        "conditionals_band8": ("if ", "conditional", "услов", "had i", "were i"),
        "passive_complex": ("passive", "пассив", "not only", "инверс", "inversion"),
        "modals_hedging": ("should have", "must have", "tend to", "likely to", "hedging", "модаль"),
        "relative_clauses_linking": ("which", "who", "thereby", "relative", "придаточ"),
    }
    return any(k in text for k in keywords.get(topic_id, ()))


def record_trainer_progress(
    user_id=DEFAULT_USER_ID,
    *,
    kind="grammar",
    topic_id="",
    item_id="",
    passed=True,
    band=None,
    db_path=None,
):
    """Sync completed trainer exercises back into learner stats and active mistake mastery."""
    clean_kind = str(kind or "grammar").strip()[:32]
    clean_topic = str(topic_id or "").strip()[:64]
    clean_item = str(item_id or "").strip()[:80]
    marker = f"trainer:{clean_kind}:{clean_topic}:{clean_item}"[:180]
    now = int(time.time())
    with _connect(db_path) as conn:
        row = _ensure_user_row(conn, user_id)
        uid = row["user_id"]
        stats = _parse_stats(row["stats_json"])
        already = False
        if clean_item:
            already = bool(conn.execute(
                "SELECT 1 FROM session_turns WHERE user_id = ? AND session_id = 'trainer_progress' AND text = ? LIMIT 1",
                (uid, marker),
            ).fetchone())

        if passed and not already:
            if clean_item:
                conn.execute(
                    "INSERT INTO session_turns (user_id, session_id, role, text, created_at) VALUES (?, 'trainer_progress', 'system', ?, ?)",
                    (uid, marker, now),
                )
            if clean_kind == "grammar":
                stats["grammarSolved"] += 1
            else:
                stats["mockCompleted"] += 1

            active_rows = conn.execute(
                "SELECT id, rule_text, wrong_example, right_example FROM mistake_bank WHERE user_id = ? AND mastered_streak < 3 ORDER BY hits DESC, last_seen_at DESC",
                (uid,),
            ).fetchall()
            matched_ids = [
                r["id"] for r in active_rows
                if clean_topic and _rule_matches_topic(r["rule_text"], r["wrong_example"], r["right_example"], clean_topic)
            ]
            if not matched_ids and clean_kind in ("speaking_mock", "writing") and active_rows:
                matched_ids = [active_rows[0]["id"]]
            for mid in matched_ids[:3]:
                conn.execute(
                    "UPDATE mistake_bank SET mastered_streak = mastered_streak + 1 WHERE id = ? AND mastered_streak < 5",
                    (mid,),
                )
        elif passed and already and clean_kind == "speaking_mock":
            stats["mockCompleted"] += 1

        if isinstance(band, (int, float)) and not isinstance(band, bool) and 4.0 <= float(band) <= 9.0:
            stats["lastSpeakingBand"] = round(float(band) * 2.0) / 2.0

        mastered = conn.execute(
            "SELECT COUNT(*) FROM mistake_bank WHERE user_id = ? AND mastered_streak >= 3",
            (uid,),
        ).fetchone()[0]
        stats["masteredCount"] = int(mastered)

        conn.execute(
            "UPDATE users SET stats_json = ?, updated_at = ? WHERE user_id = ?",
            (json.dumps(stats), now, uid),
        )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return _row_to_profile(conn, updated)


def build_prompt_context(user_id=DEFAULT_USER_ID, *, language="en", db_path=None):
    """Build a concise language-matched learner memory snippet for Sam's system prompt, or '' if empty."""
    profile = get_profile(user_id, db_path=db_path)
    name = profile["name"]
    goal = profile["goal"]
    facts = profile["facts"]
    active_mistakes = [m for m in profile["topMistakes"] if m["masteredStreak"] < 3][:3]
    has_profile_data = bool(name or goal or facts or active_mistakes)
    if not has_profile_data:
        return ""

    if language == "en":
        parts = [f"Learner level: CEFR {profile['cefrLevel']} (target IELTS {profile['targetBand']})."]
        if name:
            parts.append(f"Learner name: {name}.")
        if goal:
            clean_goal = goal if goal.isascii() else ""
            if clean_goal:
                parts.append(f"Goal: {clean_goal}.")
        en_facts = [f for f in facts if f.isascii()][:5]
        if en_facts:
            parts.append("Known details: " + "; ".join(en_facts) + ".")
        if active_mistakes:
            examples = "; ".join(
                f"{m['wrong']} -> {m['right']} (seen {m['hits']}x)" if m["wrong"] and m["right"] else m["wrong"]
                for m in active_mistakes if (m["wrong"] or "").isascii()
            )
            if examples:
                parts.append("Frequent past slips to reinforce gently when relevant: " + examples + ".")
        return " ".join(parts)[:520]

    parts = [f"Профиль ученика: уровень {profile['cefrLevel']} (цель IELTS {profile['targetBand']})."]
    if name:
        parts.append(f"Имя ученика: {name}.")
    if goal:
        parts.append(f"Цель: {goal}.")
    if facts:
        parts.append("Факты о пользователе: " + "; ".join(facts[:5]) + ".")
    if active_mistakes:
        examples = "; ".join(
            f"«{m['wrong']}» → «{m['right']}» ({m['hits']} раз)" if m["wrong"] and m["right"] else m["rule"]
            for m in active_mistakes
        )
        parts.append("Частые прошлые ошибки (учитывай при тренировке): " + examples + ".")
    return " ".join(parts)[:620]


def issue_session_token(user_id, ttl_seconds=60 * 60 * 24 * 30):
    """Sign a compact HMAC session token (`payload.sig`) for cookies or Bearer auth."""
    payload = json.dumps({"uid": _normalize_user_id(user_id), "exp": int(time.time()) + ttl_seconds}, separators=(",", ":")).encode()
    b64 = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
    sig = hmac.new(_SECRET.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_session_token(token):
    """Validate HMAC token and return `user_id` or None."""
    if not isinstance(token, str) or "." not in token:
        return None
    b64, sig = token.split(".", 1)
    expected = hmac.new(_SECRET.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        padded = b64 + "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        uid = data.get("uid")
        return _normalize_user_id(uid) if isinstance(uid, str) and uid.strip() else None
    except (ValueError, TypeError):
        return None


def verify_google_id_token(id_token):
    """Verify a Google ID token via Google tokeninfo when SAM_GOOGLE_CLIENT_ID is configured."""
    token = (id_token or "").strip()
    if not token or len(token) > 4096:
        raise ValueError("Передай корректный Google ID токен.")
    client_id = os.environ.get("SAM_GOOGLE_CLIENT_ID", "").strip()
    if not client_id:
        raise RuntimeError("Для входа через Google задай переменную окружения SAM_GOOGLE_CLIENT_ID.")

    conn = http.client.HTTPSConnection("oauth2.googleapis.com", timeout=6)
    try:
        query = urllib.parse.urlencode({"id_token": token})
        conn.request("GET", f"/tokeninfo?{query}")
        resp = conn.getresponse()
        body = json.loads(resp.read(16_384).decode("utf-8"))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ValueError("Не удалось проверить токен Google.") from exc
    finally:
        conn.close()

    if resp.status != 200 or not isinstance(body, dict):
        raise ValueError("Недействительный токен Google.")
    if body.get("aud") != client_id or not body.get("sub"):
        raise ValueError("Токен Google не принадлежит этому приложению.")
    return {
        "googleSub": str(body["sub"]),
        "email": str(body.get("email") or ""),
        "name": str(body.get("name") or ""),
        "avatarUrl": str(body.get("picture") or ""),
    }


def link_google_user(google_sub, *, email="", name="", avatar_url="", db_path=None):
    """Find or create a learner record linked to a verified Google `sub` and return `(profile, token)`."""
    sub = str(google_sub or "").strip()[:128]
    if not sub:
        raise ValueError("Отсутствует Google sub идентификатор.")
    now = int(time.time())
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE google_sub = ?", (sub,)).fetchone()
        if row is None:
            uid = "google_" + hashlib.sha256(sub.encode("utf-8")).hexdigest()[:24]
            conn.execute(
                """
                INSERT INTO users (user_id, google_sub, email, name, avatar_url, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, sub, email[:160], name[:80], avatar_url[:300], now, now),
            )
        else:
            uid = row["user_id"]
            conn.execute(
                "UPDATE users SET email = COALESCE(NULLIF(?, ''), email), name = COALESCE(NULLIF(?, ''), name), avatar_url = COALESCE(NULLIF(?, ''), avatar_url), updated_at = ? WHERE user_id = ?",
                (email[:160], name[:80], avatar_url[:300], now, uid),
            )
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        profile = _row_to_profile(conn, updated)
    return profile, issue_session_token(profile["userId"])
