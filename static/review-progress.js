"use strict";

(() => {
  const skills = ["name", "city", "question", "cafe_order", "cafe_milk", "cafe_place",
    "shop_price", "shop_buy", "directions_ask", "directions_check", "hotel_checkin", "hotel_name", "hotel_nights"];
  const prefix = "speaking-tutor.review.v1.";
  const gaps = [0, 1, 3];

  function skillOf(state) {
    if (state === "cafe_milk_last") return "cafe_milk";
    return skills.includes(state) ? state : null;
  }

  function localDay(timestamp) {
    const date = new Date(timestamp);
    return Math.floor(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / 86400000);
  }

  function decode(raw) {
    if (!raw) return null;
    try {
      const pair = JSON.parse(raw);
      if (Array.isArray(pair) && pair.length === 2) {
        const [level, day] = pair;
        if (Number.isInteger(level) && level >= 0 && level <= 3 &&
            Number.isInteger(day) && day >= 0 && day <= 100000000) return {level, day};
      }
    } catch { /* Ignore a damaged entry; other skills remain usable. */ }
    return null;
  }

  function createReviewProgress(storage, now = Date.now, events = null) {
    const cache = new Map();
    const unsaved = new Set();
    const listeners = new Set();

    function read(skill) {
      if (storage && !unsaved.has(skill)) {
        try {
          cache.set(skill, decode(storage.getItem(prefix + skill)));
        } catch { /* Use this tab's last known value if storage is blocked. */ }
      }
      return cache.get(skill) || null;
    }

    function notify() {
      for (const listener of listeners) listener();
    }

    function write(skill, level, day) {
      cache.set(skill, {level, day});
      if (storage) {
        try {
          // Each skill has its own key so updates in another tab do not erase unrelated skills.
          storage.setItem(prefix + skill, JSON.stringify([level, day]));
          unsaved.delete(skill);
        } catch {
          unsaved.add(skill);
        }
      }
      notify();
      return true;
    }

    function recordLessonTurn(previousState, action) {
      const skill = skillOf(previousState);
      if (!skill || (action !== "repair" && action !== "wrong_step")) return false;
      const today = localDay(now());
      const entry = read(skill);
      if (entry) {
        if (entry.level === 0) return false;
        const lastReview = entry.level === 3 ? entry.day : entry.day - gaps[entry.level];
        if (lastReview >= today) return false;
      }
      return write(skill, 0, today);
    }

    function recordReview(state, success) {
      const skill = skillOf(state);
      if (!skill || typeof success !== "boolean") return false;
      const entry = read(skill);
      const today = localDay(now());
      if (!entry || entry.level === 3 || entry.day > today) return false;
      if (!success) return entry.level > 0 && write(skill, 0, today);
      const next = entry.level + 1;
      // At level three the date marks mastery; earlier dates mark the next review.
      return write(skill, next, today + (gaps[next] || 0));
    }

    function getSnapshot() {
      const today = localDay(now());
      const active = [];
      const mastered = [];
      for (const skill of skills) {
        const entry = read(skill);
        if (!entry) continue;
        if (entry.level === 3) mastered.push(skill);
        else active.push({skill, dueDay: entry.day, daysUntil: entry.day - today});
      }
      // Stable ties follow lesson order. Overdue practice comes first.
      active.sort((a, b) => a.dueDay - b.dueDay);
      return {
        due: active.filter(item => item.daysUntil <= 0).map(item => item.skill),
        scheduled: active.filter(item => item.daysUntil > 0),
        mastered
      };
    }

    function getLevel(state) {
      const skill = skillOf(state);
      return skill ? Math.min(read(skill)?.level || 0, 2) : 0;
    }

    function onStorage(event) {
      if (event.storageArea && event.storageArea !== storage) return;
      if (event.key === null || skills.some(skill => event.key === prefix + skill)) notify();
    }

    function subscribe(listener) {
      if (!listeners.size) events?.addEventListener("storage", onStorage);
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
        if (!listeners.size) events?.removeEventListener("storage", onStorage);
      };
    }

    return {recordLessonTurn, recordReview, getSnapshot, getLevel, subscribe};
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {createReviewProgress};
  } else {
    let storage = null;
    try { storage = window.localStorage; } catch { /* Private windows can forbid storage. */ }
    window.ReviewProgress = createReviewProgress(storage, Date.now, window);
  }
})();
