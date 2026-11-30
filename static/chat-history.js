"use strict";

const ChatHistory = (() => {
  let db;
  const pendingPrefix = "sam.ielts.closing.v1.";
  const draftPrefix = "sam.ielts.draft.v1.";

  function restoreComposer(record) {
    const {monologueDraft, ...chat} = record;
    const draft = typeof chat.draft === "string" ? chat.draft : "";
    const notes = typeof monologueDraft === "string" ? monologueDraft.trim() : "";
    chat.draft = draft;
    if (!notes || draft.trim() === notes || draft.trimEnd().endsWith("\n\n" + notes)) return chat;
    const submitted = chat.coachState?.practice?.longAnswer === notes || chat.entries.some(entry =>
      entry?.student && (entry.contextText ?? entry.text)?.trim?.() === notes);
    if (!submitted) chat.draft = draft ? draft + "\n\n" + notes : notes;
    return chat;
  }

  function keepDraft(chat, seed) {
    const note = {id: chat.id, count: chat.entries.length, last: chat.entries.at(-1)?.text,
      draft: chat.draft, updatedAt: Date.now(), seed};
    localStorage.setItem(draftPrefix + chat.alternateId, JSON.stringify(note));
  }

  function finishDraft(record, alternateId) {
    const key = draftPrefix + alternateId;
    const note = JSON.parse(localStorage.getItem(key));
    if (note && (record.entries.length > note.count || (record.entries.length === note.count &&
        record.draft === note.draft && (record.monologueDraft || "") === (note.monologueDraft || "")))) {
      localStorage.removeItem(key);
    }
  }
  function keepClosing(snapshot, alternateId) {
    // pagehide may end the document before an IndexedDB request can finish.
    const key = pendingPrefix + alternateId;
    const raw = JSON.stringify({snapshot, alternateId});
    localStorage.setItem(key, raw);
    return () => { if (localStorage.getItem(key) === raw) localStorage.removeItem(key); };
  }

  async function recoverClosing() {
    const keys = Object.keys(localStorage).filter(key => key.startsWith(pendingPrefix));
    for (const key of keys) {
      const raw = localStorage.getItem(key);
      if (!raw) continue;
      const {snapshot, alternateId} = JSON.parse(raw);
      await put(snapshot, alternateId);
      if (localStorage.getItem(key) === raw) localStorage.removeItem(key);
    }
  }

  async function recoverDrafts(stored) {
    const byId = new Map(stored.map(chat => [chat.id, chat]));
    for (const key of Object.keys(localStorage).filter(key => key.startsWith(draftPrefix))) {
      const raw = localStorage.getItem(key);
      if (!raw) continue;
      const note = JSON.parse(raw);
      const base = byId.get(note.id) || note.seed;
      if (base && base.entries.length === note.count && base.entries.at(-1)?.text === note.last &&
          base.updatedAt <= note.updatedAt) {
        const record = {...base, draft: note.draft, monologueDraft: note.monologueDraft, updatedAt: note.updatedAt};
        const id = await put(record, key.slice(draftPrefix.length));
        byId.set(id, {...record, id});
      }
      if (localStorage.getItem(key) === raw) localStorage.removeItem(key);
    }
    return [...byId.values()];
  }
  function open() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open("sam-ielts-chats", 1);
      request.onupgradeneeded = () => request.result.createObjectStore("chats", {keyPath: "id"});
      request.onerror = () => reject(request.error);
      request.onsuccess = () => { db = request.result; resolve(); };
    });
  }

  function all() {
    return new Promise((resolve, reject) => {
      const request = db.transaction("chats").objectStore("chats").getAll();
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  function put(snapshot, alternateId) {
    return new Promise((resolve, reject) => {
      // Compare and commit inside one transaction, including writes from other tabs.
      const tx = db.transaction("chats", "readwrite");
      const store = tx.objectStore("chats");
      const read = store.get(snapshot.id);
      let id = snapshot.id;
      read.onsuccess = () => {
        const previous = read.result?.entries || [];
        const common = Math.min(previous.length, snapshot.entries.length);
        let same = true;
        for (let i = 0; i < common && same; ++i) {
          same = previous[i].text === snapshot.entries[i].text && previous[i].student === snapshot.entries[i].student;
        }
        if (same && previous.length === snapshot.entries.length && read.result?.updatedAt > snapshot.updatedAt) return;
        if (same && previous.length > snapshot.entries.length && !snapshot.draft && !snapshot.monologueDraft) return;
        if (!same || previous.length > snapshot.entries.length) id = alternateId;
        store.put({...snapshot, id});
      };
      tx.oncomplete = () => resolve(id);
      tx.onabort = () => reject(tx.error || new Error("Не удалось записать историю чата."));
    });
  }

  function turnContext(entries, question) {
    const messages = [];
    let characters = 0;
    for (const entry of entries) {
      if (entry.contextText === null) continue;
      const text = entry.contextText ?? entry.text;
      if (!text) continue;
      // Old tab snapshots have only the label for a partial or untranscribed recording.
      if (entry.student && /^(?:Распознанн(?:ое слово|ый фрагмент)|Монолог) · /u.test(text)) continue;
      messages.push({role: entry.student ? "user" : "assistant", text});
      characters += text.length;
    }
    if (messages.length <= 512 && characters <= 120000) return messages;

    // Keep each short answer with the question it actually answered. Otherwise
    // skipping an intervening turn could wrongly attribute a city, name or opinion.
    const groups = [];
    for (const message of messages) {
      if (!groups.length || message.role === "assistant") groups.push([]);
      groups.at(-1).push(message);
    }
    const chosen = new Set();
    let size = 0, count = 0;
    function take(index) {
      if (chosen.has(index)) return;
      const group = groups[index];
      const chars = group.reduce((total, message) => total + message.text.length, 0);
      if (size + chars > 120000 || count + group.length > 512) return;
      size += chars;
      count += group.length;
      chosen.add(index);
    }
    take(0);
    for (let i = groups.length - 1; i >= Math.max(0, groups.length - 24) && size < 85000; --i) take(i);
    const terms = new Set(question.toLowerCase().match(/[\p{L}\d]{3,}/gu) || []);
    const ranked = groups.map((group, index) => {
      const words = new Set(group.flatMap(m => m.text.toLowerCase().match(/[\p{L}\d]{3,}/gu) || []));
      let score = 0;
      for (const term of terms) if (words.has(term)) score++;
      return {index, score};
    }).sort((a, b) => b.score - a.score || b.index - a.index);
    for (const {index} of ranked) {
      if (count === 512) break;
      take(index);
    }
    return [...chosen].sort((a, b) => a - b).flatMap(i => groups[i]);
  }
  return {open, all, put, keepClosing, recoverClosing, keepDraft, finishDraft, recoverDrafts, restoreComposer, turnContext};
})();
