"use strict";

const TalkPane = (() => {
  let memory = null;
  let pending = null;
  let forwardedQuestion = "";
  let currentChat = null;
  let requestedChat = null;
  let prepTimer = null;
  let opened = false;
  let enrollmentBusy = false;
  let replyPlaying = null;
  let coachStyle = "edgy";
  const chats = [];
  const coaching = () => location.hash === "#ielts";
  const russianMic = () => coaching() && currentChat?.language === "ru";
  const phaseLabels = {
    idle: "Микрофон выключен", opening: "Включаю микрофон", listening: "Слушаю", hearing: "Слышу тебя",
    thinking: "Обдумываю ответ", speaking: "Говорю", error: "Разговор на паузе"
  };

  function phase(name, caption, tone) {
    if (!coaching()) return;
    const face = byId("coach-face");
    const label = name === "listening" && liveSession?.check ? "Жду подтверждения" : phaseLabels[name];
    if (face.dataset.phase !== name || byId("coach-phase").textContent !== label) {
      face.dataset.phase = name;
      byId("coach-phase").textContent = label;
    }
    if (typeof caption === "string") {
      if (caption === currentChat?.spoken && currentChat.caption) caption = currentChat.caption;
      byId("coach-caption").textContent = caption;
      byId("coach-caption").classList.toggle("long-caption", caption.length > 145);
    }
    if (tone) face.dataset.tone = tone;
  }

  function setLanguage(value) {
    currentChat.language = value;
    for (const b of byId("coach-stage").querySelectorAll("[data-language]"))
      b.setAttribute("aria-pressed", String(b.dataset.language === value));
    byId("talk-answer").lang = value;
    byId("talk-live-help").textContent = value === "ru"
      ? "Говори после включения микрофона. Для смены языка скажи «Давай по-английски», для выхода — «Останови разговор»."
      : "Говори после включения микрофона. Для смены языка скажи «Speak Russian», для выхода — «Stop listening».";
    byId("talk-speech-guide").textContent = value === "ru"
      ? "Ответь на вопрос Сэма или спроси о подготовке к IELTS Speaking. Закончи мысль и сделай паузу."
      : "Ответь по-английски своими словами. Можно сделать паузу между мыслью и примером. Если Сэм переспросит, можешь объяснить мысль по-другому.";
  }

  const tabKey = "sam.ielts.sessions.v1";
  const autoplayKey = "sam.talk.spokenReplies.v1";
  const styleKey = "sam.ielts.coachStyle.v1";
  let saveTimer = null;

  function setCoachStyle(value) {
    if ((value !== "edgy" && value !== "standard") || value === coachStyle) return;
    coachStyle = value;
    for (const button of byId("coach-stage").querySelectorAll("[data-coach-style]")) {
      button.setAttribute("aria-pressed", String(button.dataset.coachStyle === value));
    }
    try { localStorage.setItem(styleKey, value); } catch {}
  }

  function saveTab() {
    clearTimeout(saveTimer);
    if (!currentChat) return;
    const saved = [currentChat, ...chats.filter(chat => chat !== currentChat)].slice(0, 10).map(chat => {
      const selected = chat === currentChat;
      const log = selected ? byId("talk-messages") : chat.log;
      const entries = [...log.children].slice(-36).map(article => ({
        student: article.classList.contains("student"), text: article.querySelector(".utterance").textContent,
        hint: article.querySelector(".hint")?.textContent, voiceText: article.dataset.spoken, tone: article.dataset.tone
      }));
      return {
        title: chat.title, entries, memory: selected ? memory : chat.memory, coachState: chat.coachState,
        chatMode: chat.chatMode || "ielts",
        practice: chat.practice, language: chat.language, caption: chat.caption, spoken: chat.spoken, tone: chat.tone,
        draft: selected ? byId("talk-answer").value : chat.draft, monologueDraft: chat.monologueDraft,
        heard: chat.heard, lastInput: chat.lastInput, showTranscript: chat.showTranscript,
        prepLeft: chat.prepEnd ? Math.max(0, (chat.prepEnd - Date.now()) / 1000) : chat.prepLeft,
        phrases: chat.phrases, lastHint: chat.lastHint
      };
    });
    try { sessionStorage.setItem(tabKey, JSON.stringify({ saved })); }
    catch { /* The live session remains available if the browser disables storage or runs out of space. */ }
  }

  function scheduleSave() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveTab, 250);
  }

  function restoreTab() {
    try {
      const stored = JSON.parse(sessionStorage.getItem(tabKey));
      if (!Array.isArray(stored?.saved)) return null;
      const restored = [];
      for (const data of stored.saved.slice(0, 10)) {
        if (!data?.coachState || !data.memory || !Array.isArray(data.entries) ||
          !["en", "ru"].includes(data.language) || ![1, 2, 3].includes(data.practice?.part) ||
          (data.practice.cueCard && !Array.isArray(data.practice.cueCard.points))) continue;
        const log = document.createDocumentFragment();
        for (const entry of data.entries.slice(-36)) {
          if (typeof entry.text !== "string") continue;
          log.append(entry.student ? makeMessage("student", entry.text) : replyMessage(entry, "talk"));
        }
        restored.push({
          ...data, title: typeof data.title === "string" ? data.title : "", log,
          monologueURL: null, monologueBlob: null, unheardURL: null, prepEnd: null
        });
      }
      chats.push(...restored.filter(chat => chat.title));
      return restored[0] || null;
    } catch { return null; }
  }

  function renderLastInput() {
    const item = byId("coach-heard");
    const detail = currentChat.coachState?.detail ? " · Тема: " + (currentChat.coachState.topic || "") + " («" + currentChat.coachState.detail + "»)" : "";
    item.textContent = currentChat.heard ? "Микрофон услышал «" + currentChat.heard + "»" + detail
      : currentChat.lastInput ? "Ты: «" + currentChat.lastInput + "»" + detail : "";
    item.hidden = !item.textContent;
  }

  function drawHistory() {
    const history = byId("chat-history");
    const items = chats.filter(chat => chat.title).map(chat => {
      const button = document.createElement("button");
      button.type = "button";
      button.title = chat.title;
      button.textContent = chat.title;
      if (chat === currentChat) button.setAttribute("aria-current", "true");
      button.onclick = () => requestChat(chat);
      return button;
    });
    history.replaceChildren(...items);
    byId("chat-history-section").hidden = !items.length;
    byId("history-empty").hidden = !!items.length;
  }

  function switchChat(next) {
    if ((next && next === currentChat) || pending) return;
    haltPlayer();
    const log = byId("talk-messages");
    const draft = byId("talk-answer");
    if (currentChat) {
      byId("monologue-take").open = false;
      byId("unheard-take").open = false;
      currentChat.log.replaceChildren(...log.children);
      currentChat.memory = memory;
      currentChat.draft = draft.value;
    }
    if (!next) {
      next = { title: "", log: document.createDocumentFragment(), memory: null, draft: "", language: "en" };
    }
    pausePreparation();
    currentChat = next;
    memory = next.memory;
    log.replaceChildren(next.log);
    draft.value = next.draft;
    draft.style.height = "";
    for (const id of ["talk-status", "talk-audio-status"]) say(id, "");
    pausePreviews();
    clearLastTake("talk");
    answerTakes.talk.suggestion = null;
    listPhrases(next.phrases || []);
    renderPractice();
    drawHistory();
    lockControls();
    byId("talk-scroll").scrollTop = byId("talk-scroll").scrollHeight;
  }

  function requestChat(chat) {
    if (byId("talk-reset").disabled) return;
    requestedChat = chat || "new";
    if (active()) open();
    else location.hash = "#ielts";
  }

  function active() {
    return (location.hash === "#talk" || coaching()) && !byId("talk").hidden;
  }

  function prepareReferenceVoice() {
    if (byId("coach-voice-preset").value === "nurlan") {
      // Loading the local weights can overlap the time spent reading the
      // question. The playback request handles errors if the voice is needed.
      postJSON("/api/coach/voice/prepare", {}).catch(() => {});
    }
  }

  function isReplyPlaying(text, tone = "neutral") {
    return !!replyPlaying && replyPlaying.text === text && replyPlaying.tone === tone;
  }

  function setReplyPlaying(text = "", tone = "neutral") {
    if (text ? isReplyPlaying(text, tone) : !replyPlaying) return false;
    const previous = replyPlaying?.text;
    replyPlaying = text ? {text, tone} : null;
    byId("coach-replay-label").textContent = text ? "Остановить озвучку" : "Слушать";
    for (const button of byId("talk-messages").querySelectorAll("[data-voice-text]")) {
      if (button.dataset.voiceText !== previous && button.dataset.voiceText !== text) continue;
      const playing = isReplyPlaying(button.dataset.voiceText, button.closest("article").dataset.tone);
      button.textContent = playing ? "Остановить озвучку" : "Слушать";
      button.setAttribute("aria-label", playing ? "Остановить озвучку" : "Слушать ответ «" + button.dataset.voiceText + "»");
    }
    return true;
  }

  function stopReply() {
    haltPlayer();
    afterSpoken();
  }

  function lock({ micActive, recordingBusy, micArea, live }) {
    const blocked = !memory || !!pending;
    const draft = byId("talk-answer").value.trim();
    const button = byId("talk-live");
    button.disabled = !live && (blocked || micActive || recordingBusy);
    button.setAttribute("aria-pressed", String(live));
    button.setAttribute("aria-label", live ? "Остановить разговор" : "Начать голосовой разговор");
    byId("talk-live-label").textContent = live ? "Остановить разговор" : "Начать разговор";
    byId("talk-answer").disabled = blocked || micActive || recordingBusy || live;
    byId("talk-send").disabled = byId("talk-answer").disabled || !draft;
    byId("talk-mic").disabled = blocked || live || recordingBusy || (micActive && micArea !== "talk");
    byId("talk-reset").disabled = !!pending || micActive || recordingBusy || live;
    byId("unheard-edit").disabled = blocked;
    byId("talk-autoplay").disabled = live;
    byId("coach-voice-preset").disabled = live;
    byId("talk-quick-voice").disabled = live;
    for (const button of byId("coach-stage").querySelectorAll("[data-coach-style]")) button.disabled = !!pending;
    byId("coach-replay").hidden = !coaching() || !currentChat?.caption || !!live;
    byId("coach-replay").disabled = blocked || micActive || recordingBusy;
    byId("coach-enroll-save").disabled = enrollmentBusy || blocked || micActive || recordingBusy || live || !answerTakes.talk.russianSample;
    byId("coach-train-last").hidden = !russianMic() || !answerTakes.talk.russianSample;
    for (const b of byId("coach-stage").querySelectorAll("[data-language]")) b.disabled = blocked || micActive || recordingBusy || live;
    for (const button of byId("chat-history").querySelectorAll("button")) button.disabled = byId("talk-reset").disabled;
    for (const button of byId("practice-steps").querySelectorAll("button")) {
      button.disabled = blocked || micActive || recordingBusy || live;
    }
    byId("cue-action").disabled = blocked || recordingBusy || (!!pendingMic && longTurn());
    byId("coach-feedback").disabled = blocked || micActive || recordingBusy || live;
    byId("monologue-submit").disabled = blocked || micActive || recordingBusy || live;
    byId("monologue-text").disabled = byId("monologue-submit").disabled;
    byId("monologue-retry").disabled = byId("monologue-submit").disabled;
    byId("talk-use-suggestion").disabled = blocked || micActive || recordingBusy || live;
    for (const button of byId("talk-messages").querySelectorAll("button")) {
      button.disabled = blocked || micActive || recordingBusy || live;
    }
  }

  function listPhrases(phrases) {
    if (!Array.isArray(phrases)) return;
    byId("talk-phrases").replaceChildren(...phrases.map(text => {
      const li = document.createElement("li");
      li.lang = /[а-яё]/i.test(text) ? "ru" : "en";
      li.textContent = text;
      return li;
    }));
  }

  function replyMessage(reply, area) {
    const article = makeMessage("teacher", reply.text, reply.hint);
    if (area === "talk") article.querySelector(".author").textContent = "Сэм";
    if (reply.voiceText && reply.voiceText !== reply.text) article.dataset.spoken = reply.voiceText;
    if (reply.tone) article.dataset.tone = reply.tone;
    const spoken = reply.voiceText ?? reply.text;
    if (spoken) {
      const listen = document.createElement("button");
      listen.type = "button";
      listen.className = "play";
      listen.textContent = "Слушать";
      listen.setAttribute("aria-label", "Слушать ответ «" + spoken + "»");
      if (area === "talk") listen.dataset.voiceText = spoken;
      listen.onclick = () => {
        if (area === "talk" && isReplyPlaying(spoken, reply.tone)) stopReply();
        else speak(spoken, "talk", area, null, "", reply.tone);
      };
      article.querySelector(".author").append(listen);
    }
    return article;
  }

  function addReply(reply, input = "") {
    if (typeof reply.text !== "string" || !reply.memory || typeof reply.memory !== "object") {
      throw new Error("Приложение не прислало продолжение диалога. Попробуй ещё раз.");
    }
    const log = byId("talk-messages");
    const sameHint = reply.hint && currentChat?.lastHint === reply.hint;
    if (input) {
      currentChat.lastHint = reply.hint;
      log.append(makeMessage("student", input));
      if (!currentChat.title) {
        currentChat.title = input.slice(0, 120);
        chats.unshift(currentChat);
        const removed = chats.splice(24);
        for (const old of removed) {
          if (old.monologueURL) URL.revokeObjectURL(old.monologueURL);
          if (old.unheardURL) URL.revokeObjectURL(old.unheardURL);
        }
        drawHistory();
      }
    }
    if (!reply.listenAgain) {
      log.append(replyMessage(sameHint ? { ...reply, hint: "" } : reply, "talk"));
      currentChat.caption = reply.displayText || reply.text;
      currentChat.spoken = reply.voiceText ?? reply.text;
      currentChat.tone = reply.tone;
      phase("idle", currentChat.caption, reply.tone);
      byId("coach-caption").lang = /[а-яё]/i.test(reply.text) ? "ru" : "en";
    }
    currentChat.coachState = reply.coachState;
    currentChat.chatMode = "ielts";
    setCoachStyle(reply.coachStyle);
    if (reply.language) setLanguage(reply.language);
    if (reply.practice?.phase !== currentChat.practice?.phase || reply.practice?.cueCard?.title !== currentChat.practice?.cueCard?.title) {
      clearInterval(prepTimer);
      currentChat.prepLeft = null;
      currentChat.prepEnd = null;
      if (reply.practice?.phase === "preparation") currentChat.retryLong = false;
    }
    currentChat.practice = reply.practice;
    renderPractice();
    byId("talk-scroll").scrollTop = byId("talk-scroll").scrollHeight;
    currentChat.phrases = reply.voicePhrases;
    memory = reply.memory;
    listPhrases(reply.voicePhrases);
  }

  async function exchange(text = "", live = null, extra = {}, displayText = text) {
    if (!active() || pending) return;
    const isTurn = Boolean(text || extra.skipUnclear);
    if (isTurn && !live && byId("talk-autoplay").checked) unlockTalkOutput();
    const controller = new AbortController();
    pending = controller;
    byId("coach-retry").hidden = true;
    if (live) live.exchange = controller;
    const timer = setTimeout(() => controller.abort(), 20000);
    haltPlayer();
    pausePreviews();
    lockControls();
    say("talk-status", isTurn ? "Собеседник отвечает…" : "Открываем разговор…");
    phase("thinking");
    if (text) {
      currentChat.heard = live && displayText === text ? text : "";
      byId("coach-heard").textContent = currentChat.heard ? "Микрофон услышал «" + text + "»" : "";
      byId("coach-heard").hidden = !currentChat.heard;
    }
    try {
      const path = "/api/coach";
      // Older free chats sometimes already contain exam progress. Ask for the
      // current prompt without adding a user message or replaying the old reply.
      const resumePractice = !isTurn && currentChat.chatMode === "free" && !!memory;
      const postTurn = isTurn || resumePractice;
      const repeatQuestion = currentChat.language === "ru" ? "Повтори вопрос" : "Repeat the question";
      const settings = {language: currentChat.language, chatMode: "ielts", coachStyle};
      const options = postTurn ? {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: resumePractice ? repeatQuestion : text,
          memory: resumePractice ? { ...memory, awaiting: "" } : memory,
          coachState: currentChat.coachState, ...extra, ...settings }), signal: controller.signal
      } : { signal: controller.signal };
      const reply = await (await request(path + (postTurn ? "" : "?" + params(settings)), options)).json();
      if (pending !== controller || !active()) return;
      if (text) currentChat.lastInput = displayText === text ? text : "";
      if (reply.skippedUnclear) {
        currentChat.heard = currentChat.lastInput = "";
        currentChat.editingUnheard = false;
        currentChat.unheardReviewOnly = true;
      } else if (!live && text && currentChat.unheardURL && !currentChat.editingUnheard) {
        currentChat.unheardReviewOnly = true;
      }
      addReply(reply, displayText);
      renderLastInput();
      if (!live && text && byId("talk-answer").value.trim() === text) {
        if (currentChat.editingUnheard) clearUnclearRecording();
        byId("talk-answer").value = "";
        byId("talk-answer").style.height = "";
        answerTakes.talk.suggestion = null;
      }
      say("talk-status", "");
      if (isTurn && !reply.listenAgain && (live || byId("talk-autoplay").checked) && !document.hidden && currentChat.spoken) {
        speak(currentChat.spoken, "talk", "talk", live, "", reply.tone);
      } else {
        phase("idle");
        startPreparation();
        if (reply.listenAgain && live && liveSession === live) {
          live.timer = setTimeout(() => { if (liveSession === live) record("talk", live); }, 250);
        }
      }
      saveTab();
      return true;
    } catch (error) {
      if (pending === controller && active()) {
        const message = controller.signal.aborted ? "Ответ занял слишком много времени. Попробуй ещё раз." : error.message;
        if (live && liveSession === live) stopLive();
        say("talk-status", message, true);
        byId("coach-retry").hidden = !!memory;
      }
    } finally {
      clearTimeout(timer);
      if (live) live.exchange = null;
      if (pending === controller) {
        pending = null;
        lockControls();
        if (!live && text && active() && !byId("talk-answer").disabled && !byId("monologue-take").open) byId("talk-answer").focus();
      }
    }
  }

  function cancelExchange(live) {
    if (!live.exchange || live.exchange !== pending) return;
    pending.abort();
    pending = null;
  }

  function keepUnclearRecording(guess = "") {
    if (!answerTakes.talk.blob) return;
    if (currentChat.unheardURL) URL.revokeObjectURL(currentChat.unheardURL);
    currentChat.unheardURL = URL.createObjectURL(answerTakes.talk.blob);
    currentChat.unheardGuess = guess;
    currentChat.unheardReviewOnly = false;
    currentChat.editingUnheard = false;
    clearLastTake("talk");
    renderPractice();
  }

  function clearUnclearRecording() {
    if (currentChat.unheardURL) URL.revokeObjectURL(currentChat.unheardURL);
    currentChat.unheardURL = null;
    currentChat.unheardGuess = "";
    currentChat.unheardReviewOnly = false;
    currentChat.editingUnheard = false;
    renderPractice();
  }

  function editRecordedDraft() {
    currentChat.editingUnheard = true;
    renderPractice();
  }

  function afterCapture(live, ending, heard) {
    const check = live.check;
    if (!heard || heard.reason === "silence" || ending === "quiet") {
      stopLive("Сэм не услышал речь. Проверь микрофон и начни разговор снова.");
      return;
    }
    const savingAnswer = memory?.awaiting === "teach_answer"
      && !/^(?:cancel|never mind|stop listening|отмена|останови разговор|хватит слушать)[.!]?$/i.test(heard.text || "");
    const canSkip = ["interview", "discussion"].includes(currentChat.practice?.phase)
      && !currentChat.coachState?.goal && !memory?.awaiting;
    let action = VoiceTurn.talkAction(ending, heard, !!check, savingAnswer);
    live.listenHint = "";
    if (action === "excerpt") {
      if (canSkip && currentChat.language === "en" && !memory?.last?.startsWith("You mentioned “")) {
        const excerpt = heard.excerpt.trim();
        keepUnclearRecording(heard.draft || (heard.detailOnly ? "" : heard.text.trim()));
        live.retries = 0;
        const groundedTopic = heard.groundedTopic === true;
        const label = groundedTopic ? "Распознанное слово" : "Распознанный фрагмент";
        exchange(excerpt, live, { partialExcerpt: true, groundedTopic }, label + " · «" + excerpt + "»");
        return;
      }
      action = "clarify";
    }
    if (action === "send" || action === "stop") {
      const text = check && action === "send" ? check.text : heard.text.trim();
      live.check = null;
      live.retries = 0;
      if (/^(?:stop listening|останови разговор|хватит слушать)[.!]?$/i.test(text)) {
        stopLive("Голосовой разговор остановлен.");
      } else {
        const chat = currentChat;
        exchange(text, live, { spokenAnswer: true }).then(accepted => {
          if (accepted && currentChat === chat && chat.unheardURL && !chat.unheardReviewOnly) clearUnclearRecording();
        });
      }
      return;
    }
    if (action === "confirm") {
      keepUnclearRecording(heard.text.trim());
      live.check = { text: heard.text.trim(), language: heard.heardLanguage || currentChat.language };
      live.retries = 0;
      const prompt = live.check.language === "ru"
        ? "Сохранить ответ «" + live.check.text + "»? Скажи да или нет."
        : "Save this answer? " + live.check.text.replace(/([^.!?])$/, "$1.") + " Is that right?";
      speak(prompt, "talk", "talk", live);
      return;
    }
    if (check) {
      live.check = null;
      live.retries = 0;
      if (action !== "replace") {
        stopLive("Не удалось подтвердить сохранение. Можно прослушать запись и исправить текст.");
        return;
      }
      speak(russianMic() ? "Какой ответ ты хочешь сохранить?" : "What answer would you like to save?", "talk", "talk", live);
      return;
    }
    keepUnclearRecording(heard.draft || (heard.detailOnly ? "" : heard.text?.trim()) || "");
    if (++live.retries >= 2) {
      live.retries = 0;
      if (canSkip) exchange("", live, { skipUnclear: true });
      else stopLive("Сэм пока не разобрал ответ. Можно прослушать запись и ввести свои слова.");
      return;
    }
    const firstQuestion = currentChat.practice?.phase === "interview" && currentChat.coachState?.practice?.turn === 0
      && currentChat.coachState.topic === "home" && !currentChat.coachState.goal && !memory?.awaiting;
    const ru = russianMic();
    const move = currentChat.practice?.phase === "interview" && currentChat.coachState?.move;
    const prompts = ru ? {
      reason: "Я не расслышал причину. Почему ты так считаешь?",
      example: "Я пропустил часть примера. Что произошло?",
      compare: "Я не разобрал сравнение. В чём для тебя главное отличие?"
    } : {
      reason: "I missed your reason. What makes you say that?",
      example: "I missed part of your example. What happened?",
      compare: "I missed the comparison. What's the main difference for you?"
    };
    const general = ru
      ? ["Я не расслышал основную мысль. Можешь повторить её?", "Я потерял часть фразы. Скажи ещё раз, я слушаю."]
      : ["I missed your main point. Could you say it again?", "I lost part of that sentence. Could I hear it once more?"];
    const previous = currentChat.lastRepair;
    let prompt = prompts[move] || general[0];
    if (firstQuestion) prompt = russianMic() ? "Я не разобрал ответ. Из какого ты города или страны?"
      : "I didn't catch that. Where are you from?";
    if (prompt === previous) prompt = general.find(line => line !== previous);
    currentChat.lastRepair = prompt;
    speak(prompt, "talk", "talk", live);
  }

  const longTurn = () => currentChat?.practice?.phase === "longTurn";

  function renderPractice() {
    const practice = currentChat.practice || {};
    const preparing = practice.phase === "preparation";
    for (const button of byId("practice-steps").querySelectorAll("[data-part]")) {
      if (Number(button.dataset.part) === (practice.part || 1)) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    }
    const evidence = currentChat.coachState?.practice;
    const completed = practice.phase === "complete";
    byId("coach-feedback").hidden = !completed && !(evidence?.samples?.length || evidence?.longAnswer || evidence?.timing?.speechDetected);
    byId("coach-feedback").textContent = completed ? "Ещё тренировка" : "Разбор ответа";
    byId("talk-answer").maxLength = preparing || longTurn() ? 4000 :
      currentChat.editingUnheard && ["interview", "discussion"].includes(currentChat.practice?.phase) && !currentChat.coachState?.goal ? 3000 : 400;
    byId("talk").classList.toggle("has-cue", preparing || longTurn());
    byId("practice-card").hidden = !(preparing || longTurn());
    const cue = practice.cueCard || {};
    byId("cue-title").textContent = cue.title || "";
    byId("cue-title").lang = /[а-яё]/i.test(cue.title || "") ? "ru" : "en";
    byId("cue-points").replaceChildren(...(cue.points || []).map(point => {
      const item = document.createElement("li");
      item.textContent = point;
      return item;
    }));
    byId("cue-action").textContent = preparing ? "Начать монолог" : "Завершить монолог";
    if (preparing) displayPreparation();
    else byId("cue-clock").textContent = "Монолог · до 2 минут";
    const unclear = byId("unheard-preview");
    byId("unheard-take").hidden = !currentChat.unheardURL;
    byId("unheard-edit").hidden = !!currentChat.unheardReviewOnly;
    if (currentChat.unheardURL && unclear.getAttribute("src") !== currentChat.unheardURL) unclear.src = currentChat.unheardURL;
    else if (!currentChat.unheardURL && unclear.hasAttribute("src")) unclear.removeAttribute("src");
    byId("monologue-take").hidden = !currentChat.monologueURL && !evidence?.timing?.speechDetected;
    byId("monologue-preview").hidden = !currentChat.monologueURL;
    byId("monologue-retry").hidden = !longTurn() || !currentChat.retryLong;
    byId("monologue-form").hidden = !currentChat.coachState?.practice?.timing?.speechDetected;
    const audio = byId("monologue-preview");
    if (currentChat.monologueURL && audio.getAttribute("src") !== currentChat.monologueURL) audio.src = currentChat.monologueURL;
    else if (!currentChat.monologueURL && audio.hasAttribute("src")) audio.removeAttribute("src");
    byId("monologue-text").value = currentChat.monologueDraft || "";
  }

  function displayPreparation() {
    const remaining = currentChat.prepEnd ? (currentChat.prepEnd - Date.now()) / 1000 : currentChat.prepLeft ?? currentChat.practice.preparationSeconds;
    const seconds = Math.max(0, Math.ceil(remaining));
    byId("cue-clock").textContent = "Подготовка · " + Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
    return seconds;
  }

  function pausePreparation() {
    clearInterval(prepTimer);
    prepTimer = null;
    if (currentChat?.prepEnd) {
      currentChat.prepLeft = Math.max(0, (currentChat.prepEnd - Date.now()) / 1000);
      currentChat.prepEnd = null;
    }
  }

  function startPreparation() {
    if (currentChat?.practice?.phase !== "preparation" || document.hidden || !active()) return;
    if (!currentChat.prepEnd) currentChat.prepEnd = Date.now() + (currentChat.prepLeft ?? currentChat.practice.preparationSeconds) * 1000;
    clearInterval(prepTimer);
    prepTimer = setInterval(() => {
      if (displayPreparation() || pending || recordingBusy || recording?.endpoint?.hasSpeech) return;
      pausePreparation();
      sendStageAction();
    }, 250);
  }

  function beforeSpeaking(text) {
    if (currentChat?.practice?.phase === "preparation" && text === currentChat.spoken) pausePreparation();
  }

  function afterSpoken(live = null) {
    phase(live ? "opening" : "idle", live?.check ? undefined : currentChat?.caption);
    if (currentChat?.practice?.phase === "complete" && live) {
      stopLive("Тренировка завершена.");
      return false;
    }
    startPreparation();
    return true;
  }

  function sendStageAction() {
    const live = liveSession?.area === "talk" ? liveSession : null;
    if (live) clearTimeout(live.timer);
    if (recording || pendingMic) stopRecordingWork();
    const preparing = currentChat.practice?.phase === "preparation";
    exchange(preparing ? "I'm ready" : "Finish my answer", live, {}, preparing ? "Начать монолог" : "Завершить монолог");
  }

  async function completeRecording(blob, live, ticket) {
    const chat = currentChat;
    if (chat.monologueBlob !== blob) {
      if (chat.monologueURL) URL.revokeObjectURL(chat.monologueURL);
      chat.monologueBlob = blob;
      chat.monologueURL = URL.createObjectURL(blob);
      chat.monologueDraft = "";
    }
    chat.retryLong = false;
    renderPractice();
    const controller = new AbortController();
    asrRequest = controller;
    const timeout = setTimeout(() => controller.abort(), VoiceTurn.recognitionTimeout(blob.size));
    say("talk-status", "Сэм слушает монолог…");
    try {
      const response = await request("/api/coach/long-turn", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: blob, signal: controller.signal });
      const result = await response.json();
      if (chat !== currentChat || ticket !== micGeneration || !active()) return;
      if (!result.speechDetected) {
        if (live && liveSession === live) endLive();
        say("talk-status", "В монологе не слышно речи. Прослушай запись и попробуй ещё раз.", true);
        return;
      }
      const { durationSeconds, speakingSeconds, longPauses, longestPauseSeconds, spanSeconds, speechDetected } = result;
      const speechTiming = { durationSeconds, speakingSeconds, longPauses, longestPauseSeconds, spanSeconds, speechDetected };
      const spokenText = result.transcriptComplete ? result.transcript || "" : "";
      chat.monologueDraft = spokenText || result.draft || "";
      const accepted = await exchange("Finish my answer", liveSession === live ? live : null, { speechTiming, spokenText }, spokenText || "Монолог · " + Math.round(spanSeconds) + " с");
      if (!accepted) chat.retryLong = true;
    } catch (error) {
      chat.retryLong = true;
      if (ticket === micGeneration) throw new Error("Запись монолога сохранена в этой вкладке. " + error.message);
    } finally {
      if (currentChat === chat) byId("monologue-retry").hidden = !longTurn() || !chat.retryLong;
      clearTimeout(timeout);
      if (asrRequest === controller) asrRequest = null;
    }
  }

  function init() {
    try { setCoachStyle(localStorage.getItem(styleKey)); } catch {}
    for (const button of byId("coach-stage").querySelectorAll("[data-coach-style]")) {
      button.onclick = () => setCoachStyle(button.dataset.coachStyle);
    }
    // Old session snapshots also saved an unchecked default for users who
    // never changed the setting. Only an explicit choice sets this preference.
    try { byId("talk-autoplay").checked = localStorage.getItem(autoplayKey) !== "off"; } catch { }
    byId("coach-retry").onclick = () => exchange();
    byId("coach-feedback").onclick = () => {
      if (currentChat.practice?.phase === "complete") requestChat(null);
      else exchange(currentChat.language === "ru" ? "Разбор ответа" : "Give me feedback", null, {}, "Разбор ответа");
    };
    byId("practice-steps").onclick = event => {
      const part = event.target.closest("[data-part]");
      if (part && !part.disabled && part.getAttribute("aria-current") !== "step") exchange("Start Part " + part.dataset.part, null, {}, "Перейти к Part " + part.dataset.part);
    };
    byId("cue-action").onclick = async () => {
      if (longTurn() && recording?.longTurn) { finishRecording(); return; }
      if (longTurn() && byId("talk-answer").value.trim()) {
        const draft = byId("talk-answer").value.trim();
        if (await exchange(draft) && longTurn()) sendStageAction();
        return;
      }
      sendStageAction();
    };
    byId("unheard-edit").onclick = () => {
      if (liveSession?.area === "talk") stopLive();
      byId("unheard-preview").pause();
      editRecordedDraft();
      const draft = byId("talk-answer");
      if (!draft.value.trim() && currentChat.unheardGuess) {
        draft.value = currentChat.unheardGuess;
        draft.dispatchEvent(new Event("input"));
      }
      say("talk-status", "Проверь реплику в поле и отправь Сэму.");
      byId("talk-answer").focus();
    };
    byId("monologue-retry").onclick = async () => {
      if (byId("monologue-retry").disabled || !currentChat.monologueBlob) return;
      const ticket = ++micGeneration;
      recordingBusy = true;
      lockControls();
      try { await completeRecording(currentChat.monologueBlob, null, ticket); }
      catch (error) { say("talk-status", error.message, true); }
      finally { if (ticket === micGeneration) { recordingBusy = false; lockControls(); } }
    };
    byId("monologue-form").onsubmit = event => {
      event.preventDefault();
      const text = byId("monologue-text").value.trim();
      if (text) exchange(text, null, { longTurnTranscript: true });
    };
    byId("monologue-text").oninput = () => { currentChat.monologueDraft = byId("monologue-text").value; scheduleSave(); };
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) pausePreparation();
      else if (active()) startPreparation();
    });
    byId("talk-form").onsubmit = event => {
      event.preventDefault();
      const text = byId("talk-answer").value.trim();
      if (text && memory) exchange(text, null, currentChat.editingUnheard ? { spokenAnswer: true } : {});
    };
    const draft = byId("talk-answer");
    // A restored tab can outlive the server. Warm the voice while the learner types.
    draft.addEventListener("focus", prepareReferenceVoice, {once:true});
    draft.addEventListener("input", () => {
      draft.style.height = "auto";
      draft.style.height = Math.min(draft.scrollHeight, 100) + "px";
      scheduleSave();
      lockControls();
    });
    draft.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!byId("talk-send").disabled) byId("talk-form").requestSubmit();
      }
    });
    const tools = byId("talk-tools");
    const voice = byId("coach-voice-preset");
    const quickVoice = byId("talk-quick-voice");
    quickVoice.replaceChildren(...Array.from(voice.options, option => option.cloneNode(true)));
    const presetKey = "coach.voice.preset.v2";
    try {
      // Migrate the old Brian default once. Later explicit choices, including Brian, persist.
      const previous = localStorage.getItem("coach.voice.preset") || localStorage.getItem("coach.ru.voice");
      const saved = localStorage.getItem(presetKey) || (previous === "unified" ? null : previous);
      if (Array.from(voice.options).some(option => option.value === saved)) voice.value = saved;
      localStorage.setItem(presetKey, voice.value);
    } catch { /* Keep the selected voice for this tab when storage is unavailable. */ }
    quickVoice.value = voice.value;
    for (const selector of [voice, quickVoice]) {
      selector.onchange = () => {
        voice.value = quickVoice.value = selector.value;
        prepareReferenceVoice();
        try { localStorage.setItem(presetKey, selector.value); } catch {}
      };
    }
    byId("talk-settings").onclick = () => {
      tools.showModal();
      if (coaching()) refreshEnrollment();
    };
    byId("coach-train-last").onclick = () => {
      if (!russianMic() || !answerTakes.talk.russianSample) return;
      if (liveSession?.area === "talk") stopLive("Разговор на паузе.");
      byId("coach-pronunciation").open = true;
      tools.showModal();
      refreshEnrollment();
      byId("coach-enroll-text").focus();
    };
    byId("coach-enroll-form").onsubmit = async event => {
      event.preventDefault();
      const input = byId("coach-enroll-text");
      const text = input.value.trim();
      const sample = answerTakes.talk.russianSample;
      if (!sample || !text || enrollmentBusy || byId("coach-enroll-save").disabled) return;
      enrollmentBusy = true;
      lockControls();
      try {
        const response = await request("/api/coach/pronunciation", {
          method: "POST", body: sample,
          headers: { "Content-Type": "audio/wav", "X-Spoken-Phrase": encodeURIComponent(text) }
        });
        const result = await response.json();
        say("coach-enroll-status", "Сохранено произношение фразы «" + result.text + "».");
        input.value = "";
        await refreshEnrollment();
      } catch (e) { say("coach-enroll-status", e.message, true); }
      finally { enrollmentBusy = false; lockControls(); }
    };
    byId("talk-tools-close").onclick = () => tools.close();
    tools.addEventListener("click", event => {
      if (event.target !== tools) return;
      const rect = tools.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) tools.close();
    });
    byId("talk-reset").onclick = () => requestChat(null);
    byId("coach-replay").onclick = () => {
      if (replyPlaying) stopReply();
      else speak(currentChat.spoken || currentChat.caption, "talk", "talk", null, "", currentChat.tone);
    };
    for (const b of byId("coach-stage").querySelectorAll("[data-language]")) {
      b.onclick = () => {
        if (b.dataset.language === currentChat.language || b.disabled) return;
        exchange(b.dataset.language === "ru" ? "Давай по-русски." : "Let's speak English.");
      };
    }
    byId("coach-history").onclick = () => {
      const show = byId("talk").classList.toggle("show-transcript");
      currentChat.showTranscript = show;
      scheduleSave();
      byId("coach-history").setAttribute("aria-expanded", String(show));
      byId("coach-history").textContent = show ? "Вернуться к учителю" : "Переписка";
      if (show) byId("talk-scroll").scrollTop = byId("talk-scroll").scrollHeight;
    };
    byId("talk-live").onclick = () => {
      if (liveSession?.area === "talk") {
        if (recording?.longTurn) {
          endLive();
          finishRecording();
        } else stopLive("Голосовой разговор остановлен.");
      } else if (active() && !byId("talk-live").disabled && !document.hidden) {
        // A restored chat can resume after the server has restarted.
        if (!russianMic())
          postJSON("/api/coach/listen/prepare", {}).catch(() => {});
        const keepDraft = !!byId("talk-answer").value.trim();
        liveSession = { area: "talk", retries: 0, timer: null, keepDraft };
        const live = liveSession;
        if (longTurn() || !currentChat.spoken) { record("talk", live); return; }
        const Context = window.AudioContext || window.webkitAudioContext;
        try {
          if (Context) { live.context = new Context(); live.context.resume().catch(() => { }); }
        } catch { }
        lockControls();
        speak(currentChat.spoken, "talk", "talk", live, "", currentChat.tone);
      }
    };
    byId("talk-autoplay").onchange = () => {
      const checked = byId("talk-autoplay").checked;
      try { localStorage.setItem(autoplayKey, checked ? "on" : "off"); } catch { }
      if (checked) unlockTalkOutput();
      else if (replyPlaying) stopReply();
    };
  }

  async function refreshEnrollment() {
    try {
      const { phrases } = await (await request("/api/coach/pronunciation")).json();
      byId("coach-enrolled").replaceChildren(...phrases.map(text => {
        const item = document.createElement("li");
        item.append(document.createTextNode(text));
        const del = document.createElement("button");
        del.type = "button";
        del.textContent = "Удалить";
        del.setAttribute("aria-label", "Удалить своё произношение фразы «" + text + "»");
        del.onclick = async () => {
          del.disabled = true;
          try {
            await postJSON("/api/coach/pronunciation/forget", { text });
            item.remove();
            say("coach-enroll-status", "Твой образец удалён.");
          } catch (e) { del.disabled = false; say("coach-enroll-status", e.message, true); }
        };
        item.append(del);
        return item;
      }));
    } catch (e) { say("coach-enroll-status", e.message, true); }
  }

  function leave() {
    opened = false;
    closeTalkOutput();
    pausePreparation();
    saveTab();
    if (byId("talk-tools").open) byId("talk-tools").close();
    pending?.abort();
    say("talk-status", "");
    pending = null;
  }

  async function open() {
    opened = true;
    prepareReferenceVoice();
    byId("coach-pronunciation").hidden = byId("coach-voice-settings").hidden = false;
    const next = requestedChat || (!currentChat ? restoreTab() : null);
    requestedChat = null;
    if (!currentChat || next) switchChat(next === "new" ? null : next);
    const show = !!currentChat.showTranscript;
    byId("talk").classList.toggle("show-transcript", show);
    byId("coach-history").setAttribute("aria-expanded", String(show));
    byId("coach-history").textContent = show ? "Вернуться к учителю" : "Переписка";
    setLanguage(currentChat.language);
    const wasFreeChat = currentChat.chatMode === "free";
    phase("idle", wasFreeChat ? "" : currentChat.caption || "", currentChat.tone || "neutral");
    renderLastInput();
    if (!memory || wasFreeChat) await exchange();
    else { renderPractice(); startPreparation(); scheduleSave(); }
    if (!active() || !forwardedQuestion) return;
    const question = forwardedQuestion;
    forwardedQuestion = "";
    const answer = byId("talk-answer");
    if (answer.value.trim() && answer.value !== question) {
      offerHeardOptions("talk", question, false);
      say("talk-status", "Черновик сохранён. Можешь подставить вопрос из урока.");
    } else {
      answer.value = question;
      say("talk-status", "Вопрос из урока готов к отправке.");
      lockControls();
      answer.focus();
    }
  }
  return {
    init, lock, open, leave, coaching, russianMic, phase, replyMessage, setReplyPlaying, afterCapture, cancelExchange, editRecordedDraft,
    beforeSpeaking, afterSpoken, startPreparation, longTurn, completeRecording, playbackRate: () => currentChat?.coachState?.practice?.playbackRate || 1, isOpen: () => opened, forward(text) { forwardedQuestion = text; },
    listenURL(checking = false) {
      const { topic, move, goal_type, goal_move } = currentChat.coachState || {};
      return "/api/coach/listen?" + params({
        language: checking ? liveSession?.check?.language || currentChat.language : currentChat.language, bilingual: "yes", phase: currentChat.practice?.phase || "", check: checking ? "yes" : "no",
        ...(topic ? { topic, move } : {}), ...(goal_type ? { goal_type, goal_move } : {})
      });
    }
  };
})();
