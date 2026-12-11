"use strict";

const TalkPane = (() => {
  let memory = null;
  let pending = null;
  let forwardedQuestion = "";
  let currentChat = null;
  let requestedChat = null;
  let opened = false;
  let enrollmentBusy = false;
  let replyPlaying = null;
  const guest =
    typeof document !== "undefined" &&
    Boolean(document.documentElement?.hasAttribute?.("data-guest"));
  let coachStyle = "edgy";
  let ieltsHudPart = "part1";
  let ieltsCardIndex = 0;
  let ieltsTimerId = null;
  let ieltsSecondsLeft = 60;
  let requestedMode = null;
  let activeSpeechQueue = null;
  let tempPlaybackRate = null;

  function speakWordWithRate(text, rate = 1, tone = "encouraging") {
    if (isReplyPlaying(text, tone)) {
      stopReply();
      return Promise.resolve();
    }
    try {
      tempPlaybackRate = rate;
      return speak(text, "talk", "talk", null, "", tone, null, true);
    } finally {
      tempPlaybackRate = null;
    }
  }
  const chats = [];
  const normalizeChatMode = mode => mode === "lesson" ? "lesson" : "assistant";
  const wireMode = () => "assistant";
  const effectiveStyle = () => coachStyle;
  const formatTimer = seconds => {
    const mins = Math.floor(Math.max(0, seconds) / 60);
    const secs = Math.max(0, seconds) % 60;
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  };
  function stopIeltsTimer() {
    if (ieltsTimerId) {
      clearInterval(ieltsTimerId);
      ieltsTimerId = null;
    }
    const readout = byId("ielts-timer-readout");
    const stopBtn = byId("ielts-timer-stop");
    if (readout) readout.textContent = formatTimer(ieltsSecondsLeft);
    if (stopBtn) stopBtn.hidden = true;
  }
  function startIeltsTimer(seconds) {
    stopIeltsTimer();
    ieltsSecondsLeft = seconds;
    const readout = byId("ielts-timer-readout");
    const stopBtn = byId("ielts-timer-stop");
    if (readout) readout.textContent = formatTimer(ieltsSecondsLeft);
    if (stopBtn) stopBtn.hidden = false;
    ieltsTimerId = setInterval(() => {
      ieltsSecondsLeft = Math.max(0, ieltsSecondsLeft - 1);
      if (readout) readout.textContent = formatTimer(ieltsSecondsLeft);
      if (ieltsSecondsLeft === 0) {
        stopIeltsTimer();
        say("talk-status", seconds === 60 ? "Подготовка завершена — нажми «2 мин ответ» и говори." : "2 минуты вышли — заверши мысль и отправь ответ.");
      }
    }, 1000);
  }
  const coaching = () => location.hash === "#ielts";
  const russianMic = () => coaching() && currentChat?.language === "ru";
  const phaseLabels = {
    idle: "Микрофон выключен", opening: "Включаю микрофон", listening: "Слушаю", hearing: "Слышу тебя",
    thinking: "Обдумываю ответ", speaking: "Говорю", error: "Разговор на паузе"
  };
  const codeSceneRe = /```|`[^`\n]+`|(?:^|[^\p{L}])(?:code|coding|python|javascript|typescript|react|html|css|sql|bug|debug|function|script|api|server|git|terminal|vscode|код\p{L}*|програм\p{L}*|скрипт\p{L}*|функц\p{L}*|питон\p{L}*|баг\p{L}*|сервер\p{L}*|сайт\p{L}*)(?=$|[^\p{L}])/iu;
  const celebrateSceneRe = /(?:^|[^\p{L}])(?:awesome|great\s+job|well\s+done|perfect|brilliant|excellent|congrats|молодец|отлично|красава|супер|круто|идеально|браво)(?=$|[^\p{L}])/iu;
  const coffeeSceneRe = /(?:^|[^\p{L}])(?:coffee|tea|break|relax|chill|tired|sleep|rest|кофе|чай|перерыв|отдых|устал|расслаб\p{L}*)(?=$|[^\p{L}])/iu;
  const musicSceneRe = /(?:^|[^\p{L}])(?:music|song|sing|melody|audio|podcast|movie|музык\p{L}*|песн\p{L}*|подкаст\p{L}*|аудио\p{L}*|фильм\p{L}*)(?=$|[^\p{L}])/iu;
  const studySceneRe = /(?:^|[^\p{L}])(?:ielts|grammar|vocabulary|pronunciation|tense|past\s+simple|present\s+perfect|essay|band\s*\d|exam|english|study|learn|lesson|word|sentence|translate|mistake|грамматик\p{L}*|времен\p{L}*|артикль\p{L}*|словар\p{L}*|произнош\p{L}*|урок\p{L}*|экзамен\p{L}*|английск\p{L}*|перевод\p{L}*|предложен\p{L}*|учи\p{L}*|изуч\p{L}*|задани\p{L}*)(?=$|[^\p{L}])/iu;
  const ideaSceneRe = /(?:^|[^\p{L}])(?:idea\p{L}*|why|explain\p{L}*|example\p{L}*|tip|hint|brainstorm\p{L}*|suggest\p{L}*|solution\p{L}*|иде\p{L}*|почему|зачем|объясни\p{L}*|пример\p{L}*|совет\p{L}*|подскаж\p{L}*|придумай\p{L}*|предлож\p{L}*|решени\p{L}*|разниц\p{L}*|смысл\p{L}*)(?=$|[^\p{L}])/iu;

  function detectFaceScene(text = "", replyText = "") {
    const sample = `${text || ""}\n${replyText || ""}`.trim();
    if (!sample) return "";
    if (codeSceneRe.test(sample)) return "code";
    if (celebrateSceneRe.test(sample)) return "celebrate";
    if (coffeeSceneRe.test(sample)) return "coffee";
    if (musicSceneRe.test(sample)) return "music";
    if (studySceneRe.test(sample)) return "study";
    if (ideaSceneRe.test(sample)) return "idea";
    return "";
  }

  function setFaceScene(scene = "") {
    if (!coaching()) return;
    const face = byId("coach-face");
    if (scene) face.dataset.scene = scene;
    else face.removeAttribute("data-scene");
  }

  let moodCooldownTimer = null;

  function applyMoodTarget(name, tone) {
    document.documentElement.dataset.samPhase = name || "idle";
    if (tone) document.documentElement.dataset.samTone = tone;
  }

  function phase(name, tone, scene) {
    if (!coaching()) return;
    clearTimeout(moodCooldownTimer);
    const face = byId("coach-face");
    if (name !== "speaking") face.setSpeechLevel?.(null);
    if (name !== "listening" && name !== "hearing") face.setListenLevel?.(null);
    const label = name === "listening" && liveSession?.check ? "Жду подтверждения" : phaseLabels[name];
    if (face.dataset.phase !== name || byId("coach-phase").textContent !== label) {
      face.dataset.phase = name;
      byId("coach-phase").textContent = label;
    }
    if (tone) face.dataset.tone = tone;
    applyMoodTarget(name, tone);
    if (scene !== undefined) setFaceScene(scene);
  }

  function setLanguage(value) {
    currentChat.language = value;
    byId("talk-answer").lang = value;
    const langGroup = byId("coach-lang-group");
    if (langGroup) {
      for (const btn of langGroup.querySelectorAll("[data-coach-lang]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.coachLang === value));
      }
    }
    const guestLang = byId("guest-lesson-lang");
    if (guestLang && (value === "ru" || value === "kk") && guestLang.value !== value) {
      guestLang.value = value;
      try { localStorage.setItem("sam.lesson.supportLang", value); } catch {}
    }
  }

  const tabKey = "sam.ielts.sessions.v1";
  const autoplayKey = "sam.talk.spokenReplies.v1";
  const subsKey = "sam.talk.subtitles.v1";
  const styleKey = "sam.ielts.coachStyle.v1";
  const voiceKey = "sam.ielts.referenceVoice.v1";
  let subtitlesEnabled = true;
  let subtitleSyncToken = 0;
  let subtitleRafId = 0;
  let saveTimer = null;

  function clearSubtitle() {
    subtitleSyncToken++;
    if (subtitleRafId) {
      cancelAnimationFrame(subtitleRafId);
      subtitleRafId = 0;
    }
    const wordEl = byId("coach-subtitle-word");
    if (!wordEl) return;
    wordEl.hidden = true;
    wordEl.textContent = "";
    delete wordEl.dataset.wordKey;
    delete wordEl.dataset.tone;
  }

  function showSubtitleWord(text, tone = "neutral", wordMs = 360, wordKey = "") {
    if (!coaching() || !subtitlesEnabled || !text) {
      const wordEl = byId("coach-subtitle-word");
      if (wordEl && !wordEl.hidden) {
        wordEl.hidden = true;
        wordEl.textContent = "";
        delete wordEl.dataset.wordKey;
      }
      return;
    }
    const stageEl = byId("coach-subtitle-stage");
    const wordEl = byId("coach-subtitle-word");
    if (!stageEl || !wordEl) return;
    stageEl.hidden = false;
    const resolvedKey = wordKey || `${text}:${tone}`;
    if (wordEl.dataset.wordKey === resolvedKey && !wordEl.hidden) return;
    wordEl.dataset.wordKey = resolvedKey;
    wordEl.dataset.tone = tone || "neutral";
    wordEl.lang = /[әғқңөұүһі]/i.test(text) ? "kk" : /[а-яё]/i.test(text) ? "ru" : "en";
    wordEl.style.setProperty("--word-ms", `${Math.max(220, Math.min(920, Math.round(wordMs)))}ms`);
    wordEl.textContent = text;
    wordEl.hidden = false;
    wordEl.style.animation = "none";
    void wordEl.offsetWidth;
    wordEl.style.animation = "";
  }

  function syncClipSubtitles(text, { audio = null, context = null, start = 0, playerEl = null, signal = null, tone = "neutral" } = {}) {
    if (!coaching() || !text || typeof VoiceTurn?.subtitleTimeline !== "function") return;
    const token = ++subtitleSyncToken;
    if (subtitleRafId) {
      cancelAnimationFrame(subtitleRafId);
      subtitleRafId = 0;
    }
    const samples = audio?.numberOfChannels >= 1 ? audio.getChannelData(0) : null;
    const sampleRate = audio?.sampleRate || 24000;
    let duration = audio ? audio.duration : (Number.isFinite(playerEl?.duration) ? playerEl.duration : 0);
    let timeline = duration > 0 ? VoiceTurn.subtitleTimeline(text, duration, samples, sampleRate) : [];
    let lastShownIdx = -1;
    let sawAudio = Boolean(audio);

    const updateWordForElapsed = (elapsed) => {
      const wordEl = byId("coach-subtitle-word");
      if (!subtitlesEnabled || !timeline.length) {
        if (wordEl && !wordEl.hidden) wordEl.hidden = true;
        return;
      }
      if (elapsed < -0.02) return;
      const activeIdx = timeline.findIndex(item => elapsed >= item.start && elapsed <= item.end);
      if (activeIdx !== -1) {
        if (activeIdx !== lastShownIdx) {
          lastShownIdx = activeIdx;
          const entry = timeline[activeIdx];
          showSubtitleWord(entry.text, tone, (entry.end - entry.start) * 1000, `${token}:${activeIdx}:${entry.text}`);
        }
        return;
      }
      const prevEnd = lastShownIdx !== -1 ? (timeline[lastShownIdx]?.end ?? 0) : 0;
      if (lastShownIdx !== -1 && elapsed > prevEnd + 0.14 && wordEl && !wordEl.hidden) {
        wordEl.hidden = true;
      }
    };

    const step = () => {
      subtitleRafId = 0;
      if (token !== subtitleSyncToken || signal?.aborted || !coaching()) return;
      if (audio && context) {
        const elapsed = context.currentTime - start;
        if (elapsed > duration + 0.06) {
          clearSubtitle();
          return;
        }
        updateWordForElapsed(elapsed);
        subtitleRafId = requestAnimationFrame(step);
        return;
      }

      if (playerEl) {
        if (!duration && Number.isFinite(playerEl.duration) && playerEl.duration > 0) {
          duration = playerEl.duration;
          timeline = VoiceTurn.subtitleTimeline(text, duration, null, sampleRate);
        }
        const elapsed = Number(playerEl.currentTime) || 0;
        if (elapsed > 0.01) sawAudio = true;
        if (playerEl.ended || (sawAudio && playerEl.paused && !playerEl.currentSrc)) {
          clearSubtitle();
          return;
        }
        updateWordForElapsed(elapsed);
        subtitleRafId = requestAnimationFrame(step);
      }
    };

    subtitleRafId = requestAnimationFrame(step);
  }

  function setCoachStyle(value) {
    if ((value !== "edgy" && value !== "standard") || value === coachStyle) return;
    coachStyle = value;
    for (const button of document.querySelectorAll("[data-coach-style]")) {
      button.setAttribute("aria-pressed", String(button.dataset.coachStyle === value));
    }
    try { localStorage.setItem(styleKey, value); } catch { }
  }

  const currentKey = "sam.ielts.current.v2";
  let storageReady = false;
  let restoration;
  let openSequence = 0;

  function storageNotice() {
    const notice = byId("chat-save-status");
    notice.hidden = false;
    notice.textContent = "Не удалось сохранить историю в этом браузере. Проверь свободное место и разрешения сайта.";
    say("talk-status", notice.textContent, true);
  }

  function selectChat(id) {
    try {
      sessionStorage.setItem(currentKey, id);
      localStorage.setItem(currentKey, id);
    } catch { /* The transcript itself is stored in IndexedDB. */ }
  }

  function recordOf(chat) {
    return {
      id: chat.id, updatedAt: Date.now(), title: chat.title, entries: chat.entries.slice(),
      memory: chat === currentChat ? memory : chat.memory, coachState: chat.coachState,
      chatMode: normalizeChatMode(chat.chatMode), practice: chat.practice, language: chat.language,
      spoken: chat.spoken, tone: chat.tone, voiceBeats: chat.voiceBeats, draft: chat.draft,
      lessonId: chat.lessonId, lesson: chat.lesson, lessonInviteClosed: chat.lessonInviteClosed,
      pendingLessonTurn: chat.pendingLessonTurn, repairTurn: chat.repairTurn,
      showTranscript: chat.showTranscript, lastRepair: chat.lastRepair,
      phrases: chat.phrases, lastHint: chat.lastHint
    };
  }

  function saveTab(closing = false) {
    clearTimeout(saveTimer);
    const chat = currentChat;
    if (!chat || !memory) return;
    chat.draft = byId("talk-answer").value;
    if (!chat.title && !chat.draft && !chats.includes(chat)) return;
    if (!chats.includes(chat)) { chats.unshift(chat); drawHistory(); }
    const record = recordOf(chat);
    chat.updatedAt = record.updatedAt;
    if (!storageReady) {
      try {
        sessionStorage.setItem(tabKey, JSON.stringify({ saved: [record, ...chats.filter(c => c !== chat).map(recordOf)] }));
      } catch { /* The visible notice also covers a full fallback store. */ }
      storageNotice();
      return;
    }
    if (!chat.title) {
      selectChat(chat.draft ? chat.id : "new");
      drawHistory();
    }
    let clearClosing;
    if (closing) {
      try { clearClosing = ChatHistory.keepClosing(record, chat.alternateId); }
      catch { /* IndexedDB can still finish the pending transaction. */ }
    }
    const alternateId = chat.alternateId;
    return ChatHistory.put(record, alternateId).then(id => {
      chat.persisted = true;
      try { ChatHistory.finishDraft(record, alternateId); } catch { /* The main save has committed. */ }
      clearClosing?.();
      if (chat.id === record.id && id !== record.id) {
        chat.id = id;
        chat.alternateId = crypto.randomUUID();
        if (currentChat === chat) selectChat(id);
      }
    }).catch(storageNotice);
  }

  function scheduleSave() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveTab, 180);
  }

  function saveDraft() {
    const chat = currentChat;
    if (!chat || !memory) return;
    chat.draft = byId("talk-answer").value;
    selectChat(chat.id);
    // Chrome can quit without delivering pagehide or running a debounce timer.
    // An existing chat needs just its draft and the identity of the last turn.
    try { ChatHistory.keepDraft(chat, chat.persisted ? undefined : recordOf(chat)); }
    catch { storageNotice(); }
    scheduleSave();
  }

  function validChat(data) {
    return data?.coachState && data.memory && Array.isArray(data.entries) &&
      ["en", "ru", "kk"].includes(data.language) && [1, 2, 3].includes(data.practice?.part) &&
      (!data.practice.cueCard || Array.isArray(data.practice.cueCard.points));
  }

  function needsInterview(chat) {
    return !!chat?.practice && (chat.practice.phase !== "interview" ||
      chat.coachState?.practice?.phase !== "interview");
  }

  async function restoreTab() {
    let legacy = [], stored = [], activeId;
    try {
      const saved = JSON.parse(sessionStorage.getItem(tabKey))?.saved;
      if (Array.isArray(saved)) {
        legacy = saved.filter(validChat).map((chat, i) => ({
          ...chat, id: chat.id || crypto.randomUUID(), updatedAt: chat.updatedAt ?? Date.now() - i
        }));
        if (legacy.length) sessionStorage.setItem(tabKey, JSON.stringify({ saved: legacy }));
      }
      activeId = sessionStorage.getItem(currentKey) || localStorage.getItem(currentKey);
    } catch { /* Old or unavailable tab storage should not hide durable chats. */ }
    try {
      await ChatHistory.open();
      try { await ChatHistory.recoverClosing(); } catch { storageNotice(); }
      stored = await ChatHistory.all();
      const ids = new Set(stored.map(c => c.id));
      for (const chat of legacy) {
        if (!ids.has(chat.id)) {
          await ChatHistory.put(chat, chat.id);
          stored.push(chat);
        }
      }
      try { stored = await ChatHistory.recoverDrafts(stored); } catch { storageNotice(); }
      storageReady = true;
      if (legacy.length) {
        activeId = legacy[0].id;
        sessionStorage.removeItem(tabKey);
      }
    } catch { storageNotice(); }
    if (!storageReady) stored.push(...legacy.filter(c => !stored.some(s => s.id === c.id)));
    const restored = stored.filter(validChat).sort((a, b) => b.updatedAt - a.updatedAt).map(data => ({
      ...ChatHistory.restoreComposer(data), entries: data.entries.filter(e => typeof e?.text === "string"),
      title: typeof data.title === "string" ? data.title : "",
      showTranscript: Boolean(data.title && data.showTranscript === true),
      alternateId: crypto.randomUUID(), persisted: storageReady
    }));
    chats.push(...restored.filter(c => c.title || c.draft));
    return restored.find(c => c.id === activeId) || (activeId === "new" ? null : chats[0]);
  }

  function drawHistory() {
    const history = byId("chat-history");
    const items = chats.filter(chat => chat.title || chat.draft).map(chat => {
      const button = document.createElement("button");
      button.type = "button";
      button.title = chat.title || chat.draft;
      button.textContent = button.title.slice(0, 120);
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
      byId("unheard-take").open = false;
      saveTab();
      currentChat.memory = memory;
      currentChat.draft = draft.value;
    }
    if (!next) {
      next = { id: crypto.randomUUID(), alternateId: crypto.randomUUID(), title: "", entries: [], memory: null, draft: "", language: "ru", chatMode: "assistant", showTranscript: false };
    }
    next.chatMode = normalizeChatMode(next.chatMode);
    currentChat = next;
    memory = next.memory;
    const transcript = document.createDocumentFragment();
    for (const entry of next.entries) transcript.append(entry.student ? studentMessage(entry) : replyMessage(entry, "talk"));
    log.replaceChildren(transcript);
    selectChat(next.title || next.draft ? next.id : "new");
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
    if (!liveSession) {
      const recent = (next.entries || []).slice(-2).map(entry => entry.text || "").join("\n");
      phase("idle", "neutral", detectFaceScene(next.draft, recent));
    }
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

  function voiceUrl(path, rate = 1, dynamicReply = false) {
    const query = { preset: byId("coach-voice-preset").value };
    if (rate !== 1) query.rate = rate;
    if (dynamicReply) query.dialogue = "yes";
    return path + "?" + params(query);
  }

  function prepareReferenceVoice() {
    // Warm up while the learner reads. Playback reports any error to the user.
    postJSON(voiceUrl("/api/coach/voice/prepare"), {}).catch(() => { });
  }

  function isReplyPlaying(text, tone = "neutral") {
    return !!replyPlaying && replyPlaying.text === text && replyPlaying.tone === tone;
  }

  function setReplyPlaying(text = "", tone = "neutral") {
    if (text ? isReplyPlaying(text, tone) : !replyPlaying) return false;
    const previous = replyPlaying?.text;
    replyPlaying = text ? { text, tone } : null;
    byId("coach-stop-voice").hidden = !text;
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
    byId("talk-mic") && (byId("talk-mic").disabled = blocked || live || recordingBusy || (micActive && micArea !== "talk") || Boolean((pendingMic || recording)?.holdToken));
    const holdBtn = byId("talk-hold");
    if (holdBtn) {
      const holdingThis = Boolean((pendingMic || recording)?.holdToken);
      holdBtn.disabled = !holdingThis && (blocked || live || recordingBusy || micActive);
    }
    byId("talk-reset").disabled = !!pending || micActive || recordingBusy || live;
    byId("unheard-edit").disabled = blocked;
    byId("talk-autoplay").disabled = live;
    byId("coach-voice-preset").disabled = live;
    for (const button of document.querySelectorAll("[data-coach-style],[data-chat-mode]")) button.disabled = !!pending;
    byId("coach-enroll-save").disabled = enrollmentBusy || blocked || micActive || recordingBusy || live || !answerTakes.talk.russianSample;
    byId("coach-train-last").hidden = !russianMic() || !answerTakes.talk.russianSample;
    for (const button of byId("chat-history").querySelectorAll("button")) button.disabled = byId("talk-reset").disabled;
    byId("coach-feedback").disabled = blocked || micActive || recordingBusy || live;
    byId("talk-use-suggestion").disabled = blocked || micActive || recordingBusy || live;
    for (const button of byId("talk-messages").querySelectorAll("button")) {
      button.disabled = button.dataset.micEdit === "yes" ? blocked || recordingBusy :
        button.dataset.drillRecording === "yes" ? false : (blocked || micActive || recordingBusy || live);
    }
  }

  function listPhrases(phrases) {
    if (!Array.isArray(phrases)) return;
    byId("talk-phrases").replaceChildren(...phrases.map(text => {
      const li = document.createElement("li");
      li.lang = /[әғқңөұүһі]/i.test(text) ? "kk" : /[а-яё]/i.test(text) ? "ru" : "en";
      li.textContent = text;
      return li;
    }));
  }

  function renderNativeUpgradeCard(article, entry) {
    let card = article.querySelector(".native-upgrade-card");
    const data = entry?.nativeUpgrade;
    if (!data || !entry.nativeUpgradeOpen) {
      if (card) card.hidden = true;
      return;
    }
    if (!card) {
      card = document.createElement("div");
      card.className = "native-upgrade-card";
      article.append(card);
    }
    card.hidden = false;
    card.replaceChildren();

    const addVariant = (badge, phrase) => {
      if (!phrase) return;
      const row = document.createElement("div");
      row.className = "native-upgrade-row";
      const tag = document.createElement("span");
      tag.className = "native-upgrade-tag";
      tag.textContent = badge;
      const text = document.createElement("span");
      text.className = "native-upgrade-text";
      text.lang = "en";
      text.textContent = phrase;
      const listen = document.createElement("button");
      listen.type = "button";
      listen.className = "play native-upgrade-play";
      listen.textContent = "Слушать";
      listen.setAttribute("aria-label", `Слушать вариант: ${phrase}`);
      listen.onclick = () => {
        if (isReplyPlaying(phrase, "encouraging")) stopReply();
        else speak(phrase, "talk", "talk", null, "", "encouraging", null, true);
      };
      row.append(tag, text, listen);
      card.append(row);
    };

    addVariant("Разговорный", data.casual);
    addVariant("C1 / IELTS", data.advanced);

    if (Array.isArray(data.corrections) && data.corrections.length) {
      const fixes = document.createElement("ul");
      fixes.className = "native-upgrade-fixes";
      for (const fix of data.corrections.slice(0, 4)) {
        if (!fix?.wrong && !fix?.rule) continue;
        const li = document.createElement("li");
        li.textContent = fix.wrong && fix.right
          ? `❌ ${fix.wrong} → ✅ ${fix.right}${fix.rule ? ` — ${fix.rule}` : ""}`
          : String(fix.rule || fix.wrong || "");
        fixes.append(li);
      }
      if (fixes.childElementCount) card.append(fixes);
    }
    if (data.note) {
      const note = document.createElement("p");
      note.className = "native-upgrade-note";
      note.textContent = data.note;
      card.append(note);
    }
  }

  function highlightPronunciationText(utteranceNode, text, report, onSelectWord = null) {
    const weak = Array.isArray(report?.weakWords) ? report.weakWords : [];
    if (!utteranceNode || !weak.length || !text) return;
    const weakMap = new Map();
    for (const item of weak) {
      if (item?.word) weakMap.set(item.word.toLowerCase(), item);
    }
    if (!weakMap.size) return;
    const frag = document.createDocumentFragment();
    const re = /[A-Za-z]+(?:'[A-Za-z]+)?/g;
    let cursor = 0;
    let match;
    let matchedAny = false;
    while ((match = re.exec(text)) !== null) {
      if (match.index > cursor) frag.append(document.createTextNode(text.slice(cursor, match.index)));
      const word = match[0];
      const item = weakMap.get(word.toLowerCase());
      if (item) {
        matchedAny = true;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "pron-hl";
        btn.dataset.issue = item.issueType || "clarity";
        btn.textContent = word;
        btn.title = `${item.ipa || item.phonemeHint || "произношение"} · ${item.score}/100 — нажми для разбора`;
        btn.onclick = () => {
          onSelectWord?.(item);
          speakWordWithRate(item.word, 1, "encouraging");
        };
        frag.append(btn);
      } else {
        frag.append(document.createTextNode(word));
      }
      cursor = match.index + word.length;
    }
    if (!matchedAny) return;
    if (cursor < text.length) frag.append(document.createTextNode(text.slice(cursor)));
    utteranceNode.replaceChildren(frag);
  }

  function wirePronDrillButton(btn, { targetPhrase, targetWord, idleLabel, repeatLabel, hasResult, onComplete }) {
    const syncLabel = () => {
      btn.dataset.drillRecording = "";
      btn.setAttribute("aria-pressed", "false");
      btn.textContent = hasResult() ? repeatLabel : idleLabel;
    };
    syncLabel();
    btn.onclick = async () => {
      if (btn.dataset.drillRecording === "yes") {
        await finishRecording(false);
        return;
      }
      btn.dataset.drillRecording = "yes";
      btn.setAttribute("aria-pressed", "true");
      btn.textContent = "⏹ Стоп и проверить";
      await record("talk", null, false, {
        onRecordedBlob: async (blob) => {
          if (!blob) {
            syncLabel();
            lockControls();
            return;
          }
          btn.dataset.drillRecording = "";
          btn.setAttribute("aria-pressed", "false");
          btn.disabled = true;
          btn.textContent = "⏳ Проверяю…";
          try {
            const resp = await request(
              "/api/coach/pronunciation/drill?target=" + encodeURIComponent(targetPhrase),
              { method: "POST", headers: { "Content-Type": "audio/wav" }, body: blob }
            );
            const data = await resp.json();
            const nextRep = data?.pronunciationReport;
            const key = (targetWord || "").toLowerCase();
            const matched = Array.isArray(nextRep?.words)
              ? nextRep.words.find(w => (w.word || "").toLowerCase() === key)
              : null;
            onComplete({
              score: matched?.score ?? nextRep?.overallScore,
              recognizedText: data?.recognizedText || "",
              note: nextRep ? "" : "Запись слишком короткая или тихая — попробуй ещё раз.",
            });
            saveTab();
            say("talk-status", "");
          } catch (error) {
            say("talk-status", error?.message || "Не удалось проверить отработку.", true);
          } finally {
            syncLabel();
            lockControls();
          }
        },
      });
      if (!recording && !pendingMic) {
        syncLabel();
        lockControls();
      }
    };
  }

  function renderPronunciationChip(article, entry) {
    const report = entry?.pronunciationReport;
    if (!report || typeof report.overallScore !== "number") return null;
    const box = document.createElement("div");
    box.className = "pronunciation-chip";
    const head = document.createElement("div");
    head.className = "pronunciation-chip-head";
    const wpmText = report.wpm ? ` · ${report.wpm} WPM` : "";
    head.textContent = `🎯 Произношение: ${report.overallScore}/100${wpmText}`;
    box.append(head);

    const wordCardHost = document.createElement("div");
    let activeWordItem = (report.weakWords && report.weakWords[0]) || (report.wordSuggestions?.[0]
      ? {
          word: report.wordSuggestions[0].suggested,
          ipa: report.wordSuggestions[0].ipa,
          ruGuide: report.wordSuggestions[0].ruGuide,
          soundTips: report.wordSuggestions[0].soundTips,
          tip: report.wordSuggestions[0].reason,
        }
      : null);

    function renderWordCard(item) {
      wordCardHost.replaceChildren();
      if (!item?.word) return;
      activeWordItem = item;
      const card = document.createElement("div");
      card.className = "pron-word-card";

      const row = document.createElement("div");
      row.className = "pron-word-head";
      const title = document.createElement("strong");
      title.lang = "en";
      title.textContent = item.word;
      row.append(title);
      if (item.ipa) {
        const ipa = document.createElement("span");
        ipa.className = "pron-ipa";
        ipa.textContent = item.ipa;
        row.append(ipa);
      }
      if (item.ruGuide) {
        const guide = document.createElement("span");
        guide.className = "pron-ru-guide";
        guide.textContent = `[${item.ruGuide}]`;
        row.append(guide);
      }
      if (item.syllableCount > 1 && item.stressedSyllable) {
        const syl = document.createElement("span");
        syl.className = "pronunciation-tip";
        syl.textContent = `${item.syllableCount} сл., ударный ${item.stressedSyllable}-й`;
        row.append(syl);
      }
      card.append(row);

      const notes = [...new Set([...(Array.isArray(item.soundTips) ? item.soundTips : []), ...(item.tip ? [item.tip] : [])])];
      for (const noteText of notes.slice(0, 2)) {
        const p = document.createElement("p");
        p.className = "pronunciation-tip";
        p.textContent = noteText;
        card.append(p);
      }

      const actions = document.createElement("div");
      actions.className = "pron-drill-row";
      const playNorm = document.createElement("button");
      playNorm.type = "button";
      playNorm.className = "pron-drill-btn";
      playNorm.textContent = "🔊 1.0x";
      playNorm.onclick = () => speakWordWithRate(item.word, 1, "encouraging");

      const playSlow = document.createElement("button");
      playSlow.type = "button";
      playSlow.className = "pron-drill-btn";
      playSlow.textContent = "🐢 0.72x";
      playSlow.title = "Медленно и чётко по слогам";
      playSlow.onclick = () => speakWordWithRate(item.word, 0.72, "encouraging");

      const wordDrillBtn = document.createElement("button");
      wordDrillBtn.type = "button";
      wordDrillBtn.className = "pron-drill-btn";
      const wordResEl = document.createElement("div");
      const wordKey = item.word.toLowerCase();
      const renderWordRes = () => {
        const res = entry.wordDrillResults?.[wordKey];
        if (!res) { wordResEl.hidden = true; return; }
        wordResEl.hidden = false;
        const ok = typeof res.score === "number" && res.score >= 82;
        wordResEl.className = ok ? "pron-drill-result" : "pron-drill-result needs-work";
        wordResEl.textContent = typeof res.score === "number"
          ? `${typeof res.prevScore === "number" ? `Было ${res.prevScore} → Стало ` : ""}${res.score}/100${ok ? " · Закреплено!" : " · Повтори ещё разок"}`
          : (res.note || "Повтори чуть громче.");
      };
      renderWordRes();
      wirePronDrillButton(wordDrillBtn, {
        targetPhrase: item.word,
        targetWord: item.word,
        idleLabel: `🎤 Повторить «${item.word}»`,
        repeatLabel: `🎤 Ещё «${item.word}»`,
        hasResult: () => Boolean(entry.wordDrillResults?.[wordKey]),
        onComplete: (res) => {
          entry.wordDrillResults = { ...(entry.wordDrillResults || {}), [wordKey]: { ...res, prevScore: item.score } };
          renderWordRes();
        },
      });
      actions.append(playNorm, playSlow, wordDrillBtn);
      card.append(actions, wordResEl);
      wordCardHost.append(card);
    }

    if (Array.isArray(report.weakWords) && report.weakWords.length) {
      const row = document.createElement("div");
      row.className = "pronunciation-words";
      for (const item of report.weakWords.slice(0, 5)) {
        if (!item?.word) continue;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "pronunciation-word-btn";
        const issueBadge = item.phonemeHint ? ` · ${item.phonemeHint}` : "";
        btn.textContent = `🔊 ${item.word}${issueBadge} (${item.score})`;
        btn.title = item.tip || "Открыть разбор и озвучку слова";
        btn.onclick = () => {
          renderWordCard(item);
          speakWordWithRate(item.word, 1, "encouraging");
        };
        row.append(btn);
      }
      if (row.childElementCount) box.append(row);
    }

    if (Array.isArray(report.wordSuggestions) && report.wordSuggestions.length) {
      for (const sug of report.wordSuggestions) {
        if (!sug?.suggested) continue;
        const sugBox = document.createElement("div");
        sugBox.className = "pron-suggest-box";
        const label = document.createElement("span");
        label.textContent = `Послышалось «${sug.spoken}» — возможно, вы имели в виду «${sug.suggested}»${sug.ipa ? ` ${sug.ipa}` : ""}?`;
        const learnBtn = document.createElement("button");
        learnBtn.type = "button";
        learnBtn.className = "pron-drill-btn";
        learnBtn.textContent = `Как сказать «${sug.suggested}»`;
        learnBtn.onclick = () => {
          renderWordCard({
            word: sug.suggested,
            ipa: sug.ipa,
            ruGuide: sug.ruGuide,
            soundTips: sug.soundTips,
            tip: sug.reason,
          });
          speakWordWithRate(sug.suggested, 0.72, "encouraging");
        };
        sugBox.append(label, learnBtn);
        box.append(sugBox);
      }
    }

    if (activeWordItem) {
      renderWordCard(activeWordItem);
      box.append(wordCardHost);
    } else if (report.tip) {
      const tip = document.createElement("p");
      tip.className = "pronunciation-tip";
      tip.textContent = report.tip;
      box.append(tip);
    }

    const drill = report.drill;
    if (drill?.drillPhrase) {
      const drillBox = document.createElement("div");
      drillBox.className = "pronunciation-drill";

      const titleRow = document.createElement("div");
      titleRow.className = "pron-drill-row";
      const label = document.createElement("span");
      label.textContent = `🗣️ Отработка во фразе (${drill.issueLabel || "чёткость"}): `;
      const phraseEl = document.createElement("span");
      phraseEl.className = "pron-drill-phrase";
      phraseEl.lang = "en";
      phraseEl.textContent = drill.drillPhrase;
      titleRow.append(label, phraseEl);
      drillBox.append(titleRow);

      const btnRow = document.createElement("div");
      btnRow.className = "pron-drill-row";

      const listenBtn = document.createElement("button");
      listenBtn.type = "button";
      listenBtn.className = "pron-drill-btn";
      listenBtn.textContent = "🔊 Послушать";
      listenBtn.onclick = () => speakWordWithRate(drill.drillPhrase, 1, "encouraging");

      const drillBtn = document.createElement("button");
      drillBtn.type = "button";
      drillBtn.className = "pron-drill-btn";
      const resultEl = document.createElement("div");
      const renderDrillResult = () => {
        const res = entry.drillResult;
        if (!res) { resultEl.hidden = true; return; }
        resultEl.hidden = false;
        const ok = typeof res.score === "number" && res.score >= 78;
        resultEl.className = ok ? "pron-drill-result" : "pron-drill-result needs-work";
        if (typeof res.score !== "number") {
          resultEl.textContent = res.note || "Скажи фразу чуть громче и чётче.";
          return;
        }
        const diff = typeof res.prevScore === "number" ? `Было ${res.prevScore} → Стало ` : "Результат: ";
        const tail = ok ? " · Чисто!" : ` · Попробуй выделить «${drill.targetWord || drill.issueLabel}»`;
        resultEl.textContent = `${diff}${res.score}/100${tail}`;
      };
      renderDrillResult();
      wirePronDrillButton(drillBtn, {
        targetPhrase: drill.drillPhrase,
        targetWord: drill.targetWord,
        idleLabel: "🎤 Повторить фразу",
        repeatLabel: "🎤 Повторить ещё раз",
        hasResult: () => Boolean(entry.drillResult),
        onComplete: (res) => {
          entry.drillResult = { ...res, prevScore: drill.previousScore };
          renderDrillResult();
        },
      });

      btnRow.append(listenBtn, drillBtn);
      drillBox.append(btnRow, resultEl);
      box.append(drillBox);
    }
    article.append(box);
    return renderWordCard;
  }

  function studentMessage(entry) {
    const text = entry?.text || "";
    const article = makeMessage("student", text);
    if (entry.microphone) {
      const label = document.createElement("span");
      label.className = "mic-transcript-label";
      label.textContent = entry.micDisputed ? "Ошибка микрофона · снято с учёта" : "Распознано с микрофона";
      article.querySelector(".utterance").before(label);
      if (!entry.micDisputed) {
        const edit = document.createElement("button");
        edit.type = "button";
        edit.className = "native-upgrade-btn";
        edit.textContent = "Я сказал другое";
        edit.dataset.micEdit = "yes";
        edit.onclick = () => disputeRecording(entry, article, edit);
        label.append(" ", edit);
      }
    }
    if (entry.micDisputed) return article;
    const selectWord = renderPronunciationChip(article, entry);
    highlightPronunciationText(article.querySelector(".utterance"), text, entry?.pronunciationReport, selectWord);
    if (text.trim().length >= 2) {
      const actions = document.createElement("div");
      actions.className = "student-actions";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "native-upgrade-btn";
      const syncLabel = () => {
        btn.textContent = entry.nativeUpgrade && entry.nativeUpgradeOpen
          ? "Скрыть варианты"
          : "✨ Как сказал бы носитель";
      };
      syncLabel();
      btn.onclick = async () => {
        if (entry.nativeUpgrade) {
          entry.nativeUpgradeOpen = !entry.nativeUpgradeOpen;
          syncLabel();
          renderNativeUpgradeCard(article, entry);
          saveTab();
          return;
        }
        btn.disabled = true;
        btn.textContent = "Подбираю…";
        try {
          const response = await request("/api/english/native-upgrade", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
          });
          entry.nativeUpgrade = await response.json();
          entry.nativeUpgradeOpen = true;
          renderNativeUpgradeCard(article, entry);
          saveTab();
        } catch (error) {
          say("talk-status", error?.message || "Не удалось подобрать вариант.", true);
        } finally {
          btn.disabled = false;
          syncLabel();
        }
      };
      actions.append(btn);
      article.append(actions);
    }
    if (entry?.nativeUpgrade && entry.nativeUpgradeOpen) renderNativeUpgradeCard(article, entry);
    return article;
  }

  function replyMessage(reply, area) {
    const article = makeMessage("teacher", reply.text, reply.hint);
    if (area === "talk") article.querySelector(".author").textContent = "Сэм";
    if (reply.micDisputed) {
      article.querySelector(".utterance").textContent = "Разбор снят из-за ошибки микрофона.";
      return article;
    }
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
        else speak(spoken, "talk", area, null, "", reply.tone, reply.voiceBeats, !!reply.dialogueEngine);
      };
      article.querySelector(".author").append(listen);
    }
    if (reply.criteria && typeof reply.criteria === "object") {
      const grid = document.createElement("div");
      grid.className = "talk-scorecard-criteria";
      for (const item of Object.values(reply.criteria)) {
        if (!item || typeof item !== "object") continue;
        const box = document.createElement("div");
        box.className = "talk-scorecard-item";
        const head = document.createElement("strong");
        const title = document.createElement("span");
        title.textContent = item.label || "";
        const band = document.createElement("span");
        const val = Number(item.band);
        band.textContent = Number.isFinite(val) ? `Band ${val.toFixed(1)}` : "";
        head.append(title, band);
        const note = document.createElement("div");
        note.textContent = item.note || "";
        box.append(head, note);
        grid.append(box);
      }
      if (grid.childElementCount) article.append(grid);
    }
    if (entry.ieltsCard && typeof entry.ieltsCard === "object") {
      const cue = document.createElement("div");
      cue.className = "lesson-ielts-card";
      const cueHead = document.createElement("div");
      cueHead.className = "lesson-ielts-head";
      cueHead.textContent = `IELTS Part 2 · ${entry.ieltsCard.title || "Cue Card"}`;
      const cuePrompt = document.createElement("p");
      cuePrompt.lang = "en";
      cuePrompt.textContent = entry.ieltsCard.prompt || "";
      cue.append(cueHead, cuePrompt);
      if (Array.isArray(entry.ieltsCard.bullets) && entry.ieltsCard.bullets.length) {
        const ul = document.createElement("ul");
        for (const bullet of entry.ieltsCard.bullets) {
          const li = document.createElement("li");
          li.lang = "en";
          li.textContent = bullet;
          ul.append(li);
        }
        cue.append(ul);
      }
      article.append(cue);
    }
    if (area === "talk" && Array.isArray(entry.suggestedTopics) && entry.suggestedTopics.length) {
      const picks = document.createElement("div");
      picks.className = "lesson-topic-picks";
      const label = document.createElement("div");
      label.className = "lesson-topic-label";
      label.textContent = "Быстрый выбор темы или своя идея:";
      const grid = document.createElement("div");
      grid.className = "lesson-topic-grid";
      for (const topic of entry.suggestedTopics) {
        if (!topic || !topic.id || !topic.title) continue;
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "lesson-topic-btn";
        const badge = document.createElement("span");
        badge.className = "lesson-topic-badge";
        badge.textContent = topic.badge || "";
        const title = document.createElement("strong");
        title.textContent = topic.title;
        chip.append(badge, title);
        chip.onclick = () => selectLessonTopic({ topicId: topic.id });
        grid.append(chip);
      }
      const form = document.createElement("form");
      form.className = "lesson-custom-topic";
      const input = document.createElement("input");
      input.type = "text";
      input.maxLength = 120;
      input.placeholder = "Своя тема (например: собеседование, переезд, кино)…";
      input.setAttribute("aria-label", "Своя тема урока");
      const go = document.createElement("button");
      go.type = "submit";
      go.className = "lesson-custom-go";
      go.textContent = "Выбрать";
      form.onsubmit = event => {
        event.preventDefault();
        const val = input.value.trim();
        if (val) selectLessonTopic({ customTopic: val });
      };
      form.append(input, go);
      picks.append(label, grid, form);
      article.append(picks);
    }
    if (Array.isArray(reply.sources)) {
      const links = document.createElement("ul");
      links.className = "reply-sources";
      links.setAttribute("aria-label", "Источники");
      for (const source of reply.sources) {
        if (typeof source?.title !== "string" || !source.title.trim() || typeof source.url !== "string") continue;
        let url;
        try { url = new URL(source.url); } catch { continue; }
        if (url.protocol !== "https:" || url.port || url.username || url.password ||
          !["ru.wikipedia.org", "en.wikipedia.org", "kk.wikipedia.org", "www.wikidata.org", "ielts.org"].includes(url.hostname)) continue;
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = url.href;
        link.textContent = source.title;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        item.append(link);
        links.append(item);
      }
      if (links.childElementCount) article.append(links);
    }
    return article;
  }

  function addReply(reply, input = "", contextText = input, willSpeak = false, studentExtra = null) {
    if (typeof reply.text !== "string" || !reply.memory || typeof reply.memory !== "object") {
      throw new Error("Приложение не прислало продолжение диалога. Попробуй ещё раз.");
    }
    const log = byId("talk-messages");
    const sameHint = reply.hint && currentChat?.lastHint === reply.hint;
    if (!input && reply.lesson && (!currentChat.title || currentChat.title.startsWith("Урок английского"))) {
      currentChat.title = reply.lesson.topic && reply.lesson.topic !== "English conversation"
        ? `Урок · ${reply.lesson.topic}`.slice(0, 90)
        : "Урок английского · " + byId("guest-lesson-level").value;
      selectChat(currentChat.id);
    }
    if (input) {
      currentChat.lastHint = reply.hint;
      const lessonUpgrade = reply.nativeUpgrade || reply.lesson?.nativeUpgrade;
      const studentEntry = {
        student: true,
        text: input,
        contextText,
        microphone: studentExtra?.microphone === true,
        lessonTurnId: studentExtra?.lessonTurnId, lessonId: studentExtra?.lessonId,
        ...(studentExtra?.pronunciationReport ? { pronunciationReport: studentExtra.pronunciationReport } : {}),
        ...(lessonUpgrade ? { nativeUpgrade: lessonUpgrade, nativeUpgradeOpen: true } : {}),
      };
      currentChat.entries.push(studentEntry);
      log.append(studentMessage(studentEntry));
      if (!currentChat.title) {
        currentChat.title = input.slice(0, 120);
        if (!chats.includes(currentChat)) chats.unshift(currentChat);
        selectChat(currentChat.id);
        drawHistory();
      }
    }
    if (!reply.listenAgain && reply.text) {
      const isOpener = !input && currentChat.entries.length === 0;
      const entry = {
        student: false, lessonTurnId: studentExtra?.lessonTurnId, text: reply.text, hint: sameHint ? "" : reply.hint,
        voiceText: reply.voiceText, tone: reply.tone, voiceBeats: reply.voiceBeats, sources: reply.sources,
        dialogueEngine: reply.dialogueEngine,
        ...(reply.criteria ? { criteria: reply.criteria } : {}),
        ...(isOpener && Array.isArray(reply.lesson?.suggestedTopics) && !reply.lesson?.topicId ? { suggestedTopics: reply.lesson.suggestedTopics } : {}),
        ...(reply.lesson?.ieltsCard ? { ieltsCard: reply.lesson.ieltsCard } : {}),
      };
      currentChat.entries.push(entry);
      log.append(replyMessage(entry, "talk"));
      currentChat.spoken = reply.voiceText ?? reply.text;
      currentChat.tone = reply.tone;
      currentChat.voiceBeats = reply.voiceBeats;
      if (willSpeak && reply.voiceBeats?.length) phase("thinking", "neutral");
      else phase("idle", reply.tone);
    } else if (!reply.listenAgain) {
      currentChat.spoken = "";
      currentChat.tone = reply.tone || "neutral";
      currentChat.voiceBeats = null;
      phase("idle", currentChat.tone);
    }
    currentChat.coachState = reply.coachState;
    currentChat.chatMode = normalizeChatMode(currentChat.chatMode);
    if (currentChat.chatMode !== "ielts") setCoachStyle(reply.coachStyle);
    if (reply.language) setLanguage(reply.language);
    currentChat.practice = reply.practice;
    renderPractice();
    if (currentChat.entries.length > 0 && currentChat.showTranscript === true) showTranscript(true);
    byId("talk-scroll").scrollTop = byId("talk-scroll").scrollHeight;
    currentChat.phrases = reply.voicePhrases;
    memory = reply.memory;
    listPhrases(reply.voicePhrases);
  }

  function turnBody(text, extra, turnMemory = memory, contextText = text) {
    const { microphone, ...wireExtra } = extra;
    return JSON.stringify({
      text, memory: turnMemory || {}, coachState: currentChat.coachState,
      history: ChatHistory.turnContext(currentChat.entries, contextText), autoLanguage: true, webSelection: "browser",
      sessionId: currentChat?.id || "",
      ...wireExtra, language: currentChat.language, chatMode: wireMode(currentChat), coachStyle: effectiveStyle(currentChat)
    });
  }

  // Compute a disposable reply for a spoken turn. Chat entries,
  // lesson state, audio playback and external lookups wait for final capture.
  function prepareReply(heard, live, controller) {
    if (currentChat?.chatMode === "lesson" || !active() || liveSession !== live || live.check || pending || document.hidden || !coaching() ||
      memory?.awaiting || currentChat.practice?.phase !== "interview" ||
      !heard.source?.startsWith("local-whisper-") || heard.firstPass !== true || VoiceTurn.talkAction("pause", heard, false) !== "send") return;
    const text = heard.text.trim();
    // Questions inside a story are common. The preview endpoint defers web
    // lookups, and only an identical final recording and chat can claim it.
    const body = turnBody(text, { spokenAnswer: true, voiceCues: heard.voiceCues });
    const prepared = { body, chat: currentChat, live, controller, claimed: false };
    const signal = controller.signal;
    prepared.reply = request("/api/coach?preview=yes", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body, signal
    }).then(response => response.json()).then(reply => {
      if (signal.aborted || liveSession !== live || !active() || currentChat !== prepared.chat || document.hidden ||
        !reply.dialogueEngine || reply.dialogueEngine === "local-fallback") return null;
      const spoken = reply.voiceText ?? reply.text;
      if (spoken && !reply.voiceBeats?.length && !reply.listenAgain) {
        const tone = reply.tone || "neutral";
        const rate = reply.coachState?.practice?.playbackRate || 1;
        const url = voiceUrl("/api/coach/voice", rate, true);
        const part = VoiceTurn.referenceVoiceParts(spoken, tone, true)[0];
        if (part) prepared.clip = { url, part, tone, result: loadCoachClip(url, part, tone, signal).catch(() => null) };
      }
      return reply;
    }).catch(() => null);
    return prepared;
  }

  async function exchange(text = "", live = null, extra = {}, displayText = text, preview = null) {
    if (!active() || pending) return;
    const isTurn = Boolean(text || extra.skipUnclear || extra.pronunciationTrial);
    if (isTurn && !live && !extra.microphone) {
      currentChat.showTranscript = true;
      showTranscript(true);
    }
    if (isTurn && !live && byId("talk-autoplay").checked) unlockTalkOutput();
    const controller = new AbortController();
    pending = controller;
    byId("coach-retry").hidden = true;
    if (live) live.exchange = controller;
    let timer = setTimeout(() => controller.abort(), guest || currentChat.chatMode === "lesson" ? 90000 : 35000);
    const bumpTimer = () => {
      clearTimeout(timer);
      timer = setTimeout(() => controller.abort(), 35000);
    };
    haltPlayer();
    pausePreviews();
    lockControls();
    say("talk-status", isTurn ? "Сэм думает…" : "Подключаемся…");
    phase("thinking", "neutral", isTurn ? detectFaceScene(displayText || text) : "");
    let speechQueue = null;
    let optimisticStudent = null;
    let streamingArticle = null;
    try {
      const path = "/api/coach";
      // Resume a retired exam stage without inserting a learner turn or speaking its old instructions.
      const resumePractice = !isTurn && needsInterview(currentChat) && !!memory;
      const postTurn = isTurn || resumePractice;
      const uiMode = normalizeChatMode(currentChat?.chatMode);
      const serverMode = wireMode(currentChat);
      const repeatQuestion = currentChat.language === "ru" ? "Повтори вопрос" : "Repeat the question";
      const settings = { language: currentChat.language, chatMode: serverMode, coachStyle: effectiveStyle(currentChat) };
      const requestBody = postTurn ? turnBody(resumePractice ? repeatQuestion : text, extra,
        resumePractice ? { ...(memory || {}), awaiting: "" } : (memory || {}), text) : null;
      const options = postTurn ? {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: requestBody, signal: controller.signal
      } : { signal: controller.signal };

      let reply = null;
      // Clarifications use the streaming conversation with the current task in history.
      // Only submitted exercise answers go to the progress ledger.
      const asksForHelp = isTurn && !currentChat.repairTurn && VoiceTurn.isLessonQuestion(text);
      if (uiMode === "lesson" && !asksForHelp) {
        const chat = currentChat;
        const repair = chat.repairTurn;
        const sessionId = repair?.lessonId || (chat.lessonId ||= crypto.randomUUID());
        const microphone = extra.microphone === true;
        let turn = chat.pendingLessonTurn;
        if (isTurn && (!turn || turn.text !== text || turn.sessionId !== sessionId || turn.microphone !== microphone)) {
          turn = chat.pendingLessonTurn = { text, sessionId, microphone, turnId: crypto.randomUUID() };
          saveTab();
        }
        if (microphone && displayText) {
          chat.showTranscript = true;
          showTranscript(true);
          optimisticStudent = makeMessage("student", displayText);
          byId("talk-messages").append(optimisticStudent);
          byId("talk-scroll").scrollTop = byId("talk-scroll").scrollHeight;
        }
        const repairIndex = repair ? chat.entries.findIndex(e => e.student && e.lessonTurnId === repair.id) : -1;
        const entries = repairIndex < 0 ? chat.entries : chat.entries.slice(0, repairIndex);
        reply = await lessonRequest(isTurn ? "turn" : "open", {
          ...(isTurn ? {
            ...turn,
            ...(chat.lesson?.topic ? { topic: chat.lesson.topic } : {}),
            ...(chat.lesson?.scenarioPrompt ? { scenarioPrompt: chat.lesson.scenarioPrompt } : {}),
          } : { sessionId }), coachStyle,
          ...(isTurn && extra.pronunciationReport ? { pronunciationReport: extra.pronunciationReport } : {}),
          history: ChatHistory.turnContext(entries, text).slice(-10)
        }, controller.signal);
        if (pending !== controller || !active() || chat !== currentChat) return;
        optimisticStudent?.remove();
        optimisticStudent = null;
        if (isTurn) extra = { ...extra, lessonTurnId: turn.turnId, lessonId: sessionId };
        chat.lesson = reply.lesson;
        chat.pendingLessonTurn = null;
        chat.repairTurn = null;
        renderLessonProgress(reply.progress);
      }
      let streamedAudio = false;
      const isCueEval = uiMode === "ielts" && (ieltsHudPart === "part2" || ieltsHudPart === "part3")
        && isTurn && Boolean(text.trim()) && !extra.skipUnclear && !extra.pronunciationTrial;
      if (isCueEval && window.EnglishTrainer) {
        const curriculum = await EnglishTrainer.getCurriculum().catch(() => null);
        const cards = curriculum?.speakingCards || [];
        const card = cards.length ? cards[ieltsCardIndex % cards.length] : null;
        const promptText = ieltsHudPart === "part2"
          ? (card?.prompt || "IELTS Speaking Part 2 long turn")
          : (card?.part3 || "IELTS Speaking Part 3 discussion");
        const evalRes = await request("/api/english/evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: promptText, answer: text.trim(), mode: ieltsHudPart === "part2" ? "part2" : "writing" }),
          signal: controller.signal,
        });
        const evaluated = await evalRes.json();
        const lines = [evaluated.scoreLabel, evaluated.summary];
        if (evaluated.corrections?.length) lines.push("Исправления:\n• " + evaluated.corrections.join("\n• "));
        if (evaluated.improvedVersion) lines.push("Вариант Band 8–9:\n" + evaluated.improvedVersion);
        reply = {
          text: lines.filter(Boolean).join("\n\n"),
          hint: "",
          voiceText: evaluated.improvedVersion || evaluated.summary,
          tone: "encouraging",
          memory,
          coachState: currentChat.coachState,
          coachStyle: effectiveStyle(currentChat),
          language: "en",
          practice: currentChat.practice,
          voicePhrases: currentChat.phrases || [],
        };
      }
      const canStream = !reply && (serverMode === "assistant" || serverMode === "tutor") && isTurn && !extra.skipUnclear && !extra.pronunciationTrial && !extra.partialExcerpt
        && !extra.longTurnTranscript && (!preview || !preview.claimed);
      if (canStream && typeof createCoachSpeechQueue === "function") {
        const log = byId("talk-messages");
        if (displayText) {
          optimisticStudent = studentMessage({
            student: true,
            text: displayText,
            ...(extra.pronunciationReport ? { pronunciationReport: extra.pronunciationReport } : {}),
          });
          log.append(optimisticStudent);
        }
        streamingArticle = document.createElement("article");
        streamingArticle.className = "message teacher streaming";
        const author = document.createElement("div");
        author.className = "author";
        author.textContent = "Сэм";
        const utterance = document.createElement("div");
        utterance.className = "utterance";
        streamingArticle.append(author, utterance);
        log.append(streamingArticle);
        if (currentChat.showTranscript === true) showTranscript(true);
        const scroll = byId("talk-scroll");
        scroll.scrollTop = scroll.scrollHeight;

        const wantsAudio = !document.hidden && (live || byId("talk-autoplay").checked);
        const rate = currentChat.coachState?.practice?.playbackRate || 1;
        if (wantsAudio) {
          speechQueue = createCoachSpeechQueue({ rate, live, initialTone: "neutral", dynamicReply: true });
          activeSpeechQueue = speechQueue;
        }

        const response = await fetch(wantsAudio ? "/api/coach/stream?readAloud=yes" : "/api/coach/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: requestBody,
          signal: controller.signal,
          cache: "no-store",
        });
        const contentType = response.headers.get("content-type") || "";
        if (response.ok && contentType.includes("text/event-stream") && response.body) {
          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let rawBuf = "";
          let textBuf = "";
          let rafId = 0;
          let streamTone = "encouraging";
          const flushRender = () => {
            rafId = 0;
            utterance.lang = /[әғқңөұүһі]/i.test(textBuf) ? "kk" : /[а-яё]/i.test(textBuf) ? "ru" : "en";
            utterance.textContent = textBuf;
            scroll.scrollTop = scroll.scrollHeight;
          };
          const handleFrame = frame => {
            let event = "message";
            const dataLines = [];
            for (const line of frame.split("\n")) {
              if (line.startsWith("event:")) event = line.slice(6).trim();
              else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
            }
            if (!dataLines.length) return;
            const payload = JSON.parse(dataLines.join("\n"));
            if (event === "language" && ["kk", "ru", "en"].includes(payload)) {
              setLanguage(payload);
            } else if (event === "tone") {
              streamTone = payload;
              streamingArticle.dataset.tone = payload;
              const face = byId("coach-face");
              if (face) face.dataset.tone = payload;
              document.documentElement.dataset.samTone = payload;
              speechQueue?.setTone(payload);
            } else if (event === "delta") {
              textBuf += payload;
              say("talk-status", "");
              setFaceScene(detectFaceScene(displayText || text, textBuf));
              if (!rafId) rafId = requestAnimationFrame(flushRender);
            } else if (event === "sentence" && payload?.voiceText) {
              if (["ru", "kk", "en"].includes(payload.language)) setLanguage(payload.language);
              if (speechQueue) {
                streamedAudio = true;
                speechQueue.push(payload.voiceText, streamTone);
              }
            } else if (event === "done") {
              reply = payload;
            } else if (event === "error") {
              throw new Error(payload?.error || "Ошибка потока ответа.");
            }
          };
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            bumpTimer();
            rawBuf += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
            let sep;
            while ((sep = rawBuf.indexOf("\n\n")) !== -1) {
              const frame = rawBuf.slice(0, sep);
              rawBuf = rawBuf.slice(sep + 2);
              if (frame.trim()) handleFrame(frame);
            }
          }
          if (rawBuf.trim()) handleFrame(rawBuf);
          if (rafId) cancelAnimationFrame(rafId);
        }
        if (!reply) {
          streamingArticle.remove();
          streamingArticle = null;
          optimisticStudent?.remove();
          optimisticStudent = null;
          speechQueue?.abort();
          speechQueue = null;
          streamedAudio = false;
        }
      }

      if (!reply) {
        if (VoiceTurn.claimReply(preview, currentChat, live, options.body, controller.signal)) {
          reply = await preview.reply;
        }
        if (!reply) {
          reply = await (await request(path + (postTurn ? "" : "?" + params(settings)), options)).json();
          if (!postTurn && uiMode === "free" && !reply.text) {
            reply.text = reply.language === "ru"
              ? "Привет! Я Сэм. Пиши или говори по-русски либо по-английски — я автоматически подстроюсь под твой язык и помогу."
              : "Hi! I'm Sam, your English conversation partner. Tell me about your day, a hobby, or any topic — I'll chat naturally and help upgrade your phrasing.";
            reply.voiceText = reply.text;
          }
        }
      }
      if (postTurn && reply.webLookup) {
        const url = new URL(reply.webLookup);
        if (!["https://ru.wikipedia.org", "https://en.wikipedia.org"].includes(url.origin) || url.pathname !== "/w/api.php") {
          throw new Error("Неизвестный адрес источника.");
        }
        say("talk-status", "Ищу источник…");
        let pageId = null;
        try {
          const result = await fetch(url, {
            credentials: "omit", referrerPolicy: "no-referrer",
            signal: AbortSignal.any([controller.signal, AbortSignal.timeout(3500)])
          });
          if (result.ok) pageId = (await result.json()).query?.search?.[0]?.pageid ?? null;
        } catch (error) {
          if (controller.signal.aborted) throw error;
        }
        if (pending !== controller || !active()) return;
        const body = { ...JSON.parse(options.body), webSelection: pageId || "server" };
        reply = await (await request(path, { ...options, body: JSON.stringify(body) })).json();
      }
      if (pending !== controller || !active()) return;
      if (reply.skippedUnclear) {
        currentChat.editingUnheard = false;
        currentChat.unheardReviewOnly = true;
      } else if (!live && text && currentChat.unheardURL && !currentChat.editingUnheard) {
        currentChat.unheardReviewOnly = true;
      }
      const contextText = reply.aside || extra.partialExcerpt || extra.skipUnclear || extra.pronunciationTrial ? null : text;
      const willSpeak = (isTurn || uiMode === "lesson") && !reply.listenAgain && (live || byId("talk-autoplay").checked) &&
        !document.hidden && (reply.voiceText ?? reply.text);
      if (!willSpeak && preview?.claimed) preview.controller.abort();

      if (streamingArticle) {
        if (displayText) {
          currentChat.lastHint = reply.hint;
          const studentEntry = {
            student: true,
            microphone: extra.microphone === true,
            text: displayText,
            contextText,
            ...(extra.pronunciationReport ? { pronunciationReport: extra.pronunciationReport } : {}),
          };
          currentChat.entries.push(studentEntry);
          if (optimisticStudent) optimisticStudent.replaceWith(studentMessage(studentEntry));
          if (!currentChat.title) {
            currentChat.title = displayText.slice(0, 120);
            if (!chats.includes(currentChat)) chats.unshift(currentChat);
            selectChat(currentChat.id);
            drawHistory();
          }
        }
        const entry = {
          student: false, text: reply.text, hint: "",
          voiceText: reply.voiceText, tone: reply.tone, voiceBeats: reply.voiceBeats, sources: reply.sources,
          dialogueEngine: reply.dialogueEngine
        };
        currentChat.entries.push(entry);
        const completed = replyMessage(entry, "talk");
        streamingArticle.replaceWith(completed);
        streamingArticle = null;
        optimisticStudent = null;
        currentChat.spoken = reply.voiceText ?? reply.text;
        currentChat.tone = reply.tone;
        currentChat.voiceBeats = reply.voiceBeats;
        currentChat.coachState = reply.coachState;
        currentChat.chatMode = normalizeChatMode(currentChat.chatMode);
        if (currentChat.chatMode !== "ielts") setCoachStyle(reply.coachStyle);
        if (reply.language) setLanguage(reply.language);
        currentChat.practice = reply.practice;
        renderPractice();
        byId("talk-scroll").scrollTop = byId("talk-scroll").scrollHeight;
        currentChat.phrases = reply.voicePhrases;
        memory = reply.memory;
        listPhrases(reply.voicePhrases);
      } else {
        addReply(reply, displayText, contextText, willSpeak, extra);
      }

      if (!live && text && byId("talk-answer").value.trim() === text) {
        if (currentChat.editingUnheard) clearUnclearRecording();
        byId("talk-answer").value = "";
        byId("talk-answer").style.height = "";
        answerTakes.talk.suggestion = null;
      }
      const turnScene = isTurn ? detectFaceScene(displayText || text, reply.text) : "";
      setFaceScene(turnScene);
      say("talk-status", "");
      if (streamedAudio && speechQueue) {
        speechQueue.finish(currentChat.spoken, reply.tone);
      } else if (willSpeak) {
        speechQueue?.abort();
        speak(currentChat.spoken, "talk", "talk", live, "", reply.tone, currentChat.voiceBeats, !!reply.dialogueEngine,
          preview?.claimed ? preview : null);
      } else {
        speechQueue?.abort();
        phase("idle", reply.tone || "neutral", turnScene);
        if (isTurn && !byId("talk-autoplay").checked && currentChat?.showTranscript !== true) {
          say("talk-status", "Без звука: ответ сохранён в «Переписка».");
        }
        if (reply.listenAgain && live && liveSession === live) {
          live.timer = setTimeout(() => { if (liveSession === live) record("talk", live); }, 250);
        }
      }
      saveTab();
      return true;
    } catch (error) {
      streamingArticle?.remove();
      optimisticStudent?.remove();
      speechQueue?.abort();
      if (pending === controller && active()) {
        const message = controller.signal.aborted ? "Ответ занял слишком много времени. Попробуй ещё раз." : error.message;
        if (live && liveSession === live) stopLive();
        if (extra.microphone && currentChat.chatMode === "lesson" && !byId("talk-answer").value.trim()) {
          byId("talk-answer").value = text;
          answerTakes.talk.reading = {text};
          saveTab();
        }
        say("talk-status", message, true);
        byId("coach-retry").hidden = !!memory && !needsInterview(currentChat);
      }
    } finally {
      clearTimeout(timer);
      if (speechQueue && speechQueue === activeSpeechQueue) activeSpeechQueue = null;
      if (live) live.exchange = null;
      if (pending === controller) {
        pending = null;
        lockControls();
        if (!live && text && active() && !byId("talk-answer").disabled) byId("talk-answer").focus();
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

  function openUnheardDraft() {
    if (liveSession?.area === "talk") stopLive();
    byId("unheard-preview").pause();
    const draft = byId("talk-answer");
    if (!draft.value.trim()) {
      editRecordedDraft();
      if (currentChat.unheardGuess) {
        draft.value = currentChat.unheardGuess;
        draft.dispatchEvent(new Event("input"));
      }
    }
    say("talk-status", draft.value.trim()
      ? "Проверь реплику в поле и отправь Сэму."
      : "Можешь написать ответ или снова начать разговор с этого же вопроса.");
    draft.focus();
  }

  function finishPronunciation(result, live = null) {
    return exchange("", live, { pronunciationTrial: result.pronunciationTrial, spokenAnswer: true },
      currentChat.language === "ru" ? "Запись слова client" : "Pronunciation practice · client");
  }

  function afterCapture(live, ending, heard) {
    const check = live.check;
    if (heard?.pronunciationTrial && !check) {
      live.retries = 0;
      finishPronunciation(heard, live);
      return;
    }
    if (!heard || heard.reason === "silence" || ending === "quiet") {
      stopLive("Сэм не услышал речь. Проверь микрофон и начни разговор снова.");
      return;
    }
    const savingAnswer = memory?.awaiting === "teach_answer"
      && !/^(?:cancel|never mind|stop listening|отмена|останови разговор|хватит слушать)[.!]?$/i.test(heard.text || "");
    const canSkip = currentChat.practice?.phase === "interview"
      && !currentChat.coachState?.goal && !memory?.awaiting;
    const followingStory = coachStyle === "edgy" || !!currentChat.coachState?.practice?.dialogue;
    let action = currentChat?.chatMode === "lesson" && !check && heard.text?.trim()
      ? "send" : VoiceTurn.talkAction(ending, heard, !!check, savingAnswer);
    live.listenHint = "";
    if (action === "excerpt") {
      if (canSkip && (heard.heardLanguage || currentChat.language) === "en" && !memory?.last?.startsWith("You mentioned “")) {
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
        const voiceCues = check ? check.voiceCues : heard.voiceCues;
        const pronunciationReport = check ? check.pronunciationReport : heard.pronunciationReport;
        exchange(
          text,
          live,
          { microphone: true, spokenAnswer: true, voiceCues, ...(pronunciationReport ? { pronunciationReport } : {}) },
          text,
          heard?.preparedReply
        ).then(accepted => {
          if (accepted && currentChat === chat && chat.unheardURL && !chat.unheardReviewOnly) clearUnclearRecording();
        });
      }
      return;
    }
    if (action === "confirm") {
      keepUnclearRecording(heard.text.trim());
      live.check = {
        text: heard.text.trim(),
        language: heard.heardLanguage || currentChat.language,
        voiceCues: heard.voiceCues,
        pronunciationReport: heard.pronunciationReport,
      };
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
    const ru = heard.heardLanguage ? heard.heardLanguage === "ru" : russianMic();
    if (++live.retries === 2) {
      const retry = ru
        ? "Я всё ещё не расслышал. Попробуй сказать главную мысль одним предложением."
        : "I still couldn't catch that. Could you give me your main point in one sentence?";
      speak(retry, "talk", "talk", live);
      return;
    }
    if (live.retries > 2) {
      live.retries = 0;
      openUnheardDraft();
      return;
    }
    const firstQuestion = !currentChat.coachState?.practice?.dialogue &&
      currentChat.practice?.phase === "interview" && currentChat.coachState?.practice?.turn === 0
      && currentChat.coachState.topic === "home" && !currentChat.coachState.goal && !memory?.awaiting;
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
    let prompt = followingStory ? general[0] : prompts[move] || general[0];
    if (firstQuestion) prompt = ru ? "Я не разобрал ответ. Из какого ты города или страны?"
      : "I didn't catch that. Where are you from?";
    if (prompt === previous) prompt = general.find(line => line !== previous);
    currentChat.lastRepair = prompt;
    speak(prompt, "talk", "talk", live);
  }

  async function renderIeltsHud() {
    const mode = normalizeChatMode(currentChat?.chatMode);
    for (const btn of document.querySelectorAll("[data-chat-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.chatMode === mode));
    }
    const styleGroup = byId("coach-style-group");
    if (styleGroup) styleGroup.hidden = false;

    const answer = byId("talk-answer");
    if (answer) {
      answer.placeholder = mode === "lesson" ? "Ответь на английском или зажми микрофон…" : "Напиши Сэму или зажми микрофон…";
    }

    const hud = byId("ielts-hud");
    if (!hud) return;
    hud.hidden = mode !== "ielts";
    if (mode !== "ielts") return;

    for (const btn of hud.querySelectorAll("[data-ielts-part]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.ieltsPart === ieltsHudPart));
    }
    const cardBox = byId("ielts-card-box");
    cardBox.hidden = ieltsHudPart === "part1";
    if (ieltsHudPart === "part1") return;

    const data = window.EnglishTrainer ? await EnglishTrainer.getCurriculum().catch(() => null) : null;
    const cards = data?.speakingCards || [];
    if (!cards.length) {
      byId("ielts-cue-title").textContent = ieltsHudPart === "part2" ? "IELTS Part 2 · Cue Card" : "IELTS Part 3 · Дискуссия";
      byId("ielts-cue-prompt").textContent = "Describe an important experience and explain what changed after it.";
      byId("ielts-cue-bullets").replaceChildren();
      return;
    }
    const card = cards[ieltsCardIndex % cards.length];
    const isPart2 = ieltsHudPart === "part2";
    byId("ielts-cue-title").textContent = isPart2 ? `IELTS Part 2 · ${card.title}` : `IELTS Part 3 · ${card.title}`;
    byId("ielts-cue-prompt").textContent = isPart2 ? card.prompt : card.part3;
    const bullets = byId("ielts-cue-bullets");
    bullets.hidden = !isPart2;
    bullets.replaceChildren(...(isPart2 ? card.bullets.map(text => {
      const li = document.createElement("li");
      li.lang = "en";
      li.textContent = text;
      return li;
    }) : []));
    byId("ielts-cue-tip").textContent = isPart2
      ? "Формула Band 8–9: Past → Present → Future (1 мин подготовка, 2 мин ответ)."
      : "Совет для Part 3: обозначь позицию → приведи причину → добавь пример и контраргумент.";
    const timersEl = cardBox.querySelector(".ielts-timers");
    if (timersEl) timersEl.hidden = !isPart2;
  }

  let lessonGuest = "";
  let progressRevision = 0;
  function lessonGuestId() {
    if (!lessonGuest) {
      try { lessonGuest = localStorage.getItem("sam.lesson.guest") || ""; } catch {}
      if (!lessonGuest) {
        lessonGuest = crypto.randomUUID();
        try { localStorage.setItem("sam.lesson.guest", lessonGuest); } catch {}
      }
    }
    return lessonGuest;
  }

  async function lessonRequest(action, fields = {}, signal) {
    const langSel = byId("guest-lesson-lang");
    const response = await request("/api/lesson/" + action, {
      method: "POST", headers: { "Content-Type": "application/json" }, signal,
      body: JSON.stringify({
        guestId: lessonGuestId(),
        level: byId("guest-lesson-level").value,
        supportLanguage: langSel?.value || currentChat?.language || "ru",
        ...fields
      })
    });
    return response.json();
  }

  function renderLessonProgress(progress, cache = true) {
    if (!progress || !Array.isArray(progress.words) || !Array.isArray(progress.mistakes)) return;
    progressRevision++;
    if (cache) {
      try { localStorage.setItem("sam.lesson.progress." + lessonGuestId(), JSON.stringify(progress)); } catch {}
    }
    byId("lesson-totals").textContent = `Уроков с ответами: ${progress.lessons} · Ответов: ${progress.answers} · Слов в словаре: ${progress.words.length}`;
    function list(id, values, empty) {
      byId(id).replaceChildren(...(values.length ? values : [empty]).map(text => {
        const li = document.createElement("li");
        li.textContent = text;
        return li;
      }));
    }
    list("lesson-words", progress.words.map(w => w.term + " — " + w.meaning), "Здесь появятся слова из твоих ответов.");
    list("lesson-mistakes", progress.mistakes.map(m => `${m.wrong} → ${m.right} (${m.count}). ${m.rule}`), "Пока нет ошибок для повторения.");
  }

  function initLesson() {
    const level = byId("guest-lesson-level");
    const lessonLang = byId("guest-lesson-lang");
    try {
      const stored = localStorage.getItem("sam.lesson.level");
      if ([...level.options].some(o => o.value === stored)) level.value = stored;
      const storedLang = localStorage.getItem("sam.lesson.supportLang");
      if (lessonLang && [...lessonLang.options].some(o => o.value === storedLang)) lessonLang.value = storedLang;
      renderLessonProgress(JSON.parse(localStorage.getItem("sam.lesson.progress." + lessonGuestId())), false);
    } catch {}
    level.onchange = () => { try { localStorage.setItem("sam.lesson.level", level.value); } catch {} };
    if (lessonLang) {
      lessonLang.onchange = () => {
        try { localStorage.setItem("sam.lesson.supportLang", lessonLang.value); } catch {}
        if (currentChat && (lessonLang.value === "ru" || lessonLang.value === "kk")) {
          setLanguage(lessonLang.value);
        }
      };
    }
    byId("lesson-progress").ontoggle = async event => {
      if (!event.target.open) return;
      const revision = progressRevision;
      try {
        const progress = await lessonRequest("progress");
        if (revision === progressRevision) renderLessonProgress(progress);
      } catch {
        if (!byId("lesson-totals").textContent) byId("lesson-totals").textContent = "Не удалось загрузить прогресс.";
      }
    };
    byId("lesson-accept").onclick = () => setChatMode("lesson");
    byId("lesson-dismiss").onclick = () => {
      currentChat.lessonInviteClosed = true;
      renderPractice();
      saveTab();
    };
  }

  async function disputeRecording(entry, article, button) {
    if (pending || entry.micDisputed) return;
    if (liveSession) stopLive();
    stopReply();
    const chat = currentChat;
    const controller = new AbortController();
    pending = controller;
    lockControls();
    try {
      if (entry.lessonTurnId) {
        const progress = await lessonRequest("dispute", {turnId: entry.lessonTurnId}, controller.signal);
        renderLessonProgress(progress);
      }
      entry.micDisputed = true;
      entry.contextText = null;
      const next = chat.entries[chat.entries.indexOf(entry) + 1];
      if (next && !next.student) {
        next.micDisputed = true;
        next.contextText = null;
      }
      if (chat !== currentChat) return;
      if (next?.micDisputed) article.nextElementSibling?.replaceWith(replyMessage(next, "talk"));
      article.replaceWith(studentMessage(entry));
      if (entry.lessonTurnId) {
        chat.chatMode = "lesson";
        chat.lessonId = entry.lessonId;
        chat.repairTurn = {id: entry.lessonTurnId, lessonId: entry.lessonId};
      }
      chat.pendingLessonTurn = null;
      answerTakes.talk.reading = null;
      byId("talk-answer").value = entry.text;
      renderPractice();
      saveTab();
      say("talk-status", "Исправь текст и отправь его или запиши фразу ещё раз.");
    } catch (error) {
      say("talk-status", error.message, true);
    } finally {
      if (pending === controller) pending = null;
      lockControls();
      if (entry.micDisputed && currentChat === chat) {
        byId("talk-answer").focus();
        byId("talk-answer").select();
      } else button.disabled = false;
    }
  }

  async function selectLessonTopic({ topicId = "", customTopic = "" } = {}) {
    if (pending || !active() || !currentChat) return;
    if (liveSession) stopLive();
    const controller = new AbortController();
    pending = controller;
    haltPlayer();
    lockControls();
    say("talk-status", "Готовлю тему урока…");
    phase("thinking", "neutral");
    try {
      const chat = currentChat;
      chat.chatMode = "lesson";
      chat.lessonId = crypto.randomUUID();
      chat.pendingLessonTurn = null;
      chat.repairTurn = null;
      const reply = await lessonRequest("open", {
        sessionId: chat.lessonId,
        coachStyle,
        ...(topicId ? { topicId } : {}),
        ...(customTopic ? { customTopic } : {}),
      }, controller.signal);
      if (pending !== controller || !active() || chat !== currentChat) return;
      if (!chat.entries.some(e => e.student)) {
        chat.entries = [];
        byId("talk-messages").replaceChildren();
      }
      chat.lesson = reply.lesson;
      renderLessonProgress(reply.progress);
      const willSpeak = byId("talk-autoplay").checked && Boolean(reply.voiceText ?? reply.text);
      addReply(reply, "", "", willSpeak);
      saveTab();
      say("talk-status", "");
      if (willSpeak) speak(reply.voiceText ?? reply.text, "talk", "talk", null, "", reply.tone, reply.voiceBeats, true);
    } catch (error) {
      if (error.name !== "AbortError") say("talk-status", error.message || "Не удалось открыть тему.", true);
      phase("idle", currentChat?.tone || "neutral");
    } finally {
      if (pending === controller) pending = null;
      lockControls();
    }
  }

  async function setChatMode(nextMode) {
    const next = normalizeChatMode(nextMode);
    if (pending) return;
    stopIeltsTimer();
    if (!currentChat) switchChat(null);
    if (next === currentChat.chatMode && memory) return;
    if (liveSession) stopLive();
    currentChat.chatMode = next;
    currentChat.pendingLessonTurn = null;
    currentChat.repairTurn = null;
    currentChat.lesson = null;
    if (next === "lesson") {
      currentChat.lessonId = crypto.randomUUID();
      currentChat.lessonInviteClosed = true;
      currentChat.showTranscript = true;
    }
    showTranscript(currentChat.showTranscript === true);
    memory = null;
    currentChat.coachState = null;
    renderPractice();
    await exchange();
  }

  async function openMode(mode) {
    requestedMode = normalizeChatMode(mode);
    if (location.hash !== "#ielts") {
      location.hash = "#ielts";
      return;
    }
    if (!opened) await open();
    else {
      const target = requestedMode;
      requestedMode = null;
      await setChatMode(target);
    }
  }

  function collectSpeakingTurns(entries) {
    if (!Array.isArray(entries)) return [];
    const collected = [];
    let lastQuestion = "";
    for (const item of entries) {
      if (!item || item.micDisputed || (item.student && !item.lessonTurnId)) continue;
      if (!item.student && item.text) {
        lastQuestion = item.text;
        continue;
      }
      if (item.student && item.text && /[A-Za-z]/.test(item.text)) {
        collected.push({
          part: "dialogue",
          question: lastQuestion,
          answer: item.text,
          ...(item.pronunciationReport ? { pronunciationReport: item.pronunciationReport } : {}),
        });
      }
    }
    return collected.slice(-10);
  }

  function renderPractice() {
    const mode = normalizeChatMode(currentChat?.chatMode);
    const feedbackBtn = byId("coach-feedback");
    if (feedbackBtn) {
      const englishTurns = collectSpeakingTurns(currentChat?.entries).filter(t => (t.answer.match(/[A-Za-z]+/g) || []).length >= 3);
      feedbackBtn.hidden = guest || mode !== "lesson" || englishTurns.length === 0;
      feedbackBtn.textContent = "Оценить Speaking (4 критерия)";
    }
    const answer = byId("talk-answer");
    answer.maxLength = 4000;
    const last = (currentChat?.entries || []).filter(entry => entry.student && !entry.micDisputed).slice(-3);
    byId("lesson-invite").hidden = mode === "lesson" || currentChat?.lessonInviteClosed || last.length < 3 ||
      !last.every(entry => !entry.lessonTurnId && /[a-z]/i.test(entry.text) && !/[а-яё]/i.test(entry.text));
    const unclear = byId("unheard-preview");
    byId("unheard-take").hidden = !currentChat.unheardURL;
    byId("unheard-edit").hidden = !!currentChat.unheardReviewOnly;
    if (currentChat.unheardURL && unclear.getAttribute("src") !== currentChat.unheardURL) unclear.src = currentChat.unheardURL;
    else if (!currentChat.unheardURL && unclear.hasAttribute("src")) unclear.removeAttribute("src");
    renderIeltsHud();
  }

  function afterSpoken(live = null) {
    clearSubtitle();
    const keepTone = byId("coach-face")?.dataset.tone === "angry" ? "angry" : "neutral";
    phase(live ? "opening" : "idle", keepTone, live ? "" : undefined);
    if (keepTone === "angry") {
      moodCooldownTimer = setTimeout(() => {
        const f = byId("coach-face");
        if (f && f.dataset.phase === "idle" && f.dataset.tone === "angry") {
          f.dataset.tone = "neutral";
          document.documentElement.dataset.samTone = "neutral";
        }
      }, 3800);
    }
  }

  function showTranscript(show) {
    byId("talk").classList.toggle("show-transcript", show);
    document.body.classList.toggle("talk-transcript", Boolean(show));
    const button = byId("coach-history");
    button.setAttribute("aria-expanded", String(show));
    button.querySelector("use").setAttribute("href", "#i-chat");
    button.querySelector("span").textContent = "Переписка";
    if (show) byId("talk-scroll").scrollTop = byId("talk-scroll").scrollHeight;
  }

  function init() {
    try { setCoachStyle(localStorage.getItem(styleKey) || (guest ? "standard" : "edgy")); } catch { if (guest) setCoachStyle("standard"); }
    initLesson();
    const voice = byId("coach-voice-preset");
    try {
      voice.value = localStorage.getItem(voiceKey) === "video2" ? "video2" : "nurlan";
    } catch { /* Use the default recording if storage is unavailable. */ }
    voice.addEventListener("change", () => {
      if (replyPlaying) stopReply();
      try { localStorage.setItem(voiceKey, voice.value); } catch { }
      prepareReferenceVoice();
    });
    for (const button of document.querySelectorAll("[data-coach-style]")) {
      button.onclick = () => setCoachStyle(button.dataset.coachStyle);
    }
    for (const button of document.querySelectorAll("[data-coach-lang]")) {
      button.onclick = () => {
        const nextLang = button.dataset.coachLang;
        if (!currentChat || !["ru", "kk", "en"].includes(nextLang)) return;
        setLanguage(nextLang);
        if (currentChat.coachState?.practice) {
          currentChat.coachState.practice.language = nextLang;
        }
        saveTab();
        say("talk-status", nextLang === "kk" ? "Қазақ тілі қосылды — сөйле не жаз." :
          nextLang === "en" ? "English mode active." : "Русский язык активен.");
      };
    }
    const themeKey = "sam.ui.theme.v1";
    function applyUiTheme(theme) {
      const next = theme === "light" ? "light" : "dark";
      document.documentElement.dataset.uiTheme = next;
      try { localStorage.setItem(themeKey, next); } catch { }
      for (const btn of document.querySelectorAll("[data-ui-theme]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.uiTheme === next));
      }
    }
    try { applyUiTheme(localStorage.getItem(themeKey) || "dark"); } catch { applyUiTheme("dark"); }
    for (const btn of document.querySelectorAll("[data-ui-theme]")) {
      btn.onclick = () => applyUiTheme(btn.dataset.uiTheme);
    }
    for (const button of document.querySelectorAll("[data-chat-mode]")) {
      button.onclick = () => setChatMode(button.dataset.chatMode);
    }
    const hud = byId("ielts-hud");
    if (hud) {
      for (const button of hud.querySelectorAll("[data-ielts-part]")) {
        button.onclick = () => {
          ieltsHudPart = button.dataset.ieltsPart;
          if (ieltsHudPart !== "part2") stopIeltsTimer();
          renderPractice();
        };
      }
      byId("ielts-new-topic").onclick = () => {
        if (ieltsHudPart === "part1") exchange("Change topic");
        else { ieltsCardIndex += 1; renderIeltsHud(); }
      };
      byId("ielts-open-trainer").onclick = () => { location.hash = "#english"; };
      byId("ielts-timer-prep").onclick = () => startIeltsTimer(60);
      byId("ielts-timer-speak").onclick = () => startIeltsTimer(120);
      byId("ielts-timer-stop").onclick = () => stopIeltsTimer();
    }
    // Old session snapshots also saved an unchecked default for users who
    // never changed the setting. Only an explicit choice sets this preference.
    const autoplayBox = byId("talk-autoplay");
    const soundOnButton = byId("coach-sound-on");
    const muteButton = byId("coach-mute");
    const composeMuteButton = byId("talk-compose-mute");
    function syncMuteUI() {
      const muted = !autoplayBox.checked;
      if (soundOnButton) soundOnButton.setAttribute("aria-pressed", String(!muted));
      if (muteButton) muteButton.setAttribute("aria-pressed", String(muted));
      if (composeMuteButton) {
        composeMuteButton.setAttribute("aria-pressed", String(muted));
        composeMuteButton.querySelector("use")?.setAttribute("href", muted ? "#i-volume-off" : "#i-volume-on");
        composeMuteButton.title = muted
          ? "Сейчас без звука — нажми, чтобы включить голос Сэма"
          : "Общаться в переписке без звука (отключить голос Сэма)";
      }
    }
    function applyAutoplay(checked) {
      autoplayBox.checked = checked;
      try { localStorage.setItem(autoplayKey, checked ? "on" : "off"); } catch { }
      syncMuteUI();
      if (checked) {
        unlockTalkOutput();
      } else {
        activeSpeechQueue?.abort();
        activeSpeechQueue = null;
        if (replyPlaying) stopReply();
        else haltPlayer();
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      }
    }
    try { autoplayBox.checked = localStorage.getItem(autoplayKey) !== "off"; } catch { }
    syncMuteUI();
    if (soundOnButton) soundOnButton.onclick = () => applyAutoplay(true);
    if (muteButton) muteButton.onclick = () => applyAutoplay(false);
    if (composeMuteButton) composeMuteButton.onclick = () => applyAutoplay(!autoplayBox.checked);

    const subsOnButton = byId("coach-subs-on");
    const subsOffButton = byId("coach-subs-off");
    const subtitleStage = byId("coach-subtitle-stage");
    function applySubtitles(enabled) {
      subtitlesEnabled = Boolean(enabled);
      try { localStorage.setItem(subsKey, subtitlesEnabled ? "on" : "off"); } catch { }
      if (subsOnButton) subsOnButton.setAttribute("aria-pressed", String(subtitlesEnabled));
      if (subsOffButton) subsOffButton.setAttribute("aria-pressed", String(!subtitlesEnabled));
      if (subtitleStage) subtitleStage.hidden = !subtitlesEnabled;
      if (!subtitlesEnabled) {
        const wordEl = byId("coach-subtitle-word");
        if (wordEl) {
          wordEl.hidden = true;
          wordEl.textContent = "";
          delete wordEl.dataset.wordKey;
        }
      }
    }
    try { subtitlesEnabled = localStorage.getItem(subsKey) !== "off"; } catch { }
    applySubtitles(subtitlesEnabled);
    if (subsOnButton) subsOnButton.onclick = () => applySubtitles(true);
    if (subsOffButton) subsOffButton.onclick = () => applySubtitles(false);
    byId("coach-retry").onclick = () => exchange();
    byId("coach-feedback").onclick = async () => {
      const turns = collectSpeakingTurns(currentChat?.entries);
      if (!turns.length) {
        exchange(currentChat.language === "ru" ? "Разбор ответа" : "Give me feedback", null, {}, "Разбор ответа");
        return;
      }
      const btn = byId("coach-feedback");
      btn.disabled = true;
      say("talk-status", "Оцениваю Speaking по 4 критериям IELTS…");
      try {
        const res = await postJSON("/api/english/speaking-scorecard", { turns });
        const card = await res.json();
        const parts = [card.scoreLabel, card.summary];
        if (card.corrections?.length) parts.push("Точки роста:\n• " + card.corrections.join("\n• "));
        if (card.improvedVersion) parts.push("Вариант Band 8–9:\n" + card.improvedVersion);
        addReply({
          text: parts.filter(Boolean).join("\n\n"),
          hint: "",
          tone: "encouraging",
          language: currentChat?.language || "en",
          memory,
          coachState: currentChat?.coachState,
          practice: currentChat?.practice,
          criteria: card.criteria,
        });
        if (currentChat?.id) {
          postJSON("/api/english/progress", {
            kind: "speaking_mock",
            topicId: currentChat.coachState?.topic || "general",
            itemId: `live_${currentChat.id}_${turns.length}`,
            passed: (card.overallBand || 0) >= 6.0,
            band: card.overallBand,
          }).catch(() => {});
        }
        say("talk-status", "");
        saveTab();
      } catch (err) {
        say("talk-status", err?.message || "Не удалось оценить Speaking-сессию.", true);
      } finally {
        lockControls();
      }
    };
    byId("unheard-edit").onclick = openUnheardDraft;
    function submitTalkDraft() {
      const draft = byId("talk-answer");
      const text = draft.value.trim();
      if (!text) return;
      const reading = answerTakes.talk.reading;
      const matched = reading?.text === text;
      const voiceCues = matched ? reading.voiceCues : undefined;
      const pronunciationReport = matched ? reading.pronunciationReport : undefined;
      const spokenExtra = currentChat?.editingUnheard || text.length > 400 || voiceCues || pronunciationReport
        ? { spokenAnswer: true, ...(voiceCues ? { voiceCues } : {}), ...(pronunciationReport ? { pronunciationReport } : {}) }
        : {};
      exchange(text, null, { ...spokenExtra, microphone: matched });
    }
    byId("talk-send").onclick = event => {
      event.preventDefault();
      event.stopPropagation();
      if (!byId("talk-send").disabled) submitTalkDraft();
    };
    byId("talk-form").onsubmit = event => {
      event.preventDefault();
      event.stopPropagation();
      if (!byId("talk-send").disabled) submitTalkDraft();
      return false;
    };
    const draft = byId("talk-answer");
    // A restored tab can outlive the server. Warm the voice while the learner types.
    draft.addEventListener("focus", prepareReferenceVoice, { once: true });
    draft.addEventListener("input", () => {
      answerTakes.talk.reading = null;
      draft.style.height = "auto";
      draft.style.height = Math.min(draft.scrollHeight, 100) + "px";
      saveDraft();
      lockControls();
      if (!pending && !liveSession && byId("coach-face")?.dataset.phase === "idle") {
        setFaceScene(detectFaceScene(draft.value));
      }
    });
    draft.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        event.stopPropagation();
        if (!byId("talk-send").disabled) submitTalkDraft();
      }
    });
    const tools = byId("talk-tools");
    byId("talk-settings").onclick = () => {
      tools.showModal();
      if (!guest) {
        if (coaching()) refreshEnrollment();
        refreshUserProfile();
      }
    };
    const profilePanel = byId("sam-profile-panel");
    if (profilePanel) {
      profilePanel.addEventListener("toggle", () => {
        if (profilePanel.open) refreshUserProfile();
      });
    }
    const profileForm = byId("sam-profile-form");
    if (profileForm) {
      profileForm.onsubmit = async event => {
        event.preventDefault();
        const saveBtn = byId("profile-save");
        if (saveBtn) saveBtn.disabled = true;
        try {
          const updated = await (await postJSON("/api/profile", {
            name: byId("profile-name")?.value || "",
            cefrLevel: byId("profile-cefr")?.value || "B1",
            targetBand: byId("profile-band")?.value || "7.0",
            goal: byId("profile-goal")?.value || "",
          })).json();
          renderProfileMemory(updated);
          say("profile-status", "Профиль сохранён.");
        } catch (e) {
          say("profile-status", e.message || "Не удалось сохранить профиль.", true);
        } finally {
          if (saveBtn) saveBtn.disabled = false;
        }
      };
    }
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
    byId("coach-stop-voice").onclick = stopReply;
    byId("coach-history").onclick = () => {
      if (!currentChat) return;
      currentChat.showTranscript = !byId("talk").classList.contains("show-transcript");
      showTranscript(currentChat.showTranscript);
      scheduleSave();
      if (currentChat.showTranscript && !byId("talk-answer").disabled) byId("talk-answer").focus();
    };
    byId("talk-live").onclick = () => {
      if (liveSession?.area === "talk") {
        stopLive("Голосовой разговор остановлен.");
      } else if (active() && !byId("talk-live").disabled && !document.hidden) {
        // A restored chat can resume after the server has restarted.
        postJSON("/api/coach/listen/prepare", {}).catch(() => { });
        const keepDraft = !!byId("talk-answer").value.trim();
        liveSession = { area: "talk", retries: 0, timer: null, keepDraft };
        const live = liveSession;
        if (!currentChat.spoken) { record("talk", live); return; }
        const Context = window.AudioContext || window.webkitAudioContext;
        try {
          if (Context) { live.context = new Context(); live.context.resume().catch(() => { }); }
        } catch { }
        lockControls();
        speak(currentChat.spoken, "talk", "talk", live, "", currentChat.tone, currentChat.voiceBeats);
      }
    };
    byId("talk-autoplay").onchange = () => applyAutoplay(byId("talk-autoplay").checked);
    initAmbienceParticles();
  }

  function initAmbienceParticles() {
    if (typeof document === "undefined") return;
    if (!document.documentElement.dataset.samTone) {
      document.documentElement.dataset.samTone = byId("coach-face")?.dataset.tone || "neutral";
    }
    const canvas = byId("stage-particles");
    if (canvas) {
      canvas.width = 0;
      canvas.height = 0;
    }
  }

  function submitHoldAnalysis(text, voiceCues = undefined, pronunciationReport = undefined) {
    const clean = String(text || "").trim();
    if (!clean || !active()) return;
    return exchange(
      clean,
      null,
      {
        microphone: true, spokenAnswer: true,
        ...(voiceCues ? { voiceCues } : {}),
        ...(pronunciationReport ? { pronunciationReport } : {}),
      },
      clean
    );
  }

  function renderProfileMemory(profile) {
    if (!profile || typeof profile !== "object") return;
    if (byId("profile-name")) byId("profile-name").value = profile.name || "";
    if (byId("profile-cefr") && profile.cefrLevel) byId("profile-cefr").value = profile.cefrLevel;
    if (byId("profile-band") && profile.targetBand) byId("profile-band").value = profile.targetBand;
    if (byId("profile-goal")) byId("profile-goal").value = profile.goal || "";

    const factsBox = byId("profile-memory-facts");
    if (factsBox) {
      factsBox.replaceChildren();
      const facts = Array.isArray(profile.facts) ? profile.facts : [];
      if (facts.length) {
        const heading = document.createElement("p");
        heading.className = "profile-panel-note";
        heading.textContent = "Запомненные факты о тебе:";
        const list = document.createElement("ul");
        list.className = "profile-memory-list";
        for (const fact of facts) {
          const li = document.createElement("li");
          const span = document.createElement("span");
          span.textContent = fact;
          const del = document.createElement("button");
          del.type = "button";
          del.className = "secondary";
          del.textContent = "Удалить";
          del.onclick = async () => {
            del.disabled = true;
            try {
              const next = await (await postJSON("/api/profile/forget", { fact })).json();
              renderProfileMemory(next);
            } catch (e) {
              del.disabled = false;
              say("profile-status", e.message || "Не удалось удалить факт.", true);
            }
          };
          li.append(span, del);
          list.append(li);
        }
        factsBox.append(heading, list);
      }
    }

    const mistakesBox = byId("profile-memory-mistakes");
    if (mistakesBox) {
      mistakesBox.replaceChildren();
      const mistakes = Array.isArray(profile.topMistakes) ? profile.topMistakes : [];
      if (mistakes.length) {
        const heading = document.createElement("p");
        heading.className = "profile-panel-note";
        heading.textContent = "Частые ошибки на контроле Сэма:";
        const list = document.createElement("ul");
        list.className = "profile-memory-list";
        for (const m of mistakes.slice(0, 6)) {
          const li = document.createElement("li");
          const span = document.createElement("span");
          const label = m.wrong && m.right ? `❌ ${m.wrong} → ✅ ${m.right}` : (m.rule || m.wrong || "");
          span.textContent = `${label} (${m.hits}×${m.masteredStreak >= 3 ? ", закреплено" : ""})`;
          const del = document.createElement("button");
          del.type = "button";
          del.className = "secondary";
          del.textContent = "Забыть";
          del.onclick = async () => {
            del.disabled = true;
            try {
              const next = await (await postJSON("/api/profile/forget", { ruleKey: m.ruleKey })).json();
              renderProfileMemory(next);
            } catch (e) {
              del.disabled = false;
              say("profile-status", e.message || "Не удалось удалить правило.", true);
            }
          };
          li.append(span, del);
          list.append(li);
        }
        mistakesBox.append(heading, list);
      }
    }
  }

  async function refreshUserProfile() {
    try {
      const profile = await (await request("/api/profile")).json();
      renderProfileMemory(profile);
    } catch { /* Non-fatal if server profile endpoint is unavailable. */ }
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

  function leave(closing = false) {
    opened = false;
    stopIeltsTimer();
    closeTalkOutput();
    saveTab(closing);
    if (byId("talk-tools").open) byId("talk-tools").close();
    pending?.abort();
    say("talk-status", "");
    pending = null;
  }

  async function open() {
    opened = true;
    const sequence = ++openSequence;
    prepareReferenceVoice();
    byId("coach-pronunciation").hidden = byId("coach-voice-settings").hidden = false;
    const restored = !currentChat ? await (restoration ||= restoreTab()) : null;
    if (!opened || sequence !== openSequence || !active()) return;
    const next = requestedChat || restored;
    requestedChat = null;
    if (!currentChat || next) switchChat(next === "new" ? null : next);
    if (requestedMode) {
      const modeToOpen = requestedMode;
      requestedMode = null;
      if (!currentChat || currentChat.entries.length > 0) switchChat(null);
      currentChat.chatMode = modeToOpen;
      ieltsHudPart = "part1";
      memory = null;
      currentChat.coachState = null;
    }
    showTranscript(currentChat.entries.length > 0 && currentChat.showTranscript === true);
    setLanguage(currentChat.language);
    const resume = needsInterview(currentChat);
    if (resume) {
      currentChat.spoken = "";
      currentChat.tone = "neutral";
    }
    phase("idle", currentChat.tone || "neutral");
    if (!memory || resume) await exchange();
    else renderPractice();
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
    init, lock, open, openMode, leave, coaching, russianMic, phase, voiceUrl,
    voiceLangFor(text = "") {
      const sample = String(text || "");
      if (/[әғқңөұүһі]/i.test(sample)) return "kk";
      const hasCyrillic = /[а-яёәғқңөұүһі]/i.test(sample);
      if (currentChat?.language === "kk" && (hasCyrillic || !/[A-Za-z]/.test(sample))) return "kk";
      return "";
    },
    prepareReply, replyMessage, setReplyPlaying, afterCapture, cancelExchange, editRecordedDraft, finishPronunciation, submitHoldAnalysis,
    clearSubtitle, syncClipSubtitles, showSubtitleWord,
    isAssistantChat: () => coaching() && normalizeChatMode(currentChat?.chatMode) !== "ielts",
    afterSpoken, playbackRate: () => tempPlaybackRate || currentChat?.coachState?.practice?.playbackRate || 1, isOpen: () => opened, forward(text) { forwardedQuestion = text; },
    listenURL(checking = false, languageHint = null) {
      const { topic, move, goal_type, goal_move } = currentChat.coachState || {};
      if (!checking && currentChat.coachState?.practice?.pronunciationWord === "client") {
        return "/api/coach/listen?" + params({ language: currentChat.language, target: "client" });
      }
      const effectiveHint = languageHint;
      const lastTeacher = [...(currentChat?.entries || [])].reverse().find(e => !e?.student && e?.text)?.text || "";
      const question = !checking && lastTeacher ? lastTeacher.slice(0, 140) : "";
      let speechWords = [];
      try {
        const saved = JSON.parse(localStorage.getItem("sam.lesson.progress." + lessonGuestId()) || "null");
        if (Array.isArray(saved?.words)) speechWords = saved.words.slice(-8).map(w => w?.term).filter(Boolean);
      } catch {}
      const recentTurns = (currentChat?.entries || []).slice(-3)
        .map(e => String(e?.text || "").replace(/\s+/g, " ").trim().slice(0, 95))
        .filter(Boolean);
      const speechPrompt = !checking
        ? [recentTurns.join(" "), speechWords.length ? `Vocab: ${speechWords.join(", ")}` : ""].filter(Boolean).join(". ").slice(0, 320)
        : "";
      return "/api/coach/listen?" + params({
        language: checking ? liveSession?.check?.language || currentChat.language : currentChat.language, bilingual: "yes", phase: currentChat.practice?.phase || "", check: checking ? "yes" : "no",
        ...(!checking && (effectiveHint === "en" || effectiveHint === "ru" || effectiveHint === "kk") ? { languageHint: effectiveHint } : {}),
        ...(topic ? { topic, move } : {}), ...(goal_type ? { goal_type, goal_move } : {}),
        ...(question ? { question } : {}),
        ...(speechPrompt ? { speechPrompt } : {}),
        ...(currentChat.chatMode === "lesson" && currentChat.lesson ? {
          lessonPrompt: [currentChat.lesson.topic, currentChat.lesson.task, ...(currentChat.lesson.words || []).map(w => w.term)].filter(Boolean).join(". ").slice(0, 320)
        } : {}),
      });
    }
  };
})();
