"use strict";

const EnglishTrainer = (() => {
  const STORAGE_KEY = "sam.english.trainer.v1";
  const DAILY_TASKS = [
    {id: "speaking", label: "5–10 минут устной практики с Сэмом (IELTS Speaking или Разговор EN)"},
    {id: "vocab", label: "Изучить и озвучить 5 выражений или C1-коллокаций в Словаре"},
    {id: "grammar", label: "Пройти 1 грамматический тест с разбором ошибок"},
    {id: "writing", label: "Сделать 1 перевод RU→EN или мини-абзац с проверкой ИИ"},
    {id: "practice", label: "Проверить 1 диктант на слух и 1 текст True / False / Not Given"},
  ];

  let curriculum = null;
  let loadPromise = null;
  let activeTab = "overview";
  let selectedTopic = "all";
  let onlyUnlearned = false;
  let cardIndex = 0;
  let cardFlipped = false;
  let vocabQuizItem = null;
  let selectedGrammarId = "";
  let selectedWritingId = "";
  let selectedListeningId = "";
  let selectedReadingId = "";
  let selectedMockCardId = "";
  let mockStage = "part1";
  let mockDraft = "";
  let mockPrepNotes = "";
  let mockTurns = [];
  let mockScorecard = null;
  let mockBusy = false;
  let currentAudio = null;
  let currentAudioUrl = "";

  const formatTimer = sec => {
    const clean = Math.max(0, Math.floor(sec));
    return `${String(Math.floor(clean / 60)).padStart(2, "0")}:${String(clean % 60).padStart(2, "0")}`;
  };

  function makeCountdown(initialSeconds, onExpire) {
    let seconds = initialSeconds;
    let id = null;
    let clockNode = null;
    const stop = () => {
      if (id) { clearInterval(id); id = null; }
      if (clockNode) clockNode.textContent = formatTimer(seconds);
    };
    const start = (secs = initialSeconds, labelNode = null) => {
      stop();
      seconds = secs;
      if (labelNode) clockNode = labelNode;
      if (clockNode) clockNode.textContent = formatTimer(seconds);
      id = setInterval(() => {
        seconds = Math.max(0, seconds - 1);
        if (clockNode) clockNode.textContent = formatTimer(seconds);
        if (seconds === 0) {
          stop();
          onExpire?.(secs);
        }
      }, 1000);
    };
    const reset = (secs = initialSeconds) => {
      stop();
      seconds = secs;
      if (clockNode) clockNode.textContent = formatTimer(seconds);
    };
    const bindClock = node => {
      clockNode = node;
      if (clockNode) clockNode.textContent = formatTimer(seconds);
    };
    return {start, stop, reset, bindClock};
  }

  const speakingTimer = makeCountdown(60, secs => {
    setStatus(secs === 60 ? "1 минута подготовки завершена — включай «2:00 Ответ» и начинай монолог!" : "2 минуты на Part 2 вышли — зафиксируй финальную мысль и добавь ответ.");
  });
  const writingTimer = makeCountdown(1200, () => setStatus("20 минут на Writing вышли — самое время проверить ответ по 4 критериям."));
  const readingTimer = makeCountdown(900, () => setStatus("15 минут на Reading вышли — сверь оставшиеся ответы."));

  const defaultProgress = () => ({
    goal: "ielts",
    masteredVocab: [],
    grammarCorrect: {},
    dictationBest: {},
    readingAnswers: {},
    writingDone: [],
    dailyChecklist: {},
    lastDate: new Date().toISOString().slice(0, 10),
  });

  function loadProgress() {
    const today = new Date().toISOString().slice(0, 10);
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
      if (saved && typeof saved === "object") {
        const merged = {...defaultProgress(), ...saved};
        if (merged.lastDate !== today) {
          merged.dailyChecklist = {};
          merged.lastDate = today;
        }
        return merged;
      }
    } catch { /* Fallback to in-memory state when storage is unavailable. */ }
    return defaultProgress();
  }

  let progress = loadProgress();

  function saveProgress() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(progress)); } catch {}
    renderStats();
  }

  const el = (tag, attrs = {}, children = []) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "className") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (v !== undefined && v !== null) node.setAttribute(k, String(v));
    }
    for (const child of Array.isArray(children) ? children : [children]) {
      if (child !== undefined && child !== null) node.append(child);
    }
    return node;
  };

  function setStatus(text = "", isError = false) {
    const node = byId("english-status");
    if (!node) return;
    node.textContent = text;
    node.classList.toggle("error", Boolean(isError));
  }

  function stopAudio() {
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
    if (currentAudioUrl) {
      URL.revokeObjectURL(currentAudioUrl);
      currentAudioUrl = "";
    }
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }

  async function speakEnglish(text, {slow = false, button = null} = {}) {
    const line = String(text || "").trim();
    if (!line) return;
    stopAudio();
    const originalLabel = button ? button.textContent : "";
    if (button) {
      button.disabled = true;
      button.textContent = "Озвучка…";
    }
    try {
      const url = "/api/coach/voice" + (slow ? "?rate=0.8" : "");
      const res = await fetch(url, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({text: line, tone: "neutral"}),
      });
      if (res.ok) {
        const blob = await res.blob();
        currentAudioUrl = URL.createObjectURL(blob);
        const audio = new Audio(currentAudioUrl);
        currentAudio = audio;
        await new Promise((resolve, reject) => {
          audio.onended = resolve;
          audio.onerror = reject;
          audio.play().catch(reject);
        });
        return;
      }
    } catch { /* Fall through to browser Web Speech fallback. */ }
    finally {
      if (button) {
        button.disabled = false;
        button.textContent = originalLabel;
      }
    }
    if ("speechSynthesis" in window) {
      const utter = new SpeechSynthesisUtterance(line);
      utter.lang = "en-GB";
      utter.rate = slow ? 0.78 : 0.96;
      window.speechSynthesis.speak(utter);
    } else {
      setStatus("Локальная озвучка сейчас занята, а синтез речи в браузере отключён.", true);
    }
  }

  let userProfile = null;

  async function getProfile(force = false) {
    if (userProfile && !force) return userProfile;
    try {
      const res = await request("/api/profile");
      if (res.ok) userProfile = await res.json();
    } catch { /* Profile and adaptive daily plan are optional enhancements. */ }
    return userProfile;
  }

  async function syncProgress({kind, topicId = "", itemId = "", passed = true, band = undefined}) {
    try {
      const res = await request("/api/english/progress", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          kind,
          topicId,
          itemId,
          passed: Boolean(passed),
          ...(Number.isFinite(band) ? {band} : {}),
        }),
      });
      if (res.ok) {
        userProfile = await res.json();
        renderStats();
        if (activeTab === "overview") renderOverview();
      }
    } catch { /* Non-fatal if server profile endpoint is offline in standalone mode. */ }
  }

  function renderCriteriaGrid(criteria) {
    if (!criteria || typeof criteria !== "object") return null;
    const grid = el("div", {className: "eng-criteria-grid"});
    for (const item of Object.values(criteria)) {
      if (!item || typeof item !== "object") continue;
      const bandVal = Number(item.band);
      const bandText = Number.isFinite(bandVal) ? `Band ${bandVal.toFixed(1)}` : "";
      grid.append(el("div", {className: "eng-criterion"}, [
        el("div", {className: "eng-criterion-head"}, [
          el("strong", {text: item.label || ""}),
          el("span", {className: "eng-chip-ok", text: bandText}),
        ]),
        el("p", {className: "eng-muted", text: item.note || ""}),
      ]));
    }
    return grid.childElementCount ? grid : null;
  }

  function renderTimerBar(timer, title, presets) {
    const clock = el("span", {className: "eng-timer-clock", text: "00:00"});
    timer.bindClock(clock);
    const bar = el("div", {className: "eng-timer-bar"}, [
      el("span", {className: "eng-muted", text: title}),
      clock,
    ]);
    for (const preset of presets) {
      const btn = el("button", {type: "button", className: preset.primary ? "eng-btn-primary" : "eng-btn-soft", text: preset.label});
      btn.onclick = () => timer.start(preset.seconds, clock);
      bar.append(btn);
    }
    const stopBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Пауза / Стоп"});
    stopBtn.onclick = () => timer.stop();
    bar.append(stopBtn);
    return bar;
  }

  async function getCurriculum() {
    if (curriculum) return curriculum;
    if (!loadPromise) {
      loadPromise = request("/api/english/curriculum")
        .then(res => res.json())
        .then(data => {
          curriculum = data;
          if (!selectedGrammarId && data.grammarTopics?.length) selectedGrammarId = data.grammarTopics[0].id;
          if (!selectedWritingId && data.writingPrompts?.length) selectedWritingId = data.writingPrompts[0].id;
          if (!selectedListeningId && data.listeningItems?.length) selectedListeningId = data.listeningItems[0].id;
          if (!selectedReadingId && data.readingPassages?.length) selectedReadingId = data.readingPassages[0].id;
          if (!selectedMockCardId && data.speakingCards?.length) selectedMockCardId = data.speakingCards[0].id;
          return curriculum;
        })
        .catch(err => {
          loadPromise = null;
          throw err;
        });
    }
    return loadPromise;
  }

  function renderStats() {
    const bar = byId("english-stats-bar");
    if (!bar || !curriculum) return;
    const totalVocab = curriculum.vocabCards.length;
    const mastered = progress.masteredVocab.filter(id => curriculum.vocabCards.some(c => c.id === id)).length;
    const totalGrammar = curriculum.grammarTopics.reduce((sum, t) => sum + t.quiz.length, 0);
    const grammarSolved = Object.keys(progress.grammarCorrect).length;
    const readingTotal = curriculum.readingPassages.reduce((sum, p) => sum + p.questions.length, 0);
    const readingDone = Object.keys(progress.readingAnswers).length;
    const dictCount = Object.values(progress.dictationBest).filter(v => v >= 80).length;
    const items = [
      {label: "Слов и C1 освоено", val: `${mastered} / ${totalVocab}`},
      {label: "Грамматика пройдена", val: `${grammarSolved} / ${totalGrammar}`},
      {label: "Диктанты (≥80%)", val: `${dictCount} / ${curriculum.listeningItems.length}`},
      {label: "Чтение IELTS", val: `${readingDone} / ${readingTotal}`},
      {label: "План на сегодня", val: `${Object.values(progress.dailyChecklist).filter(Boolean).length} / ${DAILY_TASKS.length}`},
    ];
    if (userProfile?.stats) {
      items.push({label: "Закреплено (БД)", val: `${userProfile.stats.masteredCount || 0}`});
      if (userProfile.stats.lastSpeakingBand) {
        items.push({label: "Speaking Band", val: `${Number(userProfile.stats.lastSpeakingBand).toFixed(1)}`});
      }
    }
    bar.replaceChildren(...items.map(item =>
      el("div", {className: "eng-stat"}, [
        el("span", {text: item.label}),
        el("strong", {text: item.val}),
      ])
    ));
  }

  function markDaily(taskId) {
    progress.dailyChecklist[taskId] = true;
    saveProgress();
    if (activeTab === "overview") renderOverview();
  }

  function renderOverview() {
    const host = byId("eng-panel-overview");
    if (!host || !curriculum) return;
    const goalCard = el("article", {className: "eng-card"}, [
      el("h2", {text: "Ежедневный чек-лист и цель"}),
      el("p", {className: "eng-muted", text: "Отмечай шаги, которые уже прошёл сегодня — короткие регулярные сессии по 20–30 минут дают максимальный рост."}),
      el("div", {className: "eng-pill-row"}, [
        el("button", {type: "button", className: "eng-pill", "aria-pressed": progress.goal === "ielts", text: "Цель: IELTS 7.0–8.5"}, []),
        el("button", {type: "button", className: "eng-pill", "aria-pressed": progress.goal === "general", text: "Цель: Разговорный A2 → B2"}, []),
      ]),
    ]);
    const goalButtons = goalCard.querySelectorAll(".eng-pill");
    goalButtons[0].onclick = () => { progress.goal = "ielts"; saveProgress(); renderOverview(); };
    goalButtons[1].onclick = () => { progress.goal = "general"; saveProgress(); renderOverview(); };

    const dailyPlan = userProfile?.dailyPlan;
    if (dailyPlan && Array.isArray(dailyPlan.tasks) && dailyPlan.tasks.length) {
      const planBox = el("div", {className: "eng-plan-box"});
      const header = el("strong", {text: `Личный план на сегодня (${dailyPlan.cefrLevel} → Band ${dailyPlan.targetBand})`});
      planBox.append(header);
      if (dailyPlan.focusSummary) {
        planBox.append(el("p", {className: "eng-muted", text: dailyPlan.focusSummary}));
      }
      const planList = el("div", {className: "eng-plan-list"});
      for (const task of dailyPlan.tasks) {
        const row = el("div", {className: "eng-plan-item"});
        const copy = el("div", {className: "eng-plan-copy"}, [
          el("strong", {text: task.title}),
          el("p", {className: "eng-muted", text: task.detail}),
        ]);
        const goBtn = el("button", {
          type: "button",
          className: task.priority === "high" ? "eng-btn-primary" : "eng-btn-soft",
          text: task.tab === "speaking" ? "Начать диалог" : "К заданию",
        });
        goBtn.onclick = () => {
          if (task.tab === "speaking") {
            markDaily("speaking");
            setTab("mock");
            return;
          }
          if (task.tab === "grammar" && task.topicId) selectedGrammarId = task.topicId;
          if (task.tab === "writing" && task.promptId) selectedWritingId = task.promptId;
          setTab(task.tab || "practice");
        };
        row.append(copy, goBtn);
        planList.append(row);
      }
      planBox.append(planList);
      goalCard.append(planBox);
    }

    const list = el("ul", {className: "eng-checklist"});
    for (const task of DAILY_TASKS) {
      const box = el("input", {type: "checkbox"});
      box.checked = Boolean(progress.dailyChecklist[task.id]);
      box.onchange = () => {
        progress.dailyChecklist[task.id] = box.checked;
        saveProgress();
      };
      list.append(el("li", {}, el("label", {}, [box, el("span", {text: task.label})])));
    }
    goalCard.append(list);

    const ppf = curriculum.band9Template || {};
    const band9Card = el("article", {className: "eng-card"}, [
      el("h2", {text: "Шаблон ответа Band 8–9 (PPF) и критерии"}),
      el("p", {className: "eng-muted", text: ppf.framework || "PPF (Past - Present - Future) + Reflection"}),
    ]);
    if (ppf.part2_template && typeof ppf.part2_template === "object") {
      const tplBox = el("div", {className: "eng-c1-box"});
      tplBox.append(el("strong", {text: "Каркас монолога Band 9:"}));
      for (const [stepName, phrase] of Object.entries(ppf.part2_template)) {
        tplBox.append(el("p", {className: "eng-muted", lang: "en", text: `${stepName}: ${phrase}`}));
      }
      band9Card.append(tplBox);
    }
    if (Array.isArray(ppf.discourse_markers)) {
      const box = el("div", {className: "eng-c1-box"});
      box.append(el("strong", {text: "C1-связки для беглой речи: "}));
      box.append(document.createTextNode(ppf.discourse_markers.join(" · ")));
      band9Card.append(box);
    }
    const rubrics = curriculum.rubrics || {};
    const criteriaTitles = {
      fluency_and_coherence: "Fluency & Coherence (Беглость и связность)",
      lexical_resource: "Lexical Resource (Словарный запас C1–C2)",
      grammatical_range_and_accuracy: "Grammatical Range & Accuracy",
      pronunciation: "Pronunciation (Произношение и интонация)",
    };
    for (const [key, title] of Object.entries(criteriaTitles)) {
      const data = rubrics[key];
      if (!data) continue;
      band9Card.append(el("h3", {text: title}));
      if (data.band_9) band9Card.append(el("p", {className: "eng-muted", lang: "en", text: `Band 9: ${data.band_9}`}));
      if (data.band_7) band9Card.append(el("p", {className: "eng-muted", lang: "en", text: `Band 7: ${data.band_7}`}));
    }

    const actionsCard = el("article", {className: "eng-card"}, [
      el("h2", {text: "Быстрый переход к модулям"}),
      el("p", {className: "eng-muted", text: "Комбинируй теорию здесь и живую практику с Сэмом или в базовых диалогах."}),
      el("div", {className: "eng-actions"}, [
        el("button", {type: "button", className: "eng-btn-primary", text: "Speaking-экзамен (таймер)"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Открыть словарь C1"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Грамматика и тесты"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Перевод RU → EN"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Диктанты и чтение"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Повторение (Spaced)"}, []),
      ]),
    ]);
    const btns = actionsCard.querySelectorAll("button");
    btns[0].onclick = () => setTab("mock");
    btns[1].onclick = () => setTab("vocab");
    btns[2].onclick = () => setTab("grammar");
    btns[3].onclick = () => setTab("writing");
    btns[4].onclick = () => setTab("practice");
    btns[5].onclick = () => { location.hash = "#review"; };

    host.replaceChildren(el("div", {className: "english-grid"}, [goalCard, band9Card, actionsCard]));
  }

  function filteredVocab() {
    if (!curriculum) return [];
    let cards = curriculum.vocabCards;
    if (selectedTopic !== "all") cards = cards.filter(c => c.topic === selectedTopic);
    if (onlyUnlearned) cards = cards.filter(c => !progress.masteredVocab.includes(c.id));
    return cards;
  }

  function pickVocabQuiz(cards) {
    const pool = curriculum.vocabCards;
    if (!cards.length || pool.length < 3) {
      vocabQuizItem = null;
      return;
    }
    const target = cards[cardIndex % cards.length];
    const distractors = pool.filter(c => c.id !== target.id).sort(() => Math.random() - 0.5).slice(0, 2);
    const options = [target, ...distractors].sort(() => Math.random() - 0.5);
    vocabQuizItem = {target, options, chosenId: null};
  }

  function renderVocab() {
    const host = byId("eng-panel-vocab");
    if (!host || !curriculum) return;

    const filterCard = el("article", {className: "eng-card"});
    filterCard.append(el("h2", {text: "Темы и уровни (B1–C2)"}));
    const pills = el("div", {className: "eng-pill-row"});
    const allPill = el("button", {type: "button", className: "eng-pill", "aria-pressed": selectedTopic === "all", text: "Все темы"});
    allPill.onclick = () => { selectedTopic = "all"; cardIndex = 0; cardFlipped = false; pickVocabQuiz(filteredVocab()); renderVocab(); };
    pills.append(allPill);
    for (const t of curriculum.vocabTopics) {
      const btn = el("button", {type: "button", className: "eng-pill", "aria-pressed": selectedTopic === t.id, text: `${t.title} · ${t.level}`});
      btn.onclick = () => { selectedTopic = t.id; cardIndex = 0; cardFlipped = false; pickVocabQuiz(filteredVocab()); renderVocab(); };
      pills.append(btn);
    }
    const toggleUnlearned = el("button", {type: "button", className: "eng-pill", "aria-pressed": onlyUnlearned, text: "Только неизученные"});
    toggleUnlearned.onclick = () => { onlyUnlearned = !onlyUnlearned; cardIndex = 0; cardFlipped = false; renderVocab(); };
    pills.append(toggleUnlearned);
    filterCard.append(pills);

    const activeTopic = curriculum.vocabTopics.find(t => t.id === selectedTopic);
    if (activeTopic?.structures?.length) {
      const hint = el("div", {className: "eng-c1-box"});
      hint.append(el("strong", {text: "Конструкции для этой темы: "}));
      hint.append(document.createTextNode(activeTopic.structures.join(" · ")));
      filterCard.append(hint);
    }

    const cards = filteredVocab();
    const deckCard = el("article", {className: "eng-card"});
    deckCard.append(el("h2", {text: cards.length ? `Флеш-карточка (${(cardIndex % cards.length) + 1} из ${cards.length})` : "Все карточки изучены"}));

    if (!cards.length) {
      deckCard.append(el("p", {className: "eng-muted", text: "В выбранном фильтре не осталось неизученных слов. Сними фильтр или выбери другую тему."}));
    } else {
      const card = cards[cardIndex % cards.length];
      const known = progress.masteredVocab.includes(card.id);
      const box = el("div", {className: "eng-flashcard", tabindex: "0", role: "button", "aria-label": "Перевернуть карточку"});
      box.append(el("div", {className: "eng-muted", text: `${card.topicTitle} · ${card.level}${known ? " · Изучено ✓" : ""}`}));
      box.append(el("div", {className: "eng-word", lang: "en", text: card.phrase}));
      if (cardFlipped) {
        box.append(el("div", {className: "eng-translation", text: card.meaning}));
        box.append(el("p", {className: "eng-example", lang: "en", text: card.example}));
        box.append(el("div", {className: "eng-c1-box", text: `Замена простого «${card.upgradeFrom}» на уровень C1–C2: «${card.phrase}»`}));
      } else {
        box.append(el("p", {className: "eng-muted", text: "Нажми на карточку, чтобы увидеть перевод, пример и замену B1 → C1."}));
      }
      box.onclick = () => { cardFlipped = !cardFlipped; renderVocab(); };
      box.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); cardFlipped = !cardFlipped; renderVocab(); } };
      deckCard.append(box);

      const listenBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Слушать 1.0x"});
      listenBtn.onclick = () => speakEnglish(`${card.phrase}. ${card.example}`, {button: listenBtn});
      const slowBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Медленно 0.8x"});
      slowBtn.onclick = () => speakEnglish(card.phrase, {slow: true, button: slowBtn});
      const knowBtn = el("button", {type: "button", className: "eng-btn-primary", text: known ? "Убрать из изученных" : "Знаю, дальше →"});
      knowBtn.onclick = () => {
        if (known) progress.masteredVocab = progress.masteredVocab.filter(id => id !== card.id);
        else progress.masteredVocab = [...new Set([...progress.masteredVocab, card.id])];
        markDaily("vocab");
        cardIndex = (cardIndex + 1) % Math.max(1, filteredVocab().length);
        cardFlipped = false;
        pickVocabQuiz(filteredVocab());
        renderVocab();
      };
      const nextBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Следующая"});
      nextBtn.onclick = () => {
        cardIndex = (cardIndex + 1) % cards.length;
        cardFlipped = false;
        pickVocabQuiz(cards);
        renderVocab();
      };
      deckCard.append(el("div", {className: "eng-actions"}, [listenBtn, slowBtn, knowBtn, nextBtn]));
    }

    if (!vocabQuizItem && cards.length) pickVocabQuiz(cards);
    const quizCard = el("article", {className: "eng-card"});
    quizCard.append(el("h2", {text: "Мини-квиз на смысл"}));
    if (!vocabQuizItem) {
      quizCard.append(el("p", {className: "eng-muted", text: "Добавь хотя бы одну тему, чтобы тренировать угадывание значения."}));
    } else {
      const q = vocabQuizItem;
      quizCard.append(el("p", {className: "eng-muted", text: "Выбери точное значение выражения:"}));
      quizCard.append(el("div", {className: "eng-word", lang: "en", text: q.target.phrase}));
      const opts = el("div", {className: "eng-quiz-options"});
      for (const option of q.options) {
        const cls = ["eng-option"];
        if (q.chosenId) {
          if (option.id === q.target.id) cls.push("correct");
          else if (option.id === q.chosenId) cls.push("wrong");
        }
        const optBtn = el("button", {type: "button", className: cls.join(" "), text: option.meaning});
        optBtn.disabled = Boolean(q.chosenId);
        optBtn.onclick = () => {
          q.chosenId = option.id;
          if (option.id === q.target.id) {
            progress.masteredVocab = [...new Set([...progress.masteredVocab, q.target.id])];
            markDaily("vocab");
          }
          renderVocab();
        };
        opts.append(optBtn);
      }
      quizCard.append(opts);
      const refreshBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Новый вопрос"});
      refreshBtn.onclick = () => { pickVocabQuiz(cards.length ? cards : curriculum.vocabCards); renderVocab(); };
      quizCard.append(el("div", {className: "eng-actions"}, [refreshBtn]));
    }

    host.replaceChildren(filterCard, el("div", {className: "english-grid"}, [deckCard, quizCard]));
  }

  function renderGrammar() {
    const host = byId("eng-panel-grammar");
    if (!host || !curriculum) return;
    const topics = curriculum.grammarTopics;
    const active = topics.find(t => t.id === selectedGrammarId) || topics[0];

    const nav = el("div", {className: "eng-pill-row"});
    for (const t of topics) {
      const btn = el("button", {type: "button", className: "eng-pill", "aria-pressed": t.id === active.id, text: `${t.title} · ${t.level}`});
      btn.onclick = () => { selectedGrammarId = t.id; renderGrammar(); };
      nav.append(btn);
    }

    const ruleCard = el("article", {className: "eng-card"});
    ruleCard.append(el("h2", {text: active.title}));
    ruleCard.append(el("p", {className: "eng-muted", text: active.summary}));
    for (const ex of active.examples) {
      const box = el("div", {className: "eng-c1-box"});
      box.append(el("div", {lang: "en", text: `✓ ${ex.good}`}));
      box.append(el("div", {className: "eng-muted", lang: "en", text: `✗ ${ex.bad}`}));
      box.append(el("div", {text: ex.note}));
      const play = el("button", {type: "button", className: "eng-btn-soft", text: "Озвучить пример"});
      play.style.marginTop = "6px";
      play.onclick = () => speakEnglish(ex.good, {button: play});
      box.append(play);
      ruleCard.append(box);
    }

    const quizCard = el("article", {className: "eng-card"});
    quizCard.append(el("h2", {text: "Тренажёр по теме"}));
    active.quiz.forEach((item, idx) => {
      const qKey = `${active.id}_${idx}`;
      const chosen = progress.grammarCorrect[qKey];
      const block = el("div", {className: "eng-c1-box"});
      block.append(el("strong", {lang: "en", text: `${idx + 1}. ${item.prompt}`}));
      const opts = el("div", {className: "eng-quiz-options"});
      item.options.forEach((opt, optIdx) => {
        const cls = ["eng-option"];
        if (chosen !== undefined) {
          if (optIdx === item.answer) cls.push("correct");
          else if (optIdx === chosen) cls.push("wrong");
        }
        const btn = el("button", {type: "button", className: cls.join(" "), lang: "en", text: opt});
        btn.onclick = () => {
          progress.grammarCorrect[qKey] = optIdx;
          markDaily("grammar");
          if (optIdx === item.answer) syncProgress({kind: "grammar", topicId: active.id, itemId: qKey, passed: true});
          renderGrammar();
        };
        opts.append(btn);
      });
      block.append(opts);
      if (chosen !== undefined) {
        block.append(el("p", {className: "eng-muted", text: item.explain}));
      }
      quizCard.append(block);
    });

    host.replaceChildren(nav, el("div", {className: "english-grid"}, [ruleCard, quizCard]));
  }

  let writingDraft = "";
  let writingFeedback = null;
  let writingBusy = false;

  function renderWriting() {
    const host = byId("eng-panel-writing");
    if (!host || !curriculum) return;
    const prompts = curriculum.writingPrompts;
    const active = prompts.find(p => p.id === selectedWritingId) || prompts[0];

    const nav = el("div", {className: "eng-pill-row"});
    for (const p of prompts) {
      const btn = el("button", {type: "button", className: "eng-pill", "aria-pressed": p.id === active.id, text: `${p.title} (${p.level})`});
      btn.onclick = () => { selectedWritingId = p.id; writingFeedback = null; renderWriting(); };
      nav.append(btn);
    }

    const workCard = el("article", {className: "eng-card"});
    workCard.append(el("h2", {text: active.title}));
    workCard.append(renderTimerBar(writingTimer, "Таймер письма:", [
      {label: "Старт 10:00", seconds: 600},
      {label: "Экзамен 20:00", seconds: 1200, primary: true},
    ]));
    workCard.append(el("p", {className: "eng-passage", text: active.prompt}));

    const area = el("textarea", {className: "eng-textarea", lang: "en", maxlength: "4000", placeholder: "Напиши ответ на английском…"});
    area.value = writingDraft;
    const counter = el("p", {className: "eng-muted", text: `Слов: ${writingDraft.trim() ? writingDraft.trim().split(/\s+/).length : 0}`});
    area.oninput = () => {
      writingDraft = area.value;
      const words = writingDraft.trim() ? writingDraft.trim().split(/\s+/).length : 0;
      counter.textContent = `Слов: ${words}`;
    };

    const submitBtn = el("button", {type: "button", className: "eng-btn-primary", text: writingBusy ? "Проверяю ответ…" : "Проверить ответ с ИИ"});
    submitBtn.disabled = writingBusy;
    submitBtn.onclick = async () => {
      const clean = area.value.trim();
      if (!clean) { setStatus("Сначала введи свой вариант на английском.", true); return; }
      writingBusy = true;
      setStatus("Проверяю грамматику, лексику и стиль…");
      renderWriting();
      try {
        const res = await request("/api/english/evaluate", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({prompt: active.prompt, answer: clean, mode: active.mode}),
        });
        writingFeedback = await res.json();
        progress.writingDone = [...new Set([...progress.writingDone, active.id])];
        markDaily("writing");
        syncProgress({
          kind: "writing",
          topicId: active.id,
          itemId: active.id,
          passed: (writingFeedback.bandEstimate || 0) >= 6.0,
          band: writingFeedback.bandEstimate,
        });
        setStatus("");
      } catch (err) {
        setStatus(err.message || "Не удалось проверить ответ.", true);
      } finally {
        writingBusy = false;
        renderWriting();
      }
    };

    const showRefBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Послушать эталон"});
    showRefBtn.onclick = () => speakEnglish(active.reference, {button: showRefBtn});

    const refBox = el("details", {style: "margin-top:12px"});
    refBox.append(el("summary", {text: "Показать эталонный вариант B2–C1"}));
    refBox.append(el("p", {className: "eng-example", lang: "en", text: active.reference}));

    workCard.append(area, counter, el("div", {className: "eng-actions"}, [submitBtn, showRefBtn]), refBox);

    if (writingFeedback) {
      const fb = el("div", {className: "eng-feedback-box"});
      const badgeParts = [writingFeedback.scoreLabel];
      if (writingFeedback.bandEstimate && !String(writingFeedback.scoreLabel || "").includes(String(writingFeedback.bandEstimate))) {
        badgeParts.push(`Band ~${writingFeedback.bandEstimate}`);
      }
      badgeParts.push(`${writingFeedback.wordCount} слов`);
      fb.append(el("span", {className: "eng-badge", text: badgeParts.join(" · ")}));
      const criteriaGrid = renderCriteriaGrid(writingFeedback.criteria);
      if (criteriaGrid) fb.append(criteriaGrid);
      fb.append(el("p", {text: writingFeedback.summary}));
      if (writingFeedback.corrections?.length) {
        const ul = el("ul", {className: "ielts-cue-bullets"});
        for (const c of writingFeedback.corrections) ul.append(el("li", {text: c}));
        fb.append(el("h3", {text: "Что улучшить"}), ul);
      }
      if (writingFeedback.improvedVersion) {
        fb.append(el("h3", {text: "Улучшенная версия (B2–C1)"}));
        fb.append(el("p", {className: "eng-example", lang: "en", text: writingFeedback.improvedVersion}));
        const playBetter = el("button", {type: "button", className: "eng-btn-soft", text: "Озвучить улучшенную версию"});
        playBetter.style.marginTop = "8px";
        playBetter.onclick = () => speakEnglish(writingFeedback.improvedVersion, {button: playBetter});
        fb.append(playBetter);
      }
      workCard.append(fb);
    }

    host.replaceChildren(nav, workCard);
  }

  let dictationTyped = "";
  let dictationResult = null;

  function renderPractice() {
    const host = byId("eng-panel-practice");
    if (!host || !curriculum) return;

    const listening = curriculum.listeningItems.find(i => i.id === selectedListeningId) || curriculum.listeningItems[0];
    const listenCard = el("article", {className: "eng-card"});
    listenCard.append(el("h2", {text: "Аудирование · Диктант"}));
    listenCard.append(el("p", {className: "eng-muted", text: "Прослушай фразу и запиши её точно по-английски. Система сверит каждое слово."}));
    const lPills = el("div", {className: "eng-pill-row"});
    for (const item of curriculum.listeningItems) {
      const best = progress.dictationBest[item.id];
      const label = `${item.level}${best !== undefined ? ` · ${best}%` : ""}`;
      const btn = el("button", {type: "button", className: "eng-pill", "aria-pressed": item.id === listening.id, text: label});
      btn.onclick = () => { selectedListeningId = item.id; dictationTyped = ""; dictationResult = null; renderPractice(); };
      lPills.append(btn);
    }
    const playNorm = el("button", {type: "button", className: "eng-btn-primary", text: "Слушать 1.0x"});
    playNorm.onclick = () => speakEnglish(listening.text, {button: playNorm});
    const playSlow = el("button", {type: "button", className: "eng-btn-soft", text: "Медленно 0.8x"});
    playSlow.onclick = () => speakEnglish(listening.text, {slow: true, button: playSlow});

    const input = el("textarea", {className: "eng-textarea", style: "min-height:84px;margin-top:12px", lang: "en", maxlength: "1000", placeholder: "Введи услышанное предложение на английском…"});
    input.value = dictationTyped;
    input.oninput = () => { dictationTyped = input.value; };
    const checkBtn = el("button", {type: "button", className: "eng-btn-primary", text: "Проверить диктант"});
    checkBtn.onclick = async () => {
      const clean = input.value.trim();
      if (!clean) { setStatus("Сначала запиши услышанную фразу по-английски.", true); return; }
      try {
        const res = await request("/api/english/check-dictation", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({itemId: listening.id, typed: clean}),
        });
        dictationResult = await res.json();
        progress.dictationBest[listening.id] = Math.max(progress.dictationBest[listening.id] || 0, dictationResult.accuracy);
        markDaily("practice");
        if (dictationResult.accuracy >= 80) syncProgress({kind: "dictation", itemId: listening.id, passed: true});
        setStatus("");
        renderPractice();
      } catch (err) {
        setStatus(err.message || "Не удалось проверить диктант.", true);
      }
    };
    listenCard.append(lPills, el("div", {className: "eng-actions"}, [playNorm, playSlow]), input, el("div", {className: "eng-actions"}, [checkBtn]));
    if (dictationResult) {
      const box = el("div", {className: "eng-feedback-box"});
      box.append(el("span", {className: "eng-badge", text: dictationResult.exact ? "Идеально · 100%" : `Точность: ${dictationResult.accuracy}%`}));
      box.append(el("p", {lang: "en", text: `Эталон: ${dictationResult.expected}`}));
      box.append(el("p", {className: "eng-muted", text: `Перевод: ${dictationResult.translation}`}));
      const chips = el("div", {className: "eng-diff-row"});
      for (const w of dictationResult.missed || []) chips.append(el("span", {className: "eng-chip-miss", text: `Пропущено: ${w}`}));
      for (const w of dictationResult.extra || []) chips.append(el("span", {className: "eng-chip-extra", text: `Лишнее: ${w}`}));
      if (!dictationResult.missed?.length && !dictationResult.extra?.length) chips.append(el("span", {className: "eng-chip-ok", text: "Все слова совпали"}));
      box.append(chips);
      listenCard.append(box);
    }

    const reading = curriculum.readingPassages.find(p => p.id === selectedReadingId) || curriculum.readingPassages[0];
    const readCard = el("article", {className: "eng-card"});
    readCard.append(el("h2", {text: "Чтение IELTS · True / False / Not Given"}));
    const rPills = el("div", {className: "eng-pill-row"});
    for (const p of curriculum.readingPassages) {
      const btn = el("button", {type: "button", className: "eng-pill", "aria-pressed": p.id === reading.id, text: `${p.level} · ${p.title}`});
      btn.onclick = () => { selectedReadingId = p.id; renderPractice(); };
      rPills.append(btn);
    }
    const readAudio = el("button", {type: "button", className: "eng-btn-soft", text: "Озвучить текст"});
    readAudio.onclick = () => speakEnglish(reading.passage, {button: readAudio});
    readCard.append(
      rPills,
      renderTimerBar(readingTimer, "Таймер чтения:", [{label: "Старт 15:00", seconds: 900, primary: true}, {label: "20:00", seconds: 1200}]),
      el("h3", {lang: "en", text: reading.title}),
      el("p", {className: "eng-passage", lang: "en", text: reading.passage}),
      el("div", {className: "eng-actions"}, [readAudio]),
    );

    reading.questions.forEach((q, idx) => {
      const qKey = `${reading.id}_${idx}`;
      const chosen = progress.readingAnswers[qKey];
      const block = el("div", {className: "eng-c1-box"});
      block.append(el("strong", {lang: "en", text: `${idx + 1}. ${q.q}`}));
      const opts = el("div", {className: "eng-pill-row"});
      q.options.forEach((opt, optIdx) => {
        const cls = ["eng-option"];
        if (chosen !== undefined) {
          if (optIdx === q.answer) cls.push("correct");
          else if (optIdx === chosen) cls.push("wrong");
        }
        const btn = el("button", {type: "button", className: cls.join(" "), text: opt});
        btn.onclick = () => {
          progress.readingAnswers[qKey] = optIdx;
          markDaily("practice");
          if (optIdx === q.answer) syncProgress({kind: "reading", topicId: reading.id, itemId: qKey, passed: true});
          renderPractice();
        };
        opts.append(btn);
      });
      block.append(opts);
      if (chosen !== undefined) block.append(el("p", {className: "eng-muted", text: q.explain}));
      readCard.append(block);
    });

    host.replaceChildren(el("div", {className: "english-grid"}, [listenCard, readCard]));
  }

  function renderMockExam() {
    const host = byId("eng-panel-mock");
    if (!host || !curriculum) return;
    const cards = curriculum.speakingCards || [];
    if (!cards.length) return;
    const activeCard = cards.find(c => c.id === selectedMockCardId) || cards[0];

    const nav = el("div", {className: "eng-pill-row"});
    for (const card of cards) {
      const btn = el("button", {type: "button", className: "eng-pill", "aria-pressed": card.id === activeCard.id, text: card.title});
      btn.onclick = () => { selectedMockCardId = card.id; mockStage = "part1"; mockTurns = []; mockScorecard = null; renderMockExam(); };
      nav.append(btn);
    }

    const stageRow = el("div", {className: "eng-pill-row"});
    for (const [id, label] of [
      ["part1", "Part 1 · Разминка"],
      ["part2", "Part 2 · Cue Card (1:00 + 2:00)"],
      ["part3", "Part 3 · Дискуссия"],
    ]) {
      const b = el("button", {type: "button", className: "eng-pill", "aria-pressed": mockStage === id, text: label});
      b.onclick = () => { mockStage = id; renderMockExam(); };
      stageRow.append(b);
    }

    const part1Questions = Array.isArray(activeCard.part1) && activeCard.part1.length
      ? activeCard.part1
      : ["Could you introduce this topic briefly?", "How relevant is it to your daily routine?"];
    const currentQuestion = mockStage === "part1"
      ? part1Questions.join(" ")
      : mockStage === "part2"
        ? activeCard.prompt
        : activeCard.part3;

    const examCard = el("article", {className: "eng-card"});
    examCard.append(el("h2", {text: `Экзаменационный билет: ${activeCard.title}`}), stageRow);

    if (mockStage === "part2") {
      examCard.append(renderTimerBar(speakingTimer, "IELTS Part 2 таймер:", [
        {label: "1:00 Подготовка", seconds: 60},
        {label: "2:00 Ответ", seconds: 120, primary: true},
      ]));
      const cueBox = el("div", {className: "eng-passage"});
      cueBox.append(el("strong", {lang: "en", text: activeCard.prompt}));
      const ul = el("ul", {className: "ielts-cue-bullets"});
      for (const bullet of activeCard.bullets || []) ul.append(el("li", {lang: "en", text: bullet}));
      cueBox.append(ul);
      examCard.append(cueBox);

      const prepArea = el("textarea", {
        className: "eng-textarea",
        style: "min-height:64px;margin-top:8px",
        lang: "en",
        maxlength: "600",
        placeholder: "Заметки на 1 мин подготовки (PPF: Past — Present — Future, ключевые слова)…",
      });
      prepArea.value = mockPrepNotes;
      prepArea.oninput = () => { mockPrepNotes = prepArea.value; };
      examCard.append(prepArea);
    } else {
      examCard.append(el("div", {className: "eng-passage", lang: "en", text: currentQuestion}));
    }

    const listenQ = el("button", {type: "button", className: "eng-btn-soft", text: "Слушать вопрос экзаменатора"});
    listenQ.onclick = () => speakEnglish(currentQuestion, {button: listenQ});
    const voiceChatBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Отвечать голосом с Сэмом →"});
    voiceChatBtn.onclick = () => {
      markDaily("speaking");
      if (typeof TalkPane !== "undefined" && TalkPane.openMode) TalkPane.openMode("ielts");
    };

    const answerArea = el("textarea", {
      className: "eng-textarea",
      style: "margin-top:10px",
      lang: "en",
      maxlength: "2000",
      placeholder: "Напиши или надиктуй свой ответ на текущий этап (Part 1 / Part 2 / Part 3)…",
    });
    answerArea.value = mockDraft;
    answerArea.oninput = () => { mockDraft = answerArea.value; };

    const addTurnBtn = el("button", {type: "button", className: "eng-btn-primary", text: "Сохранить ответ в сессию"});
    addTurnBtn.onclick = () => {
      const clean = answerArea.value.trim();
      if (!/[A-Za-z]/.test(clean)) { setStatus("Добавь ответ на английском языке.", true); return; }
      mockTurns.push({part: mockStage, question: currentQuestion, answer: clean});
      mockDraft = "";
      mockScorecard = null;
      if (mockStage === "part1") mockStage = "part2";
      else if (mockStage === "part2") mockStage = "part3";
      markDaily("speaking");
      setStatus("");
      renderMockExam();
    };

    examCard.append(
      el("div", {className: "eng-actions"}, [listenQ, voiceChatBtn]),
      answerArea,
      el("div", {className: "eng-actions"}, [addTurnBtn]),
    );

    const scoreCard = el("article", {className: "eng-card"});
    scoreCard.append(el("h2", {text: `IELTS Speaking Scorecard (${mockTurns.length} отв.)`}));
    if (!mockTurns.length) {
      scoreCard.append(el("p", {className: "eng-muted", text: "Ответь на 1–3 части билета слева или проговори диалог с Сэмом — здесь появится разбор по 4 официальным критериям IELTS Speaking."}));
    } else {
      const turnList = el("div", {className: "eng-plan-list"});
      mockTurns.forEach((t, idx) => {
        const rm = el("button", {type: "button", className: "eng-btn-soft", text: "Удалить"});
        rm.onclick = () => { mockTurns.splice(idx, 1); mockScorecard = null; renderMockExam(); };
        turnList.append(el("div", {className: "eng-plan-item"}, [
          el("div", {className: "eng-plan-copy"}, [
            el("strong", {text: `${t.part.toUpperCase()} · ${t.question.slice(0, 58)}`}),
            el("p", {className: "eng-muted", lang: "en", text: t.answer.slice(0, 140) + (t.answer.length > 140 ? "…" : "")}),
          ]),
          rm,
        ]));
      });
      scoreCard.append(turnList);

      const evalBtn = el("button", {type: "button", className: "eng-btn-primary", text: mockBusy ? "Оцениваю Speaking…" : "Получить Speaking Scorecard (4 критерия)"});
      evalBtn.disabled = mockBusy;
      evalBtn.onclick = async () => {
        mockBusy = true;
        setStatus("Анализирую Fluency, лексику, грамматику и стиль речи…");
        renderMockExam();
        try {
          const res = await request("/api/english/speaking-scorecard", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({turns: mockTurns, targetBand: userProfile?.targetBand || "7.5"}),
          });
          mockScorecard = await res.json();
          markDaily("speaking");
          await syncProgress({
            kind: "speaking_mock",
            topicId: activeCard.id,
            itemId: `mock_${activeCard.id}_${mockTurns.length}`,
            passed: (mockScorecard.overallBand || 0) >= 6.0,
            band: mockScorecard.overallBand,
          });
          setStatus("");
        } catch (err) {
          setStatus(err.message || "Не удалось оценить Speaking-сессию.", true);
        } finally {
          mockBusy = false;
          renderMockExam();
        }
      };
      const clearBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Сбросить сессию"});
      clearBtn.onclick = () => { mockTurns = []; mockScorecard = null; renderMockExam(); };
      scoreCard.append(el("div", {className: "eng-actions"}, [evalBtn, clearBtn]));
    }

    if (mockScorecard) {
      const fb = el("div", {className: "eng-feedback-box"});
      fb.append(el("span", {className: "eng-badge", text: `${mockScorecard.scoreLabel} · ${mockScorecard.wordCount} слов`}));
      const grid = renderCriteriaGrid(mockScorecard.criteria);
      if (grid) fb.append(grid);
      fb.append(el("p", {text: mockScorecard.summary}));
      if (mockScorecard.corrections?.length) {
        const ul = el("ul", {className: "ielts-cue-bullets"});
        for (const c of mockScorecard.corrections) ul.append(el("li", {text: c}));
        fb.append(el("h3", {text: "Точки роста к Band 8.0"}), ul);
      }
      if (mockScorecard.improvedVersion) {
        fb.append(el("h3", {text: "Модельный ответ Band 8–9"}));
        fb.append(el("p", {className: "eng-example", lang: "en", text: mockScorecard.improvedVersion}));
        const playBtn = el("button", {type: "button", className: "eng-btn-soft", text: "Послушать эталон Band 8–9"});
        playBtn.onclick = () => speakEnglish(mockScorecard.improvedVersion, {button: playBtn});
        fb.append(playBtn);
      }
      scoreCard.append(fb);
    }

    host.replaceChildren(nav, el("div", {className: "english-grid"}, [examCard, scoreCard]));
  }

  function renderActiveTab() {
    renderStats();
    for (const btn of byId("english-tabs").querySelectorAll("[data-eng-tab]")) {
      const active = btn.dataset.engTab === activeTab;
      btn.setAttribute("aria-selected", String(active));
      const panel = byId(`eng-panel-${btn.dataset.engTab}`);
      if (panel) panel.hidden = !active;
    }
    if (!curriculum) return;
    if (activeTab === "overview") renderOverview();
    else if (activeTab === "mock") renderMockExam();
    else if (activeTab === "vocab") renderVocab();
    else if (activeTab === "grammar") renderGrammar();
    else if (activeTab === "writing") renderWriting();
    else if (activeTab === "practice") renderPractice();
  }

  function setTab(tabId) {
    if (!["overview", "mock", "vocab", "grammar", "writing", "practice"].includes(tabId)) return;
    activeTab = tabId;
    renderActiveTab();
  }

  let bound = false;
  function bindEvents() {
    if (bound) return;
    bound = true;
    for (const btn of byId("english-tabs").querySelectorAll("[data-eng-tab]")) {
      btn.onclick = () => setTab(btn.dataset.engTab);
    }
    byId("english-start-ielts").onclick = () => {
      markDaily("speaking");
      TalkPane.openMode("ielts");
    };
    byId("english-start-free").onclick = () => {
      markDaily("speaking");
      TalkPane.openMode("free");
    };
  }

  async function open() {
    bindEvents();
    setStatus("Загружаю программу обучения…");
    try {
      await Promise.all([getCurriculum(), getProfile(true)]);
      setStatus("");
      renderActiveTab();
    } catch (err) {
      setStatus(err.message || "Не удалось загрузить учебные материалы.", true);
    }
  }

  return {open, setTab, getCurriculum, speakEnglish, stopAudio};
})();
window.EnglishTrainer = EnglishTrainer;
