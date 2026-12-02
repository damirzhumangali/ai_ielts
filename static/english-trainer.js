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
  let currentAudio = null;
  let currentAudioUrl = "";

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
        el("button", {type: "button", className: "eng-btn-primary", text: "Открыть словарь C1"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Грамматика и тесты"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Перевод RU → EN"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Диктанты и чтение"}, []),
        el("button", {type: "button", className: "eng-btn-soft", text: "Повторение (Spaced)"}, []),
      ]),
    ]);
    const btns = actionsCard.querySelectorAll("button");
    btns[0].onclick = () => setTab("vocab");
    btns[1].onclick = () => setTab("grammar");
    btns[2].onclick = () => setTab("writing");
    btns[3].onclick = () => setTab("practice");
    btns[4].onclick = () => { location.hash = "#review"; };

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
      fb.append(el("span", {className: "eng-badge", text: `${writingFeedback.scoreLabel} · ${writingFeedback.wordCount} слов`}));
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
    readCard.append(rPills, el("h3", {lang: "en", text: reading.title}), el("p", {className: "eng-passage", lang: "en", text: reading.passage}), el("div", {className: "eng-actions"}, [readAudio]));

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
    else if (activeTab === "vocab") renderVocab();
    else if (activeTab === "grammar") renderGrammar();
    else if (activeTab === "writing") renderWriting();
    else if (activeTab === "practice") renderPractice();
  }

  function setTab(tabId) {
    if (!["overview", "vocab", "grammar", "writing", "practice"].includes(tabId)) return;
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
      await getCurriculum();
      setStatus("");
      renderActiveTab();
    } catch (err) {
      setStatus(err.message || "Не удалось загрузить учебные материалы.", true);
    }
  }

  return {open, setTab, getCurriculum, speakEnglish, stopAudio};
})();
window.EnglishTrainer = EnglishTrainer;
