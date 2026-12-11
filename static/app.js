"use strict";

const byId = id => document.getElementById(id);
const params = values => new URLSearchParams(values).toString();
const lessonTitles = new Map([...byId("lesson-picker").querySelectorAll("a")].map(link =>
  [link.id.slice(5), link.textContent]));
const lessonHash = id => id === "intro" ? "#lesson" : "#" + id;
let activeLesson = "", lessonInfo = null, lessonOrder = null, stepState = "", practiceErrors = [];
let attempts = 0;
let lessonTalkMemory = null;
let lessonRequest = null, asrRequest = null;
let reviewRequest = null, reviewCard = null, reviewPassed = false, reviewedCount = 0;
let demoReview = false;
const lessonComplete = () => !!lessonInfo && state === lessonInfo.doneState;
function currentStep() {
  const step = lessonInfo?.steps.find(entry => entry.state === stepState);
  const variant = lessonInfo?.stepVariants?.[state];
  return variant && step ? { ...step, ...variant } : step;
}
const player = new Audio();
const lessonVoice = byId("lesson-voice");
const voicePreferenceKey = "speaking-tutor.lesson-voice";
let preferredVoice = lessonVoice.value, teacherPack = null;
try {
  const stored = localStorage.getItem(voicePreferenceKey);
  if (Array.from(lessonVoice.options).some(option => option.value === stored)) preferredVoice = stored;
} catch { /* Voice selection also works when browser storage is unavailable. */ }
function setTeacherPack(pack) {
  teacherPack = pack?.available ? pack : null;
  const option = lessonVoice.querySelector('option[value="pack"]');
  option.hidden = option.disabled = !teacherPack;
  option.textContent = teacherPack ? "Диктор всего урока · " + teacherPack.speaker : "Диктор всего урока";
  lessonVoice.value = preferredVoice === "pack" && !teacherPack ? "native" : preferredVoice;
}
setTeacherPack(null);
let state = "", lessonBusy = false, studioBusy = false, voiceState = null;
let recording = null, pendingMic = null, micGeneration = 0, recordingBusy = false;
let preferPCM = false;
let liveSession = null;
const answerTakes = { lesson: {}, review: {}, talk: {} };
const answerNode = (area, name) => byId(area === "lesson" ? name : area + "-" + name);
let recognizableLines = [];
let clip = null, previewURL = null, playingURL = null, playVersion = 0, listenVersion = 0;
let chosenCompareLine = "";
let playbackRequest = null, bufferedPlayer = null;
let talkOutputContext = null;

function say(id, text, error = false) {
  const node = byId(id);
  node.textContent = text;
  node.classList.toggle("error", error);
  if (error && (id === "talk-status" || id === "talk-audio-status")) TalkPane.phase("error");
}

async function request(url, options = {}) {
  let response;
  try {
    response = await fetch(url, { cache: "no-store", ...options });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new Error("Нет связи с локальным приложением. Открой «Открыть урок.command» в Finder и попробуй ещё раз.");
  }
  if (response.ok) return response;
  const details = await response.json().catch(() => ({}));
  throw Object.assign(new Error(details.error || details.message || "Запрос не выполнен. Попробуй ещё раз."), { status: response.status });
}

const postJSON = (url, body) => request(url, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body)
}).then(r => r.json());

function lockControls() {
  const micActive = !!recording || !!pendingMic;
  const lessonLive = liveSession?.area === "lesson";
  const liveBusy = lessonLive && !liveSession.confirming;
  const lessonLocked = lessonBusy || lessonComplete() || !state || micActive || recordingBusy || liveBusy;
  const canEditCheck = lessonLive && !!liveSession.check && !lessonBusy && !lessonComplete();
  byId("answer").disabled = byId("send").disabled = !canEditCheck && lessonLocked;
  for (const button of byId("supported-lines").querySelectorAll("button")) button.disabled = lessonLocked;
  for (const button of byId("heard-options").querySelectorAll("button")) button.disabled = lessonLocked;
  lessonVoice.disabled = lessonBusy || !state || micActive || recordingBusy || !!liveSession;
  byId("autoplay").disabled = !!liveSession;
  const liveButton = byId("live-talk");
  liveButton.disabled = !lessonLive && (lessonLocked || !!byId("answer").value.trim());
  liveButton.setAttribute("aria-pressed", String(lessonLive));
  liveButton.textContent = lessonLive ? "Остановить разговор" : "Разговор без нажатий";
  const taking = pendingMic || recording;
  const lessonMicLocked = lessonBusy || lessonComplete() || !state || recordingBusy || (taking && taking.area !== "lesson");
  byId("lesson-mic").disabled = lessonMicLocked || liveBusy || !!liveSession?.check || !!taking?.freeQuestion;
  byId("question-mic").disabled = lessonMicLocked || !!liveSession || (taking && !taking.freeQuestion);
  const reviewLocked = !!reviewRequest || reviewPassed || !reviewCard;
  byId("review-answer").disabled = byId("review-send").disabled = reviewLocked || micActive || recordingBusy;
  byId("review-mic").disabled = reviewLocked || recordingBusy || (pendingMic && pendingMic.area !== "review") || (recording && recording.area !== "review");
  byId("review-play").disabled = micActive || recordingBusy;
  for (const button of byId("review-heard-options").querySelectorAll("button")) button.disabled = reviewLocked || micActive || recordingBusy;
  TalkPane.lock({ micActive, recordingBusy, micArea: (pendingMic || recording)?.area, live: liveSession?.area === "talk" });
  byId("studio-mic").disabled = studioBusy || !byId("line").value || (pendingMic && pendingMic.area !== "studio") || recordingBusy || (recording && recording.area !== "studio");
  byId("kind").disabled = studioBusy || micActive || recordingBusy;
  byId("line").disabled = studioBusy || micActive || recordingBusy || !byId("line").options.length;
  byId("save-example").disabled = studioBusy || micActive || recordingBusy || !clip;
  byId("train").disabled = studioBusy || micActive || recordingBusy || !voiceState;
  const compareLocked = studioBusy || micActive || recordingBusy || !byId("compare-line").value;
  byId("compare-line").disabled = compareLocked;
  byId("compare-starter").disabled = compareLocked || !voiceState?.starterAvailable;
  byId("compare-profile").disabled = compareLocked || !voiceState?.voiceProfile?.ready;
  byId("play-voice-demo").disabled = studioBusy || micActive || recordingBusy;
}

let grammarRequest = null;

function renderExplanation(reply) {
  const result = byId("grammar-result");
  const answer = document.createElement("p");
  answer.className = "grammar-answer";
  answer.textContent = reply.answer;
  result.replaceChildren(answer);
  if (!reply.found) return;
  if (reply.examples?.length) {
    const examples = document.createElement("dl");
    for (const pair of reply.examples) {
      const english = document.createElement("dt");
      english.lang = "en";
      english.textContent = pair.en;
      const russian = document.createElement("dd");
      russian.textContent = pair.ru;
      examples.append(english, russian);
    }
    result.append(examples);
  }
  if (reply.contrast) {
    const note = document.createElement("p");
    note.className = "grammar-contrast";
    note.textContent = reply.contrast;
    result.append(note);
  }
  if (reply.source?.title) {
    const source = document.createElement("p");
    source.className = "grammar-source";
    source.textContent = "Из карточки «" + reply.source.title + "»";
    result.append(source);
  }
}

async function explainGrammar(raw) {
  grammarRequest?.abort();
  grammarRequest = null;
  const query = raw.trim();
  const input = byId("grammar-query");
  const result = byId("grammar-result");
  result.replaceChildren();
  result.removeAttribute("aria-busy");
  if (!query) {
    input.setAttribute("aria-invalid", "true");
    say("grammar-status", "Введи вопрос или выбери один из примеров.");
    input.focus();
    return;
  }
  input.removeAttribute("aria-invalid");
  const controller = new AbortController();
  grammarRequest = controller;
  const timeout = setTimeout(() => controller.abort(), 12000);
  result.setAttribute("aria-busy", "true");
  say("grammar-status", "Ищу объяснение…");
  try {
    const response = await request("/api/explain", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }), signal: controller.signal
    });
    const reply = await response.json();
    if (grammarRequest !== controller) return;
    if (typeof reply.answer !== "string" || !reply.answer.trim())
      throw new Error("Не удалось получить объяснение. Попробуй ещё раз.");
    say("grammar-status", "");
    renderExplanation(reply);
  } catch (error) {
    if (grammarRequest === controller)
      say("grammar-status", controller.signal.aborted ? "Поиск занял слишком много времени. Попробуй ещё раз." : error.message, true);
  } finally {
    clearTimeout(timeout);
    if (grammarRequest === controller) {
      grammarRequest = null;
      result.removeAttribute("aria-busy");
    }
  }
}

byId("grammar-form").onsubmit = event => {
  event.preventDefault();
  explainGrammar(byId("grammar-query").value);
};
byId("grammar-query").oninput = event => event.target.removeAttribute("aria-invalid");
byId("grammar-prompts").onclick = event => {
  if (event.target.tagName !== "BUTTON") return;
  byId("grammar-query").value = event.target.textContent;
  explainGrammar(event.target.textContent);
};

function unlockTalkOutput() {
  // Resume during the click or Enter key, before waiting for the text and
  // voice requests. This output context never requests a microphone stream.
  if (navigator.userActivation?.isActive === false) return;
  const Context = window.AudioContext || window.webkitAudioContext;
  if (!Context) return;
  try {
    if (!talkOutputContext || talkOutputContext.state === "closed") talkOutputContext = new Context();
    if (talkOutputContext.state !== "running") talkOutputContext.resume().catch(() => { });
  } catch { /* The HTML audio player is still available. */ }
}

function closeTalkOutput() {
  if (talkOutputContext && talkOutputContext.state !== "closed") talkOutputContext.close().catch(() => { });
  talkOutputContext = null;
}

function haltPlayer() {
  playVersion++;
  if (TalkPane.setReplyPlaying() || byId("coach-face").dataset.phase === "speaking") TalkPane.afterSpoken();
  TalkPane.clearSubtitle?.();
  playbackRequest?.abort();
  playbackRequest = null;
  if (bufferedPlayer) {
    bufferedPlayer.onended = null;
    bufferedPlayer.stop();
    bufferedPlayer.disconnect();
    bufferedPlayer = null;
  }
  player.onended = null;
  player.onerror = null;
  player.onplaying = null;
  player.pause();
  player.removeAttribute("src");
  player.load();
  if (playingURL) URL.revokeObjectURL(playingURL);
  playingURL = null;
  say("compare-status", "");
  say("supported-status", "");
  say("review-audio-status", "");
  say("talk-audio-status", "");
}

const previewIds = ["preview", "lesson-preview", "review-preview", "talk-preview", "unheard-preview", "coach-word-preview"];
function pausePreviews() {
  for (const id of previewIds) byId(id).pause();
}

function endLive() {
  if (!liveSession) return;
  clearTimeout(liveSession.timer);
  if (liveSession.area === "talk") {
    TalkPane.phase("idle");
    TalkPane.cancelExchange(liveSession);
    if (liveSession.context && liveSession.context.state !== "closed") liveSession.context.close().catch(() => { });
  }
  liveSession = null;
  lockControls();
}

function stopLive(message) {
  if (!liveSession) return;
  const area = liveSession.area;
  endLive();
  stopRecordingWork();
  haltPlayer();
  if (message) say(area + "-status", message);
  lockControls();
}

function cancelVoiceCheck() {
  if (liveSession?.area !== "lesson" || !liveSession.check) return;
  clearTimeout(liveSession.timer);
  liveSession.check = null;
  liveSession.confirming = true;
  stopRecordingWork();
  haltPlayer();
  lockControls();
  say("lesson-status", "Проверь ответ в поле и нажми «Ответить».");
}

const voiceCheckCue = "Скажи «Yes, that's right» для подтверждения или «Try again», чтобы записать ответ заново.";
const talkCheckCue = "Скажи «Yes», чтобы отправить реплику, или «No», чтобы произнести её заново.";

function playVoiceClip(blob, context, signal, onPlaying) {
  return new Promise((resolve, reject) => {
    const finish = error => {
      signal.removeEventListener("abort", cancelled);
      if (error) reject(error);
      else resolve();
    };
    const cancelled = () => finish();
    signal.addEventListener("abort", cancelled, { once: true });
    const playBuffer = async () => {
      const audio = await context.decodeAudioData(await blob.arrayBuffer());
      if (signal.aborted) return;
      const source = context.createBufferSource();
      source.buffer = audio;
      source.connect(context.destination);
      source.onended = () => {
        source.disconnect();
        bufferedPlayer = null;
        finish();
      };
      bufferedPlayer = source;
      source.start();
      onPlaying();
    };
    if (playingURL) URL.revokeObjectURL(playingURL);
    playingURL = URL.createObjectURL(blob);
    player.src = playingURL;
    player.playbackRate = 1;
    player.onplaying = onPlaying;
    player.onended = () => finish();
    player.onerror = () => finish(new Error("Не удалось воспроизвести звук."));
    player.play().catch(error => {
      if (signal.aborted) return;
      if (error.name !== "NotAllowedError" || context?.state !== "running") throw error;
      return playBuffer();
    }).catch(finish);
  });
}

function animateSpokenAudio(face, audio, context, start, signal) {
  if (!face?.setSpeechLevel || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const samples = audio.getChannelData(0);
  const windowSize = Math.round(.025 * audio.sampleRate);
  function frame() {
    const at = Math.max(0, Math.floor((context.currentTime - start) * audio.sampleRate));
    if (signal.aborted || at >= samples.length || face.dataset.phase !== "speaking") return;
    const end = Math.min(at + windowSize, samples.length);
    let energy = 0;
    for (let i = at; i < end; i += 4) energy += samples[i] * samples[i];
    const rms = Math.sqrt(energy / Math.ceil((end - at) / 4));
    face.setSpeechLevel(Math.min(1, Math.max(0, (rms - .004) * 9)));
    requestAnimationFrame(frame);
  }
  frame();
}

async function loadCoachClip(url, part, tone, signal) {
  const voiceLang = typeof TalkPane !== "undefined" ? TalkPane.voiceLangFor?.(part) : "";
  const targetUrl = voiceLang && !/[?&]language=/.test(url)
    ? url + (url.includes("?") ? "&" : "?") + "language=" + encodeURIComponent(voiceLang)
    : url;
  const response = await request(targetUrl, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: part, tone }), signal
  });
  return { blob: await response.blob(), preserveTiming: response.headers.get("X-Sam-Prosody") === "reference-timing" };
}

async function speak(text, playbackMode = "", area = "lesson", live = null, nextQuestion = "", tone = "neutral", voiceBeats = null, dynamicReply = false, preview = null) {
  if (liveSession && !live) stopLive();
  if (recording || pendingMic) return;
  haltPlayer();
  pausePreviews();
  const ticket = playVersion;
  const controller = new AbortController();
  playbackRequest = controller;
  const mode = playbackMode || lessonVoice.value;
  const practice = mode === "practice";
  const openReply = mode === "talk";
  const coach = openReply && area === "talk" && TalkPane.coaching();
  if (coach && !live) {
    unlockTalkOutput();
    TalkPane.setReplyPlaying(text, tone);
  }
  const outputContext = live?.context || (coach ? talkOutputContext : null);
  const rate = coach ? TalkPane.playbackRate() : 1;
  // The server stretches a slow F5 clip before playback so that the unlocked
  // Web Audio buffer can run at its native pitch, including on an automatic reply.
  const replyVoiceUrl = openReply ? TalkPane.voiceUrl(coach ? "/api/coach/voice" : "/api/talk/voice", rate, dynamicReply) : null;
  const staged = coach && Array.isArray(voiceBeats) && voiceBeats.length > 0 &&
    voiceBeats.every(beat => typeof beat?.text === "string" && typeof beat.voiceText === "string" &&
      ["neutral", "encouraging", "playful", "angry"].includes(beat.tone)) &&
    voiceBeats.map(beat => beat.voiceText).join(" ") === text;
  if (coach) TalkPane.phase("thinking", "neutral");
  const statusId = openReply ? (area === "talk" ? "talk-audio-status" : "lesson-status")
    : area === "review" ? "review-audio-status" : practice ? "supported-status" : "compare-status";
  const voiceLabel = practice ? text : { starter: "Стартовый голос", profile: "Мой тембр", demo: "Пример обучения" }[mode];
  function armPlaybackTimeout() {
    clearTimeout(live.timer);
    const timeout = coach ? 120000 : openReply ? 60000 : 20000;
    live.timer = setTimeout(() => {
      if (liveSession === live) stopLive("Воспроизведение прервано. Можно снова включить разговор.");
    }, timeout);
  }
  if (live) {
    const message = live.check ? "Распознано «" + live.check.text + "». " + (area === "talk" ? (live.check?.language === "ru" ? "Скажи «Да» или «Нет»." : talkCheckCue) : voiceCheckCue)
      : "Слушай ответ. Когда собеседник закончит, микрофон включится снова.";
    say(area + "-status", message);
    armPlaybackTimeout();
  }
  if (playbackMode) say(statusId, "Готовим звук…");
  try {
    let url = "/api/voice?" + params(mode === "pack" ? { text, mode, lesson: activeLesson } : { text, mode });
    if (live?.check && area === "lesson") url = "/api/confirm-voice?" + params({ state: live.check.state, text: live.check.text });
    if (practice) url = "/api/practice-voice?" + params({ text, state: area === "review" ? reviewCard.state : state });
    if (mode === "demo") url = "/static/voice-demo.wav";
    const script = staged ? voiceBeats : [{ text, voiceText: text, tone }];
    const phrases = [];
    for (const beat of script) {
      const chunks = coach ? VoiceTurn.referenceVoiceParts(beat.voiceText, beat.tone, dynamicReply) : [text];
      for (const chunk of chunks) {
        phrases.push({ spoken: chunk, tone: beat.tone });
      }
    }
    const parts = phrases.map(phrase => phrase.spoken);
    if (!parts.length || ticket !== playVersion) return;
    if (preview) controller.signal.addEventListener("abort", () => preview.controller.abort(), { once: true });
    const loadClip = async (part, index) => {
      if (coach) {
        const cached = index === 0 && preview?.clip;
        if (cached && cached.part === part && cached.url === replyVoiceUrl && cached.tone === phrases[index].tone) {
          const clip = await cached.result;
          if (clip) return clip;
        }
        return loadCoachClip(replyVoiceUrl, part, phrases[index].tone, controller.signal);
      }
      const response = openReply ? await request(replyVoiceUrl, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: part }), signal: controller.signal
      }) : await request(url, { signal: controller.signal });
      return { blob: await response.blob(), preserveTiming: response.headers.get("X-Sam-Prosody") === "reference-timing" };
    };
    const clips = VoiceTurn.voiceClips(parts, loadClip, controller.signal, coach ? 2 : 1);
    const onPlaying = (index, audio, start) => {
      if (ticket !== playVersion) return;
      if (live) armPlaybackTimeout();
      if (coach) TalkPane.phase("speaking", phrases[index].tone);
      if (coach && audio) {
        animateSpokenAudio(byId("coach-face"), audio, outputContext, start, controller.signal);
        TalkPane.syncClipSubtitles?.(parts[index], {
          audio, context: outputContext, start, signal: controller.signal, tone: phrases[index].tone,
        });
      } else if (coach && openReply) {
        TalkPane.syncClipSubtitles?.(parts[index], {
          playerEl: player, signal: controller.signal, tone: phrases[index].tone,
        });
      }
      if (playbackMode) say(statusId, openReply ? "Звучит ответ." : "Звучит · " + voiceLabel);
    };
    if (coach && outputContext?.state === "running") {
      await VoiceTurn.playReferenceClips(clips, parts, outputContext, controller.signal, onPlaying);
    } else {
      let index = 0;
      for await (const { blob } of clips) {
        if (ticket !== playVersion) return;
        if (live) armPlaybackTimeout();
        await playVoiceClip(blob, outputContext, controller.signal, () => onPlaying(index));
        index++;
      }
    }
    if (ticket !== playVersion || controller.signal.aborted) return;
    if (nextQuestion) {
      if (liveSession !== live || byId("lesson").hidden) return;
      if (live) clearTimeout(live.timer);
      speak(nextQuestion, "", "lesson", live);
    } else if (live) {
      if (liveSession !== live) return;
      if (coach) TalkPane.afterSpoken(live);
      clearTimeout(live.timer);
      // Wait for room echo after the final clip before reopening the microphone.
      live.timer = setTimeout(() => {
        if (liveSession === live && !document.hidden && !byId(area).hidden) record(area, live);
      }, 350);
    } else if (playbackMode) {
      say(statusId, practice || openReply ? "" : "Прослушано · " + voiceLabel);
      if (coach) TalkPane.afterSpoken();
    }
  } catch (error) {
    if (ticket !== playVersion) return;
    if (live?.check && area === "lesson") {
      cancelVoiceCheck();
      return;
    }
    if (live) endLive();
    if (coach) TalkPane.afterSpoken();
    if (openReply) {
      if (live) say(area + "-status", "Голосовой разговор приостановлен.");
      let message = error.message;
      if (error.name === "NotAllowedError") message = "Нажми «Слушать», чтобы включить звук.";
      else if (coach && !error.status) message = "Не удалось воспроизвести голос из записи. " + message;
      say(statusId, message, true);
    } else if (practice) {
      say(statusId, error.name === "NotAllowedError" ? "Нажми на фразу ещё раз, чтобы услышать образец." : error.message, true);
    } else if (playbackMode) {
      const message = error.status === 409 ? "Сначала запиши фразы и обучи свой тембр."
        : error.name === "NotAllowedError" ? "Нажми на название голоса ещё раз, чтобы воспроизвести звук." : error.message;
      say("compare-status", message, true);
    } else if (error.status === 404 && mode === "lesson") {
      say("lesson-status", "Для этой реплики ещё нет голоса. Запиши её во вкладке «Записи» и обучи модель.");
      byId("to-studio").hidden = false;
    } else {
      say("lesson-status", error.name === "NotAllowedError" ? "Нажми «Слушать» рядом с репликой, чтобы включить звук." : error.message, true);
    }
  } finally {
    if (playbackRequest === controller) {
      controller.abort();
      playbackRequest = null;
      if (coach && !live) TalkPane.setReplyPlaying();
    }
  }
}

function createCoachSpeechQueue({ rate = 1, live = null, initialTone = "neutral", dynamicReply = true } = {}) {
  haltPlayer();
  pausePreviews();
  const ticket = playVersion;
  const controller = new AbortController();
  playbackRequest = controller;
  const replyVoiceUrl = TalkPane.voiceUrl("/api/coach/voice", rate, dynamicReply);
  const outputContext = live?.context || talkOutputContext;
  let currentTone = initialTone;
  let firstPart = true;
  let playChain = Promise.resolve();
  let lastScheduledDone = Promise.resolve();
  let ended = false;
  let nextTime = 0;
  let inFlight = false;
  let pumpScheduled = false;
  let pumpPromise = Promise.resolve();
  const pendingQueue = [];
  const activeSources = new Set();
  const activeTimers = new Set();

  controller.signal.addEventListener("abort", () => {
    for (const id of activeTimers) clearTimeout(id);
    activeTimers.clear();
    for (const source of activeSources) {
      try { source.stop(); } catch { }
      source.disconnect();
    }
    activeSources.clear();
    pendingQueue.length = 0;
    nextTime = 0;
  }, { once: true });

  function armTimeout() {
    if (!live) return;
    clearTimeout(live.timer);
    live.timer = setTimeout(() => {
      if (liveSession === live) stopLive("Воспроизведение прервано. Можно снова включить разговор.");
    }, 120000);
  }

  function fetchPart(part, batchTone) {
    return loadCoachClip(replyVoiceUrl, part, batchTone, controller.signal).then(async clip => {
      if (!clip || controller.signal.aborted || ticket !== playVersion) return null;
      if (outputContext?.state === "suspended") {
        await outputContext.resume().catch(() => { });
      }
      let ready = { blob: clip.blob, audio: null };
      if (outputContext?.state === "running") {
        const decoded = await outputContext.decodeAudioData(await clip.blob.arrayBuffer());
        if (controller.signal.aborted || ticket !== playVersion) return null;
        const raw = decoded.getChannelData(0);
        const trimmed = clip.preserveTiming ? raw : VoiceTurn.referencePlaybackSamples(raw, decoded.sampleRate, true, part);
        if (trimmed === raw) {
          ready = { blob: clip.blob, audio: decoded };
        } else {
          const buffer = outputContext.createBuffer(1, trimmed.length, decoded.sampleRate);
          buffer.copyToChannel(trimmed, 0);
          ready = { blob: clip.blob, audio: buffer };
        }
      }
      return { ready, batchTone };
    });
  }

  let fetchChain = Promise.resolve();
  let pumpTimer = null;

  controller.signal.addEventListener("abort", () => {
    clearTimeout(pumpTimer);
    pumpTimer = null;
  }, { once: true });

  function enqueuePart(part, batchTone) {
    // Pipeline HTTP synthesis + decoding strictly in order without waiting for playback to finish.
    const nextReady = fetchChain.then(() => {
      if (controller.signal.aborted || ticket !== playVersion) return null;
      return fetchPart(part, batchTone);
    });
    fetchChain = nextReady.catch(() => null);
    playChain = playChain.then(async () => {
      const item = await nextReady;
      if (!item || controller.signal.aborted || ticket !== playVersion) return;
      const { ready } = item;
      if (ready.audio && outputContext?.state === "running") {
        const source = outputContext.createBufferSource();
        source.buffer = ready.audio;
        source.connect(outputContext.destination);
        const now = outputContext.currentTime;
        const startAt = Math.max(now, nextTime);
        nextTime = startAt + ready.audio.duration;
        activeSources.add(source);
        lastScheduledDone = new Promise(resolve => {
          source.onended = () => {
            activeSources.delete(source);
            source.disconnect();
            if (bufferedPlayer === source) bufferedPlayer = null;
            resolve();
          };
        });
        const applyCue = () => {
          if (controller.signal.aborted || ticket !== playVersion) return;
          armTimeout();
          say("talk-audio-status", "Звучит ответ.");
          bufferedPlayer = source;
          TalkPane.phase("speaking", item.batchTone);
          animateSpokenAudio(byId("coach-face"), ready.audio, outputContext, startAt, controller.signal);
          TalkPane.syncClipSubtitles?.(part, {
            audio: ready.audio, context: outputContext, start: startAt, signal: controller.signal, tone: item.batchTone,
          });
        };
        const delayMs = (startAt - now) * 1000;
        if (delayMs > 12) {
          const cueId = setTimeout(() => { activeTimers.delete(cueId); applyCue(); }, delayMs);
          activeTimers.add(cueId);
        } else {
          applyCue();
        }
        source.start(startAt);
        return;
      }
      lastScheduledDone = lastScheduledDone.then(() => {
        if (controller.signal.aborted || ticket !== playVersion) return;
        armTimeout();
        say("talk-audio-status", "Звучит ответ.");
        return playVoiceClip(ready.blob, outputContext, controller.signal, () => {
          TalkPane.phase("speaking", item.batchTone);
          TalkPane.syncClipSubtitles?.(part, {
            playerEl: player, signal: controller.signal, tone: item.batchTone,
          });
        });
      });
      return lastScheduledDone;
    });
  }

  function runBatch(batchText, batchTone) {
    const cleanBatch = VoiceTurn.cleanSpokenText ? VoiceTurn.cleanSpokenText(batchText) : batchText;
    if (!cleanBatch) return;
    const parts = cleanBatch.length > 145 ? VoiceTurn.referenceVoiceParts(cleanBatch, batchTone, dynamicReply) : [cleanBatch];
    for (const part of parts) {
      if (controller.signal.aborted || ticket !== playVersion) return;
      enqueuePart(part, batchTone);
    }
  }

  async function drainQueue() {
    if (inFlight) return;
    inFlight = true;
    try {
      while (pendingQueue.length && !controller.signal.aborted && ticket === playVersion) {
        const first = pendingQueue.shift();
        let text = first.text;
        const tone = first.tone;
        while (pendingQueue.length && pendingQueue[0].tone === tone &&
          text.length + 1 + pendingQueue[0].text.length <= 160) {
          text += " " + pendingQueue.shift().text;
        }
        runBatch(text, tone);
      }
    } finally {
      inFlight = false;
      if (pendingQueue.length && !controller.signal.aborted && ticket === playVersion) schedulePump();
    }
  }

  function schedulePump(holdMs = 0) {
    if (inFlight || pumpScheduled) return;
    if (holdMs > 0) {
      if (!pumpTimer) {
        pumpTimer = setTimeout(() => {
          pumpTimer = null;
          if (!controller.signal.aborted && ticket === playVersion && pendingQueue.length) {
            pumpPromise = pumpPromise.then(drainQueue);
          }
        }, holdMs);
      }
      return;
    }
    if (pumpTimer) {
      clearTimeout(pumpTimer);
      pumpTimer = null;
    }
    pumpScheduled = true;
    queueMicrotask(() => {
      pumpScheduled = false;
      if (!controller.signal.aborted && ticket === playVersion && pendingQueue.length) {
        pumpPromise = pumpPromise.then(drainQueue);
      }
    });
  }

  return {
    setTone(tone) {
      if (["neutral", "encouraging", "playful", "angry"].includes(tone)) currentTone = tone;
    },
    push(spoken, toneOverride) {
      if (ended || controller.signal.aborted || ticket !== playVersion) return;
      if (firstPart) {
        firstPart = false;
        const [first, ...rest] = VoiceTurn.referenceVoiceParts(spoken, toneOverride || currentTone, dynamicReply);
        if (!first) return;
        enqueuePart(first, toneOverride || currentTone);
        if (!rest.length) return;
        spoken = rest.join(" ");
      }
      pendingQueue.push({ text: spoken, tone: toneOverride || currentTone });
      schedulePump(0);
    },
    async finish(finalSpoken = "", finalTone = currentTone) {
      ended = true;
      currentTone = finalTone;
      if (finalSpoken && !live) TalkPane.setReplyPlaying(finalSpoken, finalTone);
      try {
        while (pumpScheduled || inFlight || pendingQueue.length) {
          schedulePump();
          await Promise.resolve();
          await pumpPromise;
          if (controller.signal.aborted || ticket !== playVersion) return;
        }
        await playChain;
        await lastScheduledDone;
        if (ticket !== playVersion || controller.signal.aborted) return;
        say("talk-audio-status", "");
        if (live && liveSession === live) {
          TalkPane.afterSpoken(live);
          clearTimeout(live.timer);
          live.timer = setTimeout(() => {
            if (liveSession === live && !document.hidden && !byId("talk").hidden) record("talk", live);
          }, 350);
        } else {
          TalkPane.afterSpoken();
        }
      } catch (error) {
        if (ticket !== playVersion || controller.signal.aborted) return;
        if (live) endLive();
        TalkPane.afterSpoken();
        say("talk-audio-status", error.name === "NotAllowedError" ? "Нажми «Слушать», чтобы включить звук." : error.message, true);
      } finally {
        if (playbackRequest === controller) {
          controller.abort();
          playbackRequest = null;
          if (!live) TalkPane.setReplyPlaying();
        }
      }
    },
    abort() {
      ended = true;
      controller.abort();
      nextTime = 0;
    },
  };
}
for (const id of previewIds) byId(id).addEventListener("play", () => {
  if (liveSession) stopLive("Разговор остановлен на время прослушивания записи.");
  else haltPlayer();
});

function showMessageVoice(article) {
  const natural = lessonVoice.value === "native";
  const pack = lessonVoice.value === "pack" ? teacherPack : null;
  const recorded = pack?.transcripts?.[article.dataset.teacherText] || (natural && article.dataset.nativeText);
  const text = recorded || article.dataset.teacherText;
  article.querySelector(".utterance").textContent = text;
  article.querySelector(".play").setAttribute("aria-label", "Слушать «" + text + "»");
  const source = article.querySelector(".voice-source");
  source.replaceChildren();
  const credit = "Запись · " + (pack?.speaker || article.dataset.nativeSpeaker);
  if (recorded && (!pack || pack.builtIn)) {
    const link = document.createElement("a");
    link.href = "/voice-credits";
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = credit;
    source.append(link);
  } else if (pack) {
    source.textContent = credit;
  } else if (natural) {
    source.textContent = "Синтез диктора";
  }
  source.hidden = !natural && !pack;
}

function appendInlineCode(parent, text) {
  const parts = String(text || "").split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g);
  for (const part of parts) {
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      const code = document.createElement("code");
      code.textContent = part.slice(1, -1);
      parent.append(code);
    } else if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      parent.append(strong);
    } else if (part.startsWith("*") && part.endsWith("*") && part.length >= 3) {
      const em = document.createElement("em");
      em.textContent = part.slice(1, -1);
      parent.append(em);
    } else if (part) {
      parent.append(document.createTextNode(part));
    }
  }
}

function renderFormattedText(container, text) {
  container.replaceChildren();
  const blocks = String(text || "").split(/(```[\s\S]*?```)/g);
  for (const block of blocks) {
    if (!block) continue;
    if (block.startsWith("```") && block.endsWith("```") && block.length >= 6) {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      const inner = block.slice(3, -3).replace(/^[a-zA-Z0-9_-]{1,20}\n/, "");
      code.textContent = inner.replace(/^\n+|\n+$/g, "");
      pre.append(code);
      container.append(pre);
      continue;
    }
    const paragraphs = block.trim().split(/\n{2,}/);
    for (const para of paragraphs) {
      if (!para) continue;
      const lines = para.split("\n");
      if (lines.every(l => /^\s*[-*]\s+/.test(l))) {
        const ul = document.createElement("ul");
        for (const itemLine of lines) {
          const li = document.createElement("li");
          appendInlineCode(li, itemLine.replace(/^\s*[-*]\s+/, ""));
          ul.append(li);
        }
        container.append(ul);
      } else {
        const p = document.createElement("p");
        lines.forEach((lineText, idx) => {
          if (idx > 0) p.append(document.createElement("br"));
          appendInlineCode(p, lineText);
        });
        container.append(p);
      }
    }
  }
  if (!container.childElementCount) container.textContent = String(text || "");
}

function makeMessage(role, text, hint = "") {
  const article = document.createElement("article");
  article.className = "message " + role;
  const author = document.createElement("div");
  author.className = "author";
  author.textContent = role === "student" ? "Ты" : "Преподаватель";
  const line = document.createElement(role === "teacher" ? "div" : "p");
  line.lang = /[а-яё]/i.test(text) ? "ru" : "en";
  line.className = "utterance";
  if (role === "teacher") renderFormattedText(line, text);
  else line.textContent = text;
  article.append(author, line);
  if (hint) {
    const note = document.createElement("p");
    note.className = "hint";
    note.textContent = hint;
    article.append(note);
  }
  return article;
}

function addMessage(role, text, hint = "", grammarQuestion = "", nativeLine = null) {
  const article = makeMessage(role, text, hint);
  if (role === "teacher") {
    article.dataset.teacherText = text;
    if (nativeLine?.text && nativeLine.speaker) {
      article.dataset.nativeText = nativeLine.text;
      article.dataset.nativeSpeaker = nativeLine.speaker;
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "play";
    button.textContent = "Слушать";
    button.onclick = () => speak(text);
    const source = document.createElement("span");
    source.className = "voice-source";
    article.querySelector(".author").append(button, source);
    showMessageVoice(article);
  }
  if (grammarQuestion) {
    const why = document.createElement("button");
    why.type = "button";
    why.className = "grammar-why";
    why.textContent = "Почему так?";
    why.onclick = () => {
      byId("grammar").open = true;
      byId("grammar-query").value = grammarQuestion;
      byId("grammar-query").focus();
      explainGrammar(grammarQuestion);
    };
    article.append(why);
  }
  const messages = byId("messages");
  messages.append(article);
  messages.scrollTop = messages.scrollHeight;
}

function renderSupported(lines, speakers = {}) {
  recognizableLines = lines;
  byId("supported-lines").replaceChildren(...lines.map(line => {
    const item = document.createElement("li");
    const words = document.createElement("span");
    words.lang = "en";
    words.textContent = line;
    if (practiceErrors.includes(line)) {
      item.className = "practice-error";
      item.append(words, " (пример ошибки)");
      return item;
    }
    const sample = document.createElement("button");
    sample.type = "button";
    sample.className = "practice-line";
    sample.setAttribute("aria-label", "Слушать образец «" + line + "»");
    const icon = document.createElement("span");
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = "▶";
    sample.append(icon, words);
    sample.onclick = () => speak(line, "practice");
    item.append(sample);
    if (speakers[line]) {
      const credit = document.createElement("a");
      credit.href = "/voice-credits";
      credit.target = "_blank";
      credit.rel = "noopener";
      credit.className = "practice-credit";
      credit.textContent = "Запись · " + speakers[line];
      item.append(credit);
    }
    return item;
  }));
  byId("no-supported-lines").hidden = lines.length > 0;
  say("supported-status", "");
}

byId("supported").ontoggle = () => {
  if (!byId("supported").open && byId("supported-status").textContent) haltPlayer();
};

function showTeacher(reply) {
  state = reply.state;
  if (reply.talkMemory) lessonTalkMemory = reply.talkMemory;
  attempts = reply.attempts || 0;
  stepState = reply.stepState || state;
  lessonOrder = reply.order ?? null;
  renderSupported(reply.recognizableLines || [], reply.practiceSpeakers);
  const step = currentStep();
  byId("answer").placeholder = step?.placeholder || "";
  byId("step-example").textContent = step?.example || "";
  byId("step-note").hidden = !step?.example;
  const aside = reply.aside;
  if (aside?.text) {
    const message = TalkPane.replyMessage(aside, "lesson");
    const link = document.createElement("a");
    link.className = "continue-talk";
    link.href = "#ielts";
    link.textContent = "Открыть тренировку IELTS Speaking";
    message.append(link);
    byId("messages").append(message);
  }
  addMessage("teacher", reply.text, reply.hint || "", reply.action === "repair" ? reply.grammarQuestion : "", reply.nativeLine);
  const done = lessonComplete();
  const index = done ? lessonInfo.steps.length : lessonInfo.steps.findIndex(entry => entry.state === stepState);
  Array.from(byId("steps").children).forEach((el, i) => {
    const slot = lessonInfo.steps[i].slot;
    const complete = reply.action === "exit" ? el.classList.contains("complete") : slot ? Boolean(lessonOrder?.[slot]) : i < index;
    el.classList.toggle("complete", complete);
    el.classList.toggle("current", i === index);
    if (i === index) el.setAttribute("aria-current", "step");
    else el.removeAttribute("aria-current");
  });
  byId("reply-form").hidden = done;
  byId("lesson-mic").hidden = byId("question-mic").hidden = done;
  byId("live-talk").hidden = byId("live-help").hidden = done;
  byId("supported").hidden = done;
  byId("restart").hidden = !done;
  byId("lesson-review").hidden = !done || !ReviewProgress.getSnapshot().due.length;
  if (done) {
    const unfinished = reply.action === "exit" || lessonInfo.steps.some(item => item.slot && !lessonOrder?.[item.slot]);
    say("lesson-status", unfinished ? "Разговор окончен." : "Урок «" + lessonInfo.title + "» завершён.");
  }
  if (byId("lesson").hidden) return;
  if (aside?.voiceText && (liveSession || byId("autoplay").checked)) {
    speak(aside.voiceText, "talk", "lesson", liveSession, reply.text);
  } else if (liveSession) {
    if (done) endLive();
    speak(reply.text, "", "lesson", liveSession);
  } else if (byId("autoplay").checked) speak(reply.text);
}

function selectLesson(id) {
  activeLesson = id;
  lessonTalkMemory = null;
  setTeacherPack(null);
  attempts = 0;
  lessonInfo = null;
  lessonOrder = null;
  stepState = "";
  practiceErrors = [];
  state = "";
  byId("lesson-title").textContent = lessonTitles.get(id) || "";
  byId("lesson-description").textContent = "";
  byId("steps").replaceChildren();
  byId("step-note").hidden = true;
  byId("messages").replaceChildren();
  byId("answer").value = "";
  byId("answer").placeholder = "";
  byId("lesson-review").hidden = true;
  answerTakes.lesson.suggestion = null;
  clearLastTake();
  renderSupported([]);
  byId("supported").open = false;
  byId("supported").hidden = true;
  byId("restart").hidden = true;
  byId("reply-form").hidden = false;
  byId("lesson-mic").hidden = byId("question-mic").hidden = false;
  byId("live-talk").hidden = byId("live-help").hidden = false;
  byId("to-studio").hidden = true;
  for (const key of lessonTitles.keys()) {
    const link = byId("pick-" + key);
    if (key === id) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
  byId("review-return").href = lessonHash(id);
}

async function startLesson(id) {
  endLive();
  lessonRequest?.abort();
  const controller = new AbortController();
  lessonRequest = controller;
  lessonBusy = true;
  stopRecordingWork();
  haltPlayer();
  selectLesson(id);
  lockControls();
  say("lesson-status", "Открываем урок…");
  try {
    const response = await request("/api/start?" + params({ lesson: id }), { signal: controller.signal });
    const reply = await response.json();
    if (lessonRequest !== controller) return;
    if (reply.lessonInfo?.id !== id || !Array.isArray(reply.lessonInfo.steps)) {
      throw new Error("Сервер не прислал выбранный урок. Попробуй открыть его снова.");
    }
    lessonInfo = reply.lessonInfo;
    setTeacherPack(reply.teacherPack);
    practiceErrors = reply.practiceErrors || [];
    byId("lesson-title").textContent = lessonInfo.title;
    byId("lesson-description").textContent = lessonInfo.description;
    byId("steps").replaceChildren(...lessonInfo.steps.map(step => {
      const item = document.createElement("li");
      item.dataset.step = step.state;
      const marker = document.createElement("span");
      marker.setAttribute("aria-hidden", "true");
      item.append(marker, step.label);
      return item;
    }));
    say("lesson-status", "");
    showTeacher(reply);
  } catch (error) {
    if (lessonRequest !== controller) return;
    say("lesson-status", error.message, true);
    byId("restart").hidden = false;
  } finally {
    if (lessonRequest === controller) {
      lessonRequest = null;
      lessonBusy = false;
      lockControls();
    }
  }
}

async function submitLesson(automatic = false) {
  const answer = byId("answer");
  const text = answer.value.trim();
  if (lessonBusy || !text || !state || lessonComplete()) return;
  const controller = new AbortController();
  lessonRequest = controller;
  lessonBusy = true;
  haltPlayer();
  lockControls();
  byId("to-studio").hidden = true;
  say("lesson-status", "");
  try {
    const body = { state, text, attempts };
    if (lessonTalkMemory) body.talkMemory = lessonTalkMemory;
    if (lessonOrder !== null) body.order = lessonOrder;
    const response = await request("/api/turn", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: controller.signal });
    const reply = await response.json();
    if (lessonRequest !== controller) return;
    if (!automatic) ReviewProgress.recordLessonTurn(stepState, reply.action);
    clearLastTake();
    addMessage("student", text);
    answer.value = "";
    showTeacher(reply);
    if (!reply.aside && (reply.action === "clarify" || reply.action === "wrong_step") &&
      /\?\s*$|^(?:who|what|which|where|when|why|how|can|could|do|does|are|is|will|would)\b/i.test(text)) {
      const next = document.createElement("a");
      next.className = "continue-talk";
      next.href = "#ielts";
      next.textContent = "Задать вопрос преподавателю IELTS";
      next.onclick = () => TalkPane.forward(text);
      const messages = byId("messages");
      messages.lastElementChild.append(next);
      messages.scrollTop = messages.scrollHeight;
    }
  } catch (error) {
    if (lessonRequest === controller) {
      if (liveSession?.area === "lesson") endLive();
      say("lesson-status", error.message, true);
    }
  } finally {
    if (lessonRequest === controller) {
      lessonRequest = null;
      lessonBusy = false;
      lockControls();
      if (!byId("lesson").hidden && !liveSession) (lessonComplete() ? byId("restart") : answer).focus();
    }
  }
}
function submitReplyAnswer() {
  if (!byId("send").disabled && byId("answer").value.trim()) {
    cancelVoiceCheck();
    if (liveSession) liveSession.confirming = false;
    submitLesson();
  }
}
byId("send").onclick = event => {
  event.preventDefault();
  event.stopPropagation();
  submitReplyAnswer();
};
byId("reply-form").onsubmit = event => {
  event.preventDefault();
  event.stopPropagation();
  submitReplyAnswer();
  return false;
};
byId("answer").addEventListener("input", () => { cancelVoiceCheck(); lockControls(); });
byId("live-talk").onclick = () => {
  if (liveSession) {
    stopLive("Разговор остановлен. Можно продолжить с этого вопроса.");
    return;
  }
  if (byId("live-talk").disabled || byId("lesson").hidden) return;
  const latest = byId("messages").querySelector(".teacher:last-child");
  if (!latest) return;
  liveSession = { area: "lesson", timer: null };
  lockControls();
  speak(latest.dataset.teacherText, "", "lesson", liveSession);
};
byId("restart").onclick = () => startLesson(activeLesson);
function speakLatest() {
  const messages = byId("messages").querySelectorAll(".teacher");
  const latest = messages[messages.length - 1];
  if (latest) speak(latest.dataset.teacherText);
}
lessonVoice.onchange = () => {
  preferredVoice = lessonVoice.value;
  try {
    localStorage.setItem(voicePreferenceKey, lessonVoice.value);
  } catch { /* Keep the choice for this page when storage is unavailable. */ }
  byId("messages").querySelectorAll("[data-teacher-text]").forEach(showMessageVoice);
  speakLatest();
};
byId("autoplay").onchange = () => {
  if (!byId("autoplay").checked) haltPlayer();
  else speakLatest();
};

function closeReviewCard() {
  reviewRequest?.abort();
  reviewRequest = null;
  reviewCard = null;
  reviewPassed = false;
  byId("review-answer").value = "";
  answerTakes.review.suggestion = null;
  clearLastTake("review");
  byId("review-task").hidden = true;
  byId("review-example").open = false;
  byId("review-next").hidden = true;
  byId("review-retry").hidden = true;
  byId("review-demo").hidden = true;
  say("review-feedback", "");
  say("review-status", "");
}

function renderReviewSummary(snapshot) {
  const next = snapshot.scheduled[0];
  const lines = [];
  if (reviewedCount) lines.push("Повторение завершено.");
  if (next) {
    const date = new Date();
    date.setDate(date.getDate() + next.daysUntil);
    const when = next.daysUntil === 1 ? "завтра" : date.toLocaleDateString("ru", { day: "numeric", month: "long" });
    lines.push("Следующее повторение — " + when + ".");
  } else if (snapshot.mastered.length) {
    lines.push("Все добавленные темы пройдены.");
  } else {
    lines.push("Пока нечего повторять. Если в уроке понадобится поправить ответ, здесь появится задание.");
  }
  say("review-summary", lines.join(" "));
  byId("review-demo").hidden = false;
}

async function openReview(demo = false, focus = false) {
  closeReviewCard();
  haltPlayer();
  demoReview = demo;
  const snapshot = ReviewProgress.getSnapshot();
  const skill = demo ? "cafe_order" : snapshot.due[0];
  if (!skill) {
    renderReviewSummary(snapshot);
    if (focus) byId("review-summary").focus();
    return;
  }
  const controller = new AbortController();
  reviewRequest = controller;
  say("review-summary", "Открываем задание…");
  try {
    const level = demo ? 0 : ReviewProgress.getLevel(skill);
    const response = await request("/api/review?" + params({ skill, level }), { signal: controller.signal });
    const card = await response.json();
    if (reviewRequest !== controller || location.hash !== "#review") return;
    if (card.skill !== skill || !card.state || !card.prompt) throw new Error("Не удалось открыть задание.");
    reviewCard = card;
    byId("review-skill").textContent = card.title;
    byId("review-prompt").textContent = card.prompt;
    byId("review-example-text").textContent = card.example;
    byId("review-play").hidden = !card.example;
    byId("review-task").hidden = false;
    say("review-summary", demo ? "Пробное упражнение" : "Осталось на сегодня · " + snapshot.due.length);
    if (focus) byId("review-skill").focus();
  } catch (error) {
    if (reviewRequest !== controller || location.hash !== "#review") return;
    say("review-summary", error.message, true);
    byId("review-retry").hidden = false;
  } finally {
    if (reviewRequest === controller) {
      reviewRequest = null;
      lockControls();
    }
  }
}

byId("review-demo").onclick = () => openReview(true, true);
byId("review-retry").onclick = () => openReview(demoReview, true);
byId("review-next").onclick = () => openReview(false, true);
byId("review-play").onclick = () => speak(reviewCard.example, "practice", "review");
byId("review-example").ontoggle = () => {
  if (!byId("review-example").open && byId("review-audio-status").textContent) haltPlayer();
};

byId("review-send").onclick = event => {
  event.preventDefault();
  event.stopPropagation();
  byId("review-form").requestSubmit?.() || byId("review-form").onsubmit(event);
};

byId("review-form").onsubmit = async event => {
  event.preventDefault();
  const text = byId("review-answer").value.trim();
  if (!text || !reviewCard || reviewRequest || reviewPassed || recording || recordingBusy || pendingMic) return;
  const controller = new AbortController();
  const skill = reviewCard.skill;
  reviewRequest = controller;
  haltPlayer();
  say("review-status", "Проверяем ответ…");
  lockControls();
  try {
    const response = await request("/api/review", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ skill, text, level: reviewCard.level || 0 }), signal: controller.signal
    });
    const reply = await response.json();
    if (reviewRequest !== controller || location.hash !== "#review") return;
    if (reply.skill !== skill || typeof reply.correct !== "boolean") throw new Error("Не удалось проверить ответ. Попробуй ещё раз.");
    reviewPassed = reply.correct;
    if (!demoReview && reply.graded === true) ReviewProgress.recordReview(skill, reviewPassed);
    say("review-feedback", reply.feedback);
    say("review-status", "");
    if (reviewPassed) {
      if (!demoReview) reviewedCount++;
      const next = byId("review-next");
      next.hidden = false;
      next.textContent = ReviewProgress.getSnapshot().due.length ? "Следующее задание" : "Завершить";
      next.focus();
    }
  } catch (error) {
    if (reviewRequest === controller && location.hash === "#review") say("review-status", error.message, true);
  } finally {
    if (reviewRequest === controller) {
      reviewRequest = null;
      lockControls();
      if (!reviewPassed && location.hash === "#review") byId("review-answer").focus();
    }
  }
};

function refreshReviewProgress() {
  const snapshot = ReviewProgress.getSnapshot();
  byId("lesson-review").hidden = !lessonComplete() || !snapshot.due.length;
  if (location.hash !== "#review" || byId("review").hidden || reviewRequest || reviewCard || !byId("review-retry").hidden) return;
  if (snapshot.due.length) openReview();
  else renderReviewSummary(snapshot);
}
ReviewProgress.subscribe(refreshReviewProgress);
window.addEventListener("focus", refreshReviewProgress);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshReviewProgress();
});

function clearClip() {
  clip = null;
  const preview = byId("preview");
  preview.pause();
  preview.hidden = true;
  preview.removeAttribute("src");
  preview.load();
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  lockControls();
}

function kindDetails(kind) {
  return {
    lines: voiceState?.[kind + "Lines"] || [],
    counts: voiceState?.counts?.[kind] || voiceState?.[kind]?.counts || {},
    trained: voiceState?.trained?.[kind] ?? voiceState?.[kind]?.trained ?? false
  };
}

function showTeacherTools(active) {
  for (const id of ["voice-compare", "teacher-primer", "timbre-progress"]) byId(id).hidden = !active;
  if (!active) return;
  const { lines, counts } = kindDetails("teacher");
  const profile = voiceState?.voiceProfile;
  byId("voice-demo").hidden = !!profile?.ready;
  const minimum = profile?.minimumPhrases ?? 3;
  const recorded = profile?.recordedPhrases ?? Object.keys(counts).length;
  byId("teacher-primer").textContent = "Выбери " + minimum + " разные по звучанию реплики: например, приветствие, вопрос и прощание. Прочитай каждую точно по тексту в тихой комнате. Все записи должен сделать один человек.";
  byId("timbre-meter").max = minimum;
  byId("timbre-meter").value = Math.min(minimum, recorded);
  byId("timbre-count").textContent = "Разных фраз записано: " + recorded + ". Для тембра нужно хотя бы " + minimum + ".";
  if (profile?.ready) {
    byId("trained").textContent = "Мой тембр готов · фраз в обучении: " + profile.trainedPhrases;
  } else if (recorded >= minimum) {
    byId("trained").textContent = "Фразы собраны · можно обучать тембр";
  } else if (kindDetails("teacher").trained) {
    byId("trained").textContent = "Озвучены записанные реплики · тембр ещё не готов";
  }
  const compare = byId("compare-line");
  compare.replaceChildren(...lines.map(line => new Option(line, line)));
  const unrecorded = lines.find(line => !counts[line]);
  compare.value = lines.includes(chosenCompareLine) ? chosenCompareLine : (unrecorded || lines[0] || "");
  if (profile?.ready) {
    byId("compare-note").textContent = "Кнопка «Мой тембр» синтезирует выбранную фразу. Чтобы услышать свои записи в уроке, выбери «Голос из студии».";
  } else {
    byId("compare-note").textContent = "«Мой тембр» станет доступен после обучения на разных фразах. Сейчас можно послушать стартовый голос.";
  }
}

byId("compare-line").onchange = () => {
  haltPlayer();
  chosenCompareLine = byId("compare-line").value;
};
byId("compare-starter").onclick = () => speak(byId("compare-line").value, "starter");
byId("compare-profile").onclick = () => speak(byId("compare-line").value, "profile");
byId("play-voice-demo").onclick = () => speak("", "demo");

function showStudio() {
  const kind = byId("kind").value;
  const details = kindDetails(kind);
  const select = byId("line");
  const selected = select.value;
  const mistakes = voiceState?.practiceErrors || [];
  select.replaceChildren(...details.lines.map(line => new Option(
    mistakes.includes(line) ? line + " (пример ошибки)" : line, line)));
  if (details.lines.includes(selected)) select.value = selected;
  byId("record-line").textContent = select.value;
  byId("line-count").textContent = select.value ? "Сохранено примеров этой фразы: " + (details.counts[select.value] || 0) : "";
  byId("total-count").textContent = Object.values(details.counts).reduce((a, b) => a + b, 0);
  byId("trained").textContent = details.trained ? "Обучена" : "Ждёт обучения";
  byId("collection-tip").textContent = kind === "learner"
    ? "Для начала запиши хотя бы две разные фразы по три раза. Каждую произноси заново."
    : "После сохранения примеров нажми «Обучить на записях». Затем сравни оба голоса на фразе, которую ты ещё не читал.";
  showTeacherTools(kind === "teacher");
  lockControls();
}

async function refreshStudio() {
  try {
    voiceState = await (await request("/api/status")).json();
    showStudio();
  } catch (error) {
    voiceState = null;
    lockControls();
    say("studio-status", error.message, true);
  }
}

byId("kind").onchange = () => {
  haltPlayer(); clearClip(); say("studio-status", ""); say("training-status", ""); showStudio();
};
byId("line").onchange = () => { clearClip(); say("studio-status", ""); showStudio(); };

byId("save-example").onclick = async () => {
  if (!clip || studioBusy) return;
  const kind = byId("kind").value;
  const label = byId("line").value;
  studioBusy = true; lockControls();
  try {
    await request("/api/example?" + params({ kind, label }), { method: "POST", headers: { "Content-Type": "audio/wav" }, body: clip });
    clearClip();
    say("studio-status", "Пример сохранён. Можно записать следующий.");
    await refreshStudio();
    if (kind === "teacher" && voiceState) {
      const { lines, counts } = kindDetails(kind);
      const next = lines.find(line => !counts[line]);
      if (next) {
        byId("line").value = next;
        showStudio();
        say("studio-status", "Пример сохранён. Выбрана следующая фраза для записи.");
      }
    }
  } catch (error) {
    say("studio-status", error.message, true);
  } finally {
    studioBusy = false; lockControls();
  }
};
byId("train").onclick = async () => {
  if (studioBusy) return;
  haltPlayer();
  studioBusy = true; lockControls();
  say("training-status", "Идёт обучение…");
  try {
    const reply = await postJSON("/api/train", { kind: byId("kind").value });
    say("training-status", reply.message || "Обучение завершено.");
    await refreshStudio();
  } catch (error) {
    say("training-status", error.message, true);
  } finally {
    studioBusy = false; lockControls();
  }
};

// Average input samples into 16 kHz frames, then package as mono PCM16.
function makeWav(chunks, sampleRate, trimQuietEdges = false, englishSpeech = false) {
  const length = chunks.reduce((sum, block) => sum + block.length, 0);
  if (length < sampleRate * 0.2) throw new Error("Запись слишком короткая. Произнеси фразу после включения микрофона.");
  const samples = new Float32Array(length);
  let offset = 0;
  for (const block of chunks) { samples.set(block, offset); offset += block.length; }
  const rate = 16000;
  const speech = englishSpeech ? VoiceTurn.speechPCM(samples, sampleRate) : null;
  const size = Math.floor(length * rate / sampleRate);
  const bytes = new DataView(new ArrayBuffer(44 + size * 2));
  const word = (at, s) => [...s].forEach((c, i) => bytes.setUint8(at + i, c.charCodeAt(0)));
  word(0, "RIFF"); bytes.setUint32(4, 36 + size * 2, true); word(8, "WAVE"); word(12, "fmt ");
  bytes.setUint32(16, 16, true); bytes.setUint16(20, 1, true); bytes.setUint16(22, 1, true);
  bytes.setUint32(24, rate, true); bytes.setUint32(28, rate * 2, true); bytes.setUint16(32, 2, true);
  bytes.setUint16(34, 16, true); word(36, "data"); bytes.setUint32(40, size * 2, true);
  for (let i = 0; i < size; i++) {
    const a = Math.floor(i * sampleRate / rate);
    const b = Math.min(length, Math.max(a + 1, Math.floor((i + 1) * sampleRate / rate)));
    let sum = 0;
    if (!speech) for (let j = a; j < b; j++) sum += samples[j];
    const x = Math.min(1, Math.max(-1, speech ? speech[i] : sum / (b - a)));
    bytes.setInt16(44 + 2 * i, Math.round(x * (x < 0 ? 32768 : 32767)), true);
  }
  if (trimQuietEdges) {
    // Device gating can leave digital silence around a live question. Keep all
    // samples above one PCM16 unit, including quiet consonants and inner pauses.
    let first = 0, end = size;
    while (first < end && Math.abs(bytes.getInt16(44 + 2 * first, true)) <= 1) first++;
    while (end > first && Math.abs(bytes.getInt16(44 + 2 * (end - 1), true)) <= 1) end--;
    if (end - first >= rate * .2 && end - first < size) {
      const byteLength = (end - first) * 2;
      bytes.setUint32(4, 36 + byteLength, true);
      bytes.setUint32(40, byteLength, true);
      return new Blob([new Uint8Array(bytes.buffer, 0, 44),
      new Uint8Array(bytes.buffer, 44 + 2 * first, byteLength)], { type: "audio/wav" });
    }
  }
  return new Blob([bytes.buffer], { type: "audio/wav" });
}

const micLabels = { lesson: "Записать ответ", review: "Записать ответ", talk: "Записать реплику", studio: "Начать запись" };
function labelMic(session, label) {
  if (session.live?.area === "talk") return;
  if (session.holdToken) {
    if (!label && session.holdToken === activeHoldToken) activeHoldToken = null;
    const holdBtn = byId("talk-hold");
    const holdLabel = byId("talk-hold-label");
    if (!holdBtn || !holdLabel) return;
    holdBtn.setAttribute("aria-pressed", String(!!label));
    holdBtn.classList.toggle("holding", label === "Остановить запись");
    holdLabel.textContent = label ? (label === "Остановить запись" ? "Говори… отпусти" : "Подключаю…") : "Зажми и говори";
    return;
  }
  const button = byId(session.freeQuestion ? "question-mic" : session.area + "-mic");
  const text = label || (session.freeQuestion ? "Задать свой вопрос голосом" : micLabels[session.area]);
  if (session.area === "talk") {
    button.setAttribute("aria-label", text);
    button.title = text;
    button.setAttribute("aria-pressed", String(!!label));
  } else button.textContent = text;
}

function clearHeardOptions(area) {
  answerNode(area, "heard-options").hidden = true;
  answerNode(area, "use-suggestion").hidden = true;
  answerNode(area, "use-suggestion").onclick = null;
  answerNode(area, "heard-examples").replaceChildren();
}

function clearLastTake(area = "lesson") {
  clearHeardOptions(area);
  answerNode(area, "last-take").hidden = true;
  const preview = byId(area + "-preview");
  preview.pause(); preview.removeAttribute("src"); preview.load();
  if (answerTakes[area].url) URL.revokeObjectURL(answerTakes[area].url);
  answerTakes[area].url = null;
  if (area === "talk") { answerTakes.talk.russianSample = null; answerTakes.talk.blob = null; answerTakes.talk.reading = null; }
}

function showLastTake(area, blob, seconds) {
  clearLastTake(area);
  if (answerTakes[area].suggestion && answerNode(area, "answer").value === answerTakes[area].suggestion) answerNode(area, "answer").value = "";
  answerTakes[area].suggestion = null;
  answerTakes[area].url = URL.createObjectURL(blob);
  if (area === "talk") {
    answerTakes.talk.blob = blob;
    if (TalkPane.russianMic()) answerTakes.talk.russianSample = blob;
  }
  byId(area + "-preview").src = answerTakes[area].url;
  answerNode(area, "take-duration").textContent = "Твоя запись · " + seconds.toLocaleString("ru", { maximumFractionDigits: 1 }) + " с";
  answerNode(area, "last-take").hidden = false;
}

function chooseHeardText(area, text) {
  if (area === "talk" && answerTakes.talk.blob) TalkPane.editRecordedDraft();
  answerNode(area, "answer").value = text;
  answerTakes[area].suggestion = null;
  clearHeardOptions(area);
  say(area + "-status", area === "talk" ? "Проверь реплику и нажми «Отправить»." : "Можно поправить ответ и нажать «Ответить».");
  lockControls();
  answerNode(area, "answer").focus();
}

function offerHeardOptions(area, suggestion, includeExamples) {
  clearHeardOptions(area);
  const proposed = answerNode(area, "use-suggestion");
  if (suggestion) {
    proposed.textContent = "Подставить «" + suggestion + "»";
    proposed.onclick = () => chooseHeardText(area, suggestion);
    proposed.hidden = false;
  }
  if (area === "talk") {
    answerNode(area, "heard-options").hidden = !suggestion;
    return;
  }
  const step = area === "review" ? reviewCard : currentStep();
  const lines = area === "review" ? reviewCard.recognizableLines : recognizableLines;
  const errors = area === "review" ? reviewCard.practiceErrors : practiceErrors;
  const examples = includeExamples ? (step?.recoveryExamples || [step?.example]) : [];
  const choices = [...new Set(examples)].filter(line =>
    line !== suggestion && lines.includes(line) && !errors.includes(line)).slice(0, 2);
  for (const line of choices) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary";
    button.lang = "en";
    button.textContent = line;
    button.onclick = () => chooseHeardText(area, line);
    answerNode(area, "heard-examples").append(button);
  }
  answerNode(area, "heard-options").hidden = !suggestion && !choices.length;
}
for (const area of ["lesson", "review", "talk"]) {
  answerNode(area, "answer").addEventListener("input", () => { answerTakes[area].suggestion = null; });
}

async function listenToRecording(url, blob, signal) {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "audio/wav" }, body: blob, signal });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Сервис распознавания недоступен.");
  return result;
}

async function recognize(area, blob, check = null, freeQuestion = false, liveTalk = false, early = null, comparison = blob, languageHint = null, autoSend = false) {
  const version = listenVersion;
  const controller = new AbortController();
  asrRequest = controller;
  let timer;
  if (early) controller.signal.addEventListener("abort", () => early.cancel(), { once: true });
  say(area + "-status", check ? "Проверяем голосовое подтверждение…" : "Распознаём запись…");
  try {
    const listenState = check ? "voice_confirm" : area === "review" ? reviewCard.state : state;
    const url = freeQuestion ? "/api/talk/listen" : area === "talk" ? TalkPane.listenURL(!!check, languageHint) : "/api/listen?" + params({ state: listenState });
    let result = early ? await early.take(url, comparison).catch(() => null) : null;
    if (!result && version === listenVersion) {
      early?.cancel();
      timer = setTimeout(() => controller.abort(), area === "talk" && !check ? VoiceTurn.recognitionTimeout(blob.size) : 12000);
      result = await listenToRecording(url, blob, controller.signal);
    }
    if (version !== listenVersion) return;
    if (area === "talk" && !check && result.heardLanguage && answerTakes.talk.blob === blob) {
      answerTakes.talk.russianSample = result.heardLanguage === "ru" ? blob : null;
    }
    if (check || liveTalk) return result;
    if (area === "talk" && result.pronunciationTrial) {
      await TalkPane.finishPronunciation(result);
      return result;
    }
    if (area === "talk" && result.text) {
      answerTakes.talk.reading = {
        text: result.text.trim(),
        voiceCues: result.voiceCues,
        pronunciationReport: result.pronunciationReport,
      };
    }
    if (result.text) {
      if (autoSend && area === "talk") {
        say(area + "-status", "Анализирую твой ответ…");
        return result;
      }
      const answer = answerNode(area, "answer");
      if (answer.value.trim() && answer.value.trim() !== result.text) {
        offerHeardOptions(area, result.text, false);
        say(area + "-status", "В поле остался твой черновик. Можно подставить распознанную фразу.");
      } else {
        if (!answer.value.trim()) {
          if (area === "talk") TalkPane.editRecordedDraft();
          answer.value = result.text;
          answerTakes[area].suggestion = result.text;
        }
        say(area + "-status", area === "talk" ? "Проверь расшифровку и нажми «Отправить»." : "Проверь распознанную фразу и нажми «Ответить».");
        return result;
      }
    } else if (autoSend && area === "talk" && result.draft) {
      say(area + "-status", "Анализирую твой ответ…");
      return { ...result, text: String(result.draft).slice(0, 4000) };
    } else if (result.reason === "silence") {
      say(area + "-status", "Модель не обнаружила речь. Прослушай запись и проверь громкость микрофона в настройках звука.", true);
    } else {
      const suggestion = typeof result.suggestion === "string" ? result.suggestion.trim() : "";
      offerHeardOptions(area, suggestion, !freeQuestion);
      say(area + "-status", answerNode(area, "heard-options").hidden
        ? "Модель не узнала фразу. Прослушай запись, повтори её или введи ответ."
        : "Модель не узнала фразу. Прослушай запись и выбери, что ты сказал. Можно ввести свой ответ.");
    }
  } catch (error) {
    if (version !== listenVersion) return;
    const message = error.name === "AbortError" ? "Распознавание заняло слишком много времени. Можно прослушать запись и ввести ответ." : "Запись доступна для прослушивания. Не удалось распознать её локально. " + error.message;
    if (liveTalk) throw new Error(message);
    say(area + "-status", message, true);
  } finally {
    clearTimeout(timer);
    if (asrRequest === controller) asrRequest = null;
  }
}

function within(promise, ms, message) {
  let timer;
  return Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(message)), ms);
  })]).finally(() => clearTimeout(timer));
}

function stopCapture(session) {
  clearInterval(session.timer);
  session.early?.languageProbe?.abort();
  session.stream?.getTracks().forEach(track => { track.onended = null; track.stop(); });
  if (session.worklet) {
    session.processor.port.postMessage("stop");
    session.processor.port.onmessage = null;
    session.processor.port.close();
  } else if (session.processor) session.processor.onaudioprocess = null;
  for (const node of [session.source, session.processor, session.mute, session.analyser]) node?.disconnect();
  if (session.context && session.context !== session.live?.context && session.context.state !== "closed") session.context.close().catch(() => { });
}

function cancelPending(message = "Запрос микрофона отменён.") {
  if (!pendingMic) return;
  const current = pendingMic;
  pendingMic = null; micGeneration++;
  stopCapture(current);
  labelMic(current);
  if (current.area === "talk") TalkPane.phase("idle");
  say(current.area + "-status", message);
  lockControls();
}

function attachMeter(session) {
  if (!session.context) return;
  session.source = session.context.createMediaStreamSource(session.stream);
  session.analyser = session.context.createAnalyser();
  session.analyser.fftSize = 1024;
  session.source.connect(session.analyser);
  session.window = new Float32Array(session.analyser.fftSize);
}

function interruptInput(session, message) {
  if (session.live) stopLive(message);
  else { finishRecording(true); say(session.area + "-status", message, true); }
}

function updateMeter(session, captured) {
  if (recording !== session) return;
  if (session.worklet && !captured && session.context.state === "running") {
    if (performance.now() - (session.lastAudioAt ?? session.start) > 4000)
      interruptInput(session, "Микрофон перестал передавать звук. Включи разговор снова.");
    return;
  }
  const elapsed = captured ? captured.seconds : (performance.now() - session.start) / 1000;
  const area = session.area;
  const meter = byId(area + "-meter");
  let rms = null;
  if (captured) {
    rms = captured.rms;
    meter.hidden = false;
    meter.value = Math.min(1, rms * 7);
  } else if (session.analyser && session.context.state === "running") {
    session.analyser.getFloatTimeDomainData(session.window);
    let power = 0;
    for (const value of session.window) power += value * value;
    meter.hidden = false;
    rms = Math.sqrt(power / session.window.length);
    meter.value = Math.min(1, rms * 7);
  } else meter.hidden = true;
  if (session.endpoint) session.ending = session.endpoint.update(elapsed, rms);
  if (captured && session.early) {
    if (session.probeLanguage && !session.ending) {
      session.early.probeLanguage(session.endpoint, elapsed, () => {
        const rate = session.context.sampleRate;
        const blocks = Math.floor(3 * rate / session.chunks.at(-1).length);
        return makeWav(session.chunks.slice(-blocks), rate, true, true);
      });
    }
    session.early.observe(session.endpoint, elapsed, captured.peak, session.ending ? null : () => ({
      url: TalkPane.listenURL(false, session.early.recognitionLanguage()), blob: talkRecognitionBlob(session)
    }));
    if (!session.assistantTurn && session.early.waitForSpeech(session.ending, elapsed)) session.ending = null;
  }
  if (area === "talk" && session.endpoint) {
    if (session.endpoint.hasSpeech && byId("coach-face")?.dataset.phase === "speaking") {
      haltPlayer();
    }
    byId("coach-face")?.setListenLevel?.(rms === null ? 0 : Math.min(1, rms * 11));
    TalkPane.phase(session.endpoint.hasSpeech ? "hearing" : "listening");
  }
  let seconds = elapsed;
  if (session.endpoint?.waitForSpeech) {
    if (rms === null) {
      interruptInput(session, "Браузер приостановил микрофон. Включи разговор снова.");
      return;
    }
    const start = session.endpoint.startedAt;
    seconds = start === null ? null : elapsed - start;
  }
  byId(area + "-time").textContent = seconds === null ? "Жду речь"
    : Math.min(session.maxSeconds, Math.floor(seconds)) + " / " + session.maxSeconds + " с";
  if (session.ending || (!session.endpoint && elapsed >= session.maxSeconds)) finishRecording();
}

function startEncoder(session) {
  const Decoder = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!preferPCM && window.MediaRecorder && Decoder) {
    try {
      const recorder = new MediaRecorder(session.stream);
      const chunks = [];
      // Install the final-chunk handlers before starting. Safari can deliver
      // the entire file only on stop, including its MP4 header.
      session.encoded = new Promise((resolve, reject) => {
        recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
        recorder.onstop = () => resolve(new Blob(chunks, { type: recorder.mimeType || chunks[0]?.type || "" }));
        recorder.onerror = () => {
          reject(new Error("Браузер прервал запись. Проверь микрофон и попробуй снова."));
          if (recording === session) finishRecording();
        };
      });
      session.encoded.catch(() => { });
      recorder.start();
      session.encoder = recorder;
      return true;
    } catch {
      session.encoded = null;
    }
  }
  return false;
}

const microphoneModules = new WeakMap();

async function startTalkPCM(session) {
  const { context } = session;
  if (!context.audioWorklet || typeof AudioWorkletNode === "undefined") return false;
  if (!microphoneModules.has(context)) {
    microphoneModules.set(context, context.audioWorklet.addModule("/static/microphone-worklet.js"));
  }
  try {
    await microphoneModules.get(context);
    if (pendingMic !== session) return false;
    session.processor = new AudioWorkletNode(context, "microphone-capture", {
      channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1]
    });
  } catch { return false; }
  session.worklet = true;
  session.chunks = [];
  const rate = context.sampleRate;
  const keep = Math.ceil(.75 * rate / 1024);
  const meterWindow = Math.round(rate / 8);
  let samples = 0, windowSamples = 0, power = 0, peak = 0;
  session.processor.port.onmessage = ({ data }) => {
    if (recording !== session) return;
    session.lastAudioAt = performance.now();
    session.chunks.push(data);
    if (!session.endpoint.hasSpeech && session.chunks.length > keep) session.chunks.shift();
    session.early?.floor.capture(data, session.endpoint);
    for (const value of data) {
      samples++;
      windowSamples++;
      power += value * value;
      peak = Math.max(peak, Math.abs(value));
      if (windowSamples === meterWindow) {
        updateMeter(session, { seconds: samples / rate, rms: Math.sqrt(power / windowSamples), peak });
        windowSamples = 0;
        power = 0;
        peak = 0;
      }
    }
  };
  session.source.connect(session.processor);
  // The processor only writes to its message port. Its audio output is silent.
  session.processor.connect(context.destination);
  return true;
}

function startPCM(session) {
  if (!session.source || !session.context?.createScriptProcessor)
    throw new Error("Этот браузер не поддерживает запись. Открой урок в Safari или Chrome.");
  session.chunks = [];
  session.processor = session.context.createScriptProcessor(2048, 1, 1);
  session.mute = session.context.createGain();
  session.mute.gain.value = 0;
  const preRollBlocks = Math.ceil(.75 * session.context.sampleRate / session.processor.bufferSize);
  session.processor.onaudioprocess = e => {
    session.chunks.push(e.inputBuffer.getChannelData(0).slice());
    // While waiting, keep just the onset so minutes of silence use constant space.
    if (session.endpoint?.waitForSpeech && !session.endpoint.hasSpeech && session.chunks.length > preRollBlocks) session.chunks.shift();
  };
  session.source.connect(session.processor);
  session.processor.connect(session.mute);
  session.mute.connect(session.context.destination);
}

async function decodeTake(session) {
  let samples, rate;
  if (session.encoder) {
    const blob = await within(session.encoded, 3500, "Браузер не завершил запись. Попробуй ещё раз.");
    if (!blob.size) throw new Error("Микрофон не передал звук. Проверь выбранный вход и повтори запись.");
    session.original = blob;
    let decoded;
    try {
      const Decoder = window.OfflineAudioContext || window.webkitOfflineAudioContext;
      const decoder = new Decoder(1, 1, 16000);
      decoded = await within(decoder.decodeAudioData(await blob.arrayBuffer()), 5000,
        "Браузер не смог обработать звук. Попробуй записать ещё раз.");
    } catch (error) {
      preferPCM = true;
      throw error;
    }
    rate = decoded.sampleRate;
    samples = [decoded.getChannelData(0)];
  } else {
    samples = session.chunks;
    rate = session.context.sampleRate;
  }
  return pcmTake(session, samples, rate);
}

function pcmTake(session, samples, rate) {
  // Keep the onset pre-roll in addition to the selected recording duration.
  const clipSeconds = session.maxSeconds + (session.endpoint?.waitForSpeech ? 1 : 0);
  let remaining = Math.round(clipSeconds * rate);
  samples = samples.map(block => {
    const part = block.subarray(0, remaining);
    remaining -= part.length;
    return part;
  });
  const blob = makeWav(samples, rate, session.live?.area === "talk" && !session.check,
    session.area === "talk" && !session.check);
  let peak = 0, length = 0;
  for (const block of samples) {
    length += block.length;
    for (const value of block) peak = Math.max(peak, Math.abs(value));
  }
  return { blob, seconds: length / rate, silent: peak === 0 };
}

function talkRecognitionBlob(session, fullBlob) {
  const chunks = session.early.floor.recognitionChunks(session.chunks);
  if (fullBlob && chunks === session.chunks) return fullBlob;
  return pcmTake(session, chunks, session.context.sampleRate).blob;
}

function continueLive(current, heard) {
  const live = current.live;
  if (!live || liveSession !== live || document.hidden) return;
  if (current.area === "talk") {
    // At the hard limit the last clause of an answer can still be in progress.
    const ending = current.check && current.ending === "limit" && heard?.text ? "pause" : current.ending;
    TalkPane.afterCapture(live, ending, heard);
    return;
  }
  const answer = byId("answer");
  if (current.check) {
    const check = current.check;
    if (live.check !== check || state !== check.state || answer.value !== check.text) return;
    live.check = null;
    const action = VoiceTurn.confirmation(current.ending, heard);
    if (action === "send") {
      live.confirming = false;
      submitLesson();
      return;
    }
    if (action === "retry") {
      answer.value = "";
      answerTakes.lesson.suggestion = null;
      live.confirming = false;
      lockControls();
      speak(byId("messages").lastElementChild.dataset.teacherText, "", "lesson", live);
      return;
    }
    say("lesson-status", "Подтверждение не разобрано. Проверь ответ в поле и нажми «Ответить» или запиши его заново.");
  } else {
    const action = VoiceTurn.nextAction(current.ending, stepState, heard, recognizableLines, practiceErrors);
    if (action === "send") {
      submitLesson(true);
      return;
    }
    if (action === "confirm") {
      live.check = { state, text: heard.text };
      live.confirming = true;
      lockControls();
      speak(heard.text, "", "lesson", live);
      return;
    }
  }
  live.confirming = true;
  lockControls();
}

async function finishRecording(discard = false) {
  if (!recording) return;
  const current = recording;
  recording = null;
  const { area, ticket } = current;
  current.duration = (performance.now() - current.start) / 1000;
  if (current.encoder?.state === "recording") current.encoder.stop();
  stopCapture(current);
  byId(area + "-level").hidden = true;
  labelMic(current);
  if (discard) {
    current.early?.cancel();
    if (area === "talk") TalkPane.phase("idle");
    say(area + "-status", "Запись остановлена.");
    lockControls();
    return;
  }
  recordingBusy = true; lockControls();
  if (area === "talk") TalkPane.phase("thinking", "neutral");
  say(area + "-status", "Готовим запись…");
  let heard;
  try {
    const { blob, seconds, silent } = await decodeTake(current);
    if (ticket !== micGeneration) return;
    if (area === "studio") {
      clearClip(); clip = silent ? null : blob;
      previewURL = URL.createObjectURL(blob);
      const preview = byId("preview"); preview.src = previewURL; preview.hidden = false;
    } else if (!current.check && !current.onRecordedBlob) showLastTake(area, blob, seconds);
    if (silent) {
      if (current.onRecordedBlob) current.onRecordedBlob(null);
      say(area + "-status", "В записи тишина. Проверь выбранный микрофон в настройках браузера и уровень входа в настройках звука Mac.", true);
    } else if (current.onRecordedBlob) {
      say(area + "-status", "Проверяю произношение…");
      await current.onRecordedBlob(blob);
    } else if (area !== "studio") {
      const early = current.ending === "pause" && current.early?.candidate ? current.early : null;
      const listenBlob = early ? talkRecognitionBlob(current, blob) : blob;
      heard = await recognize(area, blob, current.check, current.freeQuestion, current.live?.area === "talk",
        early, listenBlob, current.early?.recognitionLanguage(), current.autoSend);
    }
    else if (area === "studio") say("studio-status", "Прослушай запись и сохрани пример.");
  } catch (error) {
    if (ticket === micGeneration) {
      if (current.live?.area === "talk") endLive();
      if (current.original && preferPCM && !current.check) {
        if (area !== "studio") showLastTake(area, current.original, current.duration);
        else {
          clearClip();
          previewURL = URL.createObjectURL(current.original);
          byId("preview").src = previewURL;
          byId("preview").hidden = false;
        }
        say(area + "-status", "Запись можно прослушать. Для обработки повтори её: браузер переключился на другой способ записи.", true);
      } else say(area + "-status", error.message, true);
    }
  } finally {
    if (ticket === micGeneration) {
      recordingBusy = false;
      if (area === "talk" && !current.live && byId("coach-face").dataset.phase === "thinking") {
        TalkPane.phase("idle");
      }
      if (!current.onRecordedBlob) continueLive(current, heard);
      lockControls();
      const holdSpoken = (heard?.text || heard?.draft || "").trim();
      if (current.autoSend && holdSpoken && area === "talk" && !current.live) {
        TalkPane.submitHoldAnalysis?.(holdSpoken, heard.voiceCues, heard.pronunciationReport);
        return;
      }
      if (!current.onRecordedBlob && !liveSession?.check && area !== "studio" && !byId(area).hidden && !answerNode(area, "answer").disabled) answerNode(area, "answer").focus();
    }
    current.early?.cancel();
  }
}

async function record(area, live = null, freeQuestion = false, options = {}) {
  const { autoSend = false, holdToken = null, onRecordedBlob = null } = options;
  if (pendingMic) { cancelPending(); return; }
  if (recording) { await finishRecording(); return; }
  if (recordingBusy) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    if (live) endLive();
    say(area + "-status", "Микрофон недоступен в этом окне. Открой локальный адрес урока в Safari или Chrome.", true);
    return;
  }
  if (live && !live.check) live.confirming = false;
  const liveTalk = live?.area === "talk";
  const assistantTurn = liveTalk && !live.check && Boolean(TalkPane.isAssistantChat?.());
  const interviewAnswer = liveTalk && !live.check && !assistantTurn;
  const maxSeconds = area === "talk" && !live?.check ? 90 : 8;
  const session = {
    area, ticket: ++micGeneration, live, freeQuestion, autoSend, holdToken, onRecordedBlob, releaseRequested: false, check: live?.check, maxSeconds, assistantTurn,
    endpoint: live ? new VoiceTurn.SpeechEndpoint(liveTalk, maxSeconds, interviewAnswer, false, interviewAnswer, assistantTurn) : null
  };
  pendingMic = session;
  const status = area + "-status";
  haltPlayer(); pausePreviews();
  if (area === "studio") clearClip();
  else if (!live?.keepDraft) clearHeardOptions(area);
  labelMic(session, "Отменить запрос");
  if (area === "talk") TalkPane.phase("opening");
  lockControls();
  say(status, "Разреши сайту использовать микрофон. Запрос можно отменить.");
  const Context = window.AudioContext || window.webkitAudioContext;
  // Resume during the original click so Safari retains user activation.
  if (Context) {
    try {
      session.context = liveTalk && live.context ? live.context : new Context();
      if (liveTalk) live.context = session.context;
      session.resume = session.context.resume().catch(() => { });
    } catch { /* Native MediaRecorder can still capture without a live context. */ }
  }
  try {
    const acquire = navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      video: false,
    }).catch(() => navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true }, video: false })).then(stream => {
      if (pendingMic !== session) {
        stream.getTracks().forEach(track => track.stop());
        throw new Error("Запрос микрофона отменён.");
      }
      session.stream = stream;
    });
    await within(acquire, 20000, "Браузер ждёт доступ к микрофону. Разреши его для сайта и повтори запись.");
    if (pendingMic !== session) return;
    const track = session.stream.getAudioTracks()[0];
    if (!track || track.readyState === "ended") throw new Error("Микрофон отключён. Проверь выбранный вход.");
    try { attachMeter(session); } catch { /* Meter is optional for native capture. */ }
    if (liveTalk || !startEncoder(session)) {
      if (!session.resume) throw new Error("Браузер не смог запустить аудиовход. Открой урок в Safari или Chrome.");
      await within(session.resume, 3500, "Браузер приостановил звук. Нажми кнопку записи ещё раз.");
      if (pendingMic !== session) return;
      if (session.context.state !== "running") throw new Error("Звуковой вход приостановлен. Нажми кнопку записи ещё раз.");
      if (liveTalk && !session.analyser) throw new Error("Браузер не смог измерить сигнал микрофона. Попробуй записать реплику вручную.");
      const captured = liveTalk && await startTalkPCM(session);
      if (pendingMic !== session) return;
      if (captured && (interviewAnswer || assistantTurn) && TalkPane.coaching()) {
        session.early = new VoiceTurn.PauseRecognition(listenToRecording, session.context.sampleRate,
          interviewAnswer ? (heard, controller) => TalkPane.prepareReply(heard, live, controller) : null);
        const listen = new URL(TalkPane.listenURL(), location.href);
        session.probeLanguage = listen.searchParams.get("phase") === "interview" || listen.searchParams.get("bilingual") === "yes";
      }
      if (!captured) startPCM(session);
    }
    pendingMic = null; recording = session;
    if (session.releaseRequested) {
      await finishRecording(true);
      say(status, "Удерживай кнопку «Зажми и говори», пока говоришь, потом отпусти.");
      return;
    }
    if (area === "talk") TalkPane.phase("listening");
    track.onended = () => {
      if (recording !== session) return;
      if (live) endLive();
      finishRecording(true);
      say(status, "Микрофон отключён. Подключи его и повтори запись.", true);
    };
    labelMic(session, "Остановить запись");
    byId(area + "-level").hidden = false;
    session.start = performance.now();
    session.timer = setInterval(() => updateMeter(session), 125);
    updateMeter(session);
    if (recording !== session) return;
    const device = track.label ? " · " + track.label : "";
    let cue = session.onRecordedBlob
      ? "Прочитай фразу для тренировки вслух и нажми «Стоп и проверить»."
      : session.holdToken
        ? "Удерживай кнопку и говори — как отпустишь, Сэм сразу проверит ответ."
        : "Говори сейчас, затем нажми «Остановить запись».";
    if (live) cue = session.analyser && session.context.state === "running"
      ? "Говори сейчас. После паузы запись завершится."
      : "Говори сейчас. Через восемь секунд можно будет проверить ответ.";
    if (session.check) cue = liveTalk ? (session.check.language === "ru" ? "Скажи «Да» или «Нет»." : talkCheckCue) : voiceCheckCue;
    if (area === "talk" && TalkPane.coaching() && live && !session.check && !live.listenHint) {
      say(status, "Говори по-русски или по-английски.");
    } else say(status, "Идёт запись" + device + ". " + (live?.listenHint || cue));
  } catch (error) {
    if (pendingMic === session) {
      pendingMic = null;
      if (live) endLive();
      stopCapture(session);
      labelMic(session);
      const messages = {
        NotAllowedError: "Доступ к микрофону закрыт. Разреши его для сайта в браузере и для браузера в «Системные настройки → Конфиденциальность и безопасность → Микрофон».",
        SecurityError: "Это окно блокирует микрофон. Открой локальный адрес урока в Safari или Chrome.",
        NotFoundError: "Микрофон не найден. Выбери доступный вход в настройках звука Mac.",
        NotReadableError: "Микрофон сейчас недоступен. Проверь выбранное устройство в настройках звука и повтори."
      };
      say(status, messages[error.name] || error.message, true);
    }
  } finally {
    lockControls();
  }
}

byId("lesson-mic").onclick = () => {
  cancelVoiceCheck();
  record("lesson", liveSession);
};
byId("review-mic").onclick = () => record("review");
byId("question-mic").onclick = () => record("lesson", null, true);
byId("talk-mic").onclick = () => record("talk");
let holdTokenCounter = 0;
let activeHoldToken = null;
const holdButton = byId("talk-hold");
if (holdButton) {
  function startHold() {
    if (holdButton.disabled || activeHoldToken) return;
    activeHoldToken = ++holdTokenCounter;
    record("talk", null, false, { autoSend: true, holdToken: activeHoldToken });
  }
  function releaseHold() {
    if (!activeHoldToken) return;
    const token = activeHoldToken;
    activeHoldToken = null;
    if (pendingMic?.holdToken === token) {
      pendingMic.releaseRequested = true;
    } else if (recording?.holdToken === token) {
      finishRecording();
    }
  }
  holdButton.addEventListener("pointerdown", event => {
    if ((event.button && event.button !== 0) || holdButton.disabled) return;
    event.preventDefault();
    try { holdButton.setPointerCapture(event.pointerId); } catch { }
    startHold();
  });
  holdButton.addEventListener("pointerup", releaseHold);
  holdButton.addEventListener("pointercancel", releaseHold);
  holdButton.addEventListener("lostpointercapture", releaseHold);
  holdButton.addEventListener("contextmenu", event => event.preventDefault());
  window.addEventListener("pointerup", releaseHold);
  window.addEventListener("blur", releaseHold);
  holdButton.addEventListener("keydown", event => {
    if ((event.key === " " || event.key === "Enter") && !event.repeat && !holdButton.disabled) {
      event.preventDefault();
      startHold();
    }
  });
  holdButton.addEventListener("keyup", event => {
    if (event.key === " " || event.key === "Enter") {
      event.preventDefault();
      releaseHold();
    }
  });
}
byId("studio-mic").onclick = () => record("studio");

function stopRecordingWork() {
  cancelPending(); ++micGeneration; ++listenVersion;
  asrRequest?.abort();
  if (recording) finishRecording(true);
  if (recordingBusy) {
    const visibleArea = document.querySelector("main > section:not([hidden])");
    if (visibleArea) say(visibleArea.id + "-status", "Обработка записи остановлена.");
  }
  recordingBusy = false;
}

function changeView() {
  const hash = location.hash;
  const voice = hash === "#teacher-voice";
  const studio = hash === "#studio" || voice;
  const review = hash === "#review";
  const english = hash === "#english";
  const lesson = ["#lesson", "#grammar", "#cafe"].includes(hash) || lessonTitles.has(hash.slice(1));
  const section = studio ? "studio" : review ? "review" : english ? "english" : lesson ? "lesson" : "talk";
  if (section === "talk" && hash !== "#ielts") history.replaceState(history.state, "", "#ielts");
  if (section === "talk" && TalkPane.isOpen() && !byId("talk").hidden) {
    for (const link of document.querySelectorAll("#workspace-nav a[data-nav], .side-nav a[data-nav]")) {
      if (link.dataset.nav === section) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    return;
  }
  endLive();
  stopRecordingWork();
  haltPlayer(); pausePreviews();
  EnglishTrainer?.stopAudio?.();
  if (!review && !byId("review").hidden) closeReviewCard();
  if (!byId("talk").hidden && section !== "talk") TalkPane.leave();
  document.body.dataset.section = section;
  for (const id of ["lesson", "studio", "review", "english", "talk"]) byId(id).hidden = id !== section;
  for (const link of document.querySelectorAll("#workspace-nav a[data-nav], .side-nav a[data-nav]")) {
    if (link.dataset.nav === section) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const titles = { talk: "AI Ассистент", english: "Английский и IELTS", lesson: "Диалоги и грамматика", review: "Повторение", studio: "Студия голоса" };
  byId("view-name").textContent = titles[section];
  byId("talk-settings").hidden = section !== "talk";
  if (byId("coach-history")) byId("coach-history").hidden = section !== "talk";
  document.title = "Сэм · " + titles[section];
  if (voice && byId("kind").value !== "teacher") {
    clearClip();
    byId("kind").value = "teacher";
    say("studio-status", ""); say("training-status", "");
  }
  if (location.hash === "#grammar") byId("grammar").open = true;
  if (studio) refreshStudio();
  if (english) EnglishTrainer.open();
  if (section === "talk") TalkPane.open();
  if (review) {
    reviewedCount = 0;
    openReview();
  }
  const id = location.hash.slice(1);
  const requested = id === "lesson" ? "intro" : lessonTitles.has(id) ? id : activeLesson || "intro";
  if (section === "lesson") {
    if (byId("lesson-picker").querySelectorAll("a").length <= 2) {
      loadLessonPicker().then(() => {
        for (const link of byId("lesson-picker").querySelectorAll("a")) {
          if (link.id === "pick-" + (activeLesson || requested)) link.setAttribute("aria-current", "true");
          else link.removeAttribute("aria-current");
        }
      });
    }
    if (requested !== activeLesson) startLesson(requested);
  }
  lockControls();
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) return;
  stopLive("Разговор приостановлен. Можно продолжить с этого вопроса.");
  if (!byId("talk").hidden || (pendingMic || recording)?.freeQuestion) {
    stopRecordingWork();
    haltPlayer();
    pausePreviews();
    lockControls();
  }
});
window.addEventListener("pagehide", () => { endLive(); stopRecordingWork(); haltPlayer(); TalkPane.leave(true); });
window.addEventListener("pageshow", event => {
  if (event.persisted && ["#talk", "#ielts"].includes(location.hash)) TalkPane.open();
});

async function loadLessonPicker() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await request("/api/lessons", { signal: controller.signal });
    const { lessons } = await response.json();
    if (!Array.isArray(lessons) || !lessons.length) return;
    const links = lessons.map(lesson => {
      const link = document.createElement("a");
      link.id = "pick-" + lesson.id;
      link.href = lessonHash(lesson.id);
      link.textContent = lesson.title;
      return link;
    });
    lessonTitles.clear();
    for (const lesson of lessons) lessonTitles.set(lesson.id, lesson.title);
    byId("lesson-picker").replaceChildren(...links);
  } catch { /* The initial lesson links also work while the catalogue is unavailable. */ }
  finally { clearTimeout(timer); }
}
TalkPane.init();
initWorkspaceMenu();
window.addEventListener("hashchange", changeView);
if (["", "#ielts", "#talk"].includes(location.hash)) changeView();
else loadLessonPicker().finally(changeView);

function initWorkspaceMenu() {
  const sidebar = byId("app-sidebar");
  const toggle = byId("sidebar-open");
  const scrim = byId("nav-scrim");
  function show(open, restore = false) {
    document.body.classList.toggle("nav-open", open);
    toggle.setAttribute("aria-expanded", String(open));
    scrim.hidden = !open;
    sidebar.inert = !open;
    document.querySelector("main").inert = open;
    document.querySelector(".workspace-header").inert = open;
    if (open) byId("sidebar-close").focus();
    else if (restore) toggle.focus();
  }
  toggle.onclick = () => show(true);
  byId("sidebar-close").onclick = () => show(false, true);
  scrim.onclick = () => show(false, true);
  sidebar.addEventListener("click", event => {
    const control = event.target.closest("a,button");
    if (control && control.id !== "sidebar-close") show(false, true);
  });
  document.addEventListener("keydown", event => {
    if (scrim.hidden) return;
    if (event.key === "Escape") { event.preventDefault(); show(false, true); return; }
    if (event.key !== "Tab") return;
    const links = [...sidebar.querySelectorAll("a[href],button:not(:disabled)")].filter(el => el.getClientRects().length);
    if (event.shiftKey && document.activeElement === links[0]) { event.preventDefault(); links.at(-1).focus(); }
    else if (!event.shiftKey && document.activeElement === links.at(-1)) { event.preventDefault(); links[0].focus(); }
  });
  window.addEventListener("hashchange", () => show(false));
  show(false);
}
