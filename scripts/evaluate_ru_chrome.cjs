// Replay one real recording as a Web Audio microphone stream in the local speaking tutor.
// Usage: node scripts/evaluate_ru_chrome.cjs INPUT.wav http://127.0.0.1:8765/#ielts RESULT.json
// Add --continuous to keep the recording playing across listening turns (e.g. a complete video).
// Add --next SECOND.wav to speak a different recording after Sam automatically reopens the microphone.
// Set SAM_CAPTURE_WAV to save the first WAV posted by the page for signal comparisons.
// Set SAM_UI_STALL_MS to simulate a busy browser tab during the first recording.
// To replay an answer in a particular lesson, set SAM_IELTS_SETUP to a JSON
// array of typed "Next topic" or "Start Part 3" commands to run before the mic.
// Set CHROME_BIN when Chrome is installed elsewhere. A fresh profile is used for each recording.
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const {setTimeout: wait} = require("node:timers/promises");
const {StringDecoder} = require("node:string_decoder");

function protocol(browser) {
  const requests = new Map();
  let sequence = 0, buffer = "";
  const exceptions = [];
  const decoder = new StringDecoder("utf8");
  browser.stdio[4].on("data", bytes => {
    buffer += decoder.write(bytes);
    for (let index; (index = buffer.indexOf("\0")) >= 0;) {
      const message = JSON.parse(buffer.slice(0, index));
      buffer = buffer.slice(index + 1);
      if (message.method === "Runtime.exceptionThrown") {
        const details = message.params.exceptionDetails;
        exceptions.push(details.exception?.description || details.text);
      }
      const handle = requests.get(message.id);
      if (handle) handle(message);
    }
  });
  function call(method, params = {}, sessionId) {
    const id = ++sequence;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { requests.delete(id); reject(new Error(method + " timed out")); }, 45000);
      requests.set(id, result => {
        clearTimeout(timer); requests.delete(id);
        if (result.error) reject(new Error(result.error.message));
        else resolve(result.result);
      });
      browser.stdio[3].write(JSON.stringify({id, method, params, sessionId}) + "\0");
    });
  }
  return {call, exceptions};
}

function observe(replayAudio, continuous, saveCapture, uiStallMs) {
  const audit = window.micAudit = {listens: [], listenRequests: [], voice: [], replies: [], playback: [], streams: [], errors: [], restarted: false};
  function waveform(buffer) {
    const samples = buffer.getChannelData(0);
    let peak = 0, energy = 0;
    for (const sample of samples) {
      peak = Math.max(peak, Math.abs(sample));
      energy += sample * sample;
    }
    return {duration: buffer.duration, peak, rms: Math.sqrt(energy / Math.max(1, samples.length))};
  }
  const play = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function (...args) {
    if (audit.listens.length) {
      const playback = {route: "media-element", started: false, ended: false};
      this.addEventListener("playing", () => { playback.started = true; playback.duration = this.duration; }, {once:true});
      this.addEventListener("ended", () => { playback.ended = true; }, {once:true});
      audit.playback.push(playback);
    }
    return play.apply(this, args);
  };
  // Hands-free tutor output uses Web Audio. Observe the actual buffer sent to the
  // speakers after the learner's first recording, excluding the injected input.
  const inputSources = new WeakSet();
  const startSource = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (...args) {
    if (audit.listens.length && this.buffer && !inputSources.has(this)) {
      const playback = {route: "web-audio", started: true, ended: false, ...waveform(this.buffer)};
      this.addEventListener("ended", () => { playback.ended = true; }, {once:true});
      audit.playback.push(playback);
    }
    return startSource.apply(this, args);
  };
  navigator.mediaDevices.getUserMedia = async () => {
    const context = new AudioContext();
    await context.resume();
    const destination = context.createMediaStreamDestination();
    const keepAlive = context.createConstantSource();
    keepAlive.offset.value = 0;
    keepAlive.connect(destination);
    keepAlive.start();
    if (audit.streams.length < replayAudio.length || continuous) {
      const clip = replayAudio[continuous ? 0 : audit.streams.length];
      const bytes = Uint8Array.from(atob(clip), char => char.charCodeAt(0));
      const source = context.createBufferSource();
      inputSources.add(source);
      source.buffer = await context.decodeAudioData(bytes.buffer);
      source.connect(destination);
      audit.startTime ??= performance.now() + 500;
      if (uiStallMs > 0 && !audit.streams.length) {
        setTimeout(() => {
          const until = performance.now() + uiStallMs;
          while (performance.now() < until) { /* Simulate main-thread work while audio continues. */ }
        }, 980);
      }
      const elapsed = continuous ? (performance.now() - audit.startTime) / 1000 : -.5;
      audit.inputDuration = source.buffer.duration;
      const offset = continuous ? Math.max(0, elapsed) : 0;
      if (offset < source.buffer.duration) {
        source.start(context.currentTime + Math.max(0, -elapsed), offset);
      }
    }
    const stream = destination.stream;
    // Hold the audio graph until the tutor has completed the turn.
    window.auditContexts ??= [];
    window.auditContexts.push(context);
    const track = stream.getAudioTracks()[0];
    audit.streams.push({sampleRate: track.getSettings().sampleRate, label: track.label});
    if (audit.streams.length > 1) audit.restarted = true;
    return stream;
  };
  const fetch = window.fetch.bind(window);
  window.fetch = async (input, options) => {
    const url = new URL(input, location.href);
    const endpoint = url.pathname;
    const started = performance.now();
    if (endpoint === "/api/coach/listen") {
      audit.listenRequests.push({query: url.search, bytes: options?.body?.size});
      if (saveCapture && !audit.captureWav && options?.body instanceof Blob) {
        const bytes = new Uint8Array(await options.body.arrayBuffer());
        let binary = "";
        for (let i = 0; i < bytes.length; i += 8192) {
          binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
        }
        audit.captureWav = btoa(binary);
      }
    }
    const response = await fetch(input, options);
    if (endpoint.startsWith("/api/coach") && !response.ok) audit.errors.push({endpoint, status: response.status});
    if (endpoint === "/api/coach/listen") {
      audit.listenRequests.at(-1).responseMs = Math.round(performance.now() - started);
      audit.listens.push(await response.clone().json());
    }
    if (endpoint === "/api/coach" && options?.method === "POST") {
      const reply = await response.clone().json();
      const submission = JSON.parse(options.body);
      audit.replies.push({heard: submission.text, reply: reply.text, skippedUnclear: reply.skippedUnclear === true,
        acceptedSamples: reply.coachState?.practice?.samples,
        partialExcerpt: submission.partialExcerpt === true || reply.partialExcerpt === true,
        groundedTopic: submission.groundedTopic || reply.groundedTopic || null});
    }
    if (endpoint === "/api/coach/voice") {
      const sample = {text: JSON.parse(options.body).text, status: response.status,
        format: response.headers.get("Content-Type"), afterListen: audit.listens.length > 0,
        headers: Object.fromEntries(response.headers)};
      audit.voice.push(sample);
      if (response.ok && audit.listens.length) {
        const wav = await response.clone().arrayBuffer();
        const decoder = new OfflineAudioContext(1, 1, 16000);
        const buffer = await decoder.decodeAudioData(wav);
        sample.waveform = waveform(buffer);
      }
    }
    return response;
  };
}

async function replay(input, url, output, continuous, nextInput) {
  if (!/^http:\/\/127\.0\.0\.1:\d+\/#ielts$/.test(url)) throw new Error("A loopback tutor URL is required");
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), "sam-chrome-mic-"));
  const executable = process.env.CHROME_BIN || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  let browser, exited, captureStarted = false;
  try {
    const replayAudio = (nextInput ? [input, nextInput] : [input]).map(file => fs.readFileSync(file).toString("base64"));
    browser = spawn(executable, [
      "--headless=new", "--disable-gpu", "--disable-sync", "--disable-background-networking", "--disable-extensions",
      "--disable-component-update", "--disable-default-apps", "--disable-renderer-backgrounding", "--no-first-run",
      "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1", "--mute-audio",
      "--autoplay-policy=no-user-gesture-required", "--remote-debugging-pipe",
      "--user-data-dir=" + path.join(temp, "profile"), "about:blank"
    ], {stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"]});
    exited = once(browser, "close");
    await once(browser, "spawn");
    const {call, exceptions} = protocol(browser);
    const {targetInfos} = await call("Target.getTargets");
    const target = targetInfos.find(info => info.type === "page");
    if (!target) throw new Error("Chrome did not open a page");
    const {sessionId} = await call("Target.attachToTarget", {targetId: target.targetId, flatten: true});
    const api = (method, params = {}) => call(method, params, sessionId);
    const evaluate = async (expression, userGesture = false) => {
      const {result, exceptionDetails} = await api("Runtime.evaluate", {expression, returnByValue: true, userGesture});
      if (exceptionDetails) throw new Error(exceptionDetails.exception?.description || exceptionDetails.text);
      return result.value;
    };
    await api("Page.enable");
    await api("Runtime.enable");
    await api("Page.addScriptToEvaluateOnNewDocument", {
      source: "(" + observe.toString() + ")(" + [JSON.stringify(replayAudio), !!continuous,
        !!process.env.SAM_CAPTURE_WAV, Math.min(2000, Number(process.env.SAM_UI_STALL_MS) || 0)].join(",") + ")"
    });
    await api("Page.navigate", {url});
    await api("Page.bringToFront");
    const start = Date.now();
    while (!await evaluate("!!document.querySelector('#talk-live')?.onclick && !document.querySelector('#talk-live').disabled && !!document.querySelector('#talk-messages .teacher .utterance') && !document.querySelector('#coach-stage').hidden")) {
      if (Date.now() - start > 30000) {
        const page = await evaluate("({url: location.href, ready: document.readyState, stage: document.querySelector('#coach-stage')?.hidden, status: document.querySelector('#talk-status')?.innerText})");
        throw new Error("Trainer did not initialize before capture: " + JSON.stringify({page, exceptions}));
      }
      await wait(100);
    }
    const setup = JSON.parse(process.env.SAM_IELTS_SETUP || "[]");
    if (!Array.isArray(setup) || setup.length > 6 ||
        !setup.every(cmd => cmd === "Next topic" || cmd === "Start Part 3")) {
      throw new Error("Expected up to six IELTS setup commands");
    }
    for (const cmd of setup) {
      const previous = await evaluate("window.micAudit.replies.length");
      await evaluate("(() => { const input = document.querySelector('#talk-answer'); input.value = " +
        JSON.stringify(cmd) + "; input.dispatchEvent(new Event('input',{bubbles:true})); " +
        "document.querySelector('#talk-form').requestSubmit(); })()", true);
      const deadline = Date.now() + 18000;
      const ready = "window.micAudit.replies.length > " + previous + " && !document.querySelector('#talk-live').disabled";
      while (Date.now() < deadline && !await evaluate(ready)) await wait(75);
      if (!await evaluate(ready)) throw new Error("The tutor did not accept the setup command");
    }
    const prompt = await evaluate("Array.from(document.querySelectorAll('#talk-messages .teacher .utterance')).at(-1).textContent");
    await evaluate("window.micAudit.replies=[];window.micAudit.voice=[]");
    captureStarted = true;
    await evaluate("document.querySelector('#talk-live').click()", true);
    let result;
    for (let i = 0; i < 450 * replayAudio.length; ++i) {
      await wait(200);
      const finished = nextInput
        ? await evaluate("window.micAudit.streams.length >= 3 && window.micAudit.listens.length >= 2")
        : await evaluate("window.micAudit.restarted && (window.micAudit.listens.length || window.micAudit.voice.length)" +
          (continuous ? " && (performance.now() - window.micAudit.startTime) / 1000 > window.micAudit.inputDuration + 3" : ""));
      if (finished) break;
    }
    result = await evaluate("Object.assign({timelineSeconds: (performance.now() - window.micAudit.startTime) / 1000}, window.micAudit)");
    if (result.captureWav) {
      fs.writeFileSync(process.env.SAM_CAPTURE_WAV, Buffer.from(result.captureWav, "base64"));
      delete result.captureWav;
    }
    const ui = await evaluate("({phase:document.querySelector('#coach-phase').textContent,status:document.querySelector('#talk-status').textContent,audio:document.querySelector('#talk-audio-status').textContent})");
    const snapshot = {chrome: (await call("Browser.getVersion")).product, input: "Web Audio media stream",
      setup, prompt, ...result, ui, exceptions};
    fs.writeFileSync(output, JSON.stringify(snapshot, null, 2) + "\n");
    if (result.errors.length || exceptions.length || !result.restarted || (!result.listens.length && !result.voice.length)
        || (nextInput && (result.streams.length < 3 || result.listens.length < 2)))
      throw new Error("The voice turn did not finish. Inspect the recorded snapshot.");
  } catch (error) {
    error.captureStarted = captureStarted;
    throw error;
  } finally {
    if (browser && browser.exitCode === null) browser.kill();
    if (exited) await exited.catch(() => {});
    fs.rmSync(temp, {force: true, recursive: true, maxRetries: 8, retryDelay: 150});
  }
}

if (require.main === module) {
  const [input, url, output, mode, nextInput] = process.argv.slice(2);
  if ((mode && !["--next", "--continuous"].includes(mode)) || ((mode === "--next") !== Boolean(nextInput))) throw new Error("Expected --continuous or --next SECOND.wav");
  if (!input || !url || !output) throw new Error("Expected input WAV, local tutor URL and output JSON");
  replay(input, url, output, mode === "--continuous", nextInput).catch(error => { console.error(error.message); process.exitCode = error.captureStarted === false ? 2 : 1; });
}
