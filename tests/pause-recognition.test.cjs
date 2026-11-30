"use strict";

const {test} = require("node:test");
const assert = require("node:assert/strict");
const {PauseRecognition, SpeechEndpoint} = require("../static/voice-turn.js");

const url = "/api/coach/listen?language=en";
const wav = (...bytes) => new Blob([Uint8Array.from(bytes)], {type:"audio/wav"});
const speech = lastVoice => ({hasSpeech:true, lastVoice});

test("one optional language probe runs during established speech and never waits on the live turn", async () => {
  const calls = [];
  let finish;
  const early = new PauseRecognition((path, blob, signal) => {
    calls.push({path, blob, signal});
    return path.endsWith("/language") ? new Promise(resolve => {finish = resolve;}) : Promise.resolve({text:"full"});
  });
  const sample = () => wav(1);
  early.probeLanguage({...speech(2.375), voicedFrames:19}, 2.375, sample);
  early.probeLanguage({...speech(2.5), voicedFrames:20}, 2.875, sample);
  assert.equal(calls.length, 0);
  const live = {...speech(3), voicedFrames:20};
  early.probeLanguage(live, 3, sample);
  early.probeLanguage(live, 3, sample);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].path, "/api/coach/listen/language");
  early.observe(live, 3.25, 0, () => ({url, blob:sample()}));
  await early.pending.result;
  finish({language:"en"});
  await Promise.resolve();
  assert.equal(early.recognitionLanguage(), null);
  assert.deepEqual(await early.take(url, sample()), {text:"full"});
  // A resumed utterance can use the now available hint for its new snapshot.
  early.observe(speech(4), 4, .1, null);
  assert.equal(early.recognitionLanguage(), "en");
  assert.equal(new PauseRecognition(() => {}).recognitionLanguage(), null);
});

test("invalid results and a late result from a stopped language probe cannot affect the final reading", async () => {
  for (const [language, stop] of [["en", true], ["fr", false], ["ru", false]]) {
    let finish;
    const engine = new PauseRecognition(() => new Promise(resolve => {finish = resolve;}));
    engine.probeLanguage({...speech(3), voicedFrames:20}, 3, () => wav(1));
    if (stop) engine.cancel();
    finish({language});
    await Promise.resolve();
    assert.equal(engine.recognitionLanguage(), language === "ru" ? "ru" : null);
  }
});

test("a completed read-only preview is available solely for the identical final recording and context", async () => {
  const result = {text:"I enjoy visiting my parents."};
  const requests = [];
  const early = new PauseRecognition(async (...args) => { requests.push(args); return result; });
  const snapshot = () => ({url, blob:wav(1, 2, 3)});
  early.observe({hasSpeech:false, lastVoice:null}, 1, 0, snapshot);
  early.observe(speech(1), 1.125, 0, snapshot);
  early.observe(speech(1), 1.5, .0009, snapshot);
  assert.equal(early.candidate, null);
  early.observe(speech(1), 1.625, 0, snapshot);
  early.observe(speech(1), 1.75, 0, snapshot);
  await early.candidate.result;
  assert.equal(requests.length, 1);
  assert.equal(await early.take(url, wav(1, 2, 3)), result);
  assert.equal(await early.take(url, wav(1, 2, 4)), null);
  assert.equal(await early.take(url, wav(1, 2, 3, 4)), null);
  assert.equal(await early.take(url + "&check=yes", wav(1, 2, 3)), null);
  assert.equal(early.waitForSpeech("pause", 4), false);
});

test("a clause after an internal pause invalidates the prefix without queuing another stale decode", async () => {
  let finish;
  const requests = [];
  const early = new PauseRecognition((_, blob) => {
    requests.push(blob);
    return new Promise(resolve => { finish = resolve; });
  });
  const first = () => ({url, blob:wav(1, 2)});
  const full = () => ({url, blob:wav(1, 2, 3, 4)});
  early.observe(speech(1), 1.5, 0, first);
  const stale = early.pending.result;
  await Promise.resolve();
  assert.deepEqual(requests.length, 1);
  assert.equal(early.waitForSpeech("pause", 4), true);
  early.observe(speech(4.125), 4.125, .15, full);
  assert.equal(early.candidate, null);
  assert.equal(early.waitForSpeech(null, 4.125), false);
  early.observe(speech(5), 5.75, 0, full);
  assert.equal(early.candidate, null);
  finish({text:"prefix"});
  await stale;
  assert.equal(await early.take(url, wav(1, 2)), null);
  early.observe(speech(5), 5.875, 0, full);
  await Promise.resolve();
  assert.equal(requests.length, 2);
  finish({text:"both clauses"});
  assert.deepEqual(await early.take(url, wav(1, 2, 3, 4)), {text:"both clauses"});
});

test("below-VAD sounds, failed requests, cancellation and time limits fall back to the full take", async () => {
  const snapshot = () => ({url, blob:wav(1, 2, 3)});
  const early = new PauseRecognition(async () => { throw Error("decoder unavailable"); });
  early.observe(speech(1), 1.5, 0, snapshot);
  assert.equal(await early.take(url, snapshot().blob), null);
  early.observe(speech(1), 1.875, .0003, snapshot);
  assert.equal(early.candidate, null);
  let signal;
  const slow = new PauseRecognition((_, __, inputSignal) => new Promise((resolve, reject) => {
    signal = inputSignal;
    signal.addEventListener("abort", () => reject(Error("cancelled")), {once:true});
  }));
  slow.observe(speech(1), 1.5, 0, snapshot);
  const waiting = slow.take(url, snapshot().blob);
  await Promise.resolve();
  assert.equal(slow.waitForSpeech("limit", 4), false);
  assert.equal(slow.waitForSpeech("pause", 4), true);
  assert.equal(slow.waitForSpeech("pause", 6), false);
  slow.cancel();
  assert.equal(signal.aborted, true);
  assert.equal(await waiting, null);
});

test("a preview cannot end a protected discussion pause", async () => {
  const endpoint = new SpeechEndpoint(true, 90, false, false, true);
  const early = new PauseRecognition(async () => ({text:"preview"}));
  const snapshot = () => ({url, blob:wav(1)});
  for (let frame = 1; frame <= 12; frame++) {
    assert.equal(endpoint.update(frame / 8, .06), null);
    early.observe(endpoint, frame / 8, .2, snapshot);
  }
  for (let frame = 13; frame <= 30; frame++) {
    const ending = endpoint.update(frame / 8, 0);
    assert.equal(ending, null);
    early.observe(endpoint, frame / 8, 0, snapshot);
    assert.equal(early.waitForSpeech(ending, frame / 8), false);
  }
  await early.candidate.result;
  assert.equal(endpoint.update(31 / 8, .04), null);
  early.observe(endpoint, 31 / 8, .1, snapshot);
  assert.equal(await early.take(url, wav(1)), null);
});

test("explicit hesitations keep listening for a bounded pause without preparing a premature reply", async () => {
  const snapshot = () => ({url, blob:wav(1)});
  for (const text of ["The reason is…", "Our train stopped because.", "Um, let me think.", "Дай подумать."]) {
    let started = false;
    const early = new PauseRecognition(async () => ({text}), null, () => { started = true; });
    early.observe(speech(1), 1.5, 0, snapshot);
    await early.pending.result;
    assert.equal(started, false);
    assert.equal(early.waitForSpeech("pause", 4), true);
    assert.equal(early.waitForSpeech("pause", 6.875), true);
    assert.equal(early.waitForSpeech("pause", 7), false);
    assert.equal(early.waitForSpeech("limit", 7), false);
  }
  for (const text of ["Um, it turned out well.", "Let me think. The blue one.", "I don't know."]) {
    const early = new PauseRecognition(async () => ({text}));
    early.observe(speech(1), 1.5, 0, snapshot);
    await early.pending.result;
    assert.equal(early.waitForSpeech("pause", 4), false);
  }
});

test("a quiet onset during a held pause keeps recording and invalidates the hesitant prefix", async () => {
  const early = new PauseRecognition(async () => ({text:"Although…"}));
  const snapshot = () => ({url, blob:wav(1)});
  early.observe(speech(1), 1.6, 0, snapshot);
  await early.pending.result;
  assert.equal(early.waitForSpeech("pause", 4), true);
  early.observe(speech(1), 4.125, .0003, snapshot);
  assert.equal(await early.take(url, wav(1)), null);
  assert.equal(early.waitForSpeech("pause", 4.125), true);
  assert.equal(early.waitForSpeech("limit", 4.125), false);
  assert.equal(early.waitForSpeech("pause", 5), false);
});

test("a late quiet consonant allows one fresh read even when the VAD timestamp does not move", async () => {
  let reads = 0;
  const early = new PauseRecognition(async () => ({text: String(++reads)}));
  const first = () => ({url, blob: wav(1)});
  const final = () => ({url, blob: wav(1, 2)});
  early.observe(speech(1), 1.25, 0, first);
  await early.pending.result;
  early.observe(speech(1), 1.625, .0004, final);
  assert.equal(early.candidate, null);
  early.observe(speech(1), 2.125, 0, final);
  assert.deepEqual(await early.take(url, final().blob), {text: "2"});
  early.observe(speech(1), 2.25, .0004, final);
  early.observe(speech(1), 2.75, 0, final);
  assert.equal(early.candidate, null);
  assert.equal(reads, 2);
});

for (const rate of [16000, 44100, 48000]) {
  test(`stationary device dither at ${rate} Hz preserves a quiet final syllable and all internal pauses`, async () => {
    let seed = 42;
    const noise = () => Float32Array.from({length:1024}, () => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      return (seed / 4294967296 * 2 - 1) * .000075;
    });
    const blocks = [];
    const early = new PauseRecognition(async () => ({text:"complete"}), rate);
    const floor = early.floor;
    const add = (block, endpoint) => {
      blocks.push(block);
      floor.capture(block, endpoint);
    };
    for (let i = 0; i < Math.ceil(rate / 1024); i++) add(noise(), {lastVoice:null, hasSpeech:false});
    assert.ok(floor.profile);
    assert.equal(floor.strongSpeech, false);
    // Two speech portions with a whole second of device noise between them.
    add(new Float32Array(1024).fill(.04), speech(1));
    for (let i = 0; i < Math.ceil(rate / 1024); i++) add(noise(), speech(1));
    add(new Float32Array(1024).fill(.05), speech(2));
    const endOfSpeech = blocks.length;
    const keep = Math.ceil(rate * .5 / 1024);
    for (let i = 0; i < keep + 3; i++) add(noise(), speech(2));
    const canonical = () => new Blob(floor.recognitionChunks(blocks));
    const snapshot = () => ({url, blob:canonical()});
    assert.deepEqual(floor.recognitionChunks(blocks), blocks.slice(0, endOfSpeech + keep));
    early.observe(speech(2), 2.75, .000075, snapshot);
    assert.ok(early.candidate);
    for (let i = 0; i < keep; i++) add(noise(), speech(2));
    assert.deepEqual(await early.take(url, canonical()), {text:"complete"});

    // A short, low hiss is far below the speech detector's threshold but above
    // the measured device floor; the obsolete result can no longer be reused.
    const hiss = noise();
    for (let i = 314; i < 328; i++) hiss[i] = i % 2 ? .00015 : -.00015;
    add(hiss, speech(2));
    assert.equal(floor.tail, 0);
    early.observe(speech(2), 3.25, .00015, snapshot);
    assert.equal(early.candidate, null);
    assert.equal(floor.recognitionChunks(blocks), blocks);
    const endOfHiss = blocks.length;
    for (let i = 0; i < keep + 3; i++) add(noise(), speech(2));
    assert.deepEqual(floor.recognitionChunks(blocks), blocks.slice(0, endOfHiss + keep));
    // A tonal continuation at the same peak as the dither also breaks the
    // floor match, even though an amplitude threshold alone would miss it.
    add(Float32Array.from({length:1024}, (_, i) => .00006 * Math.sin(2*Math.PI*i/64)), speech(2));
    assert.equal(floor.tail, 0);
  });
}

test("an uncalibrated or loud room never qualifies for noise-tail trimming", () => {
  const early = new PauseRecognition(async () => ({}), 48000);
  const input = new Float32Array(1024).fill(.002);
  for (let i = 0; i < 60; i++) early.floor.capture(input, {lastVoice:null, hasSpeech:false});
  assert.equal(early.floor.profile, null);
  early.floor.capture(new Float32Array(1024).fill(.04), speech(1));
  early.observe(speech(1), 1.75, .002, () => { throw Error("unexpected snapshot"); });
  assert.equal(early.candidate, null);
  const blocks = [input, input];
  assert.equal(early.floor.recognitionChunks(blocks), blocks);
});

test("a mid-answer pause cancels its unheard reply and a later stable pause can prepare the full answer", async () => {
  const jobs = [];
  const engine = new PauseRecognition(async (_url, blob) => ({text: await blob.text()}), null,
    (heard, controller) => { const job = {heard, controller}; jobs.push(job); return job; });
  const first = () => ({url, blob: new Blob(["I moved"])});
  engine.observe(speech(1), 1.6, 0, first);
  await engine.pending.result;
  assert.equal(jobs.length, 1);
  engine.observe(speech(1.8), 1.8, .09, first);
  assert.equal(jobs[0].controller.signal.aborted, true);
  assert.equal(await engine.take(url, first().blob), null);
  const full = () => ({url, blob: new Blob(["I moved back home"])});
  engine.observe(speech(2.4), 3, 0, full);
  assert.equal(engine.candidate, null);
  engine.observe(speech(2.4), 3.25, 0, full);
  const heard = await engine.take(url, full().blob);
  assert.equal(heard.text, "I moved back home");
  assert.equal(heard.preparedReply, jobs[1]);
  engine.observe(speech(3.5), 3.5, .09, full);
  assert.equal(jobs[1].controller.signal.aborted, true);
  const final = () => ({url, blob: new Blob(["I moved back home last summer"])});
  engine.observe(speech(4.5), 5.375, 0, final);
  assert.deepEqual(await engine.take(url, final().blob), {text:"I moved back home last summer"});
  assert.equal(jobs.length, 2);
  engine.cancel();
});

test("only the final identical recording can hand a prepared reply to its own chat turn", async () => {
  const {claimReply} = require("../static/voice-turn.js");
  const chat = {}, live = {}, body = '{"text":"I collect stamps."}';
  const capture = () => ({url, blob:wav(1, 2, 3)});
  const engine = new PauseRecognition(async () => ({text:"I collect stamps."}), null,
    (_, controller) => ({chat, live, body, controller, claimed:false}));
  engine.observe(speech(1), 1.6, 0, capture);
  await engine.pending.result;
  assert.equal(await engine.take(url, wav(1, 3, 2)), null);
  const {preparedReply} = await engine.take(url, capture().blob);
  const playback = new AbortController();
  assert.equal(claimReply(preparedReply, {}, live, body, playback.signal), false);
  assert.equal(claimReply(preparedReply, chat, {}, body, playback.signal), false);
  assert.equal(claimReply(preparedReply, chat, live, body + " ", playback.signal), false);
  assert.equal(claimReply(preparedReply, chat, live, body, playback.signal), true);
  assert.equal(claimReply(preparedReply, chat, live, body, playback.signal), false);
  engine.cancel();
  assert.equal(preparedReply.controller.signal.aborted, false);
  playback.abort();
  assert.equal(preparedReply.controller.signal.aborted, true);
});

test("closing the microphone cancels speculative generation even after recognition completed", async () => {
  let signal;
  const early = new PauseRecognition(async () => ({text:"I sang."}), null, (_, controller) => {
    signal = controller.signal;
    return {controller, claimed: false};
  });
  const capture = () => ({url, blob:wav(2, 4)});
  early.observe(speech(1), 1.625, 0, capture);
  await early.pending.result;
  assert.equal(signal.aborted, false);
  early.cancel();
  assert.equal(signal.aborted, true);
  assert.equal(await early.take(url, capture().blob), null);
});
