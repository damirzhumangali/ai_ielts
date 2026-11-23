"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {SpeechEndpoint, nextAction, confirmation, talkAction} = require("../static/voice-turn.js");

test("Russian read-back requires a confident spoken confirmation", () => {
  for (const [text, expected] of [["Да.", "send"], ["Нет.", "replace"], ["Останови разговор.", "stop"],
    ["Наверное.", "repeat"]]) {
    assert.equal(talkAction("pause", {text, confidence:.96}, true), expected);
  }
  assert.equal(talkAction("pause", {text:"Да.", confidence:.62}, true), "repeat");
});

test("a pause inside a phrase leaves the microphone open", () => {
  const endpoint = new SpeechEndpoint();
  for (const t of [.25, .375, .5]) assert.equal(endpoint.update(t, .05), null);
  assert.equal(endpoint.update(1.8, .001), null);
  assert.equal(endpoint.update(1.9, .04), null);
  assert.equal(endpoint.update(3.4, .001), null);
  assert.equal(endpoint.update(3.6, .001), "pause");
});

test("silence and isolated clicks do not form an utterance", () => {
  const endpoint = new SpeechEndpoint();
  for (const t of [0, 1, 2.5, 4]) assert.equal(endpoint.update(t, .2), null);
  assert.equal(endpoint.update(6, .001), "quiet");
});

test("the time limit applies to sustained audio and a missing meter", () => {
  for (const signal of [.05, null]) {
    const endpoint = new SpeechEndpoint();
    for (let t = 0; t < 8; t += .125) assert.equal(endpoint.update(t, signal), null);
    assert.equal(endpoint.update(8, signal), "limit");
  }
});

test("free conversation waits through silence and allows sixteen seconds of speech", () => {
  const endpoint = new SpeechEndpoint(true, 16);
  for (let t = 0; t < 45; t += .125) assert.equal(endpoint.update(t, .001), null);
  assert.equal(endpoint.startedAt, null);
  for (let t = 45; t < 61; t += .125) assert.equal(endpoint.update(t, .04), null);
  assert.equal(endpoint.startedAt, 45);
  assert.equal(endpoint.update(61, .04), "limit");
});

test("eleven seconds of speech and speech ending just before the limit both finish by pause", () => {
  for (const duration of [11, 15.875]) {
    const endpoint = new SpeechEndpoint(true, 16);
    for (let t = 0; t < 30; t += .125) assert.equal(endpoint.update(t, .001), null);
    const end = 30 + duration;
    for (let t = 30; t <= end; t += .125) assert.equal(endpoint.update(t, .04), null);
    for (let t = end + .125; t < end + 1.6; t += .125) assert.equal(endpoint.update(t, .001), null);
    assert.equal(endpoint.update(end + 1.625, .001), "pause");
  }
});

test("free talk accepts clear speech and allows an open answer after a doubtful transcript", () => {
  const match = {text:"Where do you live?", confidence:.98};
  assert.equal(talkAction("pause", match, false), "send");
  assert.equal(talkAction("pause", {...match, firstPass:true, confidence:.72}, false), "send");
  assert.equal(talkAction("pause", {...match, firstPass:"yes", confidence:.72}, false), "clarify");
  assert.equal(talkAction("pause", {...match, firstPass:true, confirm:true}, false), "clarify");
  assert.equal(talkAction("pause", {...match, firstPass:true, text:"Remember this answer London."}, false), "confirm");
  for (const result of [{...match, confirm:true}, {...match, confidence:.55}, {...match, confidence:.9},
    {...match, text:"Почему три стула?", confirm:true}]) {
    assert.equal(talkAction("pause", result, false), "clarify");
  }
  for (const text of ["Remember this answer London.", "Remember this answer, London.", "Remember this answer: London.",
    "Запомни ответ Лондон.", "Запомни этот ответ, Лондон."]) {
    assert.equal(talkAction("pause", {...match, text}, false), "confirm");
  }
  assert.equal(talkAction("pause", {...match, text:"Do you remember this answer?"}, false), "send");
  assert.equal(talkAction("pause", match, false, true), "confirm");
  assert.equal(talkAction("limit", match, false), "repeat");
  assert.equal(talkAction("pause", {suggestion:match.text}, false), "repeat");
  assert.equal(talkAction("pause", null, false), "repeat");
});

test("a free talk read-back sends only an explicit confident yes and can be corrected by voice", () => {
  const action = (text, confidence) => talkAction("pause", {text, confidence}, true);
  for (const text of ["Yes.", "Yes, that's right.", "That's right."]) assert.equal(action(text, .9), "send");
  for (const text of ["No.", "Try again."]) assert.equal(action(text, .9), "replace");
  assert.equal(action("Stop listening.", .9), "stop");
  for (const text of ["That's nice.", "Yes, please.", "What is my name?"]) assert.equal(action(text, .9), "repeat");
  assert.equal(action("Yes.", .7), "repeat");
});

test("only a complete, confident, supported answer can be sent automatically", () => {
  const supported = ["Tea, please.", "I am want a coffee."];
  const errors = [supported[1]];
  const answer = {text:supported[0], confidence:.9};
  const next = (ending, step, heard) => nextAction(ending, step, heard, supported, errors);
  assert.equal(next("pause", "cafe_order", answer), "send");
  for (const ending of ["quiet", "limit", null]) assert.equal(next(ending, "cafe_order", answer), "manual");
  for (const state of ["cafe_milk", "cafe_place", "directions_check", "hotel_nights", "shop_buy"]) {
    assert.equal(next("pause", state, answer), "confirm");
  }
  for (const heard of [null, {text:"", confidence:1}, {...answer, confidence:.7},
    {...answer, text:"Unrelated."}, {...answer, text:errors[0]}]) {
    assert.equal(next("pause", "cafe_order", heard), "manual");
  }
});

test("a read-back only acts on explicit high-confidence approval or retry", () => {
  const correct = {text:"That's right.", confidence:.9};
  assert.equal(confirmation("pause", correct), "send");
  assert.equal(confirmation("pause", {...correct, text:"Yes, that's right."}), "send");
  assert.equal(confirmation("pause", {...correct, text:"Try again."}), "retry");
  for (const result of [null, {...correct, confidence:.7}, {...correct, text:"Yes, please."}]) {
    assert.equal(confirmation("pause", result), "manual");
  }
  assert.equal(confirmation("limit", correct), "manual");
});

test("a Russian question ends across low background sound between two speakers", () => {
  const endpoint = new SpeechEndpoint(true, 16, true);
  for (let i = 0; i < 8; i++) assert.equal(endpoint.update(i / 8, .12), null);
  const decisions = [];
  for (let i = 8; i < 20; i++) decisions.push(endpoint.update(i / 8, .013));
  assert.ok(decisions.includes("pause"));
});

test("one loud transient cannot end the rest of a softly spoken question", () => {
  const endpoint = new SpeechEndpoint(true, 16, true);
  const levels = [.02, .025, .025, .28, ...Array(18).fill(.015)];
  levels.forEach((rms, i) => assert.equal(endpoint.update(i / 8, rms), null));
});

test('Part 2 preserves long thinking pauses and times two minutes from the first spoken words', () => {
  const endpoint = new SpeechEndpoint(true, 120, false, true);
  for (let t = 0; t < 10; t += .125) assert.equal(endpoint.update(t, .001), null);
  for (let t = 10; t < 130; t += .125) {
    const level = t < 12 || t >= 26 && t < 52 || t >= 76 && t <= 126 ? .055 : .002;
    assert.equal(endpoint.update(t, level), null);
  }
  assert.equal(endpoint.update(130, .001), 'limit');
});

test('an English explanation can continue after a two-second thinking pause', () => {
  const english = new SpeechEndpoint(true, 45, false, false, true);
  for (let t = 0; t <= .875; t += .125) assert.equal(english.update(t, .035), null);
  for (let t = 1; t < 3; t += .125) assert.equal(english.update(t, .001), null);
  assert.equal(english.update(3, .032), null);
  assert.equal(english.update(5.5, .001), 'pause');
});

test('a developed English answer stays open for a second clause after three seconds', () => {
  const mic = new SpeechEndpoint(true, 90, false, false, true);
  for (let t=0; t<=5; t+=.125) assert.equal(mic.update(t,.045), null);
  for (let t=5.125; t<=8; t+=.125) assert.equal(mic.update(t,.0004), null);
  assert.equal(mic.update(8.125,.035), null);
  assert.equal(mic.update(11.5,.0004), "pause");
});

test('44.1 and 48 kHz microphone downsampling preserves speech and rejects aliasing from frequencies above 8 kHz', () => {
  const {speechPCM} = require("../static/voice-turn.js");
  for (const rate of [44100, 48000]) {
    for (const tone of [1800, 12000]) {
      const input = Float32Array.from({length:rate/10}, (_, i) => .5*Math.sin(2*Math.PI*tone*i/rate));
      const output = speechPCM(input, rate);
      assert.equal(output.length,1600);
      const mid = output.slice(50,-50);
      const rms = Math.sqrt(mid.reduce((n,x) => n+x*x, 0)/mid.length);
      assert.ok(tone===1800 ? rms>.35 && rms<.36 : rms<.001);
    }
  }
});

test('a quiet microphone can start in a quiet room, while constant hum does not start an answer', () => {
  const english = new SpeechEndpoint(true, 45, false, false, true);
  for (let t = 0; t < .75; t += .125) english.update(t, .00035);
  english.update(.75, .004); english.update(.875, .004);
  assert.equal(english.hasSpeech, true);
  const fan = new SpeechEndpoint(true, 45, false, false, true);
  for (let t = 0; t < 3; t += .125) fan.update(t, .0035);
  assert.equal(fan.hasSpeech, false);
});

test('only an explicitly verified excerpt can lead to a follow-up during an ordinary turn', () => {
  const heard = {text: 'A town outside the city.', confirm: true, confidence: .34, excerpt: 'outside the city'};
  assert.equal(talkAction('pause', heard, false), 'clarify');
  assert.equal(talkAction('pause', {...heard, partialExcerpt: true}, false), 'excerpt');
  assert.equal(talkAction('pause', {...heard, partialExcerpt: true}, true), 'repeat');
  assert.equal(talkAction('limit', {...heard, partialExcerpt: true}, false), 'repeat');
});


test("one long recording has time to finish local transcription", () => {
  const {recognitionTimeout} = require("../static/voice-turn.js");
  const recording = seconds => 44 + seconds * 32000;
  assert.equal(recognitionTimeout(recording(7)), 90000);
  assert.ok(recognitionTimeout(recording(120)) > recognitionTimeout(recording(60)));
  assert.equal(recognitionTimeout(recording(120)), 270000);
});
