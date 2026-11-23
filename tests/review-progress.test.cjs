"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {runInNewContext} = require("node:vm");
const {createReviewProgress} = require("../static/review-progress.js");

function memoryStorage() {
  const items = new Map();
  return {items, getItem: key => items.get(key) ?? null,
    setItem: (key, value) => items.set(key, value)};
}

test("only a confirmed difficulty adds a skill, using the previous question", () => {
  const storage = memoryStorage();
  const progress = createReviewProgress(storage);
  for (const action of ["start", "clarify", "repeat", "done", "revise", "answer", "advance", "unrecognized"]) {
    assert.equal(progress.recordLessonTurn("name", action), false);
  }
  assert.equal(progress.recordLessonTurn("private text", "repair"), false);
  assert.equal(progress.recordReview("name", true), false);
  progress.recordLessonTurn("city", "wrong_step");
  progress.recordLessonTurn("cafe_milk_last", "repair");
  progress.recordLessonTurn("cafe_milk", "wrong_step");
  assert.deepEqual(progress.getSnapshot().due, ["city", "cafe_milk"]);
  assert.equal(storage.items.size, 2);
  for (const value of storage.items.values()) assert.match(value, /^\[0,\d+\]$/);
});

test("three independent successful reviews span local calendar days", () => {
  let time = new Date(2026, 2, 7, 23, 55);
  const storage = memoryStorage();
  const one = createReviewProgress(storage, () => time);
  const two = createReviewProgress(storage, () => time);
  one.recordLessonTurn("city", "wrong_step");
  assert.equal(two.getLevel("city"), 0);
  assert.equal(two.recordReview("city", true), true);
  assert.equal(one.getLevel("city"), 1);
  assert.equal(one.recordReview("city", true), false);
  assert.equal(one.recordLessonTurn("city", "wrong_step"), false);
  assert.equal(one.getSnapshot().scheduled[0].daysUntil, 1);
  time = new Date(2026, 2, 8, 0, 2);
  assert.deepEqual(one.getSnapshot().due, ["city"]);
  one.recordLessonTurn("city", "advance");
  two.recordReview("city", true);
  assert.equal(one.getLevel("city"), 2);
  assert.equal(one.getSnapshot().scheduled[0].daysUntil, 3);
  time = new Date(2026, 2, 11, 0, 1);
  one.recordReview("city", true);
  assert.deepEqual(two.getSnapshot(), {due: [], scheduled: [], mastered: ["city"]});
  assert.equal(two.recordReview("city", false), false);
  assert.equal(two.recordLessonTurn("city", "repair"), false);
  time = new Date(2026, 2, 12);
  assert.equal(two.recordLessonTurn("city", "repair"), true);
  assert.deepEqual(one.getSnapshot().due, ["city"]);
});

test("overdue priority and failed reviews survive a reload", () => {
  let time = new Date(2026, 10, 20);
  const storage = memoryStorage();
  const progress = createReviewProgress(storage, () => time);
  progress.recordLessonTurn("cafe_place", "repair");
  time = new Date(2026, 10, 21);
  progress.recordLessonTurn("name", "wrong_step");
  assert.deepEqual(progress.getSnapshot().due, ["cafe_place", "name"]);
  progress.recordReview("cafe_place", true);
  time = new Date(2026, 10, 22);
  assert.equal(progress.recordReview("cafe_place", false), true);
  assert.equal(progress.recordReview("cafe_place", false), false);
  const reloaded = createReviewProgress(storage, () => time);
  assert.deepEqual(reloaded.getSnapshot().due, ["name", "cafe_place"]);
  reloaded.recordReview("cafe_place", true);
  assert.equal(reloaded.getSnapshot().scheduled[0].daysUntil, 1);
});

test("storage denial or damage does not prevent practice", () => {
  const storage = memoryStorage();
  const progress = createReviewProgress(storage);
  progress.recordLessonTurn("city", "wrong_step");
  const key = [...storage.items.keys()][0];
  for (const invalid of ["not json", "null", "[7,12]", "[1,-1]", "[1,\"today\"]", "[0,12,22]"]) {
    storage.items.set(key, invalid);
    assert.deepEqual(progress.getSnapshot().due, []);
  }
  storage.setItem = () => { throw Error("quota"); };
  progress.recordLessonTurn("city", "repair");
  assert.deepEqual(progress.getSnapshot().due, ["city"]);
  storage.getItem = () => { throw Error("blocked"); };
  assert.equal(progress.recordReview("city", true), true);
  assert.equal(progress.getSnapshot().scheduled[0].daysUntil, 1);
  const window = new EventTarget();
  Object.defineProperty(window, "localStorage", {get() { throw Error("private mode"); }});
  const script = readFileSync(require.resolve("../static/review-progress.js"), "utf8");
  runInNewContext(script, {window});
  const temporary = window.ReviewProgress;
  temporary.recordLessonTurn("cafe_order", "wrong_step");
  assert.deepEqual(Array.from(temporary.getSnapshot().due), ["cafe_order"]);
});

test("subscribers refresh for own and other tabs' writes", () => {
  const events = new EventTarget();
  const storage = memoryStorage();
  const one = createReviewProgress(storage, Date.now, events);
  const two = createReviewProgress(storage);
  let calls = 0;
  const stop = one.subscribe(() => { calls++; });
  one.recordLessonTurn("name", "repair");
  two.recordLessonTurn("question", "wrong_step");
  const event = new Event("storage");
  event.key = [...storage.items.keys()][1];
  event.storageArea = storage;
  events.dispatchEvent(event);
  assert.equal(calls, 2);
  assert.deepEqual(one.getSnapshot().due, ["name", "question"]);
  stop();
  events.dispatchEvent(event);
  assert.equal(calls, 2);
});
