"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {runInNewContext} = require("node:vm");
const history = runInNewContext(readFileSync(require.resolve("../static/chat-history.js"), "utf8") + "\nChatHistory");

test("restoring a retired cue card keeps unsent notes in the composer exactly once", () => {
  const record = {entries: [], draft: "My next question", monologueDraft: "  The ferry ride  "};
  const restored = history.restoreComposer(record);
  assert.equal(restored.draft, "My next question\n\nThe ferry ride");
  assert.equal(restored.monologueDraft, undefined);
  assert.equal(history.restoreComposer(restored).draft, restored.draft);
  assert.equal(restored.entries.length, 0);
  assert.equal(record.draft, "My next question");
});

test("a submitted monologue does not reappear as an unsent answer", () => {
  const record = {entries: [{student: true, text: "Монолог · 21 с", contextText: "The ferry ride"}],
    draft: "Another thought", monologueDraft: "The ferry ride"};
  assert.equal(history.restoreComposer(record).draft, "Another thought");
  const archive = {...record, entries: [], coachState: {practice: {longAnswer: "The ferry ride"}}};
  assert.equal(history.restoreComposer(archive).draft, "Another thought");
});

test("context uses accepted words and excludes unconfirmed recordings from current and legacy chats", () => {
  const entries = [
    {student: false, text: "Tell me about your work."},
    {student: true, text: "Монолог · 36 с"},
    {student: true, text: "Распознанный фрагмент · «five days»"},
    {student: true, text: "Some guessed words.", contextText: null},
    {student: true, text: "Монолог · 21 с", contextText: "I make violins."}
  ];
  const context = history.turnContext(entries, "What do I do for work?");
  assert.deepEqual(Array.from(context, m => [m.role, m.text]),
    [["assistant", "Tell me about your work."], ["user", "I make violins."]]);
});

test("large chats retain the opening, recent exchange and relevant old question with its answer", () => {
  const entries = [];
  for (let i = 0; i < 500; i++) {
    entries.push({student: false, text: i === 120 ? "Which ferry did you take?" : "Question " + i});
    entries.push({student: true, text: i === 120 ? "The one to Kirkwall." : "Answer " + i});
  }
  const context = history.turnContext(entries, "Which ferry was it?");
  assert.ok(context.length <= 512);
  assert.equal(context[0].text, "Question 0");
  assert.equal(context.at(-1).text, "Answer 499");
  const index = context.findIndex(m => m.text === "The one to Kirkwall.");
  assert.equal(context[index - 1].text, "Which ferry did you take?");
  assert.equal(entries.length, 1000);
});
