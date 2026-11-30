"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {runInNewContext} = require("node:vm");

test("history highlights only the playing rendition of a repeated question", () => {
  const text = "What made you decide?";
  const buttons = [undefined, "angry"].map(tone => ({
    dataset: {voiceText: text},
    closest: () => ({dataset: {tone}}),
    setAttribute(name, value) { this[name] = value; }
  }));
  const elements = {
    "talk-messages": {querySelectorAll: () => buttons},
    "coach-stop-voice": {}
  };
  const source = readFileSync(require.resolve("../static/talk.js"), "utf8");
  const talk = runInNewContext(source + "\nTalkPane", {byId: id => elements[id]});
  const labels = () => buttons.map(button => button.textContent);

  talk.setReplyPlaying(text, "angry");
  assert.equal(elements["coach-stop-voice"].hidden, false);
  assert.deepEqual(labels(), ["Слушать", "Остановить озвучку"]);
  assert.equal(buttons[0]["aria-label"], "Слушать ответ «" + text + "»");
  talk.setReplyPlaying(text);
  assert.deepEqual(labels(), ["Остановить озвучку", "Слушать"]);
  talk.setReplyPlaying();
  assert.equal(elements["coach-stop-voice"].hidden, true);
  assert.deepEqual(labels(), ["Слушать", "Слушать"]);
});
