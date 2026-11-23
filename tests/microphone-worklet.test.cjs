"use strict";

const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {test} = require("node:test");
const vm = require("node:vm");

test("the capture processor delivers each PCM sample once across render quantum boundaries", () => {
  const blocks = [];
  let Processor;
  class Worklet {
    constructor() {
      this.port = {postMessage: block => blocks.push(...block)};
    }
  }
  vm.runInNewContext(readFileSync(require.resolve("../static/microphone-worklet.js"), "utf8"), {
    AudioWorkletProcessor: Worklet,
    registerProcessor: (_, type) => {Processor = type;}
  });
  const capture = new Processor();
  assert.equal(capture.process([[]]), true);
  const expected = Array.from({length: 2048}, (_, i) => (i % 113) / 128);
  let start = 0;
  for (const length of [128, 128, 256, 31, 999, 506]) {
    assert.equal(capture.process([[Float32Array.from(expected.slice(start, start + length))]]), true);
    start += length;
  }
  assert.deepEqual(blocks, expected);
  capture.port.onmessage({data: "stop"});
  assert.equal(capture.process([[new Float32Array(128)]]), false);
});
