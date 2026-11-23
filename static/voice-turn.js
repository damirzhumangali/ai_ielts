"use strict";

(() => {
  class SpeechEndpoint {
    constructor(waitForSpeech = false, maxSeconds = 8, detectBackgroundPause = false, longTurn = false, englishAnswer = false) {
      this.waitForSpeech = waitForSpeech;
      this.maxSeconds = maxSeconds;
      this.startedAt = null;
      this.lastVoice = null;
      this.activeFrames = 0;
      this.hasSpeech = false;
      this.noiseFloor = .001;
      this.detectBackgroundPause = detectBackgroundPause;
      this.longTurn = longTurn;
      this.englishAnswer = englishAnswer;
      this.quietRoom = false;
      this.voicedFrames = 0;
      this.loudFrames = [0, 0, 0];
      this.lastForeground = null;
      this.backgroundFrames = 0;
    }

    // The recorder supplies RMS every 125 ms. Without a meter the time limit
    // still releases the microphone, but that capture needs a human check.
    update(seconds, rms) {
      if (Number.isFinite(rms)) {
        const quietRoom = this.englishAnswer && (this.quietRoom || (!this.hasSpeech && seconds >= .375 && this.noiseFloor < .0008));
        this.quietRoom = quietRoom;
        const audible = quietRoom ? Math.max(.0025, 3.2 * this.noiseFloor) : Math.max(.006, 2.7 * this.noiseFloor);
        if (rms >= audible) {
          if (this.lastVoice === null || seconds - this.lastVoice > .4) {
            this.activeFrames = 0;
            if (!this.hasSpeech) this.voicedFrames = 0;
          }
          this.lastVoice = seconds;
          this.activeFrames++;
          this.voicedFrames++;
          if (this.activeFrames >= 2 && !this.hasSpeech) {
            this.hasSpeech = true;
            this.startedAt = seconds - .125;
          }
        } else if (!this.hasSpeech) {
          this.noiseFloor = .8 * this.noiseFloor + .2 * rms;
        }
        if (this.longTurn) {
          // In IELTS Part 2 the speaker owns the floor for two minutes,
          // including time spent searching for a word after the first sentence.
          return this.hasSpeech && seconds - this.startedAt >= this.maxSeconds ? "limit" : null;
        }
        // Give the learner time to think between clauses of a developed answer.
        const finalPause = !this.englishAnswer || this.voicedFrames < 6 ? 1.6 :
          this.voicedFrames >= 28 ? 3.2 : 2.4;
        if (this.hasSpeech && seconds - this.lastVoice >= finalPause) return "pause";
        if (this.detectBackgroundPause && this.hasSpeech) {
          // Use the third loudest frame so a single click cannot set the speech level.
          if (rms > this.loudFrames[0]) {
            this.loudFrames[0] = rms;
            this.loudFrames.sort((a, b) => a - b);
          }
          const foreground = Math.min(.04, this.loudFrames[0] * .22);
          if (rms >= Math.max(audible, foreground)) {
            this.lastForeground = seconds;
            this.backgroundFrames = 0;
          } else if (rms >= audible) {
            this.backgroundFrames++;
          }
          // Steady sound below the speaker's level can otherwise hold the
          // microphone open through the next person's entire turn.
          if (this.backgroundFrames >= 4 && this.lastForeground !== null &&
              seconds - this.lastForeground >= (this.englishAnswer ? finalPause : 1.25)) return "pause";
        }
        if (!this.waitForSpeech && !this.hasSpeech && seconds >= 6) return "quiet";
      }
      // A sentence that ends just before the limit still gets its final pause.
      const duration = this.waitForSpeech ? (this.hasSpeech ? this.lastVoice - this.startedAt : 0) : seconds;
      return duration >= this.maxSeconds ? "limit" : null;
    }
  }

  const sensitiveChoices = new Set(["cafe_milk", "cafe_place", "shop_buy", "directions_check", "hotel_nights"]);
  function nextAction(ending, state, heard, allowed, practiceErrors) {
    if (ending !== "pause" || !heard?.text || !(heard.confidence >= .82)
        || !allowed.includes(heard.text) || practiceErrors.includes(heard.text)) return "manual";
    return sensitiveChoices.has(state) ? "confirm" : "send";
  }
  function confirmation(ending, heard) {
    if (ending !== "pause" || !(heard?.confidence >= .82)) return "manual";
    if (heard.text === "Yes, that's right." || heard.text === "That's right.") return "send";
    if (heard.text === "Try again.") return "retry";
    return "manual";
  }
  function talkAction(ending, heard, checking, savingAnswer = false) {
    if (ending !== "pause" || typeof heard?.text !== "string" || !heard.text.trim() || !Number.isFinite(heard.confidence)) return "repeat";
    const text = heard.text.trim();
    if (checking) {
      if (heard.confidence < .82) return "repeat";
      if (/^(?:stop listening|останови разговор|хватит слушать)[.!]?$/i.test(text)) return "stop";
      if (/^(?:yes(?:,? that's right)?|that's right|да|верно|да,? верно)[.!]?$/i.test(text)) return "send";
      if (/^(?:no|try again|нет|попробуй ещё раз)[.!]?$/i.test(text)) return "replace";
      return "repeat";
    }
    const teachesAnswer = /^(?:remember this answer|запомни (?:этот )?ответ)(?:\s*[:,]\s*|\s+)\S/i.test(text);
    if (teachesAnswer || savingAnswer) return "confirm";
    if (heard.confirm && heard.partialExcerpt === true && typeof heard.excerpt === "string"
        && heard.excerpt.trim()) return "excerpt";
    if (heard.confirm || (heard.firstPass !== true && heard.confidence < .94)) return "clarify";
    return "send";
  }
  function speechPCM(samples, sampleRate) {
    const target = 16000;
    if (sampleRate === target) return samples;
    const ratio = sampleRate / target;
    const out = new Float32Array(Math.floor(samples.length / ratio));
    if (ratio < 1) {
      for (let i = 0; i < out.length; i++) {
        const at = i * ratio, left = Math.floor(at);
        out[i] = samples[left] + (samples[Math.min(left+1, samples.length-1)]-samples[left]) * (at-left);
      }
      return out;
    }
    // Keep consonants in the training bandwidth and reject frequencies that
    // would alias into the speech band on a 44.1 or 48 kHz microphone.
    const radius = 32, phases = 160, cutoff = .465 / ratio;
    const kernels = Array.from({length:phases}, (_, phase) => {
      const taps = new Float64Array(2*radius+1);
      let sum = 0;
      for (let k=-radius; k<=radius; k++) {
        const x = k-phase/phases;
        const sinc = x === 0 ? 2*cutoff : Math.sin(2*Math.PI*cutoff*x)/(Math.PI*x);
        const window = .42 + .5*Math.cos(Math.PI*x/(radius+1)) + .08*Math.cos(2*Math.PI*x/(radius+1));
        sum += taps[k+radius] = sinc * window;
      }
      return taps.map(w => w/sum);
    });
    for (let i=0; i<out.length; i++) {
      const step = Math.round(i*ratio*phases);
      const left = Math.floor(step/phases), taps = kernels[step%phases];
      let sum = 0;
      for (let k=Math.max(-radius,-left); k<=Math.min(radius,samples.length-1-left); k++)
        sum += samples[left+k]*taps[k+radius];
      out[i] = sum;
    }
    return out;
  }
  function recognitionTimeout(wavBytes) {
    // The local recognizer consumes successive windows of 16 kHz PCM16 audio.
    // Allow for startup and decoding the full recording on a busy laptop.
    const seconds = Math.max(0, wavBytes - 44) / 32000;
    return Math.min(300000, Math.max(90000, 30000 + 2000 * seconds));
  }

  const api = {SpeechEndpoint, nextAction, confirmation, talkAction, speechPCM, recognitionTimeout};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else window.VoiceTurn = api;
})();
