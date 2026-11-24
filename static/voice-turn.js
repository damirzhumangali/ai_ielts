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
        const finalPause = !this.englishAnswer ? 1.6 : this.voicedFrames >= 28 ? 3.2 : 3;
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
  function referenceVoiceParts(text) {
    // Keep short questions in one breath. On longer replies send the first
    // complete thought to F5 while the server prepares the following clause.
    if (text.length <= 72) return [text];
    const sentenceEnd = /[.!?…][”’"»)]*$/u;
    const abbreviation = /^(?:[\p{L}]\.(?:[\p{L}]\.)*|(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|г|см|напр)\.)$/iu;
    const clauseStart = /^(?:but|because|although|when|while|unless|before|after|which|whether|and\s+(?:then|you|we|they|i|tell|explain|give)|so\s+that|но|когда|пока|чтобы|котор(?:ый|ая|ое|ые)|если|потому\s+что)\s/iu;
    const preposition = /^(?:in|on|with|without|during|for|among|from|near|across|around|throughout|using|according\s+to|для|перед|после|через|рядом\s+с|во\s+время|вместе\s+с|между)\s/iu;
    const parts = [];
    let start = 0;
    for (const boundary of text.matchAll(/\S+(\s+)/gu)) {
      const end = boundary.index + boundary[0].length - boundary[1].length;
      const next = end + boundary[1].length;
      const word = text.slice(boundary.index, end);
      const length = end - start;
      const remaining = text.slice(next);
      if (remaining.length < 18) break;
      const bareWord = word.replace(/^[“«"(]+|[”»")]+$/gu, "");
      const sentence = sentenceEnd.test(word) && !abbreviation.test(bareWord);
      const punctuation = /[,;:—–][”’"»)]*$/u.test(word);
      const clause = clauseStart.test(remaining);
      const minPhrase = parts.length ? 48 : 26;
      const longPhrase = text.length - start > 155 && length >= 58 && preposition.test(remaining);
      if ((sentence && length >= 16) || (length >= minPhrase && (punctuation || clause)) || longPhrase) {
        parts.push(text.slice(start, end));
        start = next;
      }
    }
    parts.push(text.slice(start));
    return parts;
  }

  // Only the outside of a generated reference clip can be shortened. Keep
  // low-energy consonants and a natural pause on each side of a sentence join.
  function referencePlaybackSamples(samples, sampleRate, hasNext) {
    const frame = Math.max(1, Math.round(sampleRate * .01));
    let first = -1, last = 0, loudest = 0;
    for (let i = 0; i < samples.length; i += frame) {
      const end = Math.min(samples.length, i + frame);
      let energy = 0, peak = 0;
      for (let j = i; j < end; j++) {
        energy += samples[j] * samples[j];
        peak = Math.max(peak, Math.abs(samples[j]));
      }
      const rms = Math.sqrt(energy / (end - i));
      loudest = Math.max(loudest, rms);
      if (rms > .0018 || peak > .007) {
        if (first < 0) first = i;
        last = end;
      }
    }
    if (first < 0 || loudest < .035) return samples;
    const start = Math.min(Math.round(.3 * sampleRate), Math.max(0, first - 8 * frame));
    const end = hasNext ? Math.min(samples.length, Math.max(last + 12 * frame,
      samples.length - Math.round(.45 * sampleRate))) : samples.length;
    if (!start && end === samples.length) return samples;
    const cropped = samples.slice(start, end);
    const fade = Math.min(cropped.length, Math.max(1, Math.round(sampleRate * .004)));
    for (let i = 0; i < fade; i++) {
      if (start) cropped[i] *= i / fade;
      if (end < samples.length) cropped[cropped.length - 1 - i] *= i / fade;
    }
    return cropped;
  }

  // Keep the single local synthesis worker busy even if an intervening clip
  // is cached. Bound the work ahead of the listener and stop on cancellation.
  async function* voiceClips(parts, load, signal, lookAhead) {
    const queue = [];
    let tail = Promise.resolve(), next = 0;
    while (queue.length || next < parts.length) {
      while (queue.length <= lookAhead && next < parts.length) {
        const part = parts[next++];
        tail = tail.then(async previous => {
          if (signal.aborted || previous?.error) return previous;
          try { return {blob: await load(part)}; }
          catch (error) { return {error}; }
        });
        queue.push(tail);
      }
      const result = await queue.shift();
      if (signal.aborted) return;
      if (result.error) throw result.error;
      yield result.blob;
    }
  }

  // A microphone with dither never produces a byte-identical silent tail.
  // Learn its quiet floor before speech, then keep half a second after the
  // last block that differs from it. The complete recording is kept for replay.
  class MicrophoneFloor {
    constructor(rate) {
      this.rate = rate;
      this.calibration = [];
      this.profile = null;
      this.strongSpeech = false;
      this.tail = 0;
      this.keep = 0;
      this.revision = 0;
    }

    capture(block, endpoint) {
      const calibrating = !this.profile && endpoint.lastVoice === null;
      if (!calibrating && !this.profile) return;
      const cap = .000316; // -70 dBFS peak
      let matches = true;
      for (let start = 0; start < block.length; start += 256) {
        const end = Math.min(start + 256, block.length);
        let power = 0, changes = 0, peak = 0;
        for (let i = start; i < end; i++) {
          const v = block[i];
          power += v * v;
          if (i > start) changes += (v - block[i-1]) ** 2;
          peak = Math.max(peak, Math.abs(v));
        }
        const rms = Math.sqrt(power / (end - start));
        const brightness = power > 0 ? changes / power : 0;
        if (!this.profile) {
          if (peak > cap || rms < .000012 || brightness < .4 || brightness > 3.4) {
            this.calibration.length = 0;
            continue;
          }
          this.calibration.push({rms, peak, brightness});
          if (this.calibration.length * 256 >= this.rate * .75) {
            const values = this.calibration;
            const minRms = Math.min(...values.map(v => v.rms));
            const maxRms = Math.max(...values.map(v => v.rms));
            const low = Math.min(...values.map(v => v.brightness));
            const high = Math.max(...values.map(v => v.brightness));
            if (maxRms <= minRms * 1.5 && high - low < 1) {
              this.profile = {minRms, maxRms, low, high,
                peak:Math.min(cap, 1.12 * Math.max(...values.map(v => v.peak)))};
            }
            values.length = 0;
          }
          continue;
        }
        const p = this.profile;
        if (endpoint.hasSpeech && rms > Math.max(.003, 24 * p.maxRms)) this.strongSpeech = true;
        if (peak <= .5 / 32768) continue;
        if (peak > p.peak || rms < p.minRms * .85 || rms > p.maxRms * 1.12 ||
            brightness < p.low - .1 || brightness > p.high + .1) matches = false;
      }
      if (!this.strongSpeech) return;
      this.keep = Math.ceil(this.rate * .5 / block.length);
      if (matches) this.tail++;
      else { this.tail = 0; this.revision++; }
    }

    recognitionChunks(chunks) {
      const extra = this.tail - this.keep;
      return extra > 0 ? chunks.slice(0, -extra) : chunks;
    }
  }

  class PauseRecognition {
    constructor(listen, sampleRate) {
      this.listen = listen;
      this.floor = sampleRate ? new MicrophoneFloor(sampleRate) : null;
      this.candidate = null;
      this.pending = null;
      this.lastAttempt = null;
      this.heldSince = null;
    }

    observe(endpoint, seconds, peak, snapshot) {
      // Outside a measured, stationary device floor only digital silence is
      // eligible. A changing noise tail could contain a quiet consonant.
      const gated = this.floor?.strongSpeech ? this.floor.tail >= this.floor.keep : peak <= .5 / 32768;
      const revision = this.floor?.revision;
      if (this.candidate && (endpoint.lastVoice !== this.candidate.lastVoice ||
          revision !== this.candidate.revision || !gated)) {
        this.candidate = null;
        this.heldSince = null;
      }
      if (!snapshot || !gated || !endpoint.hasSpeech || seconds - endpoint.lastVoice < .375 ||
          this.pending || this.lastAttempt === endpoint.lastVoice) return;
      this.lastAttempt = endpoint.lastVoice;
      let take;
      try { take = snapshot(); } catch { return; }
      const controller = new AbortController();
      const attempt = {...take, controller, lastVoice: endpoint.lastVoice, revision};
      this.candidate = this.pending = attempt;
      const timer = setTimeout(() => controller.abort(), recognitionTimeout(take.blob.size));
      // Discard an obsolete result but let the local worker finish before
      // speculating again. Aborting fetch alone cannot stop Python inference.
      attempt.result = Promise.resolve().then(() => this.listen(take.url, take.blob, controller.signal))
        .catch(() => null).finally(() => {
          clearTimeout(timer);
          if (this.pending === attempt) this.pending = null;
        });
    }

    waitForSpeech(ending, seconds) {
      if (ending !== "pause" || !this.candidate || this.candidate !== this.pending) {
        this.heldSince = null;
        return false;
      }
      // Keep listening while recognition catches up. The next clause can still
      // invalidate this attempt, even beyond the usual end-of-speech deadline.
      this.heldSince ??= seconds;
      return seconds - this.heldSince < 2;
    }

    async take(url, blob) {
      const attempt = this.candidate;
      if (!attempt || url !== attempt.url || blob.size !== attempt.blob.size) return null;
      // Compare the final encoded recording, including pre-roll, resampling
      // and the length limit. Even a change below the VAD threshold counts.
      const [original, final] = await Promise.all([attempt.blob.arrayBuffer(), blob.arrayBuffer()]);
      const right = new Uint8Array(final);
      if (!new Uint8Array(original).every((value, i) => right[i] === value)) return null;
      const result = await attempt.result;
      return this.candidate === attempt ? result : null;
    }

    cancel() {
      this.candidate = null;
      this.pending?.controller.abort();
    }
  }

  function recognitionTimeout(wavBytes) {
    // The local recognizer consumes successive windows of 16 kHz PCM16 audio.
    // Allow for startup and decoding the full recording on a busy laptop.
    const seconds = Math.max(0, wavBytes - 44) / 32000;
    return Math.min(300000, Math.max(90000, 30000 + 2000 * seconds));
  }

  const api = {SpeechEndpoint, nextAction, confirmation, talkAction, speechPCM, referenceVoiceParts,
    referencePlaybackSamples, voiceClips, recognitionTimeout, PauseRecognition};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else window.VoiceTurn = api;
})();
