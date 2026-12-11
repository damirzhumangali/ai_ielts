"use strict";

(() => {
  class SpeechEndpoint {
    constructor(waitForSpeech = false, maxSeconds = 8, detectBackgroundPause = false, longTurn = false, englishAnswer = false, conversational = false) {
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
      this.conversational = conversational;
      this.quietRoom = false;
      this.voicedFrames = 0;
      this.loudFrames = [0, 0, 0];
      this.lastForeground = null;
      this.backgroundFrames = 0;
      this.quietLevels = [];
      this.pauseFloor = null;
      this.softFrames = 0;
    }

    // The recorder supplies RMS every 125 ms. Without a meter the time limit
    // still releases the microphone, but that capture needs a human check.
    update(seconds, rms) {
      if (Number.isFinite(rms)) {
        const quietRoom = this.englishAnswer && (this.quietRoom || (!this.hasSpeech && seconds >= .375 && this.noiseFloor < .0008));
        this.quietRoom = quietRoom;
        const audible = quietRoom ? Math.max(.0025, 3.2 * this.noiseFloor) : Math.max(.006, 2.7 * this.noiseFloor);
        // A speaker can drop their level while thinking. Measure half a second
        // of steady room tone, then follow softer syllables above that floor.
        // Keep the stronger threshold for the initial onset and isolated ticks.
        if (this.englishAnswer && rms < audible) {
          this.quietLevels.push(rms);
          if (this.quietLevels.length > 4) this.quietLevels.shift();
          if (this.quietLevels.length === 4) {
            const high = Math.max(...this.quietLevels);
            const low = Math.min(...this.quietLevels);
            if (high <= Math.max(1 / 32768, 1.25 * low)) this.pauseFloor = high;
          }
        } else this.quietLevels.length = 0;
        const aboveFloor = this.hasSpeech && this.pauseFloor !== null &&
          rms >= Math.max(.00085, 2.5 * this.pauseFloor);
        this.softFrames = aboveFloor ? this.softFrames + 1 : 0;
        const softSpeech = this.softFrames >= 2 && rms < audible;
        const softOnset = this.softFrames === 1 && rms < audible;
        if (rms >= audible || softSpeech) {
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
        const finalPause = this.conversational ? 1.1 : !this.englishAnswer ? 1.6 : this.voicedFrames >= 28 ? 3.2 : 3;
        if (this.hasSpeech && !softOnset && seconds - this.lastVoice >= finalPause) return "pause";
        if (this.detectBackgroundPause && this.hasSpeech) {
          // Use the third loudest frame so a single click cannot set the speech level.
          if (rms > this.loudFrames[0]) {
            this.loudFrames[0] = rms;
            this.loudFrames.sort((a, b) => a - b);
          }
          const foreground = Math.min(.04, this.loudFrames[0] * .22);
          if (rms >= Math.max(audible, foreground) || softSpeech) {
            this.lastForeground = seconds;
            this.backgroundFrames = 0;
          } else if (rms >= audible) {
            this.backgroundFrames++;
          }
          // Steady sound below the speaker's level can otherwise hold the
          // microphone open through the next person's entire turn.
          if (!softOnset && this.backgroundFrames >= 4 && this.lastForeground !== null &&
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
  function isLessonQuestion(text) {
    // An English example inside a request is material for the explanation.
    const frame = text.replace(/«[^»]*»|“[^”]*”|"[^"]*"|`[^`]*`/gu, " ").trim();
    if (/[а-яёәғқңөұүһі]/iu.test(frame)) {
      if (!/[a-z]/i.test(frame.replace(/\b(?:IELTS|Speaking|Writing|Reading|Listening)\b/gi, ""))) return true;
      return /(?:^|[^\p{L}])(?:почему|зачем|объясни\p{L}*|переведи|что значит|что такое|как сказать|как понять|подскажи|не понимаю|неге|неліктен|қалай|деген не|түсіндір\p{L}*|түсінбедім|аудар\p{L}*|көмектес\p{L}*)(?!\p{L})/iu.test(frame);
    }
    return /^(?:(?:please|can you|could you)\s+)?(?:explain|translate|what does|what is the difference|how (?:do (?:I|you)|can I) (?:say|use|pronounce)|why (?:is|isn't|do|does|did) (?:this|that|it|we))\b/i.test(frame);
  }

  function cleanSpokenText(raw) {
    if (typeof raw !== "string") return "";
    return raw
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/^[ \t]*(?:#{1,6}[ \t]+|(?:(?:\*{1,2})?\d{1,2}[.)](?:\*{1,2})?(?:[ \t]+|$)|[-*•](?:[ \t]+|$)))/gmu, "")
      .replace(/([:.!?…;])[ \t]+(?:\*{1,2})?\d{1,2}[.)](?:\*{1,2})?[ \t]+(?=[A-ZА-ЯЁa-zа-яё«"(])/gu, "$1 ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function referenceVoiceParts(rawText, tone = "neutral", dynamicReply = false) {
    // Keep short questions in one breath. On longer replies send the first
    // complete thought to F5 while the server prepares the following clause.
    // F5 already renders each sentence separately. An uncached reply can
    // play its opening sentence before the next waveform is ready.
    const text = cleanSpokenText(rawText);
    if (!text) return [];
    if (text.length <= 72 && !dynamicReply) return [text];
    const sentenceEnd = /[.!?…][”’"»)]*$/u;
    const abbreviation = /^(?:[\p{L}]\.(?:[\p{L}]\.)*|(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|г|см|напр)\.)$/iu;
    const listNumber = /^\d{1,2}\.$/u;
    const shortFollowup = /^(?:[\p{L}’'-]+\s+)?[\p{L}’'-]+[.!?…]+[”’"»)]*(?=\s|$)/u;
    const clauseStart = /^(?:but|because|although|even\s+though|when|while|whereas|unless|until|before|after|which|whether|and\s+(?:then|you|we|they|i|tell|explain|give)|so\s+(?:that|you|we|they|it|he|she|i)|но|когда|пока|чтобы|котор(?:ый|ая|ое|ые)|если|потому\s+что)\s/iu;
    const preposition = /^(?:in|on|with|without|during|for|among|from|near|across|around|throughout|using|according\s+to|для|перед|после|через|рядом\s+с|во\s+время|вместе\s+с|между)\s/iu;
    const parts = [];
    let start = 0;
    for (const boundary of text.matchAll(/\S+(\s+)/gu)) {
      const end = boundary.index + boundary[0].length - boundary[1].length;
      const next = end + boundary[1].length;
      const word = text.slice(boundary.index, end);
      const length = end - start;
      const remaining = text.slice(next);
      if (remaining.length < (dynamicReply ? 2 : 18)) break;
      const bareWord = word.replace(/^[“«"(]+|[”»")]+$/gu, "");
      const sentence = sentenceEnd.test(word) && !abbreviation.test(bareWord) && !listNumber.test(bareWord);
      if (tone === "angry" && sentence && length <= 72) {
        // Keep the emphatic echo with the setup, e.g. "One job. One!"
        const followup = remaining.match(shortFollowup)?.[0];
        if (followup && followup.length <= 16 && !abbreviation.test(followup)) continue;
      }
      const punctuation = /[,;:—–][”’"»)]*$/u.test(word);
      const clause = clauseStart.test(remaining);
      const minPhrase = dynamicReply ? 90 : (parts.length ? 48 : 26);
      const longPhrase = !dynamicReply && text.length - start > 155 && length >= 58 && preposition.test(remaining);
      const quickSentence = dynamicReply && /[.!?][”’"»)]*$/u.test(word) && !/\.\.\.[”’"»)]*$/u.test(word) && !listNumber.test(bareWord);
      if ((sentence && (quickSentence || (!dynamicReply && text.length > 72 && length >= 16))) ||
          (!dynamicReply && text.length > 72 && length >= minPhrase && (punctuation || clause)) || longPhrase) {
        parts.push(text.slice(start, end));
        start = next;
      }
    }
    parts.push(text.slice(start));
    return parts;
  }

  // F5 can put silence inside a clip as well as on both sides of a clip join.
  // Only cut quiet frames, leaving room for a breath and weak consonants.
  function referencePlaybackSamples(samples, sampleRate, hasNext, text = "") {
    const frame = Math.max(1, Math.round(sampleRate * .01));
    const punctuation = text.match(/[.!?…,;:][”’"»)]*\s+(?=\S)/gu) || [];
    const quietToKeep = punctuation.some(mark => /[.!?…]/u.test(mark)) ? 20 * frame : 14 * frame;
    const longPauses = [];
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
      // Only shorten near-silence. Quiet voiced endings can have little
      // high-frequency energy even when a listener can still hear the word.
      if (peak > 2 / 32768) {
        if (punctuation.length && last && i - last >= quietToKeep + 16 * frame)
          longPauses.push({start: last, end: i});
        if (first < 0) first = i;
        last = end;
      }
    }
    if (first < 0 || loudest < .035) return samples;
    const start = Math.max(0, first - 3 * frame);
    const tail = hasNext ? (/[,;:—–][”’"»)]*$/u.test(text) ? 4 : 7) : 18;
    const trimEnd = hasNext || /[.!?…][”’"»)]*$/u.test(text);
    const end = trimEnd ? Math.min(samples.length, last + tail * frame) : samples.length;
    const cuts = longPauses.sort((a, b) => (b.end - b.start) - (a.end - a.start))
      .slice(0, punctuation.length).sort((a, b) => a.start - b.start);
    if (!start && end === samples.length && !cuts.length) return samples;
    const removed = cuts.reduce((total, gap) => total + gap.end - gap.start - quietToKeep, 0);
    const output = new Float32Array(end - start - removed);
    const fade = Math.max(1, Math.round(sampleRate * .004));
    let written = 0, from = start;
    for (const gap of [...cuts, {start: end, end}]) {
      const internal = gap.start !== end;
      const until = internal ? gap.start + quietToKeep / 2 : end;
      const length = until - from;
      output.set(samples.subarray(from, until), written);
      for (let j = 0; j < Math.min(fade, length); j++) {
        if (from > 0) output[written + j] *= j / fade;
        if (until < samples.length) output[written + length - 1 - j] *= j / fade;
      }
      written += length;
      from = gap.end - quietToKeep / 2;
    }
    return output;
  }

  async function playReferenceClips(clips, parts, context, signal, onPlaying) {
    let nextTime = 0, index = 0;
    const scheduled = [];
    try {
      for await (const clip of clips) {
        if (signal.aborted) return;
        const blob = clip.blob ?? clip;
        const audio = await context.decodeAudioData(await blob.arrayBuffer());
        if (signal.aborted) return;
        let buffer = audio;
        // An acted reading already has its pauses and word boundaries set by the synthesizer.
        if (audio.numberOfChannels === 1 && !clip.preserveTiming) {
          const samples = audio.getChannelData(0);
          const trimmed = referencePlaybackSamples(samples, audio.sampleRate, index + 1 < parts.length, parts[index]);
          if (samples !== trimmed) {
            buffer = context.createBuffer(1, trimmed.length, audio.sampleRate);
            buffer.copyToChannel(trimmed, 0);
          }
        }
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        const start = Math.max(context.currentTime, nextTime);
        source.start(start);
        nextTime = start + buffer.duration;
        const ended = new Promise(resolve => {
          const finish = () => {
            signal.removeEventListener("abort", stop);
            source.onended = null;
            source.disconnect();
            resolve();
          };
          const stop = () => { source.stop(); finish(); };
          source.onended = finish;
          signal.addEventListener("abort", stop, {once: true});
        });
        const clipIndex = index++;
        const previous = scheduled.at(-1);
        // A source can be queued a full sentence before it becomes audible.
        // Advance the caption and expression at the join, never at decode time.
        if (previous && start > context.currentTime) {
          previous.then(() => { if (!signal.aborted) onPlaying(clipIndex, buffer, start); });
        } else {
          onPlaying(clipIndex, buffer, start);
        }
        scheduled.push(ended);
        // Decode and schedule one clip ahead on the audio clock, even while
        // the preceding sentence is playing. Keep Stop responsive on long replies.
        if (scheduled.length === 2) await scheduled.shift();
      }
    } finally {
      // A later fetch or decode can fail while an earlier source is still
      // audible. Let queued speech finish before the caller releases its output.
      await Promise.all(scheduled);
    }
  }

  // Keep the single local synthesis worker busy even if an intervening clip
  // is cached. Bound the work ahead of the listener and stop on cancellation.
  async function* voiceClips(parts, load, signal, lookAhead) {
    const queue = [];
    let tail = Promise.resolve(), next = 0;
    while (queue.length || next < parts.length) {
      while (queue.length <= lookAhead && next < parts.length) {
        const index = next++;
        const part = parts[index];
        tail = tail.then(async previous => {
          if (signal.aborted || previous?.error) return previous;
          try { return {clip: await load(part, index)}; }
          catch (error) { return {error}; }
        });
        queue.push(tail);
      }
      const result = await queue.shift();
      if (signal.aborted) return;
      if (result.error) throw result.error;
      yield result.clip;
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
    constructor(listen, sampleRate, prepareReply) {
      this.listen = listen;
      this.prepareReply = prepareReply;
      this.floor = sampleRate ? new MicrophoneFloor(sampleRate) : null;
      this.candidate = null;
      this.pending = null;
      this.lastAttempt = null;
      this.retriedTail = null;
      this.obsoleteReplies = 0;
      this.heldSince = null;
      this.continuationUntil = 0;
      this.languageHint = null;
      this.languageProbe = null;
    }

    probeLanguage(endpoint, seconds, sample) {
      // Probe once, while speech is still arriving. A short answer or silence
      // goes straight through normal bilingual recognition.
      if (this.languageProbe || this.pending || !endpoint.hasSpeech ||
          endpoint.voicedFrames < 20 || endpoint.lastVoice !== seconds) return;
      const controller = new AbortController();
      this.languageProbe = controller;
      try {
        this.listen("/api/coach/listen/language", sample(), controller.signal).then(result => {
          if (!controller.signal.aborted && ["en", "ru", "kk"].includes(result?.language))
            this.languageHint = result.language;
        }).catch(() => {});
      } catch { /* This hint is optional; the full utterance can always be decoded. */ }
    }

    recognitionLanguage() {
      // A probe that finishes after tentative ASR has started must not change
      // the recognition URL when that same waveform is committed.
      return this.candidate ? this.candidate.languageHint : this.languageHint;
    }

    observe(endpoint, seconds, peak, snapshot) {
      // Outside a measured, stationary device floor only digital silence is
      // eligible. A changing noise tail could contain a quiet consonant.
      const gated = this.floor?.strongSpeech ? this.floor.tail >= this.floor.keep : peak <= .5 / 32768;
      const revision = this.floor?.revision;
      if (this.candidate && (endpoint.lastVoice !== this.candidate.lastVoice ||
          revision !== this.candidate.revision || !gated)) {
        // A quiet new onset can invalidate the transcript a frame or two
        // before it reaches the meter's speech threshold.
        if (this.heldSince !== null) this.continuationUntil = seconds + .5;
        if (endpoint.lastVoice === this.candidate.lastVoice && this.retriedTail !== endpoint.lastVoice) {
          // A quiet final consonant can change the waveform without moving the
          // VAD timestamp. Re-read its stable tail once before turn completion.
          this.lastAttempt = null;
          this.retriedTail = endpoint.lastVoice;
        }
        if (this.candidate.reply) {
          this.candidate.controller.abort();
          this.obsoleteReplies++;
        }
        this.candidate = null;
        this.heldSince = null;
      }
      // A quiet quarter-second starts recognition only. The microphone and
      // final pause deadline stay active. After an interrupted guess, wait
      // for a more convincing pause before speculating about the whole turn.
      const previewPause = this.obsoleteReplies ? .75 : .25;
      if (!snapshot || !gated || !endpoint.hasSpeech || seconds - endpoint.lastVoice < previewPause ||
          this.pending || this.lastAttempt === endpoint.lastVoice) return;
      this.lastAttempt = endpoint.lastVoice;
      let take;
      try { take = snapshot(); } catch { return; }
      const controller = new AbortController();
      const attempt = {...take, controller, lastVoice: endpoint.lastVoice, revision, languageHint: this.languageHint};
      this.candidate = this.pending = attempt;
      const timer = setTimeout(() => controller.abort(), recognitionTimeout(take.blob.size));
      // Discard an obsolete result but let the local worker finish before
      // speculating again. Aborting fetch alone cannot stop Python inference.
      attempt.result = Promise.resolve().then(() => this.listen(take.url, take.blob, controller.signal))
        .then(heard => {
          if (heard && this.candidate === attempt && !controller.signal.aborted) {
            attempt.unfinished = soundsUnfinished(heard.text);
            try {
              if (!attempt.unfinished && this.obsoleteReplies < 2) attempt.reply = this.prepareReply?.(heard, controller);
            }
            catch { /* Recognition remains valid when reply preparation is unavailable. */ }
          }
          return heard;
        })
        .catch(() => null).finally(() => {
          clearTimeout(timer);
          if (this.pending === attempt) this.pending = null;
        });
    }

    waitForSpeech(ending, seconds) {
      if (ending === "pause" && seconds < this.continuationUntil) return true;
      if (ending !== "pause" || !this.candidate || (!this.candidate.unfinished && this.candidate !== this.pending)) {
        this.heldSince = null;
        return false;
      }
      // A thinking cue or trailing clause gets one bounded extra pause even
      // after the recognizer finishes. Complete answers keep their deadline.
      this.heldSince ??= seconds;
      return seconds - this.heldSince < (this.candidate.unfinished ? 3 : 2);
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
      if (this.candidate !== attempt || !result) return null;
      return attempt.reply ? {...result, preparedReply: attempt.reply} : result;
    }

    cancel() {
      this.languageProbe?.abort();
      if (this.candidate?.reply && !this.candidate.reply.claimed) this.candidate.controller.abort();
      this.candidate = null;
      this.pending?.controller.abort();
    }
  }

  function soundsUnfinished(text) {
    if (typeof text !== "string") return false;
    const line = text.trim().toLowerCase().replace(/[”"'»)]*$/u, "");
    if (/(?:…|\.{3}|[—–])$/u.test(line)) return true;
    const words = line.replace(/[.!?,:;]+$/u, "").replaceAll("’", "'");
    return /(?:^|[^\p{L}])(?:u+h+|u+m+|h+m+|m{2,}|let me (?:think|see)|let's see|how (?:can|do) i put (?:it|this)|because|although|and then|the reason is|and|but|the|э+м+|м{2,}|дай подумать|как бы сказать|потому что|чтобы|но)$/u.test(words);
  }

  function claimReply(preview, chat, live, body, signal) {
    if (!preview || preview.claimed || preview.chat !== chat || preview.live !== live ||
        preview.body !== body || signal.aborted || preview.controller.signal.aborted) return false;
    preview.claimed = true;
    signal.addEventListener("abort", () => preview.controller.abort(), {once: true});
    return true;
  }

  function recognitionTimeout(wavBytes) {
    // The local recognizer consumes successive windows of 16 kHz PCM16 audio.
    // Allow for startup and decoding the full recording on a busy laptop.
    const seconds = Math.max(0, wavBytes - 44) / 32000;
    return Math.min(300000, Math.max(90000, 30000 + 2000 * seconds));
  }

  function subtitleWords(text) {
    if (typeof text !== "string" || !text.trim()) return [];
    const cleaned = cleanSpokenText(text)
      .replace(/`([^`]+)`/g, "$1")
      .replace(/[*_~]+/g, "")
      .replace(/[❌✅→•]+/g, " ");
    const raw = cleaned.trim().split(/\s+/);
    const words = [];
    for (const token of raw) {
      if (!token) continue;
      if (/[\p{L}\p{N}]/u.test(token)) {
        words.push(token);
      } else if (words.length && /^[,.;:!?…»”"')\]-]+$/u.test(token)) {
        words[words.length - 1] += token;
      }
    }
    return words;
  }

  function activeSpeechWindow(samples, sampleRate, duration) {
    if (!samples?.length || !sampleRate || !Number.isFinite(duration) || duration <= 0) {
      return [0, Math.max(0, Number(duration) || 0)];
    }
    const hop = Math.max(1, Math.round(sampleRate * 0.015));
    const bins = [];
    let peak = 0;
    for (let i = 0; i < samples.length; i += hop) {
      const end = Math.min(samples.length, i + hop);
      let sum = 0;
      for (let j = i; j < end; j += 2) sum += samples[j] * samples[j];
      const rms = Math.sqrt(sum / Math.max(1, Math.ceil((end - i) / 2)));
      if (rms > peak) peak = rms;
      bins.push(rms);
    }
    if (!bins.length || peak < 0.002) return [0, duration];
    const threshold = Math.max(0.006, peak * 0.065);
    let first = 0;
    while (first < bins.length && bins[first] < threshold) first++;
    let last = bins.length - 1;
    while (last > first && bins[last] < threshold) last--;
    const hopSec = hop / sampleRate;
    const startSec = Math.max(0, first * hopSec - 0.02);
    const endSec = Math.min(duration, (last + 1) * hopSec + 0.05);
    if (endSec - startSec < 0.08) return [0, duration];
    return [startSec, endSec];
  }

  function subtitleTimeline(text, duration, samples = null, sampleRate = 24000) {
    const words = subtitleWords(text);
    const total = Number(duration);
    if (!words.length || !Number.isFinite(total) || total <= 0) return [];
    const [speechStart, speechEnd] = activeSpeechWindow(samples, sampleRate, total);
    const span = Math.max(0.08, speechEnd - speechStart);
    const weights = words.map(word => {
      const bare = word.replace(/[^\p{L}\p{N}]/gu, "");
      const vowelGroups = (bare.match(/[aeiouyаеёиоуыэюя]+/giu) || []).length;
      const base = Math.max(2.0, Math.pow(Math.max(1, bare.length), 0.72) + vowelGroups * 0.55);
      const pause = /[.!?…][»”"')]*$/u.test(word) ? 1.15 : /[,;:—–][»”"')]*$/u.test(word) ? 0.65 : 0;
      return { word, speak: base, total: base + pause };
    });
    const sumWeight = weights.reduce((acc, item) => acc + item.total, 0);
    let cursor = speechStart;
    return weights.map((item, idx) => {
      const slot = (item.total / sumWeight) * span;
      const activeDur = Math.max(0.14, (item.speak / item.total) * slot);
      const start = cursor;
      const end = idx === weights.length - 1 ? speechEnd : Math.min(speechEnd, start + Math.max(activeDur, slot * 0.86));
      cursor += slot;
      return { text: item.word, start, end: Math.max(start + 0.12, end) };
    });
  }

  const api = {isLessonQuestion, SpeechEndpoint, nextAction, confirmation, talkAction, speechPCM, cleanSpokenText, referenceVoiceParts,
    referencePlaybackSamples, playReferenceClips, voiceClips, recognitionTimeout, PauseRecognition, claimReply,
    subtitleWords, subtitleTimeline};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else window.VoiceTurn = api;
})();
