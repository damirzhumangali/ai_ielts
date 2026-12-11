"use strict";

// Each articulated part is vector geometry. Audio levels come from the existing player.
if (!customElements.get("tutor-face")) {
  customElements.define("tutor-face", class extends HTMLElement {
    setSpeechLevel(level) {
      this._audioTarget = Number.isFinite(level) ? Math.max(0, Math.min(1, level)) : 0;
      this.toggleAttribute("data-lipsync", Number.isFinite(level));
    }

    setListenLevel(level) {
      this.style.setProperty("--listen", Number.isFinite(level) ? Math.max(0, Math.min(1, level)).toFixed(3) : "0");
    }

    connectedCallback() {
      this.classList.remove("sam-static-cartoon", "sam-dark-art");
      this.setAttribute("aria-hidden", "true");
      if (!this.querySelector(".sam-rig")) this.innerHTML = `
        <svg class="sam-rig" viewBox="0 0 480 600" width="100%" height="100%" focusable="false">
          <defs>
            <radialGradient id="sam-metal" cx=".22" cy=".12" r=".95" gradientTransform="translate(0 -.1) scale(1 1.25)">
              <stop stop-color="#f1f4ff"/><stop offset=".22" stop-color="#a6b3df"/><stop offset=".48" stop-color="#63739f"/><stop offset=".7" stop-color="#253250"/><stop offset=".91" stop-color="#101b31"/><stop offset="1" stop-color="#466baf"/>
            </radialGradient>
            <linearGradient id="sam-bevel" x1="0" y1="0" x2="0" y2="1">
              <stop stop-color="#e3ecff"/><stop offset=".18" stop-color="#b4c3ec"/><stop offset=".6" stop-color="#6c7ca6"/><stop offset="1" stop-color="#384563"/>
            </linearGradient>
            <radialGradient id="sam-sleeve" cx=".35" cy=".1" r=".9">
              <stop stop-color="#45516a"/><stop offset=".3" stop-color="#232e45"/><stop offset=".7" stop-color="#090f1f"/><stop offset="1" stop-color="#030711"/>
            </radialGradient>
            <linearGradient id="sam-cuff" x1="0" y1="0" x2="1" y2=".7">
              <stop stop-color="#273958"/><stop offset=".17" stop-color="#d7def7"/><stop offset=".44" stop-color="#8f9fc6"/><stop offset=".75" stop-color="#424f71"/><stop offset="1" stop-color="#101a30"/>
            </linearGradient>
            <radialGradient id="sam-hood" cx=".5" cy="0" r="1">
              <stop stop-color="#384562"/><stop offset=".45" stop-color="#16233b"/><stop offset="1" stop-color="#030a16"/>
            </radialGradient>
            <filter id="sam-contact-shadow" x="-.25" y="-.25" width="1.5" height="1.6"><feDropShadow dx="3" dy="9" stdDeviation="5" flood-color="#00030a" flood-opacity=".8"/></filter>
            <linearGradient id="sam-side" x1="0" y1="0" x2="1" y2=".6">
              <stop stop-color="#7a8bbd"/><stop offset=".5" stop-color="#2c395e"/><stop offset="1" stop-color="#0b1326"/>
            </linearGradient>
            <linearGradient id="sam-jacket" x1="0" y1="0" x2="1" y2="1">
              <stop stop-color="#232e49"/><stop offset=".3" stop-color="#0d1528"/><stop offset=".7" stop-color="#060a14"/><stop offset="1" stop-color="#263858"/>
            </linearGradient>
            <linearGradient id="sam-glass" x1="0" y1="0" x2=".8" y2="1">
              <stop stop-color="#161c2d"/><stop offset=".4" stop-color="#05070f"/><stop offset="1" stop-color="#01030a"/>
            </linearGradient>
            <linearGradient id="sam-rim" x1="0" y1="0" x2="1" y2="1">
              <stop stop-color="#c5f4ff"/><stop offset=".25" stop-color="#3ecaff"/><stop offset=".6" stop-color="#006cff"/><stop offset="1" stop-color="#173fba"/>
            </linearGradient>
            <linearGradient id="sam-halo" x1="0" y1="0" x2="1" y2="1">
              <stop stop-color="#003382" stop-opacity="0"/><stop offset=".45" stop-color="#0049db"/><stop offset=".8" stop-color="#13c9ff"/><stop offset="1" stop-color="#00388c" stop-opacity=".1"/>
            </linearGradient>
            <clipPath id="sam-visor-mask"><path d="M104 151 128 121 320 110 350 136 346 238 316 264 129 266 102 240Z"/></clipPath>
          </defs>
          <ellipse class="rig-halo" cx="257" cy="269" rx="177" ry="184" fill="none" stroke="url(#sam-halo)" stroke-width="2.5"/>
          <g class="rig-breath">
            <!-- Hoodie silhouette, collar, seams and separate metal shoulder plates. -->
            <g stroke-linejoin="round">
              <path d="M174 309 116 331 86 389 105 477 99 553 145 575 209 555 287 574 353 553 351 468 393 385 358 328 297 307Z" fill="url(#sam-jacket)" stroke="#0a152b" stroke-width="5"/>
              <path d="M174 309Q144 305 116 326L140 393 196 376 217 334M246 332Q282 292 365 311Q372 335 320 404L257 370Z" fill="url(#sam-hood)" stroke="#32496b" stroke-width="2"/>
              <path d="M254 330Q299 302 363 312Q347 331 308 345L283 367Z" fill="#050b18"/>
              <path d="M256 330Q300 298 363 311" fill="none" stroke="#35b9ff" stroke-width="2"/>
              <path d="m122 333 50 29 33-23-13 62-40-12Z" fill="#080e1c"/>
              <path d="m351 329-44 59-47-21 22 44 53-26Z" fill="#070c17"/>
              <path d="m125 330 48 27m181-26-46 56-45-22" fill="none" stroke="url(#sam-rim)" stroke-width="3"/>
              <path d="m212 343 28 2 16 218-44-8Z" fill="#030812"/>
              <path d="m239 355 17 208 81-18m-123-188-11 192-80 13" fill="none" stroke="#0878ff" stroke-width="3"/>
              <path d="m128 460 41 7 29 64-75 15Zm143 19 62-35 10 77-40-13Z" fill="#10192a" stroke="#26324a" stroke-width="1.5"/>
              <path d="m139 482 42 35-55 12m169-25 39 24-61-6" fill="none" stroke="#090d18" stroke-width="7"/>
              <path d="M129 342 104 347 82 382 91 412 116 420 149 386Z" fill="url(#sam-side)" stroke="#3e557d" stroke-width="2"/>
              <path d="m111 350-20 32 12 22 22-9 14-25" fill="#111c30" stroke="#0a1020" stroke-width="3"/>
              <path d="m91 380 9-18 10-8" fill="none" stroke="#008eff" stroke-width="4"/>
              <path d="M331 340 359 338 389 365 396 397 371 419 334 400 318 367Z" fill="url(#sam-metal)" stroke="#1a2945" stroke-width="4"/>
              <path d="m340 349 19-1 22 24 4 20-17 15-25-14-13-24Z" fill="#10192b" stroke="#475b80" stroke-width="2"/>
              <path d="m359 344 27 24 7 27" fill="none" stroke="url(#sam-rim)" stroke-width="3"/>
              <circle cx="298" cy="397" r="17" fill="#061323" stroke="#078bff" stroke-width="4"/>
              <path d="m294 390 11 0-4 10-10 2Z" fill="#14c9ff"/>
            </g>
            <!-- Rear forearm crosses up toward the opposite elbow. -->
            <g class="rig-arm rig-arm-back" stroke-linejoin="round" filter="url(#sam-contact-shadow)">
              <path d="M112 388Q138 388 148 402L172 446 267 424 285 455 158 514Q119 524 99 491L77 456Z" fill="url(#sam-sleeve)" stroke="#26334b" stroke-width="2"/>
              <path d="M91 430Q100 408 111 408L149 420Q167 437 168 455L136 480Q119 483 109 474Z" fill="url(#sam-cuff)" stroke="#8399c3" stroke-width="1"/>
              <path d="m92 432 16 3 26 40-24-2-20-28Z" fill="#5a6d96"/>
              <path d="m117 417 26 8 17 29-24 11Z" fill="#9aa8c8" opacity=".55"/>
              <path d="m84 439 9-22 18-13" fill="none" stroke="url(#sam-rim)" stroke-width="3"/>
              <path d="m160 459 89-33 22 15-94 49Z" fill="#0b1222" stroke="#202c43" stroke-width="2"/>
              <path d="m241 429 26-8 14 7 5 25-20 7-15-9Z" fill="#1d2841" stroke="#354766" stroke-width="2"/>
              <path d="m260 428 4 21m7-22 3 18" stroke="#070d18" stroke-width="3"/>
            </g>
            <!-- Front forearm rests across the chest; shoulder remains at its pivot. -->
            <g class="rig-arm rig-arm-front" stroke-linejoin="round" filter="url(#sam-contact-shadow)">
              <path d="M370 389Q394 391 394 414L382 478Q375 501 353 506L224 482 163 450 175 416 245 441 323 444 336 400Z" fill="url(#sam-sleeve)" stroke="#263651" stroke-width="2"/>
              <path d="m343 411 22-12 19 20-12 49-22 14-34-8Z" fill="#101c31" stroke="#304569" stroke-width="2"/>
              <path d="m379 419-12 41-19 16" fill="none" stroke="#007aff" stroke-width="5"/>
              <path d="m229 435 28 8-14 44-33-10-20-24Z" fill="url(#sam-cuff)" stroke="#697fa9" stroke-width="1"/>
              <path d="m227 438-20 19 11 15 21 7 9-31Z" fill="#91a1c2" opacity=".5"/>
              <path d="m250 447 69 4-7 35-66-6Z" fill="#0a1120"/>
              <path d="M254 447Q298 447 325 456L313 473 253 469Z" fill="#40516c" opacity=".3"/>
              <path d="M256 449Q287 449 315 456" fill="none" stroke="#788aa6" stroke-width="1" opacity=".35"/>
              <path d="m264 450 39 6m-43 9 38 5" stroke="#172239" stroke-width="2"/>
              <path d="m217 435-35-22-23 4-15 18 5 17 45 13 10-13Z" fill="#111c30" stroke="#324563" stroke-width="2"/>
              <path d="m158 422 35 18m-42-9 36 19m-36-10 27 17" fill="none" stroke="#070c17" stroke-width="4"/>
              <path d="m211 478 37 13 107 16" fill="none" stroke="#075bcd" stroke-width="2"/>
            </g>
            <g class="rig-neck"><path d="m213 285 51-5-8 49-32 20-12-24Z" fill="#050a15" stroke="#2a3e64" stroke-width="3"/><path d="m245 289-7 39" stroke="#1074d6" stroke-width="2"/></g>
            <!-- Articulated head nested inside a fixed three-quarter pose. -->
            <g class="rig-head"><g transform="rotate(-10 239 206)" filter="url(#sam-contact-shadow)">
              <path d="m264 101 16-64 18-9 9 9-15 64Z" fill="#080f20" stroke="#314c78" stroke-width="2"/>
              <path d="m292 42 6 8-11 49-12-2Z" fill="#2e5cab" stroke="#158dff" stroke-width="1"/>
              <path class="rig-emissive" d="m296 30 29-27 29 3-29 31-29 0Z" fill="#00baff"/>
              <path d="m298 30 27-23 23 0-26 25Z" fill="#45dbff"/>
              <path d="m297 31 0 10 27 1 30-36-29 31Z" fill="#065bff"/>
              <!-- The right side establishes helmet depth. -->
              <path d="M317 85Q349 89 366 112L385 147 386 222Q382 258 359 277L329 291 297 284 316 245 320 133Z" fill="url(#sam-side)" stroke="#071125" stroke-width="3"/>
              <path d="M350 101Q367 109 378 138L381 220Q377 250 361 263L345 267 354 237 356 131Z" fill="url(#sam-metal)"/>
              <path d="m349 108 20 28 3 78-12 40-26 21" fill="none" stroke="#148bff" stroke-width="3"/>
              <path d="m342 115 12 22 1 91-13 30-17 11 10-39-1-98Z" fill="#59688f"/>
              <path d="M115 105Q129 93 145 87L300 80Q321 79 337 97L350 114Q358 125 357 141L354 231Q353 252 331 272L302 286 137 289Q110 288 96 270L83 251Q76 241 76 225L76 157Q76 138 91 122Z" fill="url(#sam-metal)" stroke="#081021" stroke-width="3"/>
              <path d="m82 158 13-32 24-18 31-14 153-7" fill="none" stroke="#b2dfff" stroke-width="3"/>
              <path d="m82 229 18 36 29 17 171 0 30-15" fill="none" stroke="url(#sam-rim)" stroke-width="4"/>
              <path d="M112 110Q127 95 142 92L294 85Q315 84 326 97L306 112 130 124Z" fill="url(#sam-bevel)"/>
              <path d="M115 108Q133 95 146 94L294 87Q311 86 319 92" fill="none" stroke="#f2f6ff" stroke-width="1.4" opacity=".85"/>
              <path d="m307 113 22-15 21 29-2 111-18 25-14-10 21-21 3-98Z" fill="url(#sam-bevel)"/>
              <path d="m330 105 15 23-2 107-14 19" fill="none" stroke="#b0bcda" stroke-width="1.5" opacity=".6"/>
              <path d="m110 258 19 24 168-1 30-16-18-10Z" fill="#435372"/>
              <path d="M100 146 124 117 319 105 355 134 350 241 318 270 128 272 96 243Z" fill="#01040c" stroke="#1a263e" stroke-width="5"/>
              <path d="M104 151 128 121 320 110 350 136 346 238 316 264 129 266 102 240Z" fill="url(#sam-glass)" stroke="#45506c" stroke-width="1.4"/>
              <path d="M104 236 130 260 313 258 341 233" fill="none" stroke="#000107" stroke-width="8" opacity=".7"/>
              <path d="m109 151 21-25 185-11" fill="none" stroke="#7886a5" stroke-width="1" opacity=".45"/>
              <path d="m128 126 182-10-26 28-173 51 0-39Z" fill="#263047" opacity=".13"/>
              <path d="m319 114 26 24-29 17-21-13Z" fill="#30374b" opacity=".25"/>
              <g clip-path="url(#sam-visor-mask)">
                <g class="rig-gaze">
                  <g class="rig-eye rig-eye-left"><path d="m121 206 77 25-50 1q-20-4-27-26Z" fill="var(--eye-color)"/><path d="m124 208 70 22-45-3Z" fill="#8cf2ff" opacity=".35"/></g>
                  <g class="rig-eye rig-eye-right"><path d="m240 224 89-35-31 31q-15 11-58 4Z" fill="var(--eye-color)"/><path d="m251 221 72-29-26 23Z" fill="#88f4ff" opacity=".3"/></g>
                </g>
              </g>
              <path d="m76 163-15 8-9 19 1 42 12 19 15-1Z" fill="#091224" stroke="#25518a" stroke-width="2"/>
              <path class="rig-emissive" d="m62 175-6 16 2 40 6 10" fill="none" stroke="#0cbdff" stroke-width="5"/>
              <g stroke-linejoin="round">
                <path d="m358 146 20 3 21 22 2 59-18 29-22 0-16-20-1-65Z" fill="#040b17" stroke="#293e60" stroke-width="4"/>
                <path d="m377 157 17 18 1 51-15 22-14-2-13-16 0-50 10-21Z" fill="url(#sam-side)" stroke="#087df2" stroke-width="2"/>
                <path class="rig-emissive" d="m367 165-6 16 1 47 9 12" fill="none" stroke="#03b9ff" stroke-width="7"/>
                <path d="m378 166 11 14 0 42-11 17-8-9-1-48Z" fill="#081224" stroke="#213657" stroke-width="2"/>
              </g>
              <circle cx="335" cy="121" r="2" fill="#0c1426"/>
            </g></g>
          </g>
        </svg>`;

      this._motion = window.matchMedia("(prefers-reduced-motion: reduce)");
      if (!this._pointerHandler) {
        this._pointerHandler = event => {
          if (this._motion.matches || event.pointerType !== "mouse") return;
          const rect = this.getBoundingClientRect();
          const x = Math.max(-1, Math.min(1, (event.clientX - rect.left - rect.width / 2) / 350));
          const y = Math.max(-1, Math.min(1, (event.clientY - rect.top - rect.height / 2) / 350));
          this._lookTarget = [x * 4, y * 2.5];
        };
        window.addEventListener("pointermove", this._pointerHandler, { passive: true });
      }
      if (!this._frame) this._startMotion();
    }

    _startMotion() {
      const head = this.querySelector(".rig-head");
      const front = this.querySelector(".rig-arm-front");
      const back = this.querySelector(".rig-arm-back");
      const gaze = this.querySelector(".rig-gaze");
      let previous = 0, time = 0, speaking = 0, audio = 0, lean = 0, lookX = 0, lookY = 0;
      const animate = timestamp => {
        if (!this.isConnected) { this._frame = null; return; }
        const dt = previous ? Math.min((timestamp - previous) / 1000, .05) : 0;
        previous = timestamp;
        time += dt;
        const ease = 1 - Math.exp(-dt / .65);
        const phase = this.dataset.phase;
        speaking += ((phase === "speaking" ? 1 : 0) - speaking) * ease;
        audio += ((this._audioTarget || 0) - audio) * (1 - Math.exp(-dt / .18));
        const tilt = phase === "thinking" ? 2.5 : ["listening", "hearing"].includes(phase) ? -2.5 : 0;
        lean += (tilt - lean) * ease;
        const target = this._lookTarget || [0, 0];
        lookX += (target[0] - lookX) * ease;
        lookY += (target[1] - lookY) * ease;
        if (this._motion.matches) {
          head.style.transform = front.style.transform = back.style.transform = gaze.style.transform = "none";
        } else {
          // Continuous cycles with damped strength blend into and out of each spoken turn.
          head.style.transform = `rotate(${lean + speaking * Math.sin(time * .95) * 2.2}deg) translateY(${-speaking * (1 + Math.sin(time * 1.15)) * .7}px)`;
          front.style.transform = `rotate(${speaking * (1 + Math.sin(time * .8)) * 2.8}deg)`;
          back.style.transform = `rotate(${-speaking * (1 + Math.sin(time * .65 + 1)) * 1.5}deg)`;
          gaze.style.transform = `translate(${lookX + speaking * Math.sin(time * .72) * 2.4}px, ${lookY + speaking * Math.sin(time * .53) * 1.2}px)`;
        }
        this.style.setProperty("--speech", audio.toFixed(2));
        this._frame = requestAnimationFrame(animate);
      };
      this._frame = requestAnimationFrame(animate);
    }

    disconnectedCallback() {
      cancelAnimationFrame(this._frame);
      this._frame = null;
      window.removeEventListener("pointermove", this._pointerHandler);
      this._pointerHandler = null;
    }
  });
}
