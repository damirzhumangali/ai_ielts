"use strict";

// The voice controller sets phase, tone, scene, speech level, and mic listen level.
if (!customElements.get("tutor-face")) {
  customElements.define("tutor-face", class extends HTMLElement {
    setSpeechLevel(level) {
      const mouth = this._mouth || (this._mouth = this.querySelector(".sam-mouth"));
      if (!Number.isFinite(level)) {
        if (this.speechLevel !== undefined) {
          this.speechLevel = undefined;
          this.removeAttribute("data-lipsync");
          mouth?.style.removeProperty("--sam-mouth-open");
          for (let i = 1; i <= 5; i++) mouth?.style.removeProperty(`--b${i}`);
        }
        return;
      }
      const clamped = Math.max(0, Math.min(1, level));
      const step = Math.round(clamped * 16);
      const tick = (this._lipPhase = ((this._lipPhase || 0) + 1) % 360);
      this.speechLevel = step;
      this.toggleAttribute("data-lipsync", true);
      mouth?.style.setProperty("--sam-mouth-open", (.36 + clamped * .96).toFixed(3));
      const weights = [0.55, 0.88, 1.0, 0.88, 0.55];
      for (let i = 0; i < 5; i++) {
        const ripple = 0.78 + 0.22 * Math.sin(tick * 0.42 + i * 1.15);
        const h = Math.max(0.28, Math.min(1.26, 0.28 + clamped * weights[i] * ripple * 1.05));
        mouth?.style.setProperty(`--b${i + 1}`, h.toFixed(3));
      }
    }

    setListenLevel(level) {
      if (!Number.isFinite(level)) {
        if (this.listenLevel !== undefined) {
          this.listenLevel = undefined;
          this.style.removeProperty("--listen-level");
        }
        return;
      }
      const clamped = Math.max(0, Math.min(1, level));
      if (Math.abs(clamped - (this.listenLevel ?? -1)) < 0.04) return;
      this.listenLevel = clamped;
      this.style.setProperty("--listen-level", clamped.toFixed(3));
    }

    _applyGaze(x, y, tilt = 0) {
      if (this._reducedMotion) return;
      this.style.setProperty("--ptr-x", `${x.toFixed(2)}px`);
      this.style.setProperty("--ptr-y", `${y.toFixed(2)}px`);
      this.style.setProperty("--ptr-lean", `${tilt.toFixed(2)}deg`);
    }

    _scheduleLifeBeat() {
      clearTimeout(this._lifeTimer);
      clearTimeout(this._actionResetTimer);
      if (!this.isConnected || this._reducedMotion) return;
      const delay = 2500 + Math.random() * 3200;
      this._lifeTimer = setTimeout(() => {
        if (!this.isConnected) return;
        const phase = this.dataset.phase || "idle";
        const tone = this.dataset.tone || "neutral";
        if (phase === "idle") {
          const sx = (Math.random() - 0.5) * 7.0;
          const sy = (Math.random() - 0.5) * 2.5;
          this._applyGaze(sx, sy, sx * 0.42);
          if (tone !== "angry" && Math.random() < 0.42) {
            const actions = ["wink", "curious", "smirk"];
            const action = actions[Math.floor(Math.random() * actions.length)];
            this.dataset.idleAction = action;
            this._actionResetTimer = setTimeout(() => {
              if (this.isConnected) delete this.dataset.idleAction;
            }, 1500);
          }
        } else {
          if (this.dataset.idleAction) delete this.dataset.idleAction;
          this._applyGaze(0, 0, 0);
        }
        this._scheduleLifeBeat();
      }, delay);
    }

    connectedCallback() {
      this._reducedMotion = typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;

      if (!this.querySelector(".sam-actor")) {
        this.setAttribute("aria-hidden", "true");
        this.innerHTML = `
          <span class="sam-glow"></span>
          <span class="sam-shadow"></span>
          <svg class="sam-actor" viewBox="0 0 280 212" width="100%" height="100%" focusable="false">
            <defs>
              <linearGradient id="sam-shell-grad" x1=".12" y1="0" x2=".88" y2="1">
                <stop offset="0%" stop-color="#5d7ca1"/>
                <stop offset="52%" stop-color="#3a5475"/>
                <stop offset="100%" stop-color="#243750"/>
              </linearGradient>
              <linearGradient id="sam-back-finger" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#354b69"/>
                <stop offset="100%" stop-color="#172436"/>
              </linearGradient>
              <linearGradient id="sam-visor-grad" x1=".15" y1="0" x2=".85" y2="1">
                <stop offset="0%" stop-color="#142942"/>
                <stop offset="65%" stop-color="#091322"/>
                <stop offset="100%" stop-color="#050b14"/>
              </linearGradient>
              <linearGradient id="sam-cyan-eye" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#b8f8ff"/>
                <stop offset="45%" stop-color="#3cd8ff"/>
                <stop offset="100%" stop-color="#0e95eb"/>
              </linearGradient>
              <linearGradient id="sam-angry-eye" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#ffef9e"/>
                <stop offset="48%" stop-color="#ff6b26"/>
                <stop offset="100%" stop-color="#dc221a"/>
              </linearGradient>
              <radialGradient id="sam-rage-visor-grad" cx=".5" cy=".54" r=".68">
                <stop offset="0%" stop-color="#330b10"/>
                <stop offset="70%" stop-color="#1a0508"/>
                <stop offset="100%" stop-color="#450d0e"/>
              </radialGradient>
              <linearGradient id="sam-cap-grad" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stop-color="#476080"/>
                <stop offset="100%" stop-color="#223248"/>
              </linearGradient>
              <filter id="sam-neon" x="-35%" y="-35%" width="170%" height="170%">
                <feGaussianBlur stdDeviation="2.2" result="blur"/>
                <feMerge>
                  <feMergeNode in="blur"/>
                  <feMergeNode in="SourceGraphic"/>
                </feMerge>
              </filter>
              <filter id="sam-soft-shadow" x="-20%" y="-20%" width="140%" height="140%">
                <feDropShadow dx="0" dy="5" stdDeviation="3.5" flood-color="#091524" flood-opacity=".28"/>
              </filter>
              <clipPath id="sam-visor-clip">
                <rect x="76" y="84" width="128" height="84" rx="28" ry="28"/>
              </clipPath>
            </defs>

            <!-- Crisp comic cel-shaded flames when angry -->
            <g class="sam-fire">
              <path class="sam-flame-outer f1" d="M97 79 C85 57 91 37 107 28 C104 43 114 53 117 73 Z" fill="#ff5b2b" stroke="#182232" stroke-width="2.4" stroke-linejoin="round"/>
              <path class="sam-flame-outer f2" d="M120 74 C112 45 125 18 141 11 C138 30 151 41 147 73 Z" fill="#ff4726" stroke="#182232" stroke-width="2.4" stroke-linejoin="round"/>
              <path class="sam-flame-outer f3" d="M144 73 C143 46 157 24 172 17 C169 35 178 49 168 75 Z" fill="#ff6e26" stroke="#182232" stroke-width="2.4" stroke-linejoin="round"/>
              <path class="sam-flame-outer f4" d="M164 79 C171 58 184 43 192 34 C193 50 187 64 179 80 Z" fill="#ff542b" stroke="#182232" stroke-width="2.4" stroke-linejoin="round"/>
              <path class="sam-flame-inner" d="M126 74 C124 56 133 38 141 31 C143 45 151 55 146 74 Z" fill="#ffd447"/>
              <path class="sam-flame-inner" d="M151 74 C152 57 162 44 168 39 C169 51 164 62 158 74 Z" fill="#ffe169"/>
              <circle class="sam-spark s1" cx="76" cy="58" r="3.4" fill="#ff7b2e" stroke="#182232" stroke-width="1.5"/>
              <circle class="sam-spark s2" cx="204" cy="52" r="3" fill="#ffd447" stroke="#182232" stroke-width="1.5"/>
            </g>

            <!-- Chunky comic robot antenna -->
            <g class="sam-antenna">
              <rect x="136.5" y="45" width="7" height="26" rx="3.5" fill="#5d7ca1" stroke="#152030" stroke-width="2.6"/>
              <circle class="sam-antenna-orb" cx="140" cy="40" r="8.5" fill="#46dcff" stroke="#152030" stroke-width="2.6"/>
              <circle cx="137" cy="37" r="2.2" fill="#ffffff"/>
            </g>

            <!-- Listening soundwave pulses -->
            <g class="sam-waves" filter="url(#sam-neon)">
              <path class="sam-wave w-left" d="M31 126 L37 126 L42 111 L47 141 L52 119 L57 126" fill="none" stroke="#3ed8ff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
              <path class="sam-wave w-right" d="M223 126 L228 126 L233 112 L238 140 L243 120 L249 126" fill="none" stroke="#3ed8ff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
            </g>

            <!-- Bouncing musical notes (music / audio scene) -->
            <g class="sam-notes">
              <g class="sam-note n1">
                <path d="M40 84 L40 62 L56 58 L56 79" fill="none" stroke="#152030" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M40 84 L40 62 L56 58 L56 79" fill="none" stroke="#4fe3ff" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="36" cy="84" r="5" fill="#4fe3ff" stroke="#152030" stroke-width="2.2"/>
                <circle cx="52" cy="80" r="5" fill="#4fe3ff" stroke="#152030" stroke-width="2.2"/>
              </g>
              <g class="sam-note n2">
                <path d="M230 76 L230 57 L241 62" fill="none" stroke="#152030" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M230 76 L230 57 L241 62" fill="none" stroke="#ffd84d" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="226" cy="77" r="4.8" fill="#ffd84d" stroke="#152030" stroke-width="2.2"/>
              </g>
            </g>

            <!-- Chunky comic headphones -->
            <g class="sam-headphones">
              <path d="M56 122 C54 57 226 57 224 122" fill="none" stroke="#152030" stroke-width="14" stroke-linecap="round"/>
              <path d="M56 122 C54 57 226 57 224 122" fill="none" stroke="#364f70" stroke-width="8.5" stroke-linecap="round"/>
              <path d="M74 84 C110 61 170 61 206 84" fill="none" stroke="#4ee2ff" stroke-width="3.2" stroke-linecap="round"/>
              <rect x="44" y="98" width="20" height="50" rx="9" fill="#2c415c" stroke="#152030" stroke-width="2.8"/>
              <rect x="48" y="106" width="6" height="34" rx="3" fill="#4ee2ff"/>
              <rect x="216" y="98" width="20" height="50" rx="9" fill="#2c415c" stroke="#152030" stroke-width="2.8"/>
              <rect x="226" y="106" width="6" height="34" rx="3" fill="#4ee2ff"/>
            </g>

            <!-- Comic speech bubble (...) -->
            <g class="sam-bubble">
              <rect x="101" y="12" width="78" height="39" rx="16" fill="#256aa1" stroke="#152030" stroke-width="2.8"/>
              <path d="M128 50 L121 62 L140 50 Z" fill="#256aa1" stroke="#152030" stroke-width="2.6" stroke-linejoin="round"/>
              <rect x="104" y="15" width="72" height="33" rx="13" fill="none" stroke="#6ceaff" stroke-width="1.4" opacity=".6"/>
              <circle class="sam-dot d1" cx="122" cy="31.5" r="4.3" fill="#b8f8ff"/>
              <circle class="sam-dot d2" cx="140" cy="31.5" r="4.3" fill="#b8f8ff"/>
              <circle class="sam-dot d3" cx="158" cy="31.5" r="4.3" fill="#b8f8ff"/>
            </g>

            <!-- Cartoon comic lightbulb -->
            <g class="sam-bulb">
              <g class="sam-bulb-rays" stroke="#ffbe2e" stroke-width="3" stroke-linecap="round">
                <line x1="140" y1="3" x2="140" y2="11"/>
                <line x1="112" y1="11" x2="119" y2="18"/>
                <line x1="168" y1="11" x2="161" y2="18"/>
                <line x1="104" y1="32" x2="113" y2="32"/>
                <line x1="176" y1="32" x2="167" y2="32"/>
              </g>
              <path d="M140 13 C126 13 118 22 118 32 C118 40 124 45 128 51 L152 51 C156 45 162 40 162 32 C162 22 154 13 140 13 Z" fill="#ffd94a" stroke="#152030" stroke-width="2.8" stroke-linejoin="round"/>
              <path d="M135 44 L135 35 Q140 28 145 35 L145 44" fill="none" stroke="#ffffff" stroke-width="2.4" stroke-linecap="round"/>
              <rect x="130" y="51" width="20" height="8" rx="3.5" fill="#466080" stroke="#152030" stroke-width="2.2"/>
            </g>

            <!-- Metallic robot hand peeking in angry banter -->
            <g class="sam-bird">
              <g class="sam-bird-burst" stroke="#ff7d36" stroke-width="2.4" stroke-linecap="round">
                <line x1="248" y1="84" x2="248" y2="90"/>
                <line x1="234" y1="89" x2="238.5" y2="93.5"/>
                <line x1="262" y1="89" x2="257.5" y2="93.5"/>
              </g>
              <g>
                <path d="M225.5 144 C224 139.5 226.5 135 230.5 135 L234 137 L234 150 C229.5 149.5 226.5 147.5 225.5 144 Z" fill="url(#sam-back-finger)" stroke="#152030" stroke-width="2" stroke-linejoin="round"/>
                <path d="M229 133 C229 126.5 232 123 236 123 C238.5 123 240.5 125 241 128 L240 137 L229.5 136 Z" fill="url(#sam-back-finger)" stroke="#152030" stroke-width="2" stroke-linejoin="round"/>
                <path d="M255 128 C255.5 124.5 258 123 261 123.5 C264.5 124 266.5 127.5 265.5 134 L255 136 Z" fill="url(#sam-back-finger)" stroke="#152030" stroke-width="2" stroke-linejoin="round"/>
                <path d="M263.5 134.5 C264.5 131 267 129.5 269.5 131 C271.5 132.5 271.5 137.5 269 142 C267 145 264.5 146 262.5 144.5 Z" fill="url(#sam-back-finger)" stroke="#152030" stroke-width="2" stroke-linejoin="round"/>
                <path d="M234.5 166 L261.5 166 L259.5 180 C259 183 255.5 185 248 185 C240.5 185 237 183 236.5 180 Z" fill="url(#sam-shell-grad)" stroke="#152030" stroke-width="2.2" stroke-linejoin="round"/>
                <path d="M234.5 167 C231 160 228.5 146 230 134 C231 127.5 235.5 125 241.5 125 L241.5 101.5 C241.5 94 254.5 94 254.5 101.5 L254.5 125 C260.5 125 265 127.5 266 134 C267.5 146 265 160 261.5 167 Z" fill="url(#sam-shell-grad)" stroke="#152030" stroke-width="2.2" stroke-linejoin="round"/>
              </g>
              <path d="M238 172 L258 172" fill="none" stroke="#ff8248" stroke-width="1.6" stroke-linecap="round"/>
            </g>

            <!-- Bold Western Cel-Shaded Cartoon Robot Head (NO anime cheeks/arcs) -->
            <g class="sam-head" filter="url(#sam-soft-shadow)">
              <!-- Chunky bolted side earpods -->
              <rect class="sam-ear left" x="49" y="102" width="16" height="44" rx="8" fill="#3a5475" stroke="#152030" stroke-width="2.8"/>
              <rect class="sam-ear-led left" x="53.5" y="112" width="5" height="24" rx="2.5" fill="#4ae2ff"/>
              <rect class="sam-ear right" x="215" y="102" width="16" height="44" rx="8" fill="#3a5475" stroke="#152030" stroke-width="2.8"/>
              <rect class="sam-ear-led right" x="221.5" y="112" width="5" height="24" rx="2.5" fill="#4ae2ff"/>

              <!-- Crisp geometric TV-style rounded cartoon head with bold comic ink outline -->
              <rect class="sam-shell" x="62" y="70" width="156" height="112" rx="40" ry="40" fill="url(#sam-shell-grad)" stroke="#152030" stroke-width="3.4"/>
              <!-- Crisp 2-tone cel highlights (no blurry gradients) -->
              <path d="M98 76 C126 73 154 73 182 76" fill="none" stroke="#8cb2db" stroke-width="4" stroke-linecap="round"/>
              <path d="M77 83 C84 78 90 77 95 76.5" fill="none" stroke="#ffffff" stroke-opacity=".55" stroke-width="3.2" stroke-linecap="round"/>

              <!-- Chunky cartoon visor bezel -->
              <rect class="sam-screen" x="76" y="84" width="128" height="84" rx="28" ry="28" fill="url(#sam-visor-grad)" stroke="#152030" stroke-width="2.8"/>
              <rect class="sam-screen-rage" x="76" y="84" width="128" height="84" rx="28" ry="28" fill="url(#sam-rage-visor-grad)" opacity="0"/>

              <!-- Cool charismatic cartoon face clipped inside visor -->
              <g class="sam-features" clip-path="url(#sam-visor-clip)">
                <!-- Crisp glowing eyes (solid cool character eyes — no anime circles/blush!) -->
                <g class="sam-eyes">
                  <rect class="sam-eye left" x="98" y="102" width="26" height="32" rx="11" fill="url(#sam-cyan-eye)" filter="url(#sam-neon)"/>
                  <circle class="sam-eye-glint g-left" cx="106" cy="110" r="3.6" fill="#ffffff" fill-opacity=".95"/>
                  <path class="sam-wink left" d="M97 120 L125 117" fill="none" stroke="#78f0ff" stroke-width="5.6" stroke-linecap="round" filter="url(#sam-neon)"/>

                  <rect class="sam-eye right" x="156" y="102" width="26" height="32" rx="11" fill="url(#sam-cyan-eye)" filter="url(#sam-neon)"/>
                  <circle class="sam-eye-glint g-right" cx="164" cy="110" r="3.6" fill="#ffffff" fill-opacity=".95"/>
                </g>

                <!-- Expressive tilted cartoon brow shutters -->
                <rect class="sam-brow left" x="92" y="94" width="38" height="12" rx="4" fill="#091220"/>
                <rect class="sam-brow right" x="150" y="94" width="38" height="12" rx="4" fill="#091220"/>

                <!-- Charismatic Western cartoon mouths -->
                <g class="sam-mouth">
                  <path class="sam-mouth-smile" d="M123 145 Q140 155 157 143" fill="none" stroke="#4fe3ff" stroke-width="4.2" stroke-linecap="round" filter="url(#sam-neon)"/>
                  <path class="sam-mouth-smirk" d="M126 147 Q144 153 159 140" fill="none" stroke="#5cf0ff" stroke-width="4.2" stroke-linecap="round" filter="url(#sam-neon)"/>
                  <line class="sam-mouth-think" x1="128" y1="146" x2="152" y2="143" stroke="#62e6ff" stroke-width="3.8" stroke-linecap="round"/>
                  <g class="sam-mouth-talk" filter="url(#sam-neon)">
                    <rect class="sam-bar b1" x="119.5" y="140" width="6" height="14" rx="3" fill="#48e0ff"/>
                    <rect class="sam-bar b2" x="128.2" y="138" width="6" height="18" rx="3" fill="#70eeff"/>
                    <rect class="sam-bar b3" x="137" y="136" width="6" height="22" rx="3" fill="#b5f9ff"/>
                    <rect class="sam-bar b4" x="145.8" y="138" width="6" height="18" rx="3" fill="#70eeff"/>
                    <rect class="sam-bar b5" x="154.5" y="140" width="6" height="14" rx="3" fill="#48e0ff"/>
                  </g>
                  <!-- Fierce gritted comic robot teeth grille when angry -->
                  <g class="sam-mouth-angry" filter="url(#sam-neon)">
                    <rect x="118" y="140" width="44" height="13" rx="6" fill="#2b0706" stroke="#ff5e33" stroke-width="2.6"/>
                    <line x1="129" y1="141" x2="129" y2="152" stroke="#ff7a48" stroke-width="2.2"/>
                    <line x1="140" y1="141" x2="140" y2="152" stroke="#ff7a48" stroke-width="2.2"/>
                    <line x1="151" y1="141" x2="151" y2="152" stroke="#ff7a48" stroke-width="2.2"/>
                  </g>
                </g>

                <!-- Diagonal glass shine -->
                <path class="sam-visor-glare" d="M84 90 L118 90 L92 126 L82 126 Z" fill="#ffffff" fill-opacity=".08"/>
              </g>
            </g>

            <!-- Graduation cap positioned cleanly on crown; tassel hangs to side outside visor -->
            <g class="sam-cap">
              <path d="M104 59 L104 72 C122 79 158 79 176 72 L176 59 Z" fill="#2c415e" stroke="#152030" stroke-width="2.6"/>
              <polygon points="140,24 206,48 140,69 74,48" fill="url(#sam-cap-grad)" stroke="#152030" stroke-width="2.8" stroke-linejoin="round"/>
              <polygon points="140,27 196,47 140,64 84,47" fill="none" stroke="#5ae2ff" stroke-width="1.4" opacity=".7"/>
              <g class="sam-tassel">
                <line x1="76" y1="50" x2="72" y2="78" stroke="#ffd23f" stroke-width="3" stroke-linecap="round"/>
                <path d="M67 77 L77 77 L80 91 L64 91 Z" fill="#ffd23f" stroke="#152030" stroke-width="2" stroke-linejoin="round"/>
              </g>
            </g>

            <!-- Coding mini-laptop + bright comic plant -->
            <g class="sam-laptop">
              <g class="sam-plant">
                <path d="M236 180 L252 180 L249 194 L239 194 Z" fill="#3a5475" stroke="#152030" stroke-width="2"/>
                <path d="M244 180 C244 170 236 164 232 160 C239 160 244 166 244 173 C246 163 253 159 258 160 C253 167 247 172 245 180" fill="#2fd18e" stroke="#152030" stroke-width="2" stroke-linejoin="round"/>
              </g>
              <polygon points="154,190 218,190 228,195 144,195" fill="#466080" stroke="#152030" stroke-width="2.2" stroke-linejoin="round"/>
              <polygon points="158,150 226,145 218,190 154,190" fill="#2c415e" stroke="#152030" stroke-width="2.6" stroke-linejoin="round"/>
              <circle cx="190" cy="168" r="6" fill="#4ee2ff"/>
            </g>

            <!-- Action lightning & comic stars (celebrate / cool praise — zero kawaii!) -->
            <g class="sam-stars">
              <polygon class="sam-star st1" points="48,58 38,76 47,76 42,92 58,71 49,71" fill="#ffd43b" stroke="#152030" stroke-width="2.2" stroke-linejoin="round"/>
              <path class="sam-star st2" d="M229 58 L232.5 67 L241.5 70.5 L232.5 74 L229 83 L225.5 74 L216.5 70.5 L225.5 67 Z" fill="#4ee2ff" stroke="#152030" stroke-width="2.2" stroke-linejoin="round"/>
            </g>

            <!-- Cozy cartoon coffee mug -->
            <g class="sam-coffee">
              <path class="sam-steam s1" d="M234 136 Q230 127 235 120" fill="none" stroke="#5ae2ff" stroke-width="2.6" stroke-linecap="round"/>
              <path class="sam-steam s2" d="M245 134 Q241 125 246 118" fill="none" stroke="#5ae2ff" stroke-width="2.6" stroke-linecap="round"/>
              <rect x="223" y="142" width="30" height="28" rx="6" fill="#3a5475" stroke="#152030" stroke-width="2.6"/>
              <path d="M253 148 C262 148 262 162 253 162" fill="none" stroke="#152030" stroke-width="5.2" stroke-linecap="round"/>
              <path d="M253 148 C262 148 262 162 253 162" fill="none" stroke="#5ae2ff" stroke-width="2.4" stroke-linecap="round"/>
              <rect x="228" y="148" width="20" height="5" rx="2" fill="#ffd43b"/>
            </g>
          </svg>`;
      }

      if (!this._reducedMotion && !this._boundTracking && typeof window !== "undefined") {
        this._boundTracking = true;
        this._scheduleLifeBeat();
      }
    }

    disconnectedCallback() {
      clearTimeout(this._lifeTimer);
      clearTimeout(this._actionResetTimer);
      this._boundTracking = false;
    }
  });
}
