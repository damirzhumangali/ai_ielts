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
          <svg class="sam-actor" viewBox="0 0 280 228" width="100%" height="100%" focusable="false">
            <defs>
              <!-- Cel-shaded Cartoon Robot Shell -->
              <linearGradient id="sam-shell-grad" x1=".25" y1=".1" x2=".8" y2=".95">
                <stop offset="0%" stop-color="#ffffff"/>
                <stop offset="58%" stop-color="#eff6ff"/>
                <stop offset="88%" stop-color="#cbd5e1"/>
                <stop offset="100%" stop-color="#94a3b8"/>
              </linearGradient>
              <!-- Angry Cartoon Fiery Crimson Shell -->
              <linearGradient id="sam-shell-rage-grad" x1=".25" y1=".1" x2=".8" y2=".95">
                <stop offset="0%" stop-color="#ffe4e6"/>
                <stop offset="45%" stop-color="#ff5a4f"/>
                <stop offset="82%" stop-color="#dc2626"/>
                <stop offset="100%" stop-color="#7f1d1d"/>
              </linearGradient>
              <!-- Bright Cartoon Mecha Suit & Rage Suit -->
              <linearGradient id="sam-suit-grad" x1=".2" y1="0" x2=".8" y2="1">
                <stop offset="0%" stop-color="#60a5fa"/>
                <stop offset="48%" stop-color="#2563eb"/>
                <stop offset="100%" stop-color="#1e40af"/>
              </linearGradient>
              <linearGradient id="sam-suit-rage-grad" x1=".2" y1="0" x2=".8" y2="1">
                <stop offset="0%" stop-color="#ff6b4a"/>
                <stop offset="50%" stop-color="#dc2626"/>
                <stop offset="100%" stop-color="#7f1d1d"/>
              </linearGradient>
              <linearGradient id="sam-ceramic-collar" x1=".15" y1="0" x2=".85" y2="1">
                <stop offset="0%" stop-color="#ffffff"/>
                <stop offset="65%" stop-color="#e2e8f0"/>
                <stop offset="100%" stop-color="#94a3b8"/>
              </linearGradient>
              <linearGradient id="sam-ear-blue" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#38bdf8"/>
                <stop offset="100%" stop-color="#0284c7"/>
              </linearGradient>
              <linearGradient id="sam-back-finger" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#e2e8f0"/>
                <stop offset="100%" stop-color="#64748b"/>
              </linearGradient>
              <!-- Deep Cartoon Screen -->
              <radialGradient id="sam-visor-grad" cx=".5" cy=".32" r=".74">
                <stop offset="0%" stop-color="#1b2842"/>
                <stop offset="60%" stop-color="#0d1322"/>
                <stop offset="100%" stop-color="#050811"/>
              </radialGradient>
              <radialGradient id="sam-rage-visor-grad" cx=".5" cy=".42" r=".72">
                <stop offset="0%" stop-color="#3b0712"/>
                <stop offset="60%" stop-color="#180207"/>
                <stop offset="100%" stop-color="#580814"/>
              </radialGradient>
              <linearGradient id="sam-cyan-eye" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#e0fbff"/>
                <stop offset="42%" stop-color="#38d9ff"/>
                <stop offset="100%" stop-color="#0284c7"/>
              </linearGradient>
              <linearGradient id="sam-happy-eye" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#dcfce7"/>
                <stop offset="50%" stop-color="#34d399"/>
                <stop offset="100%" stop-color="#059669"/>
              </linearGradient>
              <linearGradient id="sam-angry-eye" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#fef08a"/>
                <stop offset="45%" stop-color="#ff4d2e"/>
                <stop offset="100%" stop-color="#dc2626"/>
              </linearGradient>
              <linearGradient id="sam-glass-sheen" x1="0" y1="0" x2=".3" y2="1">
                <stop offset="0%" stop-color="#ffffff" stop-opacity=".22"/>
                <stop offset="50%" stop-color="#ffffff" stop-opacity=".04"/>
                <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
              </linearGradient>
              <linearGradient id="sam-cap-grad" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stop-color="#475569"/>
                <stop offset="100%" stop-color="#1e293b"/>
              </linearGradient>
              <clipPath id="sam-visor-clip">
                <rect x="75" y="75" width="130" height="84" rx="34" ry="34"/>
              </clipPath>
            </defs>

            <!-- Soft hidden halo anchor -->
            <g class="sam-halo" aria-hidden="true">
              <circle class="sam-halo-outer" cx="140" cy="118" r="80" fill="none" stroke="rgba(255,255,255,0)" stroke-width="1"/>
            </g>

            <!-- Comic flames & embers when angry -->
            <g class="sam-fire" stroke="#18181b" stroke-width="2.2" stroke-linejoin="round">
              <path class="sam-flame-outer f1" d="M96 72 C86 48 93 30 110 22 C108 38 116 49 118 68 Z" fill="#ff3b2f"/>
              <path class="sam-flame-outer f2" d="M120 67 C113 37 127 10 142 5 C140 24 152 36 148 67 Z" fill="#ff2424"/>
              <path class="sam-flame-outer f3" d="M145 67 C145 39 160 17 175 12 C172 30 179 44 170 69 Z" fill="#ff5e26"/>
              <path class="sam-flame-inner" d="M127 67 C125 50 133 34 142 28 C144 41 150 50 146 67 Z" fill="#ffd166" stroke="none"/>
              <path class="sam-flame-inner" d="M150 67 C152 51 161 39 166 35 C167 46 162 56 157 67 Z" fill="#ffe680" stroke="none"/>
              <circle class="sam-spark s1" cx="72" cy="50" r="3.4" fill="#ff7a45" stroke="#18181b" stroke-width="1.5"/>
              <circle class="sam-spark s2" cx="208" cy="44" r="3" fill="#ffd166" stroke="#18181b" stroke-width="1.5"/>
            </g>

            <!-- Chubby Full-Body Cartoon Robot Suit, Arms, Mittens & Little Feet -->
            <g class="sam-suit">
              <!-- Left Arm + Rounded Mitten Hand (zero inline transform!) -->
              <g class="sam-arm left">
                <path d="M104 166 C87 167 74 177 73 190" fill="none" stroke="#1e293b" stroke-width="14" stroke-linecap="round"/>
                <path d="M104 166 C87 167 74 177 73 190" fill="none" stroke="url(#sam-ceramic-collar)" stroke-width="9" stroke-linecap="round"/>
                <circle cx="71" cy="193" r="10.5" fill="url(#sam-ear-blue)" stroke="#1e293b" stroke-width="2.4"/>
                <circle cx="67.5" cy="189.5" r="3" fill="#ffffff" opacity=".65"/>
              </g>
              <!-- Right Arm + Cheerful Waving Mitten Hand (zero inline transform!) -->
              <g class="sam-arm right">
                <path d="M176 166 C194 164 206 156 211 142" fill="none" stroke="#1e293b" stroke-width="14" stroke-linecap="round"/>
                <path d="M176 166 C194 164 206 156 211 142" fill="none" stroke="url(#sam-ceramic-collar)" stroke-width="9" stroke-linecap="round"/>
                <circle cx="213" cy="138" r="10.5" fill="url(#sam-ear-blue)" stroke="#1e293b" stroke-width="2.4"/>
                <circle cx="210" cy="134.5" r="3" fill="#ffffff" opacity=".65"/>
              </g>

              <!-- Cute Rounded Robot Boots/Thrusters -->
              <path d="M113 206 L133 206 L132 217 Q132 223 122 223 Q112 223 112 217 Z" fill="#334155" stroke="#1e293b" stroke-width="2.4"/>
              <path d="M147 206 L167 206 L168 217 Q168 223 158 223 Q148 223 148 217 Z" fill="#334155" stroke="#1e293b" stroke-width="2.4"/>

              <!-- Chunky Chibi Cartoon Body Capsule -->
              <rect x="103" y="156" width="74" height="53" rx="24" ry="24" fill="url(#sam-suit-grad)" stroke="#1e293b" stroke-width="2.8"/>
              <rect class="sam-suit-rage" x="103" y="156" width="74" height="53" rx="24" ry="24" fill="url(#sam-suit-rage-grad)" stroke="#1e293b" stroke-width="2.8" opacity="0"/>
              <!-- White Belly Panel & Mini Core Display -->
              <rect x="115" y="168" width="50" height="32" rx="14" fill="#f8fafc" stroke="#1e293b" stroke-width="2"/>
              <rect class="sam-chest-core" x="124" y="176" width="32" height="16" rx="8" fill="#0f172a"/>
              <circle class="sam-core-dot" cx="140" cy="184" r="4.5" fill="#38d9ff"/>
              <circle cx="138.4" cy="182.4" r="1.5" fill="#ffffff" opacity=".9"/>
            </g>

            <!-- Playful Curved Cartoon Spring Antenna -->
            <g class="sam-antenna">
              <path d="M140 57 L135 49 L145 43 L140 34" fill="none" stroke="#1e293b" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
              <path d="M140 57 L135 49 L145 43 L140 34" fill="none" stroke="#e2e8f0" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
              <circle class="sam-antenna-orb" cx="140" cy="27" r="8.2" fill="#38d9ff" stroke="#1e293b" stroke-width="2.4"/>
              <circle cx="137.3" cy="24.3" r="2.6" fill="#ffffff" opacity=".95"/>
            </g>

            <!-- Listening audio pulses -->
            <g class="sam-waves">
              <path class="sam-wave w-left" d="M26 116 L34 116 L39 99 L44 133 L49 107 L54 116" fill="none" stroke="#38d9ff" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
              <path class="sam-wave w-right" d="M226 116 L231 116 L236 100 L241 132 L246 108 L254 116" fill="none" stroke="#38d9ff" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
            </g>

            <!-- Floating musical notes -->
            <g class="sam-notes">
              <g class="sam-note n1">
                <path d="M40 78 L40 56 L56 52 L56 73" fill="none" stroke="#38d9ff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="36" cy="78" r="5" fill="#38d9ff"/>
                <circle cx="52" cy="74" r="5" fill="#38d9ff"/>
              </g>
              <g class="sam-note n2">
                <path d="M230 70 L230 51 L241 56" fill="none" stroke="#fbbf24" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="226" cy="71" r="4.8" fill="#fbbf24"/>
              </g>
            </g>

            <!-- Chunky Cartoon Headphones -->
            <g class="sam-headphones">
              <path d="M55 114 C53 46 227 46 225 114" fill="none" stroke="#1e293b" stroke-width="11" stroke-linecap="round"/>
              <path d="M74 74 C110 52 170 52 206 74" fill="none" stroke="#38d9ff" stroke-width="2.8" stroke-linecap="round"/>
              <rect x="42" y="88" width="20" height="50" rx="10" fill="#334155" stroke="#0f172a" stroke-width="2.2"/>
              <rect x="49" y="99" width="5" height="28" rx="2.5" fill="#38d9ff"/>
              <rect x="218" y="88" width="20" height="50" rx="10" fill="#334155" stroke="#0f172a" stroke-width="2.2"/>
              <rect x="226" y="99" width="5" height="28" rx="2.5" fill="#38d9ff"/>
            </g>

            <!-- Comic thinking bubble (...) -->
            <g class="sam-bubble">
              <rect x="102" y="8" width="76" height="36" rx="18" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
              <circle cx="127" cy="51" r="4.2" fill="#1e293b" stroke="#38bdf8" stroke-width="1.5"/>
              <circle cx="133" cy="58" r="2.4" fill="#1e293b"/>
              <circle class="sam-dot d1" cx="123" cy="26" r="3.8" fill="#38d9ff"/>
              <circle class="sam-dot d2" cx="140" cy="26" r="3.8" fill="#38d9ff"/>
              <circle class="sam-dot d3" cx="157" cy="26" r="3.8" fill="#38d9ff"/>
            </g>

            <!-- Cartoon idea bulb -->
            <g class="sam-bulb">
              <g class="sam-bulb-rays" stroke="#fbbf24" stroke-width="2.8" stroke-linecap="round">
                <line x1="140" y1="2" x2="140" y2="9"/>
                <line x1="113" y1="10" x2="119" y2="16"/>
                <line x1="167" y1="10" x2="161" y2="16"/>
                <line x1="105" y1="30" x2="113" y2="30"/>
                <line x1="175" y1="30" x2="167" y2="30"/>
              </g>
              <path d="M140 11 C127 11 119 20 119 29 C119 37 125 42 129 47 L151 47 C155 42 161 37 161 29 C161 20 153 11 140 11 Z" fill="#fde047" stroke="#1e293b" stroke-width="2.2"/>
              <rect x="131" y="47" width="18" height="7" rx="3.5" fill="#64748b"/>
            </g>

            <!-- Cheeky comic gesture when furious -->
            <g class="sam-bird">
              <g class="sam-bird-burst" stroke="#ff5238" stroke-width="2.4" stroke-linecap="round">
                <line x1="248" y1="80" x2="248" y2="86"/>
                <line x1="234" y1="85" x2="238.5" y2="89.5"/>
                <line x1="262" y1="85" x2="257.5" y2="89.5"/>
              </g>
              <g stroke="#1e293b" stroke-width="2" stroke-linejoin="round">
                <path d="M225.5 140 C224 135.5 226.5 131 230.5 131 L234 133 L234 146 C229.5 145.5 226.5 143.5 225.5 140 Z" fill="url(#sam-back-finger)"/>
                <path d="M229 129 C229 122.5 232 119 236 119 C238.5 119 240.5 121 241 124 L240 133 L229.5 132 Z" fill="url(#sam-back-finger)"/>
                <path d="M255 124 C255.5 120.5 258 119 261 119.5 C264.5 120 266.5 123.5 265.5 130 L255 132 Z" fill="url(#sam-back-finger)"/>
                <path d="M263.5 130.5 C264.5 127 267 125.5 269.5 127 C271.5 128.5 271.5 133.5 269 138 C267 141 264.5 142 262.5 140.5 Z" fill="url(#sam-back-finger)"/>
                <path d="M234.5 162 L261.5 162 L259.5 176 C259 179 255.5 181 248 181 C240.5 181 237 179 236.5 176 Z" fill="url(#sam-shell-rage-grad)"/>
                <path d="M234.5 163 C231 156 228.5 142 230 130 C231 123.5 235.5 121 241.5 121 L241.5 97.5 C241.5 90 254.5 90 254.5 97.5 L254.5 121 C260.5 121 265 123.5 266 130 C267.5 142 265 156 261.5 163 Z" fill="url(#sam-shell-rage-grad)"/>
              </g>
            </g>

            <!-- Expressive Rounded TV / Helmet Cartoon Robot Head -->
            <g class="sam-head">
              <!-- Vibrant Sky-Blue Cartoon Side Ear-Domes -->
              <rect class="sam-ear left" x="48" y="95" width="18" height="44" rx="9" fill="url(#sam-ear-blue)" stroke="#1e293b" stroke-width="2.4"/>
              <rect class="sam-ear-led left" x="54" y="106" width="5" height="22" rx="2.5" fill="#e0f2fe"/>
              <rect class="sam-ear right" x="214" y="95" width="18" height="44" rx="9" fill="url(#sam-ear-blue)" stroke="#1e293b" stroke-width="2.4"/>
              <rect class="sam-ear-led right" x="221" y="106" width="5" height="22" rx="2.5" fill="#e0f2fe"/>

              <!-- Clean Plump Cartoon TV-Helmet Shell -->
              <rect class="sam-shell" x="60" y="56" width="160" height="118" rx="52" ry="48" fill="url(#sam-shell-grad)" stroke="#1e293b" stroke-width="2.8"/>
              <rect class="sam-shell-rage" x="60" y="56" width="160" height="118" rx="52" ry="48" fill="url(#sam-shell-rage-grad)" stroke="#1e293b" stroke-width="2.8" opacity="0"/>

              <!-- Crisp Cel Highlight Arc on Top of Head -->
              <ellipse cx="140" cy="65" rx="46" ry="5.5" fill="#ffffff" opacity=".82"/>

              <!-- Deep Recessed Screen Bezel -->
              <rect class="sam-screen" x="75" y="75" width="130" height="84" rx="34" ry="34" fill="url(#sam-visor-grad)" stroke="#1e293b" stroke-width="2.4"/>
              <rect class="sam-screen-rage" x="75" y="75" width="130" height="84" rx="34" ry="34" fill="url(#sam-rage-visor-grad)" stroke="#1e293b" stroke-width="2.4" opacity="0"/>

              <!-- Crisp Expressive Cartoon Face inside Screen -->
              <g class="sam-features" clip-path="url(#sam-visor-clip)">
                <!-- Rosy pink pixel/pill cheeks -->
                <ellipse class="sam-blush left" cx="93" cy="133" rx="7" ry="4" fill="#f472b6" opacity=".32"/>
                <ellipse class="sam-blush right" cx="187" cy="133" rx="7" ry="4" fill="#f472b6" opacity=".32"/>

                <g class="sam-eyes">
                  <!-- Tall Friendly Cartoon Eyes with Dual Glossy Sparkles -->
                  <rect class="sam-eye left" x="95" y="92" width="28" height="35" rx="14" fill="url(#sam-cyan-eye)"/>
                  <circle class="sam-eye-glint g-left" cx="103" cy="101" r="4.8" fill="#ffffff" fill-opacity=".96"/>
                  <circle class="sam-eye-glint g-left" cx="115" cy="117" r="2" fill="#ffffff" fill-opacity=".85"/>
                  <path class="sam-wink left" d="M95 110 Q109 98 123 110" fill="none" stroke="#78f0ff" stroke-width="5.4" stroke-linecap="round"/>

                  <rect class="sam-eye right" x="157" y="92" width="28" height="35" rx="14" fill="url(#sam-cyan-eye)"/>
                  <circle class="sam-eye-glint g-right" cx="165" cy="101" r="4.8" fill="#ffffff" fill-opacity=".96"/>
                  <circle class="sam-eye-glint g-right" cx="177" cy="117" r="2" fill="#ffffff" fill-opacity=".85"/>
                </g>

                <!-- Brow masks for Smirk & Furious V-glare -->
                <rect class="sam-brow left" x="88" y="83" width="44" height="16" rx="5" fill="#060913"/>
                <rect class="sam-brow right" x="148" y="83" width="44" height="16" rx="5" fill="#060913"/>

                <!-- Cheerful Wide Cartoon Mouth + Animated Voice Bars -->
                <g class="sam-mouth">
                  <path class="sam-mouth-smile" d="M122 138 Q140 151 158 138" fill="none" stroke="#38d9ff" stroke-width="4.2" stroke-linecap="round"/>
                  <path class="sam-mouth-smirk" d="M124 141 Q144 148 159 134" fill="none" stroke="#5cf0ff" stroke-width="4.2" stroke-linecap="round"/>
                  <line class="sam-mouth-think" x1="128" y1="141" x2="152" y2="139" stroke="#62e6ff" stroke-width="3.8" stroke-linecap="round"/>
                  <g class="sam-mouth-talk">
                    <rect class="sam-bar b1" x="119" y="134" width="6" height="13" rx="3" fill="#38d9ff"/>
                    <rect class="sam-bar b2" x="128" y="132" width="6" height="17" rx="3" fill="#67e8ff"/>
                    <rect class="sam-bar b3" x="137" y="130" width="6" height="21" rx="3" fill="#e0fbff"/>
                    <rect class="sam-bar b4" x="146" y="132" width="6" height="17" rx="3" fill="#67e8ff"/>
                    <rect class="sam-bar b5" x="155" y="134" width="6" height="13" rx="3" fill="#38d9ff"/>
                  </g>
                  <g class="sam-mouth-angry">
                    <polyline points="116,141 124,134 132,145 140,134 148,145 156,134 164,141" fill="none" stroke="#ff3b2f" stroke-width="3.6" stroke-linejoin="round" stroke-linecap="round"/>
                  </g>
                </g>

                <path class="sam-visor-glare" d="M84 82 C110 74 165 74 194 82 C198 92 188 100 168 96 C142 90 108 94 84 108 Z" fill="url(#sam-glass-sheen)"/>
              </g>
            </g>

            <!-- Cartoon Graduation Cap on crown -->
            <g class="sam-cap" stroke="#1e293b" stroke-width="2" stroke-linejoin="round">
              <path d="M104 54 L104 66 C122 72 158 72 176 66 L176 54 Z" fill="#1e293b"/>
              <polygon points="140,18 206,42 140,63 74,42" fill="url(#sam-cap-grad)"/>
              <polygon points="140,22 196,42 140,59 84,42" fill="none" stroke="#38d9ff" stroke-width="1.3" opacity=".7"/>
              <g class="sam-tassel">
                <line x1="78" y1="45" x2="74" y2="73" stroke="#fbbf24" stroke-width="3" stroke-linecap="round"/>
                <path d="M69 72 L79 72 L82 85 L66 85 Z" fill="#fbbf24"/>
              </g>
            </g>

            <!-- Cartoon mini-laptop & potted plant -->
            <g class="sam-laptop" stroke="#1e293b" stroke-width="2" stroke-linejoin="round">
              <g class="sam-plant">
                <path d="M236 180 L252 180 L249 194 L239 194 Z" fill="#e2e8f0"/>
                <path d="M244 180 C244 170 236 164 232 160 C239 160 244 166 244 173 C246 163 253 159 258 160 C253 167 247 172 245 180" fill="#10b981"/>
              </g>
              <polygon points="154,190 218,190 228,195 144,195" fill="#475569"/>
              <polygon points="158,150 226,145 218,190 154,190" fill="#1e293b"/>
              <circle cx="190" cy="168" r="5.5" fill="#38d9ff" stroke="none"/>
            </g>

            <!-- Praise comic stars -->
            <g class="sam-stars" stroke="#1e293b" stroke-width="2" stroke-linejoin="round">
              <polygon class="sam-star st1" points="48,54 38,72 47,72 42,88 58,67 49,67" fill="#fbbf24"/>
              <path class="sam-star st2" d="M229 54 L232.5 63 L241.5 66.5 L232.5 70 L229 79 L225.5 70 L216.5 66.5 L225.5 63 Z" fill="#38d9ff"/>
            </g>

            <!-- Chunky Cartoon Coffee Mug -->
            <g class="sam-coffee">
              <path class="sam-steam s1" d="M234 132 Q230 123 235 116" fill="none" stroke="#38d9ff" stroke-width="2.6" stroke-linecap="round"/>
              <path class="sam-steam s2" d="M245 130 Q241 121 246 114" fill="none" stroke="#38d9ff" stroke-width="2.6" stroke-linecap="round"/>
              <rect x="223" y="138" width="30" height="28" rx="7" fill="#f8fafc" stroke="#1e293b" stroke-width="2.4"/>
              <path d="M253 144 C262 144 262 158 253 158" fill="none" stroke="#1e293b" stroke-width="5.6" stroke-linecap="round"/>
              <path d="M253 144 C262 144 262 158 253 158" fill="none" stroke="#f8fafc" stroke-width="2.8" stroke-linecap="round"/>
              <rect x="228" y="144" width="20" height="4.5" rx="2" fill="#fbbf24"/>
            </g>
          </svg>`;
      }

      if (!this._reducedMotion && !this._boundTracking && typeof window !== "undefined") {
        this._boundTracking = true;
        this._scheduleLifeBeat();
        this._lastPointerX = null;
        this._lastPointerY = null;
        this._gazeRaf = 0;
        this._pointerMoveHandler = (e) => {
          if (e.pointerType !== "mouse" || (this.dataset.phase || "idle") !== "idle") return;
          if (e.buttons) return;
          this._lastPointerX = e.clientX;
          this._lastPointerY = e.clientY;
          if (this._gazeRaf) return;
          this._gazeRaf = requestAnimationFrame(() => {
            this._gazeRaf = 0;
            if ((this.dataset.phase || "idle") !== "idle" || this._lastPointerX == null) return;
            const vw = window.innerWidth || 1;
            const vh = window.innerHeight || 1;
            const dx = Math.max(-1, Math.min(1, (this._lastPointerX - vw * 0.5) / (vw * 0.45)));
            const dy = Math.max(-1, Math.min(1, (this._lastPointerY - vh * 0.34) / (vh * 0.45)));
            this._applyGaze(dx * 5.2, dy * 2.6, dx * 2.6);
          });
        };
        window.addEventListener("pointermove", this._pointerMoveHandler, { passive: true });
      }
    }

    disconnectedCallback() {
      clearTimeout(this._lifeTimer);
      clearTimeout(this._actionResetTimer);
      if (this._gazeRaf) {
        cancelAnimationFrame(this._gazeRaf);
        this._gazeRaf = 0;
      }
      if (this._pointerMoveHandler && typeof window !== "undefined") {
        window.removeEventListener("pointermove", this._pointerMoveHandler);
        this._pointerMoveHandler = null;
      }
      this._boundTracking = false;
    }
  });
}
