"use strict";

// The voice controller sets phase, tone, and speech level as each reply plays.
if (!customElements.get("tutor-face")) {
  customElements.define("tutor-face", class extends HTMLElement {
    setSpeechLevel(level) {
      const mouth = this._mouth || (this._mouth = this.querySelector(".sam-mouth"));
      if (!Number.isFinite(level)) {
        if (this.speechLevel !== undefined) {
          this.speechLevel = undefined;
          this.removeAttribute("data-lipsync");
          mouth?.style.removeProperty("--sam-mouth-open");
        }
        return;
      }
      const step = Math.round(Math.max(0, Math.min(1, level)) * 12);
      if (step === this.speechLevel) return;
      this.speechLevel = step;
      this.toggleAttribute("data-lipsync", true);
      mouth?.style.setProperty("--sam-mouth-open", String(.35 + step * .085));
    }

    connectedCallback() {
      if (this.querySelector(".sam-actor")) return;
      this.setAttribute("aria-hidden", "true");
      this.innerHTML = `
        <span class="sam-glow"></span>
        <span class="sam-shadow"></span>
        <svg class="sam-actor" viewBox="0 0 280 220" width="100%" height="100%" focusable="false">
          <defs>
            <linearGradient id="sam-shell-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#3c506b"/>
              <stop offset="52%" stop-color="#223045"/>
              <stop offset="100%" stop-color="#131c2b"/>
            </linearGradient>
            <linearGradient id="sam-back-finger" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#26364d"/>
              <stop offset="100%" stop-color="#0f1724"/>
            </linearGradient>
            <linearGradient id="sam-visor-grad" x1=".15" y1="0" x2=".85" y2="1">
              <stop offset="0%" stop-color="#142338"/>
              <stop offset="55%" stop-color="#08101c"/>
              <stop offset="100%" stop-color="#040811"/>
            </linearGradient>
            <linearGradient id="sam-cyan-eye" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#9cf2ff"/>
              <stop offset="45%" stop-color="#3ad0ff"/>
              <stop offset="100%" stop-color="#1299f0"/>
            </linearGradient>
            <linearGradient id="sam-angry-eye" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#ffd06b"/>
              <stop offset="45%" stop-color="#ff5b2b"/>
              <stop offset="100%" stop-color="#dc1e1e"/>
            </linearGradient>
            <radialGradient id="sam-rage-visor-grad" cx=".5" cy=".55" r=".65">
              <stop offset="0%" stop-color="#380b10"/>
              <stop offset="65%" stop-color="#22060a"/>
              <stop offset="100%" stop-color="#4d0d0b"/>
            </radialGradient>
            <linearGradient id="sam-cap-grad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#3d506b"/>
              <stop offset="100%" stop-color="#1a2536"/>
            </linearGradient>
            <filter id="sam-neon" x="-40%" y="-40%" width="180%" height="180%">
              <feGaussianBlur stdDeviation="3.4" result="blur"/>
              <feMerge>
                <feMergeNode in="blur"/>
                <feMergeNode in="SourceGraphic"/>
              </feMerge>
            </filter>
            <clipPath id="sam-visor-clip">
              <rect x="78" y="84" width="124" height="86" rx="41" ry="41"/>
            </clipPath>
          </defs>

          <!-- Top-head cartoon rage flames (shown when angry) -->
          <g class="sam-fire">
            <path class="sam-flame-outer f1" d="M96 76 C84 56 89 35 103 24 C101 40 112 49 116 68 Z" fill="#ff542e"/>
            <path class="sam-flame-outer f2" d="M118 72 C109 42 123 16 142 6 C138 28 152 38 148 70 Z" fill="#ff3c24"/>
            <path class="sam-flame-outer f3" d="M142 70 C140 44 156 20 172 12 C169 32 178 46 168 74 Z" fill="#ff6629"/>
            <path class="sam-flame-outer f4" d="M164 76 C171 54 185 38 193 29 C194 48 188 62 180 78 Z" fill="#ff4b2b"/>
            <path class="sam-flame-inner" d="M122 72 C119 52 131 32 141 24 C143 41 153 50 147 72 Z" fill="#ffcf4d"/>
            <path class="sam-flame-inner" d="M150 72 C152 54 163 40 170 35 C171 49 166 60 158 72 Z" fill="#ffe175"/>
            <circle class="sam-spark s1" cx="72" cy="58" r="3.5" fill="#ff8438"/>
            <circle class="sam-spark s2" cx="206" cy="52" r="3" fill="#ffcf4d"/>
            <circle class="sam-spark s3" cx="108" cy="14" r="2.6" fill="#ffae42"/>
          </g>

          <!-- Listening soundwave pulses -->
          <g class="sam-waves" filter="url(#sam-neon)">
            <path class="sam-wave w-left" d="M40 127 L46 127 L50 112 L55 142 L60 120 L64 127" fill="none" stroke="#44d7ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
            <path class="sam-wave w-right" d="M216 127 L220 127 L225 113 L230 141 L235 121 L240 127" fill="none" stroke="#44d7ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
          </g>

          <!-- Over-ear headphones (opening / listening / hearing) -->
          <g class="sam-headphones">
            <path d="M62 124 C60 66 220 66 218 124" fill="none" stroke="#1e2b3e" stroke-width="11" stroke-linecap="round"/>
            <path d="M74 88 C108 66 172 66 206 88" fill="none" stroke="#3fd5ff" stroke-width="4" stroke-linecap="round" filter="url(#sam-neon)"/>
            <rect x="52" y="102" width="16" height="48" rx="8" fill="#1b2738" stroke="#3fd5ff" stroke-width="2.2"/>
            <rect x="212" y="102" width="16" height="48" rx="8" fill="#1b2738" stroke="#3fd5ff" stroke-width="2.2"/>
          </g>

          <!-- Thinking speech bubble (...) -->
          <g class="sam-bubble" filter="url(#sam-neon)">
            <rect x="104" y="18" width="72" height="38" rx="15" fill="#215e8c" fill-opacity=".86" stroke="#4ce0ff" stroke-width="2.2"/>
            <path d="M128 55 L122 65 L138 55 Z" fill="#215e8c" stroke="#4ce0ff" stroke-width="1.6" stroke-linejoin="round"/>
            <circle class="sam-dot d1" cx="124" cy="37" r="4.2" fill="#8ef1ff"/>
            <circle class="sam-dot d2" cx="140" cy="37" r="4.2" fill="#8ef1ff"/>
            <circle class="sam-dot d3" cx="156" cy="37" r="4.2" fill="#8ef1ff"/>
          </g>

          <!-- Idea lightbulb (encouraging / insight) -->
          <g class="sam-bulb" filter="url(#sam-neon)">
            <g class="sam-bulb-rays" stroke="#5ce4ff" stroke-width="2.4" stroke-linecap="round">
              <line x1="140" y1="6" x2="140" y2="14"/>
              <line x1="115" y1="14" x2="121" y2="20"/>
              <line x1="165" y1="14" x2="159" y2="20"/>
              <line x1="108" y1="34" x2="116" y2="34"/>
              <line x1="172" y1="34" x2="164" y2="34"/>
            </g>
            <path d="M140 16 C128 16 121 25 121 34 C121 41 126 46 129 51 L151 51 C154 46 159 41 159 34 C159 25 152 16 140 16 Z" fill="#2dbef7" fill-opacity=".88" stroke="#9ef4ff" stroke-width="2"/>
            <path d="M135 45 L135 37 Q140 31 145 37 L145 45" fill="none" stroke="#e4fbff" stroke-width="2" stroke-linecap="round"/>
            <rect x="131" y="52" width="18" height="7" rx="3" fill="#2b4561" stroke="#62dfff" stroke-width="1.4"/>
          </g>

          <!-- Metallic robot hand peeking occasionally from behind Sam (larger palm/arm, compact shorter fingers) -->
          <g class="sam-bird">
            <g class="sam-bird-burst" stroke="#ff8640" stroke-width="2" stroke-linecap="round" filter="url(#sam-neon)">
              <line x1="248" y1="84" x2="248" y2="90"/>
              <line x1="234" y1="89" x2="238.5" y2="93.5"/>
              <line x1="262" y1="89" x2="257.5" y2="93.5"/>
            </g>
            <!-- Subtle outer neon glow under larger gauntlet + shorter finger -->
            <g filter="url(#sam-neon)">
              <!-- Compact curled fingers + thumb tucked tightly BEHIND the palm -->
              <path d="M225.5 144 C224 139.5 226.5 135 230.5 135 L234 137 L234 150 C229.5 149.5 226.5 147.5 225.5 144 Z" fill="url(#sam-back-finger)" stroke="#ff5e36" stroke-width="1.25" stroke-linejoin="round"/>
              <path d="M229 133 C229 126.5 232 123 236 123 C238.5 123 240.5 125 241 128 L240 137 L229.5 136 Z" fill="url(#sam-back-finger)" stroke="#ff5e36" stroke-width="1.25" stroke-linejoin="round"/>
              <path d="M255 128 C255.5 124.5 258 123 261 123.5 C264.5 124 266.5 127.5 265.5 134 L255 136 Z" fill="url(#sam-back-finger)" stroke="#ff5e36" stroke-width="1.25" stroke-linejoin="round"/>
              <path d="M263.5 134.5 C264.5 131 267 129.5 269.5 131 C271.5 132.5 271.5 137.5 269 142 C267 145 264.5 146 262.5 144.5 Z" fill="url(#sam-back-finger)" stroke="#ff5e36" stroke-width="1.25" stroke-linejoin="round"/>
              <!-- Sturdy robot gauntlet forearm / cuff -->
              <path d="M234.5 166 L261.5 166 L259.5 180 C259 183 255.5 185 248 185 C240.5 185 237 183 236.5 180 Z" fill="url(#sam-shell-grad)" stroke="#ff6238" stroke-width="1.5" stroke-linejoin="round"/>
              <!-- Larger sculpted dorsal palm + shorter, compact extended middle finger -->
              <path d="M234.5 167 C231 160 228.5 146 230 134 C231 127.5 235.5 125 241.5 125 L241.5 101.5 C241.5 94 254.5 94 254.5 101.5 L254.5 125 C260.5 125 265 127.5 266 134 C267.5 146 265 160 261.5 167 Z" fill="url(#sam-shell-grad)" stroke="#ff6638" stroke-width="1.6" stroke-linejoin="round"/>
            </g>
            <!-- Clean metallic gauntlet details -->
            <path d="M238 172 L258 172" fill="none" stroke="#ff8248" stroke-width="1.35" stroke-linecap="round" stroke-opacity=".7"/>
            <path d="M238.5 177.5 L257.5 177.5" fill="none" stroke="#ff8248" stroke-width="1" stroke-linecap="round" stroke-opacity=".4"/>
            <path d="M244 121 L244 101.5 C244 98.5 245.8 97.2 248 97.2" fill="none" stroke="#ffffff" stroke-opacity=".22" stroke-width="1.6" stroke-linecap="round"/>
            <path d="M243.5 109 Q248 110.5 252.5 109" fill="none" stroke="#0d1522" stroke-width="1.5" stroke-linecap="round"/>
            <path d="M243.5 108.2 Q248 109.7 252.5 108.2" fill="none" stroke="#ff854d" stroke-width=".9" stroke-linecap="round" stroke-opacity=".65"/>
            <path d="M243 118 Q248 119.5 253 118" fill="none" stroke="#0d1522" stroke-width="1.5" stroke-linecap="round"/>
            <path d="M243 117.2 Q248 118.7 253 117.2" fill="none" stroke="#ff854d" stroke-width=".9" stroke-linecap="round" stroke-opacity=".65"/>
            <!-- Sleek dorsal palm plate highlight -->
            <path d="M237.5 131 L240 159" fill="none" stroke="#ffffff" stroke-opacity=".1" stroke-width="1.3" stroke-linecap="round"/>
            <path d="M248 128 L248 159" fill="none" stroke="#ffffff" stroke-opacity=".09" stroke-width="1.3" stroke-linecap="round"/>
            <path d="M258.5 131 L256 159" fill="none" stroke="#ffffff" stroke-opacity=".08" stroke-width="1.3" stroke-linecap="round"/>
            <path d="M234.5 130 Q248 125.5 261.5 130" fill="none" stroke="#ffffff" stroke-opacity=".15" stroke-width="1.5" stroke-linecap="round"/>
          </g>

          <!-- Main Robot Head -->
          <g class="sam-head">
            <!-- Side earpods -->
            <rect class="sam-ear left" x="59" y="108" width="14" height="38" rx="7" fill="url(#sam-shell-grad)" stroke="#38c5ff" stroke-width="1.5"/>
            <rect class="sam-ear right" x="207" y="108" width="14" height="38" rx="7" fill="url(#sam-shell-grad)" stroke="#38c5ff" stroke-width="1.5"/>

            <!-- Metallic shell + rim -->
            <rect class="sam-shell-rim" x="66" y="72" width="148" height="110" rx="54" ry="52" fill="url(#sam-shell-grad)" stroke="#42d4ff" stroke-width="3" filter="url(#sam-neon)"/>
            <rect class="sam-shell" x="66" y="72" width="148" height="110" rx="54" ry="52" fill="url(#sam-shell-grad)" stroke="#39c8ff" stroke-width="2.2"/>
            <!-- Top specular highlight -->
            <path d="M88 86 C115 76 165 76 192 86" fill="none" stroke="#ffffff" stroke-opacity=".22" stroke-width="3.5" stroke-linecap="round"/>

            <!-- Glossy visor screen -->
            <rect class="sam-screen" x="78" y="84" width="124" height="86" rx="41" ry="41" fill="url(#sam-visor-grad)" stroke="#23486e" stroke-width="1.6"/>
            <rect class="sam-screen-rage" x="78" y="84" width="124" height="86" rx="41" ry="41" fill="url(#sam-rage-visor-grad)" opacity="0"/>
            <!-- Diagonal glass glare -->
            <path d="M90 95 C118 88 158 88 186 98 C162 96 122 96 92 110 Z" fill="#ffffff" fill-opacity=".09"/>

            <!-- Animated visor features -->
            <g class="sam-features" clip-path="url(#sam-visor-clip)">
              <g class="sam-eyes">
                <rect class="sam-eye left" x="103" y="109" width="21" height="32" rx="10.5" fill="url(#sam-cyan-eye)" filter="url(#sam-neon)"/>
                <circle class="sam-eye-glint g-left" cx="110" cy="117" r="3" fill="#ffffff" fill-opacity=".85"/>
                <path class="sam-wink left" d="M101 128 Q113.5 117 126 128" fill="none" stroke="#6ee7ff" stroke-width="5.2" stroke-linecap="round" filter="url(#sam-neon)"/>

                <rect class="sam-eye right" x="156" y="109" width="21" height="32" rx="10.5" fill="url(#sam-cyan-eye)" filter="url(#sam-neon)"/>
                <circle class="sam-eye-glint g-right" cx="163" cy="117" r="3" fill="#ffffff" fill-opacity=".85"/>
              </g>

              <!-- Expressive slanted brows (shown sharply when angry or quizzical) -->
              <rect class="sam-brow left" x="98" y="101" width="32" height="8.5" rx="4.2" fill="#091220"/>
              <rect class="sam-brow right" x="150" y="101" width="32" height="8.5" rx="4.2" fill="#091220"/>

              <!-- Visor digital mouth / lip-sync element -->
              <g class="sam-mouth">
                <path class="sam-mouth-smile" d="M126 146 Q140 156 154 146" fill="none" stroke="#47d8ff" stroke-width="3.6" stroke-linecap="round" filter="url(#sam-neon)"/>
                <rect class="sam-mouth-talk" x="125" y="143" width="30" height="12" rx="6" fill="#4ce0ff" filter="url(#sam-neon)"/>
                <path class="sam-mouth-angry" d="M123 152 L131 144 L140 152 L149 144 L157 152" fill="none" stroke="#ff5c33" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" filter="url(#sam-neon)"/>
              </g>
            </g>
          </g>

          <!-- Academic graduation cap (study / English fix / IELTS) -->
          <g class="sam-cap">
            <path d="M104 68 L104 82 C122 90 158 90 176 82 L176 68 Z" fill="#1d293b" stroke="#39c8ff" stroke-width="1.6"/>
            <polygon points="140,34 204,57 140,78 76,57" fill="url(#sam-cap-grad)" stroke="#53d8ff" stroke-width="2.2" stroke-linejoin="round"/>
            <g class="sam-tassel">
              <line x1="186" y1="62" x2="186" y2="92" stroke="#3dd6ff" stroke-width="2.6" stroke-linecap="round" filter="url(#sam-neon)"/>
              <path d="M180 91 L192 91 L195 107 L177 107 Z" fill="#2cc8ff" stroke="#8df2ff" stroke-width="1.2" stroke-linejoin="round" filter="url(#sam-neon)"/>
            </g>
          </g>

          <!-- Coding mini-laptop + sprout (code scene) -->
          <g class="sam-laptop">
            <g class="sam-plant">
              <path d="M236 184 L252 184 L249 198 L239 198 Z" fill="#1e2c3f" stroke="#38c5ff" stroke-width="1.3"/>
              <path d="M244 184 C244 174 236 168 232 164 C239 164 244 170 244 177 C246 167 253 163 258 164 C253 171 247 176 245 184" fill="#2d4c68" stroke="#45d3ff" stroke-width="1.3" stroke-linejoin="round"/>
            </g>
            <polygon points="154,194 218,194 228,199 144,199" fill="#24354c" stroke="#47d8ff" stroke-width="1.4" stroke-linejoin="round"/>
            <polygon points="158,154 226,149 218,194 154,194" fill="#1b273b" stroke="#4cdbff" stroke-width="2" stroke-linejoin="round"/>
            <circle cx="190" cy="172" r="6.5" fill="#46dcff" filter="url(#sam-neon)"/>
          </g>
        </svg>`;
    }
  });
}
