"use strict";

// The voice controller sets phase and tone when a clip starts playing.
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
      // Small changes between adjacent playback frames produce the same mouth shape.
      const step = Math.round(Math.max(0, Math.min(1, level)) * 12);
      if (step === this.speechLevel) return;
      this.speechLevel = step;
      this.toggleAttribute("data-lipsync", true);
      mouth?.style.setProperty("--sam-mouth-open", String(.3 + step * .083));
    }

    connectedCallback() {
      if (this.querySelector(".sam-actor")) return;
      this.setAttribute("aria-hidden", "true");
      this.innerHTML = `
        <span class="sam-glow"></span>
        <span class="sam-shadow"></span>
        <span class="sam-actor">
          <span class="sam-fire"><i></i><i></i><i></i><i></i><i></i></span>
          <span class="sam-shell">
            <span class="sam-screen">
              <span class="sam-features">
                <span class="sam-eye left"></span><span class="sam-eye right"></span>
                <span class="sam-brow left"></span><span class="sam-brow right"></span>
                <span class="sam-mouth"></span>
              </span>
            </span>
          </span>
        </span>`;
    }
  });
}
