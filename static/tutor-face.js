"use strict";

if (!customElements.get("tutor-face")) {
  customElements.define("tutor-face", class extends HTMLElement {
    setSpeechLevel(level) {
      this.hasSpeechLevel = Number.isFinite(level);
      this.speechLevel = Number.isFinite(level) ? Math.max(0, Math.min(1, level)) : 0;
    }
    setListenLevel(level) {
      this.listenLevel = Number.isFinite(level) ? Math.max(0, Math.min(1, level)) : 0;
    }
    async connectedCallback() {
      const generation = this._generation = (this._generation || 0) + 1;
      this.setAttribute("aria-hidden", "true");
      this._onPointer = event => {
        const r = this.getBoundingClientRect();
        this.lookX = Math.max(-1, Math.min(1, (event.clientX - r.left - r.width/2) / innerWidth * 2));
        this.lookY = Math.max(-1, Math.min(1, (event.clientY - r.top - r.height/2) / innerHeight * 2));
      };
      window.addEventListener("pointermove", this._onPointer, {passive:true});
      try {
        const {SamAvatar3D} = await import("./sam-avatar-3d.js");
        if (!this.isConnected || generation !== this._generation) return;
        this.avatar = new SamAvatar3D(this);
      } catch (error) {
        if (!this.isConnected || generation !== this._generation) return;
        this.dataset.renderer = "unavailable";
        this.removeAttribute("aria-hidden");
        this.textContent = "3D-персонаж недоступен в этом браузере";
        console.error("Unable to start Sam's 3D avatar", error);
      }
    }
    disconnectedCallback() {
      this._generation = (this._generation || 0) + 1;
      window.removeEventListener("pointermove", this._onPointer);
      this.avatar?.dispose(); this.avatar = null;
    }
  });
}
