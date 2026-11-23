"use strict";

// The call controller owns the conversation state. This element only draws it.
if (!customElements.get("tutor-face")) {
  customElements.define("tutor-face", class extends HTMLElement {
    connectedCallback() {
      if (this.querySelector(".tutor-face-head")) return;
      this.setAttribute("aria-hidden", "true");
      this.innerHTML = `
        <span class="tutor-face-halo"></span>
        <span class="tutor-face-head">
          <span class="tutor-face-features">
            <span class="tutor-face-eye tutor-face-eye-left"></span>
            <span class="tutor-face-mouth"></span>
            <span class="tutor-face-eye tutor-face-eye-right"></span>
          </span>
        </span>
        <span class="tutor-face-shadow"></span>`;
    }
  });
}
