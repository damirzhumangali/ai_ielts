"use strict";

(() => {
  const endpoint = "/api/coach/voice/words";
  const panel = byId("coach-voice-words");
  const form = byId("coach-word-form");
  const word = byId("coach-word");
  const spoken = byId("coach-word-spoken");
  const list = byId("coach-word-list");
  const player = byId("coach-word-preview");
  let previewRequest = null;
  let clipURL = null;
  let revision = 0;
  let saving = false;

  function stopPreview() {
    previewRequest?.abort();
    previewRequest = null;
    if (clipURL) {
      player.pause();
      player.removeAttribute("src");
      player.load();
      URL.revokeObjectURL(clipURL);
      clipURL = null;
    }
    player.hidden = true;
  }

  async function preview(text) {
    if (liveSession || recording || pendingMic) {
      say("coach-word-status", "Заверши запись, чтобы проверить произношение.");
      return;
    }
    stopPreview();
    pausePreviews();
    haltPlayer();
    const controller = new AbortController();
    previewRequest = controller;
    say("coach-word-status", "Готовим образец произношения…");
    try {
      const response = await request(TalkPane.voiceUrl("/api/coach/voice"), {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({text, tone:"neutral"}), signal:controller.signal
      });
      const clip = await response.blob();
      if (previewRequest !== controller) return;
      clipURL = URL.createObjectURL(clip);
      player.src = clipURL;
      player.hidden = false;
      say("coach-word-status", text);
      await player.play();
    } catch (error) {
      if (previewRequest === controller) say("coach-word-status",
        error.name === "NotAllowedError" ? "Нажми воспроизведение под словарём." : error.message, true);
    }
  }

  function render(words) {
    list.replaceChildren(...Object.entries(words).map(([text, reading]) => {
      const row = document.createElement("li");
      const pronunciation = document.createElement("span");
      pronunciation.textContent = text + " → " + reading;
      row.append(pronunciation);
      for (const [label, action] of [
        ["Послушать", () => preview(text)],
        ["Изменить", () => { word.value = text; spoken.value = reading; spoken.focus(); }],
        ["Удалить", () => update(endpoint + "/forget", {word:text}, "Произношение удалено.")]
      ]) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "secondary";
        button.textContent = label;
        button.setAttribute("aria-label", label + " · " + text);
        button.onclick = action;
        row.append(button);
      }
      return row;
    }));
  }

  async function update(url, data, message) {
    if (saving) return;
    saving = true;
    revision++;
    stopPreview();
    try {
      const {words} = await postJSON(url, data);
      render(words);
      if (url === endpoint) form.reset();
      say("coach-word-status", message);
    } catch (error) { say("coach-word-status", error.message, true); }
    finally { saving = false; }
  }

  panel.addEventListener("toggle", async () => {
    if (!panel.open) { stopPreview(); return; }
    const current = revision;
    try {
      const {words} = await (await request(endpoint)).json();
      if (current === revision && !saving) render(words);
    } catch (error) { if (current === revision) say("coach-word-status", error.message, true); }
  });
  byId("talk-tools").addEventListener("close", stopPreview);
  byId("coach-voice-preset").addEventListener("change", () => {
    if (previewRequest) {
      stopPreview();
      say("coach-word-status", "");
    }
  });
  form.onsubmit = event => {
    event.preventDefault();
    update(endpoint, {word:word.value, spoken:spoken.value}, "Сохранено. Можно послушать произношение.");
  };
})();
