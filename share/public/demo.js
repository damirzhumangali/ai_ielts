"use strict";
const el = id => document.getElementById(id);
const history = [];
let context, playing, sequence = 0, pending = false, recorder, micStarting = false;
const status = text => { el("status").textContent = text; };
function audioContext() {
  context ||= new AudioContext();
  return context.resume().then(() => context);
}
function stopVoice() {
  sequence++;
  if (playing) playing.stop();
  playing = null;
  el("face").dataset.phase = "idle";
}
async function post(path, body, type = "application/json") {
  const response = await fetch("/api/" + path, {method:"POST", headers:{"Content-Type":type},
    body:type === "application/json" ? JSON.stringify(body) : body});
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw Error(detail?.error || "Сэм сейчас недоступен. Попробуй позже или послушай пример ниже.");
  }
  return response;
}
async function speak(text, tone) {
  stopVoice();
  const id = sequence;
  try {
    const ctx = await audioContext();
    const pieces = text.match(/[^.!?…]+(?:[.!?…]+|$)|[.!?…]+/gu) || [text];
    const chunks = pieces.flatMap(piece => piece.trim().match(/.{1,500}(?:\s|$)|.{1,500}/gsu) || []);
    for (const chunk of chunks) {
      if (id !== sequence) return;
      status("Готовлю голос…");
      const response = await post("voice", {text:chunk.trim(), tone});
      const buffer = await ctx.decodeAudioData(await response.arrayBuffer());
      if (id !== sequence) return;
      playing = ctx.createBufferSource();
      playing.buffer = buffer;
      playing.connect(ctx.destination);
      el("face").dataset.phase = "speaking";
      status("Сэм говорит…");
      await new Promise(resolve => { playing.onended = resolve; playing.start(); });
    }
    if (id === sequence) { playing = null; status(""); el("face").dataset.phase = "idle"; }
  } catch (e) { if (id === sequence) status(e.message); }
}
function line(name, text, tone) {
  const article = document.createElement("article");
  const who = document.createElement("b");
  who.textContent = name;
  article.append(who, document.createTextNode(text));
  if (tone) {
    const replay = document.createElement("button");
    replay.type = "button"; replay.textContent = "Послушать";
    replay.onclick = () => speak(text, tone);
    article.append(document.createElement("br"), replay);
  }
  el("messages").append(article);
  el("messages").scrollTop = el("messages").scrollHeight;
}
async function send() {
  const text = el("entry").value.trim();
  if (!text || pending || recorder || micStarting) return;
  pending = true; stopVoice();
  if (el("speak").checked) audioContext().catch(() => {});
  el("send").disabled = el("mic").disabled = true;
  el("entry").value = ""; line("Ты", text); status("Сэм думает…");
  try {
    const result = await (await post("chat", {text, history:history.slice(-8), edgy:el("edgy").checked})).json();
    history.push({role:"user", content:text}, {role:"assistant", content:result.text.slice(0,1200)});
    line("Сэм", result.text, result.tone);
    status("");
    if (el("speak").checked) void speak(result.text, result.tone);
  } catch (e) { status(e.message); if (!el("entry").value) el("entry").value = text; }
  finally { pending = false; el("send").disabled = el("mic").disabled = false; }
}
el("form").onsubmit = e => { e.preventDefault(); void send(); };
el("entry").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); void send(); }
};
el("speak").onchange = () => { if (!el("speak").checked) { stopVoice(); status(""); } };
async function encodeWav(blob) {
  const decoded = await context.decodeAudioData(await blob.arrayBuffer());
  const offline = new OfflineAudioContext(1, Math.ceil(Math.min(45,decoded.duration)*16000),16000);
  const src = offline.createBufferSource();
  src.buffer = decoded; src.connect(offline.destination); src.start();
  const data = (await offline.startRendering()).getChannelData(0);
  const view = new DataView(new ArrayBuffer(44 + data.length*2));
  const tag = (at,s) => [...s].forEach((c,i) => view.setUint8(at+i,c.charCodeAt(0)));
  tag(0,"RIFF"); view.setUint32(4,view.byteLength-8,true); tag(8,"WAVE"); tag(12,"fmt ");
  view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,16000,true); view.setUint32(28,32000,true); view.setUint16(32,2,true);
  view.setUint16(34,16,true); tag(36,"data"); view.setUint32(40,data.length*2,true);
  data.forEach((v,i) => view.setInt16(44+i*2,Math.round(Math.max(-1,Math.min(1,v))*32767),true));
  return view.buffer;
}
el("mic").onclick = async () => {
  if (recorder?.state === "recording") { recorder.stop(); return; }
  if (pending || micStarting || recorder) return;
  stopVoice(); micStarting = true;
  let stream;
  try {
    await audioContext();
    stream = await navigator.mediaDevices.getUserMedia({audio:true});
    const rec = new MediaRecorder(stream);
    recorder = rec;
    const chunks = [];
    rec.ondataavailable = e => { if(e.data.size) chunks.push(e.data); };
    const timer = setTimeout(() => { if(rec.state === "recording") rec.stop(); },44000);
    rec.onstop = async () => {
      clearTimeout(timer); stream.getTracks().forEach(t => t.stop());
      el("mic").disabled = true; el("mic").textContent = "Микрофон"; status("Распознаю речь…");
      try {
        const wav = await encodeWav(new Blob(chunks,{type:rec.mimeType}));
        const result = await (await post("listen",wav,"audio/wav")).json();
        const heard = (result.text || "").trim();
        if (heard) { el("entry").value = heard.slice(0,1200); recorder = null; await send(); }
        else status("Речь не распознана. Попробуй ещё раз.");
      } catch(e) { status(e.message); }
      finally { recorder = null; el("send").disabled = el("mic").disabled = false; }
    };
    rec.start(); el("send").disabled = true; el("mic").textContent = "Закончить запись";
    status("Говори, затем нажми «Закончить запись».");
  } catch(e) {
    stream?.getTracks().forEach(t => t.stop()); recorder = null;
    status("Микрофон недоступен. Проверь разрешение браузера или напиши сообщение.");
  } finally { micStarting = false; }
};
