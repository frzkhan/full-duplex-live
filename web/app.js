const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const tl = new Timeline($("timeline"));

let ws, micCtx, playCtx, micNode, playerNode, stream, micAnalyser, playAnalyser;
let levelSource = null; // () => {user, agent}; real analysers or the preview simulation
let preview = null;     // running preview controller

// ------------------------------------------------------------------ render loop
function rms(analyser, buf) {
  analyser.getFloatTimeDomainData(buf);
  let s = 0;
  for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
  return Math.sqrt(s / buf.length);
}
const shape = (r) => Math.min(1, Math.pow(r * 5, 0.75)); // make quiet speech visible

// Sample levels on a fixed ~60 Hz clock (not tied to animation frames, which stall when the
// window is hidden or busy) so the waveform has no gaps; draw on animation frames.
setInterval(() => {
  if (!tl.running || !levelSource) return;
  const lv = levelSource();
  tl.pushLevel("user", lv.user);
  tl.pushLevel("agent", lv.agent);
}, 16);
function frame() { tl.draw(); requestAnimationFrame(frame); }
requestAnimationFrame(frame);

// ------------------------------------------------------------------ panels
function setState(s) {
  const el = $("state");
  el.className = `state ${s}`;
  el.querySelector("span").textContent = { listening: "listening", responding: "thinking", speaking: "speaking" }[s] || s;
}

function renderHistory(msgs) {
  $("history").innerHTML = msgs.map((m) => {
    let body = esc(m.content);
    if (m.role === "assistant" && m.content.endsWith("—")) body = esc(m.content.slice(0, -1)) + ` <span class="cut">✂ interrupted here</span>`;
    return `<div class="msg ${m.role}"><span class="role">${m.role === "user" ? "you" : "agent"}</span><span>${body}</span></div>`;
  }).join("");
  $("history").scrollTop = $("history").scrollHeight;
}

function logEvent(html) {
  const el = document.createElement("div");
  el.className = "ev";
  const s = tl.t0 ? (performance.now() - tl.t0) / 1000 : 0;
  el.innerHTML = `<span class="t">${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}</span>${html}`;
  $("events").prepend(el);
  while ($("events").children.length > 100) $("events").lastChild.remove();
}

// One marker/tag per user utterance, so a growing partial doesn't spam the timeline.
let lastDecisionUtterance = null, lastDecisionAction = null;

function onDecision(d) {
  const u = tl.live || tl.utterances[tl.utterances.length - 1];
  const sec = (d.since_onset_ms / 1000).toFixed(1);
  const kind = d.fast_path === "backchannel" || d.reason.includes("backchannel") ? "backchannel" : d.reason.includes("noise") ? "noise" : "listening";
  if (d.action === "yield") {
    tl.tagUser("yield", "interruption");
    if (!(lastDecisionUtterance === u && lastDecisionAction === "yield")) tl.marker("yield", `yield · ${sec}s`);
    $("stat-decision").textContent = `${sec}s`;
  } else if (d.action === "continue") {
    tl.tagUser("keep", kind === "listening" ? "backchannel" : kind);
    if (lastDecisionUtterance !== u) tl.marker("keep", "kept talking");
    $("stat-decision").textContent = `${sec}s`;
  }
  if (lastDecisionUtterance === u && lastDecisionAction === d.action && !d.final) return; // don't log repeats
  lastDecisionUtterance = u; lastDecisionAction = d.action;
  const probs = d.probs ? Object.entries(d.probs).filter(([, v]) => v > 0.01).map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(" · ") : "";
  const pill = d.action === "yield" ? `<span class="pill yield">yield</span>` : `<span class="pill keep">kept talking</span>`;
  const how = d.fast_path !== "none" ? "word list (instant)" : `decider ${d.decider_ms ?? "–"} ms`;
  logEvent(`${pill}“${esc(d.user)}”<div class="sub">${esc(d.reason)}${probs ? " · " + probs : ""}</div>
    <div class="sub">${how} · ${d.since_onset_ms} ms after you started speaking</div>`);
}

// Shared by the real call and the preview.
function onServer(m) {
  switch (m.type) {
    case "audio":
      tl.agentWords(m.ctx, m.words || [], { ack: !!m.ack });
      playerNode && playerNode.port.postMessage({ type: "push", ctx: m.ctx, samples: b64ToFloat32(m.pcm), words: (m.words || []).map((w) => w.e) });
      break;
    case "audio_end":
      tl.agentWords(m.ctx, m.words || []);
      playerNode && playerNode.port.postMessage({ type: "end", ctx: m.ctx, words: (m.words || []).map((w) => w.e) });
      break;
    case "stop_at_boundary":
      playerNode && playerNode.port.postMessage({ type: "stop" });
      break;
    case "state": setState(m.state); break;
    case "vad": m.speaking ? tl.userOnset(performance.now() - 120) : tl.userOffset(); break;
    case "partial": tl.userPartial(m.text); break;
    case "commit": tl.userCommit(m.text); break;
    case "decision": onDecision(m); break;
    case "yielded":
      logEvent(`<span class="pill yield">stopped</span>at a word boundary, ${m.since_onset_ms} ms after you started
        <div class="sub">heard: “${esc(m.spoken || "(nothing yet)")}”</div><div class="sub">not heard: “${esc((m.remainder || "").slice(0, 160))}”</div>`);
      break;
    case "overlap_end":
      if (/dropped/.test(m.result)) tl.tagUser("keep", /noise/.test(m.result) ? "noise" : "backchannel");
      break;
    case "ttfa": $("stat-ttfa").textContent = `${(m.ms / 1000).toFixed(1)}s`; break;
    case "history": renderHistory(m.messages); break;
    case "error": logEvent(`<span class="pill err">error</span>${esc(m.message)}`); break;
  }
}

// ------------------------------------------------------------------ real call
function b64ToFloat32(b64) {
  const bin = atob(b64), n = bin.length >> 1, out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    if (v >= 0x8000) v -= 0x10000;
    out[i] = v / 0x8000;
  }
  return out;
}

// Route playback through a local WebRTC loopback so Chrome's echo canceller treats it as a
// far-end reference. Use if the agent hears itself.
async function routeViaLoopback(node, ctx) {
  const dest = ctx.createMediaStreamDestination();
  node.connect(dest);
  const pc1 = new RTCPeerConnection(), pc2 = new RTCPeerConnection();
  pc1.onicecandidate = (e) => e.candidate && pc2.addIceCandidate(e.candidate);
  pc2.onicecandidate = (e) => e.candidate && pc1.addIceCandidate(e.candidate);
  const audio = new Audio();
  audio.autoplay = true;
  pc2.ontrack = (e) => { audio.srcObject = e.streams[0]; audio.play().catch(() => {}); };
  dest.stream.getTracks().forEach((t) => pc1.addTrack(t, dest.stream));
  const offer = await pc1.createOffer();
  await pc1.setLocalDescription(offer); await pc2.setRemoteDescription(offer);
  const answer = await pc2.createAnswer();
  await pc2.setLocalDescription(answer); await pc1.setRemoteDescription(answer);
}

async function loadConfig() {
  try {
    const cfg = await (await fetch("/config")).json();
    $("stat-cfg").textContent = `${cfg.decider} · yield ≥ ${cfg.yield_threshold}`;
    $("cfg-stat").title = `decider ${cfg.decider_model} · STT ${cfg.stt_model} · TTS ${cfg.tts_model} · safety net ${cfg.safety_net_ms} ms`;
    return cfg;
  } catch { return { missing: [] }; }
}

async function start() {
  stopPreview();
  tl.clear(); $("history").innerHTML = ""; $("events").innerHTML = "";
  $("start").disabled = true;
  const cfg = await loadConfig();
  if (cfg.missing && cfg.missing.length) {
    logEvent(`<span class="pill err">setup</span>Missing env vars: ${esc(cfg.missing.join(", "))}`);
    $("start").disabled = false;
    return;
  }
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  micCtx = new AudioContext({ sampleRate: 16000 });
  playCtx = new AudioContext({ sampleRate: 24000 });
  await micCtx.audioWorklet.addModule("/static/mic-worklet.js");
  await playCtx.audioWorklet.addModule("/static/player-worklet.js");

  const src = micCtx.createMediaStreamSource(stream);
  micNode = new AudioWorkletNode(micCtx, "mic-processor");
  micAnalyser = micCtx.createAnalyser(); micAnalyser.fftSize = 512;
  src.connect(micNode); src.connect(micAnalyser);

  playerNode = new AudioWorkletNode(playCtx, "player-processor", { outputChannelCount: [1] });
  playAnalyser = playCtx.createAnalyser(); playAnalyser.fftSize = 512;
  playerNode.connect(playAnalyser);
  if ($("loopback").checked) await routeViaLoopback(playerNode, playCtx);
  else playerNode.connect(playCtx.destination);

  const mb = new Float32Array(512), pb = new Float32Array(512);
  levelSource = () => ({ user: shape(rms(micAnalyser, mb)), agent: shape(rms(playAnalyser, pb)) });
  const outLatencyMs = () => ((playCtx.outputLatency || 0) + (playCtx.baseLatency || 0)) * 1000;

  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    tl.clear(); tl.start();
    $("stop").disabled = false;
  };
  ws.onclose = () => { setState("off"); tl.stop(); $("start").disabled = false; $("stop").disabled = true; };
  ws.onmessage = (e) => onServer(JSON.parse(e.data));

  micNode.port.onmessage = (e) => { if (ws.readyState === 1) ws.send(e.data); };
  playerNode.port.onmessage = (e) => {
    const m = e.data, heardAt = performance.now() + outLatencyMs();
    if (m.type === "playhead") tl.agentPlaying(m.ctx, m.ms, heardAt);
    if (m.type === "stopped" && m.ctx) tl.agentStop(m.ctx, m.ms, heardAt);
    if (ws.readyState === 1) ws.send(JSON.stringify(m));
  };
}

function stop() {
  ws && ws.close();
  stream && stream.getTracks().forEach((t) => t.stop());
  micCtx && micCtx.close();
  playCtx && playCtx.close();
  playerNode = null; levelSource = null;
  tl.stop();
  $("start").disabled = false; $("stop").disabled = true;
}

// ------------------------------------------------------------------ preview (simulated call)
// Drives the exact same UI with a scripted conversation: a question, a long answer, a
// backchannel the agent talks through, and a real interruption it yields to at a word boundary.
function wordTimings(text, startMs = 0) {
  const out = []; let t = startMs;
  for (const w of text.split(/\s+/).filter(Boolean)) {
    const d = 110 + 52 * w.replace(/[^\w]/g, "").length;
    out.push({ w, s: t, e: t + d });
    t += d + 45 + (/[.!?]$/.test(w) ? 260 : /[,—]$/.test(w) ? 120 : 0);
  }
  return out;
}

function startPreview() {
  stop();
  stopPreview();
  document.body.classList.add("preview");
  tl.clear(); tl.start();
  $("history").innerHTML = ""; $("events").innerHTML = "";
  $("stat-decision").textContent = "–"; $("stat-ttfa").textContent = "–"; $("stat-cfg").textContent = "simulated";
  const T = performance.now(), timers = [];
  const at = (ms, fn) => timers.push(setTimeout(fn, ms));
  const send = (m) => onServer(m);
  const userSpans = [], agentCtx = {};
  const noise = () => 0.6 + 0.4 * Math.random();

  levelSource = () => {
    const t = performance.now() - T;
    let user = 0.012 * Math.random(), agent = 0.008 * Math.random();
    for (const [a, b] of userSpans) if (t >= a && t <= b) user = (0.25 + 0.55 * Math.abs(Math.sin((t - a) / 95))) * noise();
    for (const c of Object.values(agentCtx)) {
      for (const w of c.words) {
        const s = c.start + w.s, e = c.start + w.e;
        if (c.stopAt != null && s >= c.stopAt) break;
        if (t >= s && t <= e) agent = (0.3 + 0.5 * Math.abs(Math.sin((t - s) / 70))) * noise();
      }
    }
    return { user, agent };
  };
  const history = [];
  const pushHistory = (role, content) => { history.push({ role, content }); send({ type: "history", messages: [...history] }); };

  function userSays(text, from, dur, partials, commitAfter = 650) {
    userSpans.push([from, from + dur]);
    at(from + 90, () => send({ type: "vad", speaking: true }));
    at(from + dur + 300, () => send({ type: "vad", speaking: false }));
    for (const [ms, p] of partials) at(from + ms, () => send({ type: "partial", text: p }));
    at(from + dur + commitAfter, () => send({ type: "commit", text }));
  }
  function agentSays(ctx, text, from, { ack = false } = {}) {
    const words = wordTimings(text);
    agentCtx[ctx] = { start: from, words, stopAt: null };
    at(from, () => { tl.agentWords(ctx, words, { ack }); tl.agentPlaying(ctx, 0, T + from); });
    return words;
  }
  function decision(user, action, reason, fast, onsetMs, extra = {}) {
    send({ type: "decision", user, action, reason, fast_path: fast, since_onset_ms: onsetMs, decider_ms: extra.decider_ms ?? null,
      probs: extra.probs ?? null, final: false, p_yield: null });
  }

  // 1) you ask a question
  at(0, () => setState("listening"));
  userSays("Can you explain how a credit score is calculated?", 700, 2400,
    [[1500, "Can you explain"], [2300, "Can you explain how a credit"], [2900, "Can you explain how a credit score is calculated?"]]);
  at(3800, () => { setState("responding"); pushHistory("user", "Can you explain how a credit score is calculated?"); });

  // 2) the agent answers
  const answer = "Sure. Your credit score is mostly driven by your payment history, so paying every bill on time matters the most. " +
    "Next comes how much of your available credit you are using, and keeping that under thirty percent really helps. " +
    "The length of your credit history counts too, along with your mix of accounts and how often you apply for new credit.";
  const A0 = 5100;
  const aw = agentSays("a", answer, A0);
  at(A0, () => { setState("speaking"); send({ type: "ttfa", ms: A0 - 3800 }); });

  // 3) you backchannel: "right, okay" -> the agent keeps talking
  userSays("Right, okay.", 9200, 750, [[1000, "Right, okay."]], 600);
  at(10200, () => decision("Right, okay.", "continue", "fast_path_backchannel", "backchannel", 1000));
  at(10600, () => send({ type: "overlap_end", result: "dropped: fast_path_backchannel" }));

  // 4) you ask something else mid-answer: decider says needs_response -> stop at the next word end
  const Q = "Wait, does checking my own score lower it?";
  const I0 = 15200;
  userSays(Q, I0, 2300, [[900, "Wait, does"], [1700, "Wait, does checking my own"], [2400, Q]], 700);
  const decideAt = I0 + 950;
  at(decideAt, () => decision("Wait, does", "yield", "fast_path_yield", "yield", 950));
  const playedMs = decideAt - A0;
  const stopWord = aw.find((w) => w.e >= playedMs) || aw[aw.length - 1];
  const stopAbs = A0 + stopWord.e;
  agentCtx.a.stopAt = stopAbs;
  const spoken = aw.filter((w) => w.e <= stopWord.e).map((w) => w.w).join(" ");
  const unheard = aw.filter((w) => w.e > stopWord.e).map((w) => w.w).join(" ");
  at(stopAbs, () => {
    tl.agentStop("a", stopWord.e, T + stopAbs);
    setState("listening");
    send({ type: "yielded", spoken, remainder: unheard, since_onset_ms: Math.round(stopAbs - I0) });
    history.push({ role: "assistant", content: spoken + "—" });
    send({ type: "history", messages: [...history] });
  });

  // 5) acknowledgment, then the answer, resuming what you didn't hear
  const C = I0 + 2300 + 700;
  at(C + 50, () => { setState("responding"); pushHistory("user", Q); });
  agentSays("ack", "Oh, sure—", C + 150, { ack: true });
  const reply = "No, checking your own score is a soft inquiry, so it never affects it. Only hard inquiries, like a lender " +
    "pulling your report for a loan, can lower it a little. As I was saying, keeping your usage under thirty percent really helps.";
  const B0 = C + 1500;
  const bw = agentSays("b", reply, B0);
  at(B0, () => setState("speaking"));

  // 6) a quick "mm-hmm" during the reply: ignored again
  userSays("mm-hmm", B0 + 4200, 500, [[850, "mm-hmm"]], 500);
  at(B0 + 4200 + 850, () => decision("mm-hmm", "continue", "fast_path_backchannel", "backchannel", 850));
  at(B0 + 4200 + 1000, () => send({ type: "overlap_end", result: "dropped: fast_path_backchannel" }));

  const endB = B0 + bw[bw.length - 1].e;
  at(endB + 200, () => { setState("listening"); pushHistory("assistant", "Oh, sure— " + reply); });
  at(endB + 6000, () => { setState("off"); });
  preview = { timers };
}

function stopPreview() {
  if (!preview) return;
  preview.timers.forEach(clearTimeout);
  preview = null;
  levelSource = null;
  document.body.classList.remove("preview");
}

// ------------------------------------------------------------------ controls
$("start").onclick = () => start().catch((e) => { logEvent(`<span class="pill err">error</span>${esc(e.message || e)}`); $("start").disabled = false; });
$("stop").onclick = () => { stopPreview(); stop(); };
$("reset").onclick = () => {
  ws && ws.readyState === 1 && ws.send(JSON.stringify({ type: "reset" }));
  tl.clear(); $("history").innerHTML = ""; $("events").innerHTML = "";
};
$("preview").onclick = startPreview;

if (new URLSearchParams(location.search).has("preview")) startPreview();
else loadConfig();
