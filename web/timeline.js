// Two-lane live timeline: your mic and the agent's voice on one shared, continuously scrolling
// clock, each with its waveform and transcript. "Now" is the right edge; everything slides left.
// Agent words appear only as they're actually played, so a stop at a word boundary shows
// exactly what the listener heard.
(function () {
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  class Timeline {
    constructor(canvas, { pxPerSec = 120, gutter = 96, nowPad = 36 } = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.pps = pxPerSec;
      this.gutter = gutter;
      this.nowPad = nowPad;
      this.t0 = null; // wall-clock start of the call (performance.now())
      this.levels = { user: [], agent: [] };
      this.utterances = []; // {t0, t1, text, final, tag, tagLabel}
      this.live = null; // current (uncommitted) user utterance
      this.agentCtx = new Map(); // ctx -> {start, words: [{w,s,e}], stopMs, ack}
      this.markers = []; // {t, kind, label}
      this.running = false;
      this.colors = { you: css("--you"), agent: css("--agent"), keep: css("--keep"), yield: css("--yield"),
        stop: css("--stop"), fg: css("--fg"), mute: css("--mute"), dim: css("--dim"), line: css("--line"), panel: css("--panel") };
      new ResizeObserver(() => this.resize()).observe(canvas);
      this.resize();
    }

    // ---- geometry
    resize() {
      const dpr = window.devicePixelRatio || 1;
      const r = this.canvas.getBoundingClientRect();
      this.w = r.width; this.h = r.height;
      this.canvas.width = Math.round(r.width * dpr);
      this.canvas.height = Math.round(r.height * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const axis = 26, laneH = (this.h - axis - 6) / 2;
      this.lanes = {
        user: { top: axis, h: laneH, waveH: laneH * 0.58 },
        agent: { top: axis + laneH, h: laneH, waveH: laneH * 0.58 },
      };
      const place = (id, lane) => {
        const el = document.getElementById(id);
        if (el) el.style.top = `${lane.top + lane.waveH / 2 - 16}px`;
      };
      place("label-you", this.lanes.user);
      place("label-agent", this.lanes.agent);
    }

    now() { return performance.now(); }
    x(t) { return this.w - this.nowPad - ((this.now() - t) / 1000) * this.pps; }
    windowMs() { return ((this.w - this.gutter - this.nowPad) / this.pps) * 1000; }

    // ---- data in
    start() { this.t0 = this.now(); this.running = true; }
    stop() { this.running = false; }
    clear() {
      this.levels = { user: [], agent: [] }; this.utterances = []; this.live = null;
      this.agentCtx.clear(); this.markers = [];
    }
    pushLevel(lane, v, t = this.now()) { this.levels[lane].push({ t, v }); }

    userOnset(t = this.now()) {
      if (this.live) return;
      this.live = { t0: t, t1: null, text: "", final: false, tag: null };
      this.utterances.push(this.live);
    }
    userOffset(t = this.now()) { if (this.live) this.live.t1 = t; }
    userPartial(text, t = this.now()) {
      if (!text) return;
      if (!this.live) this.userOnset(t - 900); // partials lag speech; anchor a little earlier
      this.live.text = text;
    }
    userCommit(text, t = this.now()) {
      if (!this.live) { if (!text) return; this.userOnset(t - 1500); }
      const u = this.live;
      if (text) u.text = text;
      u.final = true;
      if (!u.t1) u.t1 = t;
      if (!u.text) this.utterances.splice(this.utterances.indexOf(u), 1);
      this.live = null;
      return u;
    }
    tagUser(kind, label) {
      const u = this.live || this.utterances[this.utterances.length - 1];
      if (u) { u.tag = kind; u.tagLabel = label; }
    }

    agentPlaying(ctx, ms, t = this.now()) {
      // Map context-relative audio time to wall clock from the player's playhead.
      const c = this.agentCtx.get(ctx) || this._newCtx(ctx);
      if (c.stopMs == null) c.start = t - ms;
    }
    agentWords(ctx, words, { ack = false } = {}) {
      const c = this.agentCtx.get(ctx) || this._newCtx(ctx);
      c.ack = c.ack || ack;
      c.words.push(...words);
    }
    agentStop(ctx, ms, t = this.now()) {
      const c = this.agentCtx.get(ctx);
      if (c) { c.stopMs = ms; if (c.start == null) c.start = t - ms; }
      this.marker("stop", "stopped here", t);
    }
    marker(kind, label, t = this.now()) { this.markers.push({ t, kind, label }); }
    _newCtx(ctx) { const c = { start: null, words: [], stopMs: null, ack: false }; this.agentCtx.set(ctx, c); return c; }

    // ---- draw
    draw() {
      const g = this.ctx, C = this.colors, now = this.now();
      g.clearRect(0, 0, this.w, this.h);
      this._prune(now);
      this._axis(g, now);
      for (const lane of ["user", "agent"]) {
        const L = this.lanes[lane];
        g.strokeStyle = C.line; g.lineWidth = 1;
        g.beginPath(); g.moveTo(this.gutter, L.top + L.waveH / 2); g.lineTo(this.w, L.top + L.waveH / 2); g.stroke();
      }
      g.beginPath(); g.moveTo(0, this.lanes.agent.top); g.lineTo(this.w, this.lanes.agent.top); g.strokeStyle = C.line; g.stroke();

      this._speechBands(g, now);
      this._wave(g, "user", C.you);
      this._wave(g, "agent", C.agent);
      this._userText(g, now);
      this._agentText(g, now);
      this._markers(g);

      // now line + fade on the left so content slides out softly
      const nx = this.w - this.nowPad;
      g.strokeStyle = "rgba(255,255,255,.18)"; g.setLineDash([2, 4]);
      g.beginPath(); g.moveTo(nx, 22); g.lineTo(nx, this.h); g.stroke(); g.setLineDash([]);
      g.fillStyle = C.mute; g.font = "11px ui-sans-serif, system-ui"; g.textAlign = "center";
      g.fillText("now", nx, 15); g.textAlign = "left";
      const grad = g.createLinearGradient(this.gutter - 10, 0, this.gutter + 60, 0);
      grad.addColorStop(0, C.panel); grad.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = grad; g.fillRect(0, 22, this.gutter + 60, this.h);
      g.fillStyle = C.panel; g.fillRect(0, 22, this.gutter - 10, this.h);
    }

    _prune(now) {
      const cutoff = now - this.windowMs() - 3000;
      for (const k of ["user", "agent"]) {
        const a = this.levels[k]; let i = 0; while (i < a.length && a[i].t < cutoff) i++; if (i) a.splice(0, i);
      }
      this.markers = this.markers.filter((m) => m.t > cutoff);
      this.utterances = this.utterances.filter((u) => u === this.live || (u.t1 || now) > cutoff - 10000);
      for (const [k, c] of this.agentCtx) {
        const last = c.words.length ? c.start + c.words[c.words.length - 1].e : c.start;
        if (c.start != null && last < cutoff - 10000) this.agentCtx.delete(k);
      }
    }

    _axis(g, now) {
      if (this.t0 == null) return;
      g.font = "11px ui-sans-serif, system-ui"; g.fillStyle = this.colors.dim; g.strokeStyle = this.colors.line;
      const first = Math.floor((now - this.windowMs() - this.t0) / 1000);
      for (let s = Math.max(0, first); s <= (now - this.t0) / 1000; s++) {
        const x = this.x(this.t0 + s * 1000);
        if (x < this.gutter) continue;
        g.globalAlpha = s % 5 === 0 ? 0.9 : 0.35;
        g.beginPath(); g.moveTo(x, 22); g.lineTo(x, this.h); g.stroke();
        if (s % 5 === 0 && x < this.w - this.nowPad - 44) g.fillText(`${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`, x + 4, 15);
      }
      g.globalAlpha = 1;
    }

    _speechBands(g, now) {
      const L = this.lanes.user;
      for (const u of this.utterances) {
        const x0 = Math.max(this.gutter, this.x(u.t0)), x1 = this.x(u.t1 || now);
        if (x1 < this.gutter) continue;
        const col = u.tag === "keep" ? this.colors.keep : u.tag === "yield" ? this.colors.yield : this.colors.you;
        g.fillStyle = col; g.globalAlpha = 0.07;
        g.fillRect(x0, L.top + 4, Math.max(2, x1 - x0), L.h - 8);
        g.globalAlpha = 1;
      }
    }

    _wave(g, lane, color) {
      const L = this.lanes[lane], mid = L.top + L.waveH / 2, pts = this.levels[lane];
      const bw = Math.max(1.5, this.pps / 60 - 0.6);
      g.fillStyle = color;
      for (const p of pts) {
        const x = this.x(p.t);
        if (x < this.gutter - 4 || x > this.w) continue;
        const v = Math.min(1, p.v);
        const hh = Math.max(1, v * (L.waveH / 2 - 6));
        g.globalAlpha = 0.35 + 0.65 * Math.min(1, v * 2.5);
        g.fillRect(x - bw / 2, mid - hh, bw, hh * 2);
      }
      g.globalAlpha = 1;
    }

    _chip(g, x, y, text, color, maxW) {
      g.font = "600 10.5px ui-sans-serif, system-ui";
      let w = g.measureText(text).width + 12;
      if (maxW && w > maxW) w = maxW;
      g.fillStyle = color; g.globalAlpha = 0.16;
      this._round(g, x, y - 11, w, 16, 8); g.fill();
      g.globalAlpha = 1; g.fillStyle = color;
      g.save(); g.beginPath(); g.rect(x, y - 12, w, 18); g.clip();
      g.fillText(text, x + 6, y + 1); g.restore();
      return w;
    }
    _round(g, x, y, w, h, r) {
      g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
      g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
    }

    _clipText(g, text, maxW) {
      if (g.measureText(text).width <= maxW) return text;
      let lo = 0, hi = text.length;
      while (lo < hi) { const m = (lo + hi + 1) >> 1; if (g.measureText(text.slice(0, m) + "…").width <= maxW) lo = m; else hi = m - 1; }
      return text.slice(0, lo) + "…";
    }

    _userText(g, now) {
      const L = this.lanes.user, y = L.top + L.waveH + 22;
      const items = this.utterances.filter((u) => u.text);
      for (let i = 0; i < items.length; i++) {
        const u = items[i];
        if (this.x(u.t1 || now) < this.gutter) continue; // its speech has scrolled out
        const x = Math.max(this.gutter + 4, this.x(u.t0));
        const nextX = i + 1 < items.length ? this.x(items[i + 1].t0) - 10 : this.w - 8;
        if (nextX < this.gutter) continue;
        let cx = x;
        if (u.tag) {
          const col = u.tag === "keep" ? this.colors.keep : this.colors.yield;
          cx += this._chip(g, x, y, u.tagLabel || u.tag, col) + 6;
        }
        g.font = `${u.final ? "" : "italic "}14px ui-sans-serif, system-ui`;
        g.fillStyle = u.final ? this.colors.fg : this.colors.mute;
        const shown = this._clipText(g, u.text + (u.final ? "" : " …"), Math.max(20, nextX - cx));
        g.fillText(shown, cx, y + 1);
      }
    }

    _agentText(g, now) {
      const L = this.lanes.agent, y = L.top + L.waveH + 22;
      let lastRight = -Infinity;
      const ctxs = [...this.agentCtx.values()].filter((c) => c.start != null).sort((a, b) => a.start - b.start);
      for (const c of ctxs) {
        for (const w of c.words) {
          const ws = c.start + w.s;
          if (ws > now) break; // not spoken yet
          if (c.stopMs != null && w.s >= c.stopMs) break; // cut off: never heard
          const speaking = now < c.start + w.e;
          g.font = `${c.ack ? "italic " : ""}${speaking ? "600 " : ""}14px ui-sans-serif, system-ui`;
          const tw = g.measureText(w.w).width;
          const nx = this.x(ws);
          if (nx + tw < this.gutter) continue; // scrolled out: takes no space
          const x = Math.max(nx, lastRight + 4); // nudge right only to avoid overlapping a neighbour
          lastRight = x + tw;
          g.fillStyle = speaking ? "#ffffff" : this.colors.agent;
          g.globalAlpha = speaking ? 1 : 0.85;
          g.fillText(w.w, x, y + 1);
          g.globalAlpha = 1;
        }
      }
    }

    _markers(g) {
      const top = this.lanes.user.top, bottom = this.h;
      for (const m of this.markers) {
        const x = this.x(m.t);
        if (x < this.gutter) continue;
        const col = this.colors[m.kind] || this.colors.mute;
        if (m.kind === "stop") {
          const A = this.lanes.agent;
          g.strokeStyle = col; g.lineWidth = 2;
          g.beginPath(); g.moveTo(x, A.top + 6); g.lineTo(x, A.top + A.waveH - 4); g.stroke(); g.lineWidth = 1;
          this._chip(g, x + 6, A.top + 16, `■ ${m.label}`, col);
          continue;
        }
        g.strokeStyle = col; g.globalAlpha = 0.7; g.setLineDash([3, 3]);
        g.beginPath(); g.moveTo(x, top + 4); g.lineTo(x, bottom - 4); g.stroke();
        g.setLineDash([]); g.globalAlpha = 1;
        this._chip(g, x + 6, top + 16, m.label, col);
      }
    }
  }

  window.Timeline = Timeline;
})();
