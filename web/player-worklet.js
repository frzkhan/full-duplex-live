// Sample-accurate player for agent speech. Plays queued segments (one per TTS context) in order,
// reports its playhead, and on "stop" finishes the current word (never mid-syllable), fades out
// over ~10 ms ending exactly at the word boundary, and drops everything queued.
const FADE = 240; // 10 ms @ 24 kHz

class Segment {
  constructor(ctx) {
    this.ctx = ctx;
    this.chunks = [];
    this.chunkIdx = 0;
    this.chunkPos = 0;
    this.buffered = 0;   // samples received
    this.played = 0;     // samples output
    this.wordEnds = [];  // sample offsets of word ends, ascending
    this.ended = false;  // server sent audio_end
  }
  available() { return this.buffered - this.played; }
}

class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.stopTarget = null;  // sample offset in the current segment where we stop
    this.stopDrop = null;    // ctx ids to drop once stopped
    this.sinceReport = 0;
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  seg(ctx) {
    let s = this.queue.find((q) => q.ctx === ctx);
    if (!s) { s = new Segment(ctx); this.queue.push(s); }
    return s;
  }

  addWords(s, words) {
    for (const ms of words || []) s.wordEnds.push(Math.round((ms / 1000) * sampleRate));
  }

  onMessage(m) {
    if (m.type === "push") {
      const s = this.seg(m.ctx);
      s.chunks.push(m.samples);
      s.buffered += m.samples.length;
      this.addWords(s, m.words);
    } else if (m.type === "end") {
      const s = this.seg(m.ctx);
      this.addWords(s, m.words);
      s.ended = true;
    } else if (m.type === "stop") {
      this.requestStop();
    }
  }

  requestStop() {
    const cur = this.queue[0];
    if (!cur || cur.played === 0 && cur.available() === 0) {
      const ctx = cur ? cur.ctx : null;
      this.queue = [];
      this.port.postMessage({ type: "stopped", ctx, ms: 0 });
      return;
    }
    // First word boundary at or after the playhead; if we're inside the last (still open) word,
    // play to the end of what's buffered, which is exactly that word.
    let target = cur.wordEnds.find((w) => w >= cur.played);
    if (target === undefined) target = cur.buffered;
    target = Math.min(target, cur.played + Math.round(1.2 * sampleRate)); // hard cap
    this.stopTarget = Math.max(target, cur.played);
    this.stopDrop = new Set(this.queue.map((q) => q.ctx));
  }

  finishStop() {
    const cur = this.queue[0];
    const ms = cur ? (cur.played / sampleRate) * 1000 : 0;
    this.port.postMessage({ type: "stopped", ctx: cur ? cur.ctx : null, ms });
    this.queue = this.queue.filter((q) => !this.stopDrop.has(q.ctx));
    this.stopTarget = null;
    this.stopDrop = null;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length) {
      const cur = this.queue[0];
      if (!cur) break;
      if (this.stopTarget !== null && cur.played >= this.stopTarget) { this.finishStop(); continue; }
      if (cur.available() === 0) {
        if (cur.ended && this.stopTarget === null) {
          this.port.postMessage({ type: "played", ctx: cur.ctx, ms: (cur.played / sampleRate) * 1000 });
          this.queue.shift();
          continue;
        }
        if (this.stopTarget !== null && cur.ended) { this.finishStop(); continue; }
        break; // underrun: wait for more audio (playhead pauses, timings stay aligned)
      }
      const chunk = cur.chunks[cur.chunkIdx];
      let v = chunk[cur.chunkPos];
      if (this.stopTarget !== null) {
        const left = this.stopTarget - cur.played;
        if (left < FADE) v *= Math.max(0, left / FADE);
      }
      out[i++] = v;
      cur.played++;
      if (++cur.chunkPos >= chunk.length) { cur.chunkIdx++; cur.chunkPos = 0; }
    }
    for (; i < out.length; i++) out[i] = 0;
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);

    this.sinceReport += out.length;
    if (this.sinceReport >= sampleRate / 10 && this.queue[0]) {
      this.sinceReport = 0;
      const cur = this.queue[0];
      this.port.postMessage({ type: "playhead", ctx: cur.ctx, ms: (cur.played / sampleRate) * 1000 });
    }
    return true;
  }
}
registerProcessor("player-processor", PlayerProcessor);
