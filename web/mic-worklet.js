// Runs in an AudioContext created at 16 kHz (Chrome resamples the mic for us).
// Converts Float32 to PCM16 and posts ~20 ms frames to the main thread.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Int16Array(320); // 20 ms @ 16 kHz
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.frame[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n === this.frame.length) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Int16Array(320);
        this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor("mic-processor", MicProcessor);
