// Lock-free streaming 24 kHz -> AudioContext.sampleRate AudioWorkletProcessor for Pokka v5 WASM/WebGPU
class PokkaPcmPlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.srcRate = (options.processorOptions && options.processorOptions.srcRate) || 24000;
    this.ratio = this.srcRate / sampleRate;
    this.queue = [];
    this.curChunk = null;
    this.curPos = 0.0;
    this.totalQueued = 0;
    this.playedSamples = 0.0;
    this.reportCounter = 0;
    this.drainId = null;

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (msg === "clear" || msg.type === "handoff") {
        if (msg.type === "handoff") {
          // totalQueued includes the whole current chunk, including samples already rendered.
          const remaining = Math.max(0, this.totalQueued - this.curPos);
          this.port.postMessage({ type: "handoff", id: msg.id, remaining });
        }
        this.queue = [];
        this.curChunk = null;
        this.curPos = 0.0;
        this.totalQueued = 0;
        this.playedSamples = 0.0;
        this.reportCounter = 0;
        this.drainId = null;
        return;
      }
      if (msg.type === "drain") {
        this.drainId = msg.id;
        return;
      }
      if (msg instanceof Float32Array && msg.length > 0) {
        this.queue.push(msg);
        this.totalQueued += msg.length;
      }
    };
  }

  _nextSample() {
    while (!this.curChunk || this.curPos >= this.curChunk.length) {
      if (this.curChunk) {
        this.curPos -= this.curChunk.length;
        this.totalQueued -= this.curChunk.length;
      }
      if (this.queue.length === 0) {
        this.curChunk = null;
        this.curPos = 0.0;
        return 0.0;
      }
      this.curChunk = this.queue.shift();
    }
    const idx = Math.floor(this.curPos);
    const frac = this.curPos - idx;
    const s0 = this.curChunk[idx];
    let s1 = s0;
    if (idx + 1 < this.curChunk.length) {
      s1 = this.curChunk[idx + 1];
    } else if (this.queue.length > 0) {
      s1 = this.queue[0][0];
    }
    this.curPos += this.ratio;
    this.playedSamples += this.ratio;
    return s0 + (s1 - s0) * frac;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    const before = this.playedSamples;
    for (let i = 0; i < out.length; i++) {
      out[i] = this._nextSample();
    }
    if (this.playedSamples > before) {
      this.reportCounter += 1;
      if (this.reportCounter >= 8) {
        this.reportCounter = 0;
        this.port.postMessage({ type: "time", played: this.playedSamples });
      }
    }
    // A gap between chunks is only final once synthesis has marked the end.
    if (this.drainId !== null && this.totalQueued === 0) {
      this.port.postMessage({ type: "time", played: this.playedSamples });
      this.port.postMessage({ type: "drained", id: this.drainId });
      this.drainId = null;
    }
    return true;
  }
}

registerProcessor("pokka-pcm-player", PokkaPcmPlayer);
