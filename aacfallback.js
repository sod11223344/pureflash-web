// AAC encoder fallback for browsers whose WebCodecs has no AudioEncoder (older Safari/iOS).
// Runs FFmpeg's native AAC-LC encoder (compiled to WebAssembly by the Mediabunny project, MPL-2.0 wrapper + LGPL-2.1 FFmpeg, see vendor/aac) in a worker.
// Loaded only when needed. Same shape as AudioEncoder: configure / encode(AudioData) / flush / encodeQueueSize / close.
// output(data:Uint8Array, timestampUs, durationUs, meta) is called with raw AAC packets; meta.decoderConfig.description is the AudioSpecificConfig on the first one.
export class AacFallback {
  constructor({ output, error }) { this.output = output; this.error = error; this.id = 1; this.pending = new Map(); this.q = 0; this.buf = new Float32Array(1 << 16); this.n = 0; this.t0 = null; this.chain = Promise.resolve(); this.first = true; }
  async configure({ sampleRate, numberOfChannels, bitrate }) {
    this.sr = sampleRate; this.ch = numberOfChannels;
    this.w = new Worker(new URL("./vendor/aac/aac.worker.js", import.meta.url));
    this.w.onmessage = e => { const p = this.pending.get(e.data.id); if (!p) return; this.pending.delete(e.data.id); e.data.success ? p.ok(e.data.data) : p.no(e.data.error); };
    this.w.onerror = e => { const err = new Error(e.message || "AAC worker failed"); for (const p of this.pending.values()) p.no(err); this.pending.clear(); this.error?.(err); };
    const r = await this.cmd({ type: "init", data: { numberOfChannels, sampleRate, bitrate } });
    this.ctx = r.ctx; this.fs = r.frameSize; this.desc = new Uint8Array(r.extradata);
  }
  cmd(command, tr) { return new Promise((ok, no) => { const id = this.id++; this.pending.set(id, { ok, no }); this.w.postMessage({ id, command }, tr || []); }); }
  get encodeQueueSize() { return this.q; }
  emit(packets) {
    for (const p of packets) {
      const meta = this.first ? { decoderConfig: { codec: "mp4a.40.2", numberOfChannels: this.ch, sampleRate: this.sr, description: this.desc } } : undefined; this.first = false;
      // timestamps come from the packet count, not from the encoder's pts: the encoder's first packet is its priming delay (pts below zero), and clamping it made two packets
      // start at 0, i.e. a sample of zero length in the MP4 sample table, which Safari refuses to open. One packet = one frame = a strictly increasing, constant step.
      const k = this.k = (this.k ?? -1) + 1, fs = this.fs;
      this.output(new Uint8Array(p.encodedData), Math.round(k * fs / this.sr * 1e6), Math.round(fs / this.sr * 1e6), meta);
    }
  }
  // AudioData with format f32-planar (the editor's own); queued so frames are encoded in order
  encode(ad) {
    const n = ad.numberOfFrames, ch = this.ch, planes = [];
    for (let c = 0; c < ch; c++) { const a = new Float32Array(n); ad.copyTo(a, { planeIndex: c, format: "f32-planar" }); for (let i = 0; i < n; i++) { const v = a[i]; a[i] = v > 1 ? 1 : v < -1 ? -1 : v === v ? v : 0; } planes.push(a); }   // the encoder rejects NaN; clip stray peaks
    if (this.t0 === null) this.t0 = Math.round(ad.timestamp / 1e6 * this.sr);
    ad.close?.();
    this.q++;
    this.chain = this.chain.then(async () => {
      if ((this.n + n) * ch > this.buf.length) { let s = this.buf.length; while (s < (this.n + n) * ch) s *= 2; const b = new Float32Array(s); b.set(this.buf.subarray(0, this.n * ch)); this.buf = b; }
      for (let i = 0; i < n; i++) for (let c = 0; c < ch; c++) this.buf[(this.n + i) * ch + c] = planes[c][i];
      this.n += n; let used = 0;
      while (this.n - used >= this.fs) {
        const fr = this.buf.slice(used * ch, (used + this.fs) * ch); used += this.fs;
        const r = await this.cmd({ type: "encode", data: { ctx: this.ctx, audioData: fr.buffer, timestamp: this.t0 } }, [fr.buffer]); this.t0 += this.fs; this.emit(r.packets);
      }
      this.buf.copyWithin(0, used * ch, this.n * ch); this.n -= used;
    }).catch(e => { this.error?.(e); }).finally(() => { this.q--; });
  }
  async flush() {
    await this.chain;
    if (this.n > 0) { const ch = this.ch; this.buf.fill(0, this.n * ch, this.fs * ch); const fr = this.buf.slice(0, this.fs * ch); this.n = 0; const r = await this.cmd({ type: "encode", data: { ctx: this.ctx, audioData: fr.buffer, timestamp: this.t0 } }, [fr.buffer]); this.emit(r.packets); }
    const r = await this.cmd({ type: "flush", data: { ctx: this.ctx } }); this.emit(r.packets);
  }
  close() { try { this.w?.terminate(); } catch {} }
}
