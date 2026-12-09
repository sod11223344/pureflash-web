// MP4/MOV video decoding by WebCodecs, sequential and without seeking: the sample table is read from the moov box, samples are fed in decode
// order from the key frame before the wanted start, frames come out in presentation order. Used by the editor's export; anything it cannot open
// (MKV/WebM, fragmented MP4, a codec the device cannot decode) falls back to a <video> element that is seeked.
import { view, boxes, child, findMoov, fourcc } from "./audio.js";

const hex = (n, w = 2) => n.toString(16).padStart(w, "0").toUpperCase();
function hevcCodec(b) {
  const idc = b[1] & 31, tier = (b[1] >> 5) & 1, space = ["", "A", "B", "C"][b[1] >> 6];
  let compat = 0; for (let i = 0; i < 4; i++) compat = (compat << 8 | b[2 + i]) >>> 0;
  let rev = 0; for (let i = 0; i < 32; i++) if (compat & (1 << i)) rev |= 1 << (31 - i); rev >>>= 0;
  const cons = [...b.slice(6, 12)]; while (cons.length && cons[cons.length - 1] === 0) cons.pop();
  return `hvc1.${space}${idc}.${rev.toString(16)}.${tier ? "H" : "L"}${b[12]}${cons.length ? "." + cons.map(x => hex(x)).join(".") : ".B0"}`;
}

export async function openVideo(file) {
  if (!/mp4|mov|m4v|quicktime/i.test((file.type || "") + file.name)) return null;
  const { moov: d } = await findMoov(file); if (!d) return null;
  const root = { s: 0, e: d.byteLength };
  let trak = null;
  for (const b of boxes(d, root.s, root.e)) if (b.type === "trak") { const hd = child(d, child(d, b, "mdia"), "hdlr"); if (hd && fourcc(d, hd.s + 8) === "vide") { trak = b; break; } }
  if (!trak) return null;
  const mdia = child(d, trak, "mdia"), mdhd = child(d, mdia, "mdhd"), stbl = child(d, child(d, mdia, "minf"), "stbl");
  const stsd = child(d, stbl, "stsd"), stts = child(d, stbl, "stts"), stsz = child(d, stbl, "stsz"), stsc = child(d, stbl, "stsc"), stco = child(d, stbl, "stco") || child(d, stbl, "co64");
  if (!stsd || !stts || !stsz || !stsc || !stco) return null;
  const ts = d.getUint8(mdhd.s) === 1 ? d.getUint32(mdhd.s + 20) : d.getUint32(mdhd.s + 12), n = x => d.getUint32(x);
  const e0 = stsd.s + 8, entry = fourcc(d, e0 + 4), size0 = n(e0), w = d.getUint16(e0 + 32), h = d.getUint16(e0 + 34);
  let codec = null, desc = null, hdr = false, depth = 8, par = 1, rot = 0;
  const tkhd = child(d, trak, "tkhd");
  if (tkhd) { const m = tkhd.s + (d.getUint8(tkhd.s) === 1 ? 52 : 40), a = d.getInt32(m) / 65536, b = d.getInt32(m + 4) / 65536; rot = Math.abs(b) > 0.5 ? (b > 0 ? 90 : 270) : a < -0.5 ? 180 : 0; }
  for (const b of boxes(d, e0 + 86, e0 + size0)) {
    if (b.type === "avcC") { desc = new Uint8Array(d.buffer.slice(d.byteOffset + b.s, d.byteOffset + b.e)); codec = `avc1.${hex(desc[1])}${hex(desc[2])}${hex(desc[3])}`; }
    else if (b.type === "hvcC") { desc = new Uint8Array(d.buffer.slice(d.byteOffset + b.s, d.byteOffset + b.e)); codec = hevcCodec(desc); depth = desc[17] & 7 ? (desc[17] & 7) + 8 : 8; }
    else if (b.type === "pasp") { const hs = d.getUint32(b.s), vs = d.getUint32(b.s + 4); if (hs && vs) par = hs / vs; }
    else if (b.type === "colr" && fourcc(d, b.s) === "nclx") { const tr = d.getUint16(b.s + 6); hdr = tr === 16 || tr === 18; }
  }
  if (!codec || !/^(avc|hvc|hev)/.test(entry)) return null;
  const cfg = { codec, description: desc, codedWidth: w, codedHeight: h };
  if (!globalThis.VideoDecoder || !(await VideoDecoder.isConfigSupported(cfg).catch(() => ({}))).supported) return null;
  const count = n(stsz.s + 8), constSize = n(stsz.s + 4), dts = new Float64Array(count), cts = new Float64Array(count);
  let k = 0, t = 0; for (let i = 0, c = n(stts.s + 4); i < c; i++) { const cn = n(stts.s + 8 + i * 8), dl = n(stts.s + 12 + i * 8); for (let j = 0; j < cn && k < count; j++, k++) { dts[k] = t; t += dl; } }
  const ctts = child(d, stbl, "ctts"); k = 0;
  if (ctts) for (let i = 0, c = n(ctts.s + 4); i < c; i++) { const cn = n(ctts.s + 8 + i * 8), off = d.getInt32(ctts.s + 12 + i * 8); for (let j = 0; j < cn && k < count; j++, k++) cts[k] = dts[k] + off; }
  else cts.set(dts);
  let shift = Infinity; for (let i = 0; i < count; i++) shift = Math.min(shift, cts[i]);
  const key = new Uint8Array(count), stss = child(d, stbl, "stss");
  if (stss) for (let i = 0, c = n(stss.s + 4); i < c; i++) key[n(stss.s + 8 + i * 4) - 1] = 1; else key.fill(1);
  const sizes = new Uint32Array(count); for (let i = 0; i < count; i++) sizes[i] = constSize || n(stsz.s + 12 + i * 4);
  const runs = []; for (let i = 0, c = n(stsc.s + 4); i < c; i++) runs.push([n(stsc.s + 8 + i * 12), n(stsc.s + 12 + i * 12)]);
  const chunks = n(stco.s + 4), big = stco.type === "co64", off = new Float64Array(count); let s = 0, r = 0;
  for (let c = 0; c < chunks && s < count; c++) {
    while (r + 1 < runs.length && runs[r + 1][0] <= c + 1) r++;
    let o = big ? n(stco.s + 8 + c * 8) * 2 ** 32 + n(stco.s + 12 + c * 8) : n(stco.s + 8 + c * 4);
    for (let j = 0; j < runs[r][1] && s < count; j++, s++) { off[s] = o; o += sizes[s]; }
  }
  return { cfg, ts, count, dts, cts, key, sizes, off, shift, w, h, par, rot, dw: Math.round(w * par), dh: h, hdr, depth, codec, duration: (Math.max(...cts.subarray(Math.max(0, count - 4))) - shift) / ts };
}

const sleep = ms => new Promise(r => setTimeout(r, ms));
export class VideoSource {
  constructor(file, info, from) {
    this.f = file; this.i = info; this.q = []; this.err = null; this.done = false; this.kind = "decoder";
    const us = from * info.ts + info.shift; let idx = 0; for (let i = 0; i < info.count; i++) if (info.cts[i] <= us) idx = i;   // sample at or before `from`
    while (idx > 0 && !info.key[idx]) idx--;
    this.di = idx; this.busy = false;
    this.dec = new VideoDecoder({ output: fr => this.q.push(fr), error: e => { this.err = e; } }); this.dec.configure(info.cfg);
  }
  async feed() {
    if (this.busy || this.di >= this.i.count) return; this.busy = true;
    try {
      const i = this.i, a = this.di; let b = a, end = i.off[a] + i.sizes[a];
      while (b + 1 < i.count && b - a < 15 && i.off[b + 1] === end && end - i.off[a] < 24e6) { b++; end += i.sizes[b]; }
      const buf = new Uint8Array(await this.f.slice(i.off[a], end).arrayBuffer());
      for (let k = a, p = 0; k <= b; k++) { this.dec.decode(new EncodedVideoChunk({ type: i.key[k] ? "key" : "delta", timestamp: Math.round((i.cts[k] - i.shift) * 1e6 / i.ts), data: buf.subarray(p, p + i.sizes[k]) })); p += i.sizes[k]; }
      this.di = b + 1;
      if (this.di >= i.count) { await this.dec.flush(); this.done = true; }
    } finally { this.busy = false; }
  }
  // the frame on screen at media time t (seconds): the last one whose timestamp is <= t
  async frameAt(t) {
    const us = t * 1e6, t0 = performance.now();
    for (;;) {
      if (this.err) throw this.err;
      while (this.q.length >= 2 && this.q[1].timestamp <= us) this.q.shift().close();
      if (this.q.length && !this.hdrChecked) { this.hdrChecked = true; const tr = this.q[0].colorSpace && this.q[0].colorSpace.transfer; this.i.hdr = this.i.hdr || tr === "pq" || tr === "hlg"; }
      if (this.q.length >= 2 || (this.done && this.q.length)) return { img: this.q[0], dw: this.i.dw, dh: this.i.dh, rot: this.i.rot };
      if (this.q.length < 8 && this.dec.decodeQueueSize < 24 && this.di < this.i.count) await this.feed(); else await sleep(2);
      if (performance.now() - t0 > 20000) throw new Error("decoder stalled");
    }
  }
  release() { for (const f of this.q) f.close(); this.q = []; try { this.dec.close(); } catch {} }
}

// fallback: a <video> element that is seeked for every frame
export class SeekSource {
  constructor(file) { this.kind = "seek"; this.v = document.createElement("video"); this.v.muted = true; this.v.preload = "auto"; this.v.playsInline = true; this.url = URL.createObjectURL(file); this.v.src = this.url; this.ready = new Promise((ok, bad) => { this.v.onloadedmetadata = ok; this.v.onerror = () => bad(new Error("cannot open " + file.name)); }); }
  async frameAt(t) {
    await this.ready; const v = this.v, want = Math.min(t, (v.duration || 1e9) - 0.001);
    if (Math.abs(v.currentTime - want) > 1 / 240) { v.currentTime = want; await new Promise(ok => { v.addEventListener("seeked", ok, { once: true }); setTimeout(ok, 3000); }); }
    return { img: v, dw: v.videoWidth, dh: v.videoHeight, rot: 0 };
  }
  release() { URL.revokeObjectURL(this.url); this.v.removeAttribute("src"); }
}
