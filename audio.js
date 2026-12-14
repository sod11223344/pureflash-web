// Sound out of a media file without reading the whole file: MP4/MOV/M4A are opened box by box (File.slice), only the part
// asked for is read, AAC frames are wrapped in ADTS and decoded by the browser (decodeAudioData, then WebCodecs as a second way).
// MKV/WebM is read the same way (mkv.js). Opus, Vorbis, FLAC and MP3 go to the browser's WebCodecs; AC-3 and E-AC-3 (Dolby, which
// browsers do not decode) go to a small WebAssembly decoder loaded only when such a track is met (vendor/ac3).
// WAV is cut from its PCM bytes. Everything else (MP3, Ogg, ...) falls back to decoding the file whole, within a size limit.
import { log, StageError } from "./log.js";
import { lang } from "./i18n.js";
import { openMkv, packets as mkvPackets, pickTrack, kindOf } from "./mkv.js";

const RATE = 48000, WHOLE_LIMIT = 120 * 2 ** 20;
const ar = lang() === "ar";
const say = (a, e) => (ar ? a : e);
export const fourcc = (d, o) => String.fromCharCode(d.getUint8(o), d.getUint8(o + 1), d.getUint8(o + 2), d.getUint8(o + 3));
const CHN = { 0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 8, 11: 7, 12: 8, 14: 8 };   // AAC channelConfiguration -> channel count
const RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

export async function view(file, pos, len) {
  try { return new DataView(await file.slice(pos, pos + len).arrayBuffer()); }
  catch (e) { throw new StageError("read", say("تعذّرت قراءة الملف من التخزين", "The file could not be read"), e); }
}

export function* boxes(d, s, e) {
  let p = s;
  while (p + 8 <= e) {
    let size = d.getUint32(p), head = 8;
    const type = fourcc(d, p + 4);
    if (size === 1) { size = d.getUint32(p + 8) * 2 ** 32 + d.getUint32(p + 12); head = 16; } else if (size === 0) size = e - p;
    if (size < head || p + size > e) return;
    yield { type, s: p + head, e: p + size };
    p += size;
  }
}
export const child = (d, b, type) => { if (b) for (const c of boxes(d, b.s, b.e)) if (c.type === type) return c; return null; };

export async function findMoov(file) {
  let pos = 0; const tops = [];
  while (pos + 8 <= file.size && tops.length < 64) {
    const d = await view(file, pos, 16);
    let size = d.getUint32(0), head = 8;
    const type = fourcc(d, 4);
    if (size === 1) { size = d.getUint32(8) * 2 ** 32 + d.getUint32(12); head = 16; } else if (size === 0) size = file.size - pos;
    if (size < head) break;
    tops.push(type);
    if (type === "moov") {
      if (size > 256 * 2 ** 20) throw new StageError("container", say("جدول الملف أكبر من المسموح", "The file index is too large"));
      return { moov: await view(file, pos + head, size - head), tops };
    }
    pos += size;
  }
  return { moov: null, tops };
}

function parseEsds(d, s, e) {
  let p = s + 4, oti = null, asc = null;
  const len = () => { let l = 0; for (let i = 0; i < 4; i++) { const b = d.getUint8(p++); l = (l << 7) | (b & 0x7f); if (!(b & 0x80)) break; } return l; };
  while (p < e) {
    const tag = d.getUint8(p++), l = len(), end = p + l;
    if (tag === 3) { p += 2; const f = d.getUint8(p++); if (f & 0x80) p += 2; if (f & 0x40) p += 1 + d.getUint8(p); if (f & 0x20) p += 2; }
    else if (tag === 4) { oti = d.getUint8(p); p += 13; }
    else if (tag === 5) { asc = new Uint8Array(d.buffer, d.byteOffset + p, l); p = end; }
    else p = end;
  }
  return { oti, asc };
}

function parseAsc(a) {
  let bit = 0;
  const read = n => { let v = 0; for (let i = 0; i < n; i++) { v = v * 2 + ((a[bit >> 3] >> (7 - (bit & 7))) & 1); bit++; } return v; };
  let ot = read(5); if (ot === 31) ot = 32 + read(6);
  const fi = read(4); if (fi === 15) read(24);
  return { ot, fi, ch: read(4) };
}

function parseTrack(d, trak) {
  const mdia = child(d, trak, "mdia"), hdlr = child(d, mdia, "hdlr");
  if (!hdlr || fourcc(d, hdlr.s + 8) !== "soun") return null;
  const mdhd = child(d, mdia, "mdhd"), stbl = child(d, child(d, mdia, "minf"), "stbl");
  const stsd = child(d, stbl, "stsd"), stts = child(d, stbl, "stts"), stsz = child(d, stbl, "stsz"), stsc = child(d, stbl, "stsc");
  const stco = child(d, stbl, "stco") || child(d, stbl, "co64");
  if (!mdhd || !stsd || !stts || !stsz || !stsc || !stco) throw new StageError("container", say("الملف لا يحوي جدول عينات صوتية (ربما فيديو مجزأ fMP4)", "No audio sample table (fragmented MP4?)"));
  const v = d.getUint8(mdhd.s), timescale = v === 1 ? d.getUint32(mdhd.s + 20) : d.getUint32(mdhd.s + 12);
  const e0 = stsd.s + 8, format = fourcc(d, e0 + 4), ver = d.getUint16(e0 + 16);
  const trk = { format, timescale, channels: d.getUint16(e0 + 24), bits: d.getUint16(e0 + 26), rate: d.getUint16(e0 + 32), ver };
  const esize = d.getUint32(e0);
  const scan = (s, e) => { for (const b of boxes(d, s, e)) { if (b.type === "esds") return b; if (b.type === "wave") { const r = scan(b.s, b.e); if (r) return r; } } return null; };
  const es = ver < 2 ? scan(e0 + 36 + (ver === 1 ? 16 : 0), e0 + esize) : null;
  if (es) { const { oti, asc } = parseEsds(d, es.s, es.e); trk.oti = oti; if (asc) { trk.asc = new Uint8Array(asc); trk.cfg = parseAsc(trk.asc); } }
  if (ver < 2) for (const b of boxes(d, e0 + 36 + (ver === 1 ? 16 : 0), e0 + esize)) if (b.type === "dOps" || b.type === "dfLa") trk[b.type] = new Uint8Array(d.buffer.slice(d.byteOffset + b.s, d.byteOffset + b.e));
  const n = x => d.getUint32(x);
  trk.stts = []; for (let i = 0, c = n(stts.s + 4); i < c; i++) trk.stts.push([n(stts.s + 8 + i * 8), n(stts.s + 12 + i * 8)]);
  trk.constSize = n(stsz.s + 4); trk.count = n(stsz.s + 8);
  if (!trk.constSize) { trk.sizes = new Uint32Array(trk.count); for (let i = 0; i < trk.count; i++) trk.sizes[i] = n(stsz.s + 12 + i * 4); }
  const runs = []; for (let i = 0, c = n(stsc.s + 4); i < c; i++) runs.push([n(stsc.s + 8 + i * 12), n(stsc.s + 12 + i * 12)]);
  const chunks = n(stco.s + 4), big = stco.type === "co64";
  trk.chunkOff = new Float64Array(chunks); trk.chunkFirst = new Float64Array(chunks); trk.chunkLen = new Uint32Array(chunks);
  for (let i = 0; i < chunks; i++) trk.chunkOff[i] = big ? n(stco.s + 8 + i * 8) * 2 ** 32 + n(stco.s + 12 + i * 8) : n(stco.s + 8 + i * 4);
  let first = 0, r = 0;
  for (let c = 0; c < chunks; c++) {
    while (r + 1 < runs.length && runs[r + 1][0] <= c + 1) r++;
    trk.chunkFirst[c] = first; trk.chunkLen[c] = runs[r][1]; first += runs[r][1];
  }
  return trk;
}

// sample index (and its decode time) at a media time in track units
function sampleAt(trk, time) {
  let t = 0, s = 0;
  for (const [count, delta] of trk.stts) {
    if (time < t + count * delta) { const k = Math.floor((time - t) / delta); return { i: s + k, dts: t + k * delta }; }
    t += count * delta; s += count;
  }
  const last = trk.stts[trk.stts.length - 1]; return { i: Math.max(0, trk.count - 1), dts: t - (last ? last[1] : 0) };
}

function dtsOf(trk, idx) {
  let t = 0, s = 0;
  for (const [count, delta] of trk.stts) { if (idx < s + count) return t + (idx - s) * delta; t += count * delta; s += count; }
  return t;
}

// byte runs (one per chunk) holding samples [i0, i1)
function runs(trk, i0, i1) {
  const out = [];
  let lo = 0, hi = trk.chunkFirst.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (trk.chunkFirst[mid] <= i0) lo = mid; else hi = mid - 1; }
  for (let c = lo; c < trk.chunkFirst.length && trk.chunkFirst[c] < i1; c++) {
    const first = trk.chunkFirst[c], a = Math.max(i0, first), b = Math.min(i1, first + trk.chunkLen[c]);
    if (b <= a) continue;
    let off = trk.chunkOff[c], len = 0;
    if (trk.sizes) { for (let k = first; k < a; k++) off += trk.sizes[k]; for (let k = a; k < b; k++) len += trk.sizes[k]; }
    else { off += (a - first) * trk.constSize; len = (b - a) * trk.constSize; }
    out.push({ off, len, a, b });
  }
  return out;
}

const adts = (cfg, size) => {
  const ot = cfg.ot === 5 || cfg.ot === 29 ? 2 : cfg.ot, len = size + 7;
  return [0xff, 0xf1, ((ot - 1) & 3) << 6 | cfg.fi << 2 | (cfg.ch >> 2) & 1, (cfg.ch & 3) << 6 | (len >> 11) & 3, (len >> 3) & 0xff, (len & 7) << 5 | 0x1f, 0xfc];
};

const offline = () => new (self.OfflineAudioContext || self.webkitOfflineAudioContext)(2, 1, RATE);

async function decodeBuffer(bytes) {
  const ctx = offline();
  return await new Promise((ok, bad) => { const p = ctx.decodeAudioData(bytes, ok, bad); if (p && p.catch) p.catch(bad); });
}

// 3..8 channels (Web Audio order: L R C LFE SL SR BL BR; quad: L R SL SR) -> stereo, keeping the centre (where film dialogue lives) and the surrounds
export function downmix(ch) {
  if (ch.length <= 2) return ch;
  const n = ch[0].length, L = new Float32Array(n), R = new Float32Array(n), k = Math.SQRT1_2;
  const quad = ch.length === 4;
  for (let i = 0; i < n; i++) {
    let l = ch[0][i], r = ch[1][i];
    if (quad) { l += k * ch[2][i]; r += k * ch[3][i]; }
    else {
      if (ch[2]) { l += k * ch[2][i]; r += k * ch[2][i]; }
      if (ch[4]) l += k * ch[4][i]; if (ch[5]) r += k * ch[5][i];
      if (ch[6]) l += 0.5 * ch[6][i]; if (ch[7]) r += 0.5 * ch[7][i];
    }
    L[i] = l; R[i] = r;
  }
  limit(L); limit(R);
  return [L, R];
}

// soft ceiling for downmixed peaks, sample by sample: the same sound always comes out the same, so the Studio's pieces of one
// film keep one level (scaling each piece by its own peak gave every 90 s piece a different loudness)
export function limit(x) {
  for (let i = 0; i < x.length; i++) { const v = x[i], a = Math.abs(v); if (a > 0.9) x[i] = Math.sign(v) * (0.9 + 0.1 * Math.tanh((a - 0.9) / 0.1)); }
}

// planar Float32 at `rate` -> 48 kHz (browser resampler)
async function to48k(chans, rate) {
  if (rate === RATE) return chans;
  const n = Math.ceil(chans[0].length * RATE / rate), ctx = new (self.OfflineAudioContext || self.webkitOfflineAudioContext)(chans.length, n, RATE);
  const buf = ctx.createBuffer(chans.length, chans[0].length, rate);
  chans.forEach((c, i) => buf.copyToChannel(c, i));
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination); src.start();
  const out = await ctx.startRendering();
  return Array.from({ length: chans.length }, (_, i) => out.getChannelData(i));
}

async function viaWebCodecs(frames, trk) {
  if (typeof AudioDecoder === "undefined") throw new Error("WebCodecs AudioDecoder not available");
  const cfg = { codec: "mp4a.40." + (trk.cfg.ot || 2), sampleRate: RATES[trk.cfg.fi] || trk.rate, numberOfChannels: CHN[trk.cfg.ch] || 2, description: trk.asc };
  const sup = await AudioDecoder.isConfigSupported(cfg);
  if (!sup.supported) throw new Error("AudioDecoder config not supported");
  const planes = []; let err = null, rate = cfg.sampleRate;
  const dec = new AudioDecoder({
    output: ad => { rate = ad.sampleRate; for (let c = 0; c < ad.numberOfChannels; c++) { const a = new Float32Array(ad.numberOfFrames); ad.copyTo(a, { planeIndex: c, format: "f32-planar" }); (planes[c] ||= []).push(a); } ad.close(); },
    error: e => { err = e; } });
  dec.configure(cfg);
  frames.forEach((f, i) => dec.decode(new EncodedAudioChunk({ type: "key", timestamp: Math.round(i * 1024e6 / rate), data: f })));
  await dec.flush(); dec.close();
  if (err) throw err;
  const chans = planes.map(p => { const o = new Float32Array(p.reduce((s, a) => s + a.length, 0)); let k = 0; for (const a of p) { o.set(a, k); k += a.length; } return o; });
  return to48k(chans, rate);
}

async function fromAac(file, trk, startS, durS, info) {
  const cfg = trk.cfg;
  if (!cfg || !trk.asc) throw new StageError("container", say("لا يوجد وصف ترميز AAC في الملف", "No AAC configuration in the file"));
  const { i, dts } = sampleAt(trk, startS * trk.timescale), end = sampleAt(trk, (startS + durS) * trk.timescale).i;
  const i0 = Math.max(0, i - 2), i1 = Math.min(trk.count, end + 2);
  const i0dts = dtsOf(trk, i0);
  const frames = (await mp4Frames(file, trk, i0, i1)).map(f => f.data);
  info.frames = frames.length;
  const skip = Math.max(0, ((dts - i0dts) / trk.timescale) + (startS - dts / trk.timescale)) * RATE;
  const chans = await aacChans(frames, trk, info);
  const from = Math.round(skip), to = Math.min(chans[0].length, from + Math.round(durS * RATE));
  return chans.map(c => c.slice(from, to));
}

// raw AAC frames -> stereo at 48 kHz (ADTS through decodeAudioData, then WebCodecs as a second way)
async function aacChans(frames, trk, info) {
  const cfg = trk.cfg;
  if (!(cfg.ch in CHN)) throw new StageError("container", say("إعداد قنوات AAC غير مدعوم", "Unsupported AAC channel layout") + " (" + cfg.ch + ")");
  const total = frames.reduce((s, f) => s + f.length + 7, 0), all = new Uint8Array(total);
  let p = 0; for (const f of frames) { all.set(adts(cfg, f.length), p); p += 7; all.set(f, p); p += f.length; }
  let chans, tier = "adts";
  try { if (cfg.ch > 7) throw new Error("channel layout is not ADTS-coded"); const ab = await decodeBuffer(all.buffer.slice(0)); chans = downmix(Array.from({ length: ab.numberOfChannels }, (_, c) => ab.getChannelData(c))); }
  catch (e) {
    log("decode", "ADTS decodeAudioData failed", `${e && e.name}: ${e && e.message}`);
    try { chans = await viaWebCodecs(frames, trk); tier = "webcodecs"; chans = downmix(chans); }
    catch (e2) { log("decode", "WebCodecs failed", `${e2 && e2.name}: ${e2 && e2.message}`); throw new StageError("decode", say("المتصفح لم يستطع فك ترميز مسار AAC", "The browser could not decode the AAC track"), e2); }
  }
  info.tier = tier;
  return chans;
}

// MP4 samples [i0, i1) -> [{ ts (seconds, first one only), data }]
async function mp4Frames(file, trk, i0, i1) {
  const out = [];
  for (const r of runs(trk, i0, i1)) {
    const buf = new Uint8Array(await file.slice(r.off, r.off + r.len).arrayBuffer());
    if (buf.length < r.len) throw new StageError("read", say("انتهى الملف قبل المتوقع (ملف ناقص أو غير مكتمل الاستيراد)", "The file ends early (incomplete import?)"));
    let p = 0; for (let k = r.a; k < r.b; k++) { const sz = trk.sizes ? trk.sizes[k] : trk.constSize; out.push({ ts: NaN, data: buf.subarray(p, p + sz) }); p += sz; }
  }
  if (out.length) out[0].ts = dtsOf(trk, i0) / trk.timescale;
  return out;
}

// ------------------------------------------------------------ codecs other than AAC (MKV/WebM tracks, and MP4 with Opus, FLAC, MP3, AC-3, E-AC-3)
const PREROLL = 0.3;   // seconds decoded before the asked-for start: Opus needs 80 ms of warm-up, the rest less
const K = Math.SQRT1_2;
// decoded planes -> stereo, in the decoders' channel order (WebCodecs and FFmpeg): 3 L R C, 4 L R SL SR, 5 L R C SL SR,
// 6 L R C LFE SL SR, 7 L R C LFE BC SL SR, 8 L R C LFE BL BR SL SR. The centre (dialogue) and surrounds are kept, the LFE is not.
class Stereo {
  constructor() { this.parts = []; this.n = 0; this.multi = false; }
  add(pl) {
    const n = pl[0].length; if (!n) return;
    let L, R;
    if (pl.length === 1) { L = pl[0]; R = pl[0].slice(); }
    else if (pl.length === 2) { L = pl[0]; R = pl[1]; }
    else {
      this.multi = true; L = pl[0].slice(); R = pl[1].slice();
      const c = pl.length, both = (x, g) => { for (let i = 0; i < n; i++) { L[i] += g * x[i]; R[i] += g * x[i]; } }, side = (l, r, g) => { for (let i = 0; i < n; i++) { L[i] += g * l[i]; R[i] += g * r[i]; } };
      if (c === 4) side(pl[2], pl[3], K);
      else {
        both(pl[2], K);
        if (c === 5) side(pl[3], pl[4], K);
        else if (c === 6) side(pl[4], pl[5], K);
        else if (c === 7) { both(pl[4], 0.5); side(pl[5], pl[6], K); }
        else if (c >= 8) { side(pl[4], pl[5], K); side(pl[6], pl[7], K); }
      }
    }
    this.parts.push([L, R]); this.n += n;
  }
  done() {
    const L = new Float32Array(this.n), R = new Float32Array(this.n); let k = 0;
    for (const [l, r] of this.parts) { L.set(l, k); R.set(r, k); k += l.length; }
    this.parts = [];
    if (this.multi) { limit(L); limit(R); }
    return [L, R];
  }
}

async function wcDecode(cfg, pk, mix) {
  if (typeof AudioDecoder === "undefined") throw new Error("WebCodecs AudioDecoder not available");
  if (!cfg.description) delete cfg.description;
  const sup = await AudioDecoder.isConfigSupported(cfg).catch(e => ({ e }));
  if (!sup.supported) throw new Error(`AudioDecoder: ${cfg.codec} not supported${sup.e ? " (" + sup.e.message + ")" : ""}`);
  let err = null, rate = cfg.sampleRate;
  const dec = new AudioDecoder({
    output: ad => { rate = ad.sampleRate; const pl = []; for (let c = 0; c < ad.numberOfChannels; c++) { const a = new Float32Array(ad.numberOfFrames); ad.copyTo(a, { planeIndex: c, format: "f32-planar" }); pl.push(a); } ad.close(); mix.add(pl); },
    error: e => { err = e; } });
  dec.configure(cfg);
  let t = Math.round((pk[0].ts || 0) * 1e6);
  for (const f of pk) {
    if (err) break;
    if (Number.isFinite(f.ts)) t = Math.max(t, Math.round(f.ts * 1e6));
    dec.decode(new EncodedAudioChunk({ type: "key", timestamp: t++, data: f.data }));
    if (dec.decodeQueueSize > 64) await new Promise(r => setTimeout(r, 0));
  }
  if (!err) await dec.flush().catch(e => { err ||= e; });
  try { dec.close(); } catch {}
  if (err) throw err;
  return rate;
}

// AC-3 / E-AC-3: FFmpeg's decoder compiled to WebAssembly (Mediabunny's @mediabunny/ac3, MPL-2.0 + LGPL-2.1, see vendor/ac3), in a worker
let ac3 = null;
function ac3Worker() {
  if (ac3) return ac3;
  const w = new Worker(new URL("./vendor/ac3/ac3.worker.js", import.meta.url)), pend = new Map(); let id = 0;
  const fail = err => { for (const p of pend.values()) p.no(err); pend.clear(); };
  w.onmessage = e => { const p = pend.get(e.data.id); if (!p) return; pend.delete(e.data.id); e.data.success ? p.ok(e.data.data) : p.no(new Error(String(e.data.error?.message || e.data.error))); };
  w.onerror = e => { e.preventDefault?.(); fail(new Error(e.message || "AC-3 decoder failed to start")); ac3 = null; w.terminate(); };
  ac3 = { cmd: (command, tr) => new Promise((ok, no) => { const i = id++; pend.set(i, { ok, no }); w.postMessage({ id: i, command }, tr || []); }) };
  return ac3;
}
const PCM = { "f32-planar": [Float32Array, true, 1], "f32": [Float32Array, false, 1], "s16-planar": [Int16Array, true, 32768], "s16": [Int16Array, false, 32768], "s32-planar": [Int32Array, true, 2147483648], "s32": [Int32Array, false, 2147483648] };
function planesOf(c) {
  const [T, planar, div] = PCM[c.format] || []; if (!T) throw new Error("decoder sample format " + c.format);
  const a = new T(c.pcmData), n = c.sampleCount, pl = [];
  for (let ch = 0; ch < c.channels; ch++) {
    const o = new Float32Array(n);
    if (planar) for (let i = 0; i < n; i++) o[i] = a[ch * n + i] / div; else for (let i = 0; i < n; i++) o[i] = a[i * c.channels + ch] / div;
    pl.push(o);
  }
  return pl;
}
async function ac3Decode(codec, pk, mix) {
  const w = ac3Worker(), { ctx } = await w.cmd({ type: "init-decoder", data: { codec } });
  let rate = 48000;
  const take = chunks => { for (const c of chunks) { rate = c.sampleRate; mix.add(planesOf(c)); } };
  try {
    const jobs = pk.map((f, i) => { const buf = f.data.slice().buffer; return w.cmd({ type: "decode", data: { ctx, encodedData: buf, timestamp: i } }, [buf]); });
    jobs.forEach(j => j.catch(() => {}));
    for (const j of jobs) take((await j).chunks);
    take((await w.cmd({ type: "flush-decoder", data: { ctx } })).chunks);
  } finally { w.cmd({ type: "close-decoder", data: { ctx } }).catch(() => {}); }
  return rate;
}

// Opus head for WebCodecs from MP4's dOps box (big-endian, no magic) 
function opusHead(dOps) {
  const d = new DataView(dOps.buffer, dOps.byteOffset, dOps.byteLength), fam = dOps[10], ch = dOps[1];
  const o = new Uint8Array(19 + (fam ? 2 + ch : 0)), v = new DataView(o.buffer);
  o.set([79, 112, 117, 115, 72, 101, 97, 100, 1, ch]);
  v.setUint16(10, d.getUint16(2), true); v.setUint32(12, d.getUint32(4), true); v.setInt16(16, d.getInt16(8), true); o[18] = fam;
  if (fam) o.set(dOps.subarray(11, 13 + ch), 19);
  return o;
}

const NAMES = { ac3: "AC-3 (Dolby Digital)", eac3: "E-AC-3 (Dolby Digital Plus)", opus: "Opus", vorbis: "Vorbis", flac: "FLAC", mp3: "MP3", pcm: "PCM" };
// packets of a non-AAC track -> stereo at 48 kHz, starting at packet 0's time
async function decodeOther(kind, pk, t, info) {
  const mix = new Stereo(); let rate = t.rate, tier;
  const cfg = { sampleRate: Math.round(t.rate), numberOfChannels: t.ch, description: t.desc || undefined };
  if (kind === "pcm") {
    const fl = /FLOAT/.test(t.codec), by = (t.depth || (fl ? 32 : 16)) / 8, ch = t.ch;
    for (const f of pk) {
      const d = new DataView(f.data.buffer, f.data.byteOffset, f.data.byteLength), n = Math.floor(f.data.length / (by * ch)), pl = Array.from({ length: ch }, () => new Float32Array(n));
      for (let i = 0; i < n; i++) for (let c = 0; c < ch; c++) { const o = (i * ch + c) * by; pl[c][i] = fl ? (by === 8 ? d.getFloat64(o, true) : d.getFloat32(o, true)) : by === 2 ? d.getInt16(o, true) / 32768 : by === 3 ? (d.getUint8(o) | d.getUint8(o + 1) << 8 | d.getInt8(o + 2) << 16) / 8388608 : by === 4 ? d.getInt32(o, true) / 2147483648 : (d.getUint8(o) - 128) / 128; }
      mix.add(pl);
    }
    tier = "pcm";
  } else if (kind === "ac3" || kind === "eac3") {
    try { rate = await wcDecode({ ...cfg, codec: kind === "ac3" ? "ac-3" : "ec-3" }, pk, mix); tier = "webcodecs"; }
    catch (e) {
      log("decode", "no native " + kind + ", using the bundled decoder", e && e.message);
      if (mix.n) throw new StageError("decode", say("توقّف فك ترميز صوت Dolby في منتصفه", "Dolby decoding stopped part way"), e);
      try { rate = await ac3Decode(kind, pk, mix); tier = "wasm-ac3"; }
      catch (e2) { throw new StageError("decode", say("تعذّر فك ترميز صوت Dolby (AC-3/E-AC-3) في هذا المتصفح", "Dolby (AC-3/E-AC-3) sound could not be decoded in this browser"), e2); }
    }
  } else if (kind === "mp3") {
    try { rate = await wcDecode({ ...cfg, codec: "mp3", description: undefined }, pk, mix); tier = "webcodecs"; }
    catch (e) {
      if (mix.n) throw new StageError("decode", say("المتصفح لم يستطع فك ترميز صوت MP3", "The browser could not decode the MP3 sound"), e);
      const all = new Uint8Array(pk.reduce((s, f) => s + f.data.length, 0)); let p = 0; for (const f of pk) { all.set(f.data, p); p += f.data.length; }
      try { const ab = await decodeBuffer(all.buffer); mix.add(Array.from({ length: ab.numberOfChannels }, (_, c) => ab.getChannelData(c))); rate = ab.sampleRate; tier = "mp3-whole"; }
      catch (e2) { throw new StageError("decode", say("المتصفح لم يستطع فك ترميز صوت MP3", "The browser could not decode the MP3 sound"), e2); }
    }
  } else {
    const codec = { opus: "opus", vorbis: "vorbis", flac: "flac" }[kind];
    if (kind === "opus") {   // the container's times already account for the encoder's start padding: keep the decoder from dropping it a second time
      cfg.sampleRate = 48000;
      if (cfg.description && cfg.description.length >= 19) { cfg.description = cfg.description.slice(); cfg.description[10] = cfg.description[11] = 0; }
    }
    try { rate = await wcDecode({ ...cfg, codec }, pk, mix); tier = "webcodecs"; }
    catch (e) { throw new StageError("decode", say(`المتصفح لم يستطع فك ترميز صوت ${NAMES[kind]}`, `The browser could not decode the ${NAMES[kind]} sound`), e); }
  }
  info.tier = tier;
  if (!mix.n) throw new StageError("decode", say("لم يخرج صوت من مسار الصوت", "The audio track gave no sound"));
  return to48k(mix.done(), rate);
}

const cut = (chans, firstTs, startS, durS) => {
  const from = Math.max(0, Math.round((startS - firstTs) * RATE)), to = Math.min(chans[0].length, from + Math.round(durS * RATE));
  return chans.map(c => c.slice(from, to));
};

async function fromMp4Other(file, trk, kind, startS, durS, info) {
  const t0 = Math.max(0, startS - PREROLL), i0 = sampleAt(trk, t0 * trk.timescale).i, i1 = Math.min(trk.count, sampleAt(trk, (startS + durS) * trk.timescale).i + 2);
  const pk = await mp4Frames(file, trk, i0, i1);
  if (!pk.length) throw new StageError("decode", say("الموضع المطلوب خارج الملف", "Position is outside the file"));
  info.frames = pk.length;
  const desc = kind === "opus" && trk.dOps ? opusHead(trk.dOps) : kind === "flac" && trk.dfLa ? (() => { const d = new Uint8Array(4 + trk.dfLa.length - 4); d.set([102, 76, 97, 67]); d.set(trk.dfLa.subarray(4), 4); return d; })() : null;
  const chans = await decodeOther(kind, pk, { rate: kind === "opus" ? 48000 : trk.rate, ch: trk.channels || 2, desc, codec: trk.format }, info);
  return cut(chans, pk[0].ts, startS, durS);
}

async function fromMkv(file, startS, durS, info) {
  const m = await openMkv(file), { track, audio } = pickTrack(m.tracks);
  info.tracks = audio.map(t => t.codec + (t.lang ? ":" + t.lang : "")).join(",");
  if (!audio.length) throw new StageError("container", say("لا يوجد مسار صوتي في هذا الفيديو", "This video has no audio track"));
  if (!track) {
    const names = [...new Set(audio.map(t => t.codec.replace(/^A_/, "")))].join("، ");
    throw new StageError("decode", say(`صوت هذا الفيلم بترميز ${names}، والمتصفح ما يقدر يفكّه. الصيغ المدعومة: AAC وDolby (AC-3 وE-AC-3) وOpus وVorbis وFLAC وMP3.`, `This film's sound is ${names}, which the browser cannot decode. Supported: AAC, Dolby (AC-3, E-AC-3), Opus, Vorbis, FLAC, MP3.`));
  }
  const kind = kindOf(track.codec);
  info.codec = track.codec; info.audio = `${track.ch}ch ${track.rate}Hz${track.lang ? " " + track.lang : ""}${track.strip ? " stripped" : ""}`;
  log("container", "audio track", info);
  const pk = await mkvPackets(file, m, track, startS - PREROLL, startS + durS);   // times can start below 0 (encoder delay)
  info.frames = pk.length;
  if (!pk.length) throw new StageError("decode", say("الموضع المطلوب خارج الملف", "Position is outside the file"));
  let chans;
  if (kind === "aac") {
    let asc = track.priv;
    if (!asc || asc.length < 2) {   // old "A_AAC/MPEG4/LC/SBR" ids carry no config: build one from the track's rate and channels
      const fi = Math.max(0, RATES.indexOf(Math.round(/SBR/.test(track.codec) ? track.rate / 2 : track.rate))), ot = /MAIN/.test(track.codec) ? 1 : /LTP/.test(track.codec) ? 4 : 2;
      asc = new Uint8Array([ot << 3 | fi >> 1, (fi & 1) << 7 | (track.ch & 15) << 3]);
    }
    chans = await aacChans(pk.map(f => f.data), { cfg: parseAsc(asc), asc, rate: track.rate }, info);
  } else chans = await decodeOther(kind, pk, { rate: track.outRate || track.rate, ch: track.ch, desc: track.priv, codec: track.codec, depth: track.depth }, info);
  return cut(chans, pk[0].ts, startS, durS);
}

async function fromPcm(file, trk, startS, durS) {
  const big = trk.format === "twos", bytes = trk.bits / 8, frame = trk.channels * bytes;
  if (trk.bits !== 16 || !trk.constSize || trk.constSize !== frame) throw new StageError("container", say("صيغة PCM غير مدعومة في هذا المسار", "Unsupported PCM layout"));
  const i0 = Math.floor(startS * trk.rate), i1 = Math.min(trk.count, i0 + Math.ceil(durS * trk.rate));
  const chans = Array.from({ length: Math.min(2, trk.channels) }, () => new Float32Array(i1 - i0)); let o = 0;
  for (const r of runs(trk, i0, i1)) {
    const d = await view(file, r.off, r.len);
    for (let k = 0; k < r.b - r.a; k++) for (let c = 0; c < chans.length; c++) chans[c][o + k] = d.getInt16(k * frame + c * 2, !big) / 32768;
    o += r.b - r.a;
  }
  return to48k(chans, trk.rate);
}

async function fromWav(file, startS, durS) {
  const d = await view(file, 0, Math.min(file.size, 1 << 20));
  let p = 12, fmt = null, data = null;
  while (p + 8 <= d.byteLength) { const id = fourcc(d, p), size = d.getUint32(p + 4, true); if (id === "fmt ") fmt = { tag: d.getUint16(p + 8, true), ch: d.getUint16(p + 10, true), rate: d.getUint32(p + 12, true), bits: d.getUint16(p + 22, true) }; if (id === "data") { data = { off: p + 8, size }; break; } p += 8 + size + (size & 1); }
  if (!fmt || !data) throw new StageError("container", say("ترويسة WAV غير مفهومة", "Unreadable WAV header"));
  const bytes = fmt.bits / 8, frame = fmt.ch * bytes, total = Math.min(data.size, file.size - data.off) / frame | 0;
  const f0 = Math.floor(startS * fmt.rate), f1 = Math.min(total, f0 + Math.ceil(durS * fmt.rate));
  if (f1 <= f0) throw new StageError("container", say("الموضع المطلوب خارج الملف", "Position is outside the file"));
  const dv = await view(file, data.off + f0 * frame, (f1 - f0) * frame), chans = Array.from({ length: Math.min(2, fmt.ch) }, () => new Float32Array(f1 - f0));
  const rd = (o) => fmt.tag === 3 || (fmt.tag === 0xfffe && fmt.bits === 32 && false) ? dv.getFloat32(o, true) : fmt.bits === 16 ? dv.getInt16(o, true) / 32768 : fmt.bits === 24 ? (dv.getUint8(o) | dv.getUint8(o + 1) << 8 | dv.getInt8(o + 2) << 16) / 8388608 : dv.getInt32(o, true) / 2147483648;
  for (let k = 0; k < f1 - f0; k++) for (let c = 0; c < chans.length; c++) chans[c][k] = rd(k * frame + c * bytes);
  return to48k(chans, fmt.rate);
}

async function whole(file, startS, durS, info) {
  if (file.size > WHOLE_LIMIT) throw new StageError("decode", say(`هذا النوع من الملفات يُفك كاملًا في الذاكرة، والملف أكبر من ${WHOLE_LIMIT / 2 ** 20} ميجابايت. استخدم MP4 أو MKV أو MOV أو M4A أو WAV.`, `This file type is decoded whole in memory and the file exceeds ${WHOLE_LIMIT / 2 ** 20} MB. Use MP4, MKV, MOV, M4A or WAV.`));
  let ab;
  try { ab = await decodeBuffer(await file.arrayBuffer()); }
  catch (e) { throw new StageError("decode", say("المتصفح لم يستطع فك ترميز صوت هذا الملف", "The browser could not decode this file's sound"), e); }
  info.tier = "whole";
  const from = Math.floor(startS * RATE), to = Math.min(ab.length, from + Math.round(durS * RATE));
  return downmix(Array.from({ length: ab.numberOfChannels }, (_, c) => ab.getChannelData(c))).map(c => c.slice(from, to));
}

const MP4_KIND = { "ac-3": "ac3", "ec-3": "eac3", Opus: "opus", fLaC: "flac", ".mp3": "mp3" };
// -> { channels: Float32Array[] at 48 kHz, info }
export async function extract(file, startS, durS, { onStage } = {}) {
  const info = { size: file.size, type: file.type || "?", name: (file.name || "").split(".").pop() };
  const stage = s => { onStage?.(s); log(s, "begin", info.container ? `${info.container}` : ""); };
  const t0 = performance.now();
  stage("read");
  const head = await view(file, 0, 16);
  const tag = fourcc(head, 0), at4 = fourcc(head, 4);
  let channels;
  stage("container");
  if (tag === "RIFF" && fourcc(head, 8) === "WAVE") { info.container = "wav"; stage("decode"); channels = await fromWav(file, startS, durS); info.tier = "wav"; }
  else if (head.getUint32(0) === 0x1A45DFA3) {
    info.container = "mkv"; stage("decode");
    try { channels = await fromMkv(file, startS, durS, info); }
    catch (e) {   // a small file the reader could not follow still has the browser's own whole-file decoding
      if (file.size > WHOLE_LIMIT || (e instanceof StageError && /decode/.test(e.stage || ""))) throw e;
      log("decode", "MKV reader failed, trying whole-file decoding", e && e.message); channels = await whole(file, startS, durS, info);
    }
  }
  else {
    const { moov, tops } = await findMoov(file);
    if (!moov && (at4 === "ftyp" || tops.includes("mdat") || tops.includes("ftyp")) && !tops.includes("moof")) {
      throw new StageError("container", say("ملف MP4/MOV ناقص أو غير مكتمل (لا يوجد فهرس moov). أعد استيراده من المصدر.", "The MP4/MOV file is incomplete (no moov index). Import it again."));
    }
    if (!moov) {
      info.container = "other"; info.tops = tops.join(",");
      stage("decode"); channels = await whole(file, startS, durS, info);
    } else {
      info.container = at4 === "ftyp" ? "mp4/" + fourcc(head, 8).trim() : "mov-like"; info.tops = tops.join(",");
      let trk = null;
      for (const b of boxes(moov, 0, moov.byteLength)) if (b.type === "trak" && !trk) trk = parseTrack(moov, b);
      if (!trk) throw new StageError("container", say("لا يوجد مسار صوتي في هذا الفيديو", "This video has no audio track"));
      info.codec = trk.format + (trk.oti != null ? "/" + trk.oti.toString(16) : "") + (trk.cfg ? `/ot${trk.cfg.ot}` : "");
      info.audio = `${trk.channels}ch ${trk.rate}Hz n=${trk.count}`;
      log("container", "audio track", info);
      stage("decode");
      if (trk.format === "mp4a" && (trk.oti === 0x40 || trk.oti === 0x67)) channels = await fromAac(file, trk, startS, durS, info);
      else if (trk.format === "sowt" || trk.format === "twos") { channels = await fromPcm(file, trk, startS, durS); info.tier = "pcm"; }
      else if (MP4_KIND[trk.format] || (trk.format === "mp4a" && (trk.oti === 0x69 || trk.oti === 0x6B))) channels = await fromMp4Other(file, trk, MP4_KIND[trk.format] || "mp3", startS, durS, info);
      else { log("decode", "codec not handled by the demuxer, trying whole-file decoding", info.codec); channels = await whole(file, startS, durS, info); }
    }
  }
  if (!channels || !channels[0] || channels[0].length < RATE) throw new StageError("decode", say("لم يُستخرج صوت كافٍ من هذا الموضع (أقل من ثانية)", "Less than one second of sound at this position"));
  info.ms = Math.round(performance.now() - t0); info.seconds = +(channels[0].length / RATE).toFixed(1);
  log("decode", "done", info);
  return { channels, info };
}
