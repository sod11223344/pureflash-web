// Sound out of a media file without reading the whole file: MP4/MOV/M4A are opened box by box (File.slice), only the part
// asked for is read, AAC frames are wrapped in ADTS and decoded by the browser (decodeAudioData, then WebCodecs as a second way).
// WAV is cut from its PCM bytes. Everything else (MP3, Ogg, ...) falls back to decoding the file whole, within a size limit.
import { log, StageError } from "./log.js";
import { lang } from "./i18n.js";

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
  let pk = 0; for (let i = 0; i < n; i++) pk = Math.max(pk, Math.abs(L[i]), Math.abs(R[i]));
  if (pk > 1) { const g = 1 / pk; for (let i = 0; i < n; i++) { L[i] *= g; R[i] *= g; } }
  return [L, R];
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
  if (!(cfg.ch in CHN)) throw new StageError("container", say("إعداد قنوات AAC غير مدعوم", "Unsupported AAC channel layout") + " (" + cfg.ch + ")");
  const { i, dts } = sampleAt(trk, startS * trk.timescale), end = sampleAt(trk, (startS + durS) * trk.timescale).i;
  const i0 = Math.max(0, i - 2), i1 = Math.min(trk.count, end + 2);
  const i0dts = dtsOf(trk, i0);
  const frames = [];
  for (const r of runs(trk, i0, i1)) {
    const buf = new Uint8Array(await file.slice(r.off, r.off + r.len).arrayBuffer());
    if (buf.length < r.len) throw new StageError("read", say("انتهى الملف قبل المتوقع (ملف ناقص أو غير مكتمل الاستيراد)", "The file ends early (incomplete import?)"));
    let p = 0; for (let k = r.a; k < r.b; k++) { const sz = trk.sizes ? trk.sizes[k] : trk.constSize; frames.push(buf.subarray(p, p + sz)); p += sz; }
  }
  info.frames = frames.length;
  const skip = Math.max(0, ((dts - i0dts) / trk.timescale) + (startS - dts / trk.timescale)) * RATE;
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
  const from = Math.round(skip), to = Math.min(chans[0].length, from + Math.round(durS * RATE));
  return chans.map(c => c.slice(from, to));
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
  if (file.size > WHOLE_LIMIT) throw new StageError("decode", say(`هذا النوع من الملفات يُفك كاملًا في الذاكرة، والملف أكبر من ${WHOLE_LIMIT / 2 ** 20} ميجابايت. استخدم MP4 أو MOV أو M4A أو WAV.`, `This file type is decoded whole in memory and the file exceeds ${WHOLE_LIMIT / 2 ** 20} MB. Use MP4, MOV, M4A or WAV.`));
  let ab;
  try { ab = await decodeBuffer(await file.arrayBuffer()); }
  catch (e) { throw new StageError("decode", say("المتصفح لم يستطع فك ترميز صوت هذا الملف", "The browser could not decode this file's sound"), e); }
  info.tier = "whole";
  const from = Math.floor(startS * RATE), to = Math.min(ab.length, from + Math.round(durS * RATE));
  return downmix(Array.from({ length: ab.numberOfChannels }, (_, c) => ab.getChannelData(c))).map(c => c.slice(from, to));
}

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
      else { log("decode", "codec not handled by the demuxer, trying whole-file decoding", info.codec); channels = await whole(file, startS, durS, info); }
    }
  }
  if (!channels || !channels[0] || channels[0].length < RATE) throw new StageError("decode", say("لم يُستخرج صوت كافٍ من هذا الموضع (أقل من ثانية)", "Less than one second of sound at this position"));
  info.ms = Math.round(performance.now() - t0); info.seconds = +(channels[0].length / RATE).toFixed(1);
  log("decode", "done", info);
  return { channels, info };
}
