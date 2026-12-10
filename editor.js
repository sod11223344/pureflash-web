// Video editor: clips on a timeline (trim, split, order, speed with pitch kept, volume), text and picture overlays, dip-to-black or cross-fade transitions,
// subtitles burned in, music removal per clip, and an MP4 export by WebCodecs: sequential decode (no seek per frame) -> canvas -> H.264, written to disk.
// Not preserved: HDR (frames pass through a canvas = SDR; clips are flagged), audio is re-encoded (AAC).
import * as store from "./store.js";
import { extract } from "./audio.js";
import { lang } from "./i18n.js";
import { openVideo, VideoSource, SeekSource } from "./videodec.js";
import { mp4Output } from "./avcnorm.js";
import { Muxer, ArrayBufferTarget, StreamTarget } from "./vendor/mux/mp4-muxer.mjs";

const L = (ar, en) => lang() === "en" ? en : ar;
const KEY = "pf.project", DIP = 0.4, XF = 0.5;
const fresh = () => ({ clips: [], texts: [], images: [], trans: "none", subs: true, res: "source", fps: 30 });
const load = () => { try { return { ...fresh(), ...JSON.parse(localStorage.getItem(KEY)) }; } catch { return fresh(); } };
const uid = () => crypto.randomUUID?.() || String(Date.now()) + Math.random().toString(16).slice(2);
const dur = c => Math.max(0.05, (c.to - c.from) / c.speed);
const fmt = s => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

// ------------------------------------------------------------ timeline maths (shared by preview and export)
// o = {c, start, end, xin, xout}: xin/xout = seconds shared with the previous / next clip (cross-fade only)
export function layout(P) {
  const out = []; let prev = null;
  for (const c of P.clips) {
    const x = P.trans === "cross" && prev ? Math.min(XF, dur(prev.c) / 2, dur(c) / 2) : 0, start = prev ? prev.end - x : 0, o = { c, start, end: start + dur(c), xin: x, xout: 0 };
    if (prev) prev.xout = x; out.push(o); prev = o;
  }
  return out;
}
export const total = P => { const l = layout(P); return l.length ? l[l.length - 1].end : 0; };
const active = (lay, t) => { const a = lay.filter(o => t >= o.start && t < o.end); return a.length ? a : [lay[lay.length - 1]]; };
const srcTime = (o, t) => o.c.from + (t - o.start) * o.c.speed;
const alphaOf = (P, o, t) => P.trans === "dip" ? Math.max(0, Math.min(1, (t - o.start) / DIP, (o.end - t) / DIP)) : o.xin ? Math.min(1, (t - o.start) / o.xin) : 1;
// sound gain of a clip at timeline time t
function gainOf(P, o, t) {
  let g = Number.isFinite(o.c.vol) ? o.c.vol : 1;   // a clip without a volume (old projects, imports) plays at full level, never NaN
  if (P.trans === "dip") g *= Math.max(0, Math.min(1, (t - o.start) / DIP, (o.end - t) / DIP));
  else if (P.trans === "cross") { if (o.xin) g *= Math.min(1, (t - o.start) / o.xin); if (o.xout) g *= Math.min(1, (o.end - t) / o.xout); }
  return g;
}

const imgCache = new Map();
function bitmap(src) { if (!imgCache.has(src)) { const i = new Image(); i.src = src; imgCache.set(src, i); } return imgCache.get(src); }
// layers: [{o, img, dw?, dh?, rot?}] bottom first; dw/dh = display size of the unrotated picture (pixel aspect applied), rot = degrees clockwise
function draw(ctx, W, H, P, layers, t, cuesOf) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  for (const l of layers) if (l.img) {
    const cw = l.dw || l.img.videoWidth || l.img.displayWidth, ch = l.dh || l.img.videoHeight || l.img.displayHeight; if (!cw) continue;
    const turn = l.rot === 90 || l.rot === 270, vw = turn ? ch : cw, vh = turn ? cw : ch, s = Math.min(W / vw, H / vh);
    ctx.save(); ctx.globalAlpha = alphaOf(P, l.o, t); ctx.translate(W / 2, H / 2); ctx.rotate((l.rot || 0) * Math.PI / 180); ctx.drawImage(l.img, -cw * s / 2, -ch * s / 2, cw * s, ch * s); ctx.restore();
  }
  for (const im of P.images) if (t >= im.start && t < im.start + im.dur) {
    const b = bitmap(im.src); if (b.complete && b.naturalWidth) { const w = im.w * W, h = w * b.naturalHeight / b.naturalWidth; ctx.drawImage(b, im.x * W, im.y * H, w, h); }
  }
  for (const tx of P.texts) if (t >= tx.start && t < tx.start + tx.dur) {
    ctx.font = `700 ${Math.round(tx.size * H)}px system-ui, sans-serif`; ctx.fillStyle = tx.color; ctx.textBaseline = "top"; ctx.textAlign = "left"; ctx.shadowColor = "#000"; ctx.shadowBlur = H * 0.01;
    ctx.fillText(tx.text, tx.x * W, tx.y * H); ctx.shadowBlur = 0;
  }
  const top = layers[layers.length - 1];
  if (P.subs && top) {
    const o = top.o, st = srcTime(o, t), cue = cuesOf(o.c.item).find(q => st >= q.start && st < q.end);
    if (cue) {
      const size = Math.round(H * 0.045); ctx.font = `600 ${size}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      const lines = wrap(ctx, cue.text, W * 0.86); let y = H * 0.95;
      for (const ln of lines.reverse()) { const w = ctx.measureText(ln).width; ctx.fillStyle = "rgba(0,0,0,.6)"; ctx.fillRect(W / 2 - w / 2 - 10, y - size - 4, w + 20, size + 8); ctx.fillStyle = "#fff"; ctx.fillText(ln, W / 2, y); y -= size + 10; }
      ctx.textAlign = "left";
    }
  }
}
function wrap(ctx, text, max) {
  const words = text.split(/\s+/), lines = []; let cur = "";
  for (const w of words) { const n = cur ? cur + " " + w : w; if (ctx.measureText(n).width > max && cur) { lines.push(cur); cur = w; } else cur = n; }
  if (cur) lines.push(cur); return lines;
}

// ------------------------------------------------------------ pitch-preserving speed change (WSOLA: overlap-add of frames picked by best waveform match)
export function stretch(ch, speed) {
  if (Math.abs(speed - 1) < 0.005) return ch;
  const n = ch[0].length, F = 1536, S = F / 2, SEARCH = 192, win = new Float32Array(F); for (let i = 0; i < F; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 0.5) / F);
  const outN = Math.max(1, Math.floor(n / speed)), out = ch.map(() => new Float32Array(outN + F)), norm = new Float32Array(outN + F), mono = ch[0];
  let prev = 0;                                         // where the previous chosen frame started, so the next one should continue from prev+S
  for (let o = 0, k = 0; o < outN; o += S, k++) {
    const nominal = Math.round(o * speed); let best = nominal;
    if (k > 0) {
      const want = prev + S; let bc = -Infinity;
      for (let d = -SEARCH; d <= SEARCH; d += 2) {
        const c = nominal + d; if (c < 0 || c + F > n) continue;
        let acc = 0; for (let i = 0; i < 384; i += 2) acc += mono[want + i] * mono[c + i];
        if (want + 384 <= n && acc > bc) { bc = acc; best = c; }
      }
    }
    prev = best;
    for (let c = 0; c < ch.length; c++) { const src = ch[c], dst = out[c]; for (let i = 0; i < F; i++) { const s = best + i < n ? src[best + i] : 0; dst[o + i] += s * win[i]; } }
    for (let i = 0; i < F; i++) norm[o + i] += win[i];
  }
  return out.map(a => { const r = new Float32Array(outN); for (let i = 0; i < outN; i++) r[i] = norm[i] > 1e-3 ? a[i] / norm[i] : 0; return r; });
}

// ------------------------------------------------------------ export
const CODECS = ["avc1.640034", "avc1.640033", "avc1.64002a", "avc1.640028", "avc1.4d0028", "avc1.42001f"];
async function pickVideoConfig(W, H, fps) {
  const bitrate = Math.round(Math.min(80e6, W * H * fps * 0.12));
  for (const codec of CODECS) for (const hw of ["prefer-hardware", "no-preference"]) {
    const cfg = { codec, width: W, height: H, bitrate, framerate: fps, hardwareAcceleration: hw, avc: { format: "avc" } };
    try { if ((await VideoEncoder.isConfigSupported(cfg)).supported) return cfg; } catch {}
    const plain = { ...cfg }; delete plain.avc;
    try { if ((await VideoEncoder.isConfigSupported(plain)).supported) return plain; } catch {}
  }
  return null;
}

// sound of timeline window [w0,w1): every clip touching it is cut from its source (the music-free file when it covers the range), stretched,
// faded, mixed. Returns planar stereo Float32Arrays at 48 kHz.
async function mixWindow(P, lay, w0, w1, fileOf) {
  const N = Math.round((w1 - w0) * 48000), mix = [new Float32Array(N), new Float32Array(N)];
  for (const o of lay) {
    if (o.end <= w0 || o.start >= w1) continue;
    const c = o.c, a = Math.max(w0, o.start), b = Math.min(w1, o.end), s0 = c.from + (a - o.start) * c.speed, s1 = c.from + (b - o.start) * c.speed;
    const ok = c.clean && s0 >= c.clean.from - 0.01 && s1 <= c.clean.to + 0.01, file = ok ? await fileOf(c.clean.id) : await fileOf(c.item), base = ok ? c.clean.from : 0;
    const got = await extract(file, Math.max(0, s0 - base), s1 - s0), src = got.channels.length > 1 ? got.channels : [got.channels[0], got.channels[0]], st = stretch(src, c.speed);
    const at = Math.round((a - w0) * 48000);
    for (let i = 0; i < st[0].length && at + i < N; i++) { const g = gainOf(P, o, a + i / 48000); mix[0][at + i] += st[0][i] * g; mix[1][at + i] += st[1][i] * g; }
  }
  return mix;
}


// Audio-only edit of one clip (volume, music removal, trim): the picture is copied sample by sample, never decoded or re-encoded, so size, frame rate, HDR and quality stay exactly
// as in the source. The cut starts at the first key frame at or after "from" and ends at the last key frame at or before "to". Only MP4/MOV with H.264/HEVC.
export async function canCopy(P, fileOf) {
  if (P.clips.length !== 1 || P.texts.length || P.images.length || P.trans !== "none" || P.res !== "source") return null;
  const c = P.clips[0]; if (Math.abs(c.speed - 1) > 1e-6) return null;
  const f = await fileOf(c.item), info = await openVideo(f).catch(() => null);
  if (!info || !/^(avc|hvc|hev)/.test(info.codec)) return null;
  if (P.subs) return null;                                    // burned subtitles need the picture
  const r = cutPoints(info, c); if (!r) return null;
  return { file: f, info, cut: r };
}
// key-frame aligned cut: start within 0.5 s after "from"; end at the end of the file or within 0.5 s before "to". Otherwise the picture must be re-encoded.
function cutPoints(info, c) {
  const secOf = i => (info.cts[i] - info.shift) / info.ts, atEnd = c.to >= info.duration - 0.05;
  let a = 0; while (a < info.count && !(info.key[a] && secOf(a) >= c.from - 0.05)) a++;
  if (a >= info.count || secOf(a) - c.from > 0.5) return null;
  let b = info.count;
  if (!atEnd) { b = -1; for (let i = info.count - 1; i > a; i--) if (info.key[i] && secOf(i) <= c.to + 0.05) { b = i; break; } if (b < 0 || c.to - secOf(b) > 0.5) return null; }
  return { a, b };
}
export async function copyExport(P, { onProgress, signal, fileOf }, got) {
  const { file, info } = got, c = P.clips[0], t0 = performance.now(), ts = info.ts;
  const secOf = i => (info.cts[i] - info.shift) / ts;
  const { a, b } = got.cut;
  const startS = secOf(a); let endS = 0; for (let i = a; i < b; i++) endS = Math.max(endS, secOf(i) + 1 / (info.count / info.duration));
  const lay = [{ c: { ...c, from: startS, to: Math.min(c.to, endS), speed: 1 }, start: 0, end: Math.min(c.to, endS) - startS, xin: 0, xout: 0 }], T = lay[0].end;
  const opfs = !!(await store.streamMode()), id = uid();
  let writable = null, target;
  if (opfs) { writable = await store.openWritable(id); target = new StreamTarget({ onData: (d, pos) => { Promise.resolve(writable.write({ type: "write", data: d, position: pos })).catch(() => {}); }, chunked: true, chunkSize: 1 << 24 }); }
  else { if (file.size > 400e6) throw new Error(L("هذا المتصفح يبني الملف في الذاكرة والملف كبير", "This browser builds the file in memory and the file is large")); target = new ArrayBufferTarget(); }
  const acfg = { codec: "mp4a.40.2", sampleRate: 48000, numberOfChannels: 2, bitrate: 192000 }, aac = await aacAvailable(acfg);
  const muxer = new Muxer({ target, video: { codec: /^avc/.test(info.codec) ? "avc" : "hevc", width: info.w, height: info.h }, audio: aac ? { codec: "aac", numberOfChannels: 2, sampleRate: 48000 } : undefined, fastStart: opfs ? false : "in-memory", firstTimestampBehavior: "offset" });
  let fail = null; const aenc = aac ? await makeAac(muxer, acfg, e => { fail = e; }) : null;
  try {
    const meta = { decoderConfig: { codec: info.codec, description: info.cfg.description, codedWidth: info.w, codedHeight: info.h } }, dts0 = info.dts[a];
    for (let i = a; i < b;) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      let j = i, end = info.off[i] + info.sizes[i]; while (j + 1 < b && info.off[j + 1] === end && j - i < 63 && end - info.off[i] < 32e6) { j++; end += info.sizes[j]; }
      const buf = new Uint8Array(await file.slice(info.off[i], end).arrayBuffer());
      for (let k = i, p = 0; k <= j; k++) {
        const dts = (info.cts[k] - dts0) * 1e6 / ts, off = (info.cts[k] - info.dts[k]) * 1e6 / ts, dur = (k + 1 < info.count ? info.dts[k + 1] - info.dts[k] : info.dts[k] - info.dts[k - 1]) * 1e6 / ts;
        muxer.addVideoChunkRaw(buf.slice(p, p + info.sizes[k]), info.key[k] ? "key" : "delta", Math.round(dts), Math.round(dur), k === i && i === a ? meta : undefined, Math.round(off)); p += info.sizes[k];
      }
      i = j + 1; if (i % 50 < 2) onProgress?.(0.6 * (i - a) / (b - a), 0);
    }
    if (aenc) for (let w0 = 0; w0 < T; w0 += 20) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError"); if (fail) throw fail;
      const w1 = Math.min(T, w0 + 20), mix = await mixWindow(P, lay, w0, w1, fileOf), n = mix[0].length;
      for (let p = 0; p < n; p += 48000) { const len = Math.min(48000, n - p), part = new Float32Array(len * 2); part.set(mix[0].subarray(p, p + len), 0); part.set(mix[1].subarray(p, p + len), len); aenc.encode(mkAudio(part, len, Math.round((w0 + p / 48000) * 1e6))); }
      while (aenc.encodeQueueSize > 20) await new Promise(r => setTimeout(r, 4));
      onProgress?.(0.6 + 0.39 * w1 / T, 0);
    }
    await aenc?.flush(); muxer.finalize();
    let size = 0;
    if (writable) { await writable.close(); writable = null; size = (await (await (await (await navigator.storage.getDirectory()).getDirectoryHandle("media")).getFileHandle(id)).getFile()).size; }
    const item = { id, name: L("مونتاج", "Edit") + " " + new Date().toISOString().slice(0, 16).replace(/[T:]/g, "-") + ".mp4", type: "video/mp4", added: Date.now(), cues: [], size, where: "opfs" };
    if (target instanceof ArrayBufferTarget) { const blob = new Blob([target.buffer], { type: "video/mp4" }); item.size = blob.size; await store.save(item, new Response(blob).body); } else await store.put(item);
    onProgress?.(1, 0);
    const took = (performance.now() - t0) / 1000;
    return { item, info: { copied: true, noAudio: !aenc, inMemory: !opfs, W: info.w, H: info.h, fps: +(info.count / info.duration).toFixed(2), codec: info.codec, audio: "mp4a.40.2", seconds: T, took, speedX: T / took, hdr: info.hdr, decoder: 0, seek: 0 } };
  } catch (e) { try { aenc?.close(); } catch {} if (writable) { await writable.abort().catch(() => {}); (await navigator.storage.getDirectory().then(d => d.getDirectoryHandle("media"))).removeEntry(id).catch(() => {}); } throw e; }
}

// ---- audio encoding: native AudioEncoder (AAC) when the browser has it, otherwise the bundled WebAssembly AAC-LC encoder
const nativeAac = async cfg => !!globalThis.AudioEncoder && !!(await AudioEncoder.isConfigSupported(cfg).catch(() => ({}))).supported;
async function aacAvailable(cfg, force) { return (!force?.wasmAac && await nativeAac(cfg)) || (typeof Worker === "function"); }
async function makeAac(muxer, cfg, onFail, force) {
  if (!force?.wasmAac && await nativeAac(cfg)) { const e = new AudioEncoder({ output: (c, m) => muxer.addAudioChunk(c, m), error: onFail }); e.configure(cfg); return e; }
  const { AacFallback } = await import("./aacfallback.js"), e = new AacFallback({ output: (d, ts, du, m) => muxer.addAudioChunkRaw(d, "key", ts, du, m), error: onFail }); await e.configure(cfg); return e;
}
// planar stereo block -> AudioData, or a minimal stand-in where this browser has no AudioData (the wasm encoder only needs copyTo)
const mkAudio = (part, len, ts) => globalThis.AudioData ? new AudioData({ format: "f32-planar", sampleRate: 48000, numberOfFrames: len, numberOfChannels: 2, timestamp: ts, data: part })
  : { numberOfFrames: len, timestamp: ts, copyTo: (dst, o) => dst.set(part.subarray(o.planeIndex * len, (o.planeIndex + 1) * len)), close() {} };

export async function exportProject(P, { onProgress, signal, cuesOf, fileOf, force }) {
  if (!P.clips.length) throw new Error(L("لا توجد مقاطع", "No clips"));
  if (!force?.noCopy) { const got = await canCopy(P, fileOf).catch(() => null); if (got) return copyExport(P, { onProgress, signal, fileOf }, got); }
  if (!globalThis.VideoEncoder) throw new Error(L("المتصفح لا يدعم ترميز الفيديو (WebCodecs)", "This browser has no WebCodecs video encoder"));
  const lay = layout(P), T = total(P), infos = new Map(), files = new Map(), srcs = new Map(), stats = { decoder: 0, seek: 0, hdr: false };
  for (const c of P.clips) if (!infos.has(c.item)) { const f = await fileOf(c.item); files.set(c.item, f); const i = await openVideo(f).catch(() => null); infos.set(c.item, i); if (i?.hdr) stats.hdr = true; }
  const getSrc = o => {
    if (!srcs.has(o.c.id)) { const i = infos.get(o.c.item), f = files.get(o.c.item); srcs.set(o.c.id, i && !force?.seek ? new VideoSource(f, i, o.c.from) : new SeekSource(f)); }
    return srcs.get(o.c.id);
  };
  const first = infos.get(P.clips[0].item); let W, H;
  if (first) { const turn = first.rot === 90 || first.rot === 270; W = turn ? first.dh : first.dw; H = turn ? first.dw : first.dh; } else { const s = new SeekSource(files.get(P.clips[0].item)); await s.ready; W = s.v.videoWidth || 1280; H = s.v.videoHeight || 720; s.release(); }
  if (P.res !== "source") { const h = +P.res; if (H > h) { W = Math.round(W * h / H); H = h; } }
  if (force?.size) [W, H] = force.size;
  W -= W % 2; H -= H % 2;
  const fps = +P.fps || 30, vcfg = await pickVideoConfig(W, H, fps);
  if (!vcfg) throw new Error(L("هذا الجهاز لا يرمّز الفيديو بهذه الدقة والمعدل", "This device cannot encode video at this size and frame rate"));
  const acfg = { codec: "mp4a.40.2", sampleRate: 48000, numberOfChannels: 2, bitrate: 192000 };
  const aac = await aacAvailable(acfg, force);   // native AAC, else the bundled WebAssembly AAC encoder (Safari without audio WebCodecs)
  const opfs = !!(await store.streamMode());
  if (!opfs && T * vcfg.bitrate / 8 > 400e6) throw new Error(L("هذا المتصفح يبني الملف في الذاكرة؛ اختر دقة أقل أو مدة أقصر (الحد نحو 400 ميجابايت)", "This browser builds the file in memory; choose a lower size or a shorter edit (limit about 400 MB)"));
  const id = uid(); let writable = null, target;
  if (opfs) { writable = await store.openWritable(id); target = new StreamTarget({ onData: (d, pos) => { Promise.resolve(writable.write({ type: "write", data: d, position: pos })).catch(() => {}); }, chunked: true, chunkSize: 1 << 24 }); }
  else target = new ArrayBufferTarget();
  const muxer = new Muxer({ target, video: { codec: "avc", width: W, height: H, frameRate: fps }, audio: aac ? { codec: "aac", numberOfChannels: 2, sampleRate: 48000 } : undefined, fastStart: opfs ? false : "in-memory", firstTimestampBehavior: "offset" });
  let fail = null;
  const venc = new VideoEncoder({ output: mp4Output(muxer), error: e => { fail = e; } }); venc.configure(vcfg);
  const aenc = aac ? await makeAac(muxer, acfg, e => { fail = e; }, force) : null;
  const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(W, H) : Object.assign(document.createElement("canvas"), { width: W, height: H }), ctx = cv.getContext("2d", { alpha: false });
  const N = Math.ceil(T * fps), t0 = performance.now();
  try {
    for (let i = 0; i < N; i++) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError"); if (fail) throw fail;
      const t = i / fps, act = active(lay, t), layers = [];
      for (const o of act) {
        let s = getSrc(o), r;
        try { r = await s.frameAt(Math.max(0, srcTime(o, t))); }
        catch (e) {   // the hardware decoder gave up on this file (seen on iPhone): carry on with the <video> reader instead of failing the export
          if (s.kind !== "decoder" || force?.noFallback) throw e;
          try { s.release(); } catch {} s = new SeekSource(files.get(o.c.item)); srcs.set(o.c.id, s); stats.decoderFallback = (stats.decoderFallback || 0) + 1; stats.decoderError = String(e && e.message || e).slice(0, 80);
          r = await s.frameAt(Math.max(0, srcTime(o, t)));
        }
        layers.push({ o, ...r });
      }
      draw(ctx, W, H, P, layers, t, cuesOf);
      const frame = new VideoFrame(cv, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps) });
      venc.encode(frame, { keyFrame: i % (fps * 2) === 0 }); frame.close();
      while (venc.encodeQueueSize > 6) await new Promise(r => setTimeout(r, 2));
      if (i % 5 === 0) { const p = i / N * 0.85; onProgress?.(p, (performance.now() - t0) / 1000 / Math.max(p, 0.001) * (1 - p)); }
      for (const [k, s] of srcs) if (!lay.find(o => o.c.id === k && o.end > t)) { s.release(); srcs.delete(k); }   // done with this clip
    }
    for (const s of srcs.values()) stats[s.kind]++; for (const [, s] of srcs) s.release();
    for (const i of infos.values()) if (i?.hdr) stats.hdr = true;
    await venc.flush();
    if (aenc) for (let w0 = 0; w0 < T; w0 += 20) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      const w1 = Math.min(T, w0 + 20), mix = await mixWindow(P, lay, w0, w1, fileOf), n = mix[0].length;
      for (let p = 0; p < n; p += 48000) {
        const len = Math.min(48000, n - p), part = new Float32Array(len * 2); part.set(mix[0].subarray(p, p + len), 0); part.set(mix[1].subarray(p, p + len), len);
        aenc.encode(mkAudio(part, len, Math.round((w0 + p / 48000) * 1e6)));
      }
      while (aenc.encodeQueueSize > 20) await new Promise(r => setTimeout(r, 4));
      onProgress?.(0.85 + 0.14 * w1 / T, 0);
    }
    await aenc?.flush();
    muxer.finalize();
    let size = 0;
    if (writable) { await writable.close(); writable = null; size = (await (await (await (await navigator.storage.getDirectory()).getDirectoryHandle("media")).getFileHandle(id)).getFile()).size; }
    const item = { id, name: L("مونتاج", "Edit") + " " + new Date().toISOString().slice(0, 16).replace(/[T:]/g, "-") + ".mp4", type: "video/mp4", added: Date.now(), cues: [], size, where: "opfs" };
    if (target instanceof ArrayBufferTarget) { const blob = new Blob([target.buffer], { type: "video/mp4" }); item.size = blob.size; await store.save(item, new Response(blob).body); } else await store.put(item);
    onProgress?.(1, 0);
    const took = (performance.now() - t0) / 1000;
    return { item, info: { noAudio: !aenc, inMemory: !opfs, W, H, fps, codec: vcfg.codec, audio: acfg.codec, seconds: T, took, speedX: T / took, bitrate: vcfg.bitrate, ...stats } };
  } catch (e) {
    try { venc.close(); aenc?.close(); } catch {}
    for (const s of srcs.values()) s.release();
    if (writable) { await writable.abort().catch(() => {}); (await navigator.storage.getDirectory().then(d => d.getDirectoryHandle("media"))).removeEntry(id).catch(() => {}); }
    throw e;
  }
}

// ------------------------------------------------------------ page
export async function editorPage({ h, card, dim, toast, t, size, download, runClean, paintTasks, local }) {
  const P = load(), items = await store.list(), byId = new Map(items.map(i => [i.id, i]));
  // every change goes through save(): it autosaves the project and keeps up to 100 snapshots for undo / redo
  const hist = [JSON.stringify(P)], redoS = [];
  const save = () => { const s = JSON.stringify(P); try { localStorage.setItem(KEY, s); } catch {} if (s !== hist[hist.length - 1]) { hist.push(s); if (hist.length > 100) hist.shift(); redoS.length = 0; } };
  const restore = s => { for (const k of Object.keys(P)) delete P[k]; Object.assign(P, { ...fresh(), ...JSON.parse(s) }); sel = null; try { localStorage.setItem(KEY, s); } catch {} paintAll(); frame(true); };
  const undo = () => { if (hist.length > 1) { redoS.push(hist.pop()); restore(hist[hist.length - 1]); } };
  const redo = () => { if (redoS.length) { const s = redoS.pop(); hist.push(s); restore(s); } };
  if (window.__pfKeys) removeEventListener("keydown", window.__pfKeys);
  window.__pfKeys = e => { if (!(e.ctrlKey || e.metaKey) || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName)) return; const k = e.key.toLowerCase(); if (k === "z" && !e.shiftKey) { e.preventDefault(); undo(); } else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); redo(); } };
  addEventListener("keydown", window.__pfKeys);
  let sel = null, playing = false, now = 0, raf = 0, last = 0, exp = null;
  const vids = new Map();
  const cuesOf = id => (byId.get(id)?.cues || []).filter(c => c.end > c.start);
  const pickable = items.filter(i => /^(video|audio)\//.test(i.type || "") || /\.(mp4|mkv|webm|mov|m4v)$/i.test(i.name));
  const canvas = h("canvas", { width: 960, height: 540, style: "width:100%;background:#000;border-radius:12px;display:block" }), ctx = canvas.getContext("2d");
  const clock = h("span", { className: "dim" }), seek = h("input", { type: "range", min: 0, max: 1000, value: 0, oninput: () => { now = seek.value / 1000 * total(P); frame(true); } });
  const tl = h("div", { style: "position:relative;overflow-x:auto;border:1px solid var(--line);border-radius:12px;padding:6px;background:var(--bg)", dir: "ltr" });
  const inspector = h("div", {}), outBox = h("div", {});
  for (const box of [outBox, inspector]) { const rc = box.replaceChildren.bind(box); box.replaceChildren = (...n) => rc(...n.flat().filter(x => x !== null && x !== undefined && x !== false)); }   // optional notes may be null
  const PXS = () => Math.max(6, Math.min(40, 900 / Math.max(10, total(P))));

  async function mediaFor(c) {
    let m = vids.get(c.id);
    if (!m) { const f = await store.file(byId.get(c.item)), v = document.createElement("video"); v.playsInline = true; v.preload = "auto"; v.src = URL.createObjectURL(f); m = { v, a: null, cid: null }; vids.set(c.id, m); await new Promise(ok => { v.onloadedmetadata = ok; v.onerror = ok; setTimeout(ok, 4000); }); }
    if (c.clean && m.cid !== c.clean.id) { const e = byId.get(c.clean.id) || await store.get(c.clean.id); if (e) { if (m.a) URL.revokeObjectURL(m.a.src); m.a = new Audio(URL.createObjectURL(await store.file(e))); m.cid = c.clean.id; } }
    if (!c.clean && m.a) { m.a.pause(); m.a = null; m.cid = null; }
    return m;
  }
  const stopAll = () => vids.forEach(m => { m.v.pause(); m.a?.pause(); });
  async function frame(seeking) {
    const lay = layout(P); if (!lay.length) { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 960, 540); ctx.fillStyle = "#888"; ctx.font = "32px sans-serif"; ctx.textAlign = "center"; ctx.fillText(L("اختر ملفًا من «إضافة» ثم اضغط «إضافة مقطع»", "Pick a file under Add, then press Add clip"), 480, 280); ctx.textAlign = "start"; return paintClock(); }
    now = Math.max(0, Math.min(now, total(P) - 0.001)); const act = active(lay, now), layers = [], ids = new Set(act.map(o => o.c.id));
    for (const [id, m] of vids) if (!ids.has(id)) { if (!m.v.paused) m.v.pause(); m.a?.pause(); }
    for (const o of act) {
      const c = o.c, m = await mediaFor(c), want = srcTime(o, now), g = Math.max(0, Math.min(1, gainOf(P, o, now))), cleanOk = m.a && c.clean && want >= c.clean.from && want <= c.clean.to;
      const v = m.v; v.playbackRate = Math.min(16, Math.max(0.0625, c.speed)); v.preservesPitch = true; v.muted = !!cleanOk || g === 0; v.volume = g;
      if (seeking || Math.abs(v.currentTime - want) > 0.35) v.currentTime = want;
      if (seeking && v.readyState < 2) await new Promise(ok => { v.addEventListener("loadeddata", ok, { once: true }); setTimeout(ok, 1500); });   // first picture of a freshly opened clip
      if (m.a) { m.a.playbackRate = v.playbackRate; m.a.preservesPitch = true; m.a.volume = g; const aw = want - c.clean.from; if (cleanOk && (seeking || Math.abs(m.a.currentTime - aw) > 0.35)) m.a.currentTime = Math.max(0, aw); }
      const wantAudio = playing && cleanOk;
      if (playing && v.paused) v.play().catch(() => {}); if (!playing && !v.paused) v.pause();
      if (m.a) { if (wantAudio && m.a.paused) m.a.play().catch(() => {}); if (!wantAudio && !m.a.paused) m.a.pause(); }
      layers.push({ o, img: v });
    }
    draw(ctx, 960, 540, P, layers, now, cuesOf); paintClock();
  }
  function paintClock() { clock.textContent = `${fmt(now)} / ${fmt(total(P))}`; seek.value = total(P) ? Math.round(now / total(P) * 1000) : 0; paintHead(); }
  function loop(ts) { if (!playing) return; now += (ts - last) / 1000; last = ts; if (now >= total(P)) { playing = false; now = 0; stopAll(); } frame(false); raf = requestAnimationFrame(loop); }
  const play = h("button", { className: "primary", onclick: () => { playing = !playing; play.textContent = playing ? "⏸" : "▶"; if (playing) { last = performance.now(); raf = requestAnimationFrame(loop); } else stopAll(); } }, "▶");

  let head = null;
  function paintHead() { if (head) head.style.left = 6 + now * PXS() + "px"; }
  function paintTimeline() {
    const px = PXS(), lay = layout(P), W = Math.max(total(P) * px + 40, 300);
    const row = (label, blocks) => h("div", { style: `position:relative;height:34px;margin:3px 0;width:${W}px` }, h("span", { style: "position:absolute;left:0;top:0;font-size:11px;opacity:.5;z-index:1" }, label), ...blocks);
    const blk = (id, left, width, text, color, kind) => h("div", { onclick: () => { sel = { kind, id }; paintAll(); }, title: text, style: `position:absolute;left:${left}px;width:${Math.max(width, 6)}px;top:8px;height:24px;border-radius:6px;background:${color};color:#000;font-size:11px;overflow:hidden;white-space:nowrap;padding:3px 5px;box-sizing:border-box;cursor:pointer;${sel && sel.id === id ? "outline:2px solid #fff" : ""}` }, text);
    head = h("div", { style: "position:absolute;top:0;bottom:0;width:2px;background:#fff;z-index:3;pointer-events:none" });
    tl.replaceChildren(h("div", { style: `position:relative;width:${W}px`, onclick: e => { if (e.target.closest("[title]")) return; const r = e.currentTarget.getBoundingClientRect(); now = Math.max(0, (e.clientX - r.left - 6) / px); frame(true); } },
      row("V", lay.map(o => blk(o.c.id, o.start * px, dur(o.c) * px, `${o.c.name}${o.c.clean ? " ♪" : ""}`, "#ffd400", "clip"))),
      row("T", P.texts.map(x => blk(x.id, x.start * px, x.dur * px, x.text, "#7dd3fc", "text"))),
      row("▣", P.images.map(x => blk(x.id, x.start * px, x.dur * px, "img", "#a7f3d0", "image"))), head));
    paintHead();
  }
  const num = (label, get, set, step = 0.1, min = 0, max) => h("label", { className: "dim", style: "display:flex;flex-direction:column;gap:2px;min-width:90px" }, label, h("input", { type: "number", step, min, max, value: +get().toFixed(2), onchange: e => { set(+e.target.value); save(); paintAll(); frame(true); } }));
  function paintInspector() {
    if (!sel) return inspector.replaceChildren(dim(L("اختر عنصرًا في الخط الزمني", "Select something on the timeline")));
    if (sel.kind === "clip") {
      const i = P.clips.findIndex(c => c.id === sel.id), c = P.clips[i]; if (!c) return inspector.replaceChildren();
      const it = byId.get(c.item), len = it?.duration || 1e5;
      inspector.replaceChildren(h("div", { className: "row" }, h("b", {}, c.name), c.clean ? h("span", { className: "ok" }, L("صوت بلا موسيقى", "music removed")) : null),
        h("div", { className: "row" }, num(L("من (ث)", "From (s)"), () => c.from, v => { c.from = Math.min(v, c.to - 0.1); }), num(L("إلى (ث)", "To (s)"), () => c.to, v => { c.to = Math.max(v, c.from + 0.1); }),
          num(L("السرعة", "Speed"), () => c.speed, v => { c.speed = Math.min(8, Math.max(0.1, v)); }, 0.25, 0.1, 8), num(L("الصوت", "Volume"), () => c.vol, v => { c.vol = Math.min(2, Math.max(0, v)); }, 0.1, 0, 2)),
        h("div", { className: "row" },
          h("button", { onclick: () => { if (now <= layout(P)[i].start + 0.1 || now >= layout(P)[i].end - 0.1) return toast(L("ضع المؤشر داخل المقطع", "Put the playhead inside the clip")); const cut = srcTime(layout(P)[i], now); const b = { ...c, id: uid(), from: cut }; c.to = cut; P.clips.splice(i + 1, 0, b); sel = { kind: "clip", id: b.id }; save(); paintAll(); } }, L("قصّ عند المؤشر", "Split at playhead")),
          h("button", { onclick: () => { if (i > 0) { [P.clips[i - 1], P.clips[i]] = [P.clips[i], P.clips[i - 1]]; save(); paintAll(); frame(true); } } }, "◀"),
          h("button", { onclick: () => { if (i < P.clips.length - 1) { [P.clips[i + 1], P.clips[i]] = [P.clips[i], P.clips[i + 1]]; save(); paintAll(); frame(true); } } }, "▶"),
          h("button", { onclick: () => { P.clips.splice(i, 1); sel = null; save(); paintAll(); frame(true); } }, L("حذف", "Delete")),
          h("button", { className: "primary", onclick: async e => { e.currentTarget.disabled = true; try { await runClean(it, c); save(); toast(L("اكتملت إزالة الموسيقى", "Music removal done")); } catch (er) { toast(String(er.message || er)); } paintAll(); } }, L("إزالة الموسيقى من المقطع", "Remove music from clip")),
          c.clean ? h("button", { onclick: () => { c.clean = null; save(); paintAll(); } }, L("الصوت الأصلي", "Use original sound")) : null),
        h("a", { href: "#item/" + c.item, className: "btn" }, L("تفريغ الكلام والترجمة لهذا الملف", "Transcribe / translate this file")), dim(it?.cues?.length ? L(`${it.cues.length} سطر ترجمة تُحرق على الفيديو عند التفعيل`, `${it.cues.length} subtitle lines, burned in when enabled`) : L("لا توجد ترجمة لهذا الملف بعد", "No subtitles for this file yet")));
    } else {
      const list = sel.kind === "text" ? P.texts : P.images, x = list.find(q => q.id === sel.id); if (!x) return inspector.replaceChildren();
      inspector.replaceChildren(sel.kind === "text" ? h("input", { value: x.text, oninput: e => { x.text = e.target.value; save(); frame(true); }, onchange: paintAll }) : null,
        h("div", { className: "row" }, num(L("يبدأ (ث)", "Start (s)"), () => x.start, v => { x.start = v; }), num(L("المدة (ث)", "Length (s)"), () => x.dur, v => { x.dur = Math.max(0.2, v); }),
          num("X", () => x.x, v => { x.x = Math.min(1, v); }, 0.02, 0, 1), num("Y", () => x.y, v => { x.y = Math.min(1, v); }, 0.02, 0, 1),
          sel.kind === "text" ? num(L("الحجم", "Size"), () => x.size, v => { x.size = Math.max(0.02, v); }, 0.01, 0.02, 0.3) : num(L("العرض", "Width"), () => x.w, v => { x.w = Math.min(1, v); }, 0.05, 0.05, 1),
          sel.kind === "text" ? h("input", { type: "color", value: x.color, style: "width:60px", onchange: e => { x.color = e.target.value; save(); frame(true); } }) : null),
        h("button", { onclick: () => { list.splice(list.indexOf(x), 1); sel = null; save(); paintAll(); frame(true); } }, L("حذف", "Delete")));
    }
  }
  const paintAll = () => { paintTimeline(); paintInspector(); paintClock(); };

  const addSel = h("select", {}, ...pickable.map(i => h("option", { value: i.id }, "⁨" + i.name + "⁩")));
  const imgIn = h("input", { type: "file", accept: "image/*", hidden: true, onchange: async e => { const f = e.target.files[0]; if (!f) return; if (f.size > 4 * 2 ** 20) return toast(L("الصورة أكبر من 4 ميجابايت", "Picture over 4 MB")); const src = await new Promise(ok => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(f); }); const x = { id: uid(), src, start: now, dur: 3, x: 0.05, y: 0.05, w: 0.2 }; P.images.push(x); sel = { kind: "image", id: x.id }; save(); paintAll(); frame(true); } });
  const projIn = h("input", { type: "file", accept: ".json,application/json", hidden: true, onchange: async e => { const f = e.target.files[0]; e.target.value = ""; if (!f) return; try { const o = JSON.parse(await f.text()); if (!Array.isArray(o.clips)) throw 0; const missing = o.clips.filter(c => !byId.has(c.item)).length; if (!confirm(L("استبدال المشروع الحالي؟", "Replace the current project?"))) return; restore(JSON.stringify(o)); save(); toast(missing ? L(`${missing} مقطع ملفه غير موجود في هذه المكتبة`, `${missing} clip(s) use files that are not in this library`) : L("فُتح المشروع", "Project opened")); } catch { toast(L("ملف مشروع غير صالح", "Not a valid project file")); } } });
  const opt = (v, a, b) => h("option", { value: v }, L(a, b));
  const sTrans = h("select", { onchange: e => { P.trans = e.target.value; save(); frame(true); } }, opt("none", "بلا انتقال", "No transition"), opt("dip", "انتقال عبر الأسود", "Dip to black"), opt("cross", "تلاشٍ متقاطع", "Cross-fade"));
  const sRes = h("select", { onchange: e => { P.res = e.target.value; save(); } }, opt("source", "دقة المصدر (حتى 4K)", "Source size (up to 4K)"), opt("1080", "1080p", "1080p"), opt("720", "720p", "720p"));
  const sFps = h("select", { onchange: e => { P.fps = +e.target.value; save(); } }, opt("24", "24 إطارًا", "24 fps"), opt("30", "30 إطارًا", "30 fps"), opt("60", "60 إطارًا", "60 fps"));
  const sSubs = h("input", { type: "checkbox", checked: P.subs, onchange: e => { P.subs = e.target.checked; save(); frame(true); } });
  sTrans.value = P.trans; sRes.value = P.res; sFps.value = String(P.fps);
  const prog = h("progress", { max: 1, value: 0, style: "width:100%;display:none" }), eta = dim("");
  const expBtn = h("button", { className: "primary", onclick: async () => {
    if (!P.clips.length) return toast(L("أضف مقطعًا أولًا", "Add a clip first"));
    expBtn.disabled = true; cancelBtn.hidden = false; prog.style.display = ""; outBox.replaceChildren(); exp = new AbortController();
    const id = "export" + Date.now(), job = { title: L("تصدير المونتاج", "Export edit"), p: 0, abort: exp }; local.set(id, job);
    try {
      const r = await exportProject(P, { signal: exp.signal, cuesOf, fileOf: async k => store.file(byId.get(k) || await store.get(k)), onProgress: (p, left) => { prog.value = p; job.p = p; job.eta = left; eta.textContent = left ? `${L("المتبقي", "left")} ${fmt(left)}` : ""; paintTasks(); } });
      job.done = true; const f = await store.file(r.item), i = r.info;
      outBox.replaceChildren(h("video", { src: URL.createObjectURL(f), controls: true, style: "width:100%;border-radius:12px" }), dim(`${i.W}×${i.H} · ${i.fps} fps · ${i.codec} / ${i.audio} · ${fmt(i.seconds)} → ${fmt(i.took)} (${i.speedX.toFixed(1)}×) · ${size(r.item.size)}`), i.copied ? h("p", { className: "ok" }, L("الصورة نُسخت كما هي دون إعادة ترميز (الدقة والمعدل وHDR محفوظة)", "The picture was copied as is, not re-encoded (size, frame rate and HDR kept)")) : null, i.noAudio ? h("p", { className: "bad" }, L("هذا الجهاز لا يرمّز الصوت: الملف بلا صوت", "This device cannot encode audio: the file has no sound")) : null, i.hdr ? h("p", { className: "bad" }, L("تنبيه: مصدر HDR حُوّل إلى SDR في هذا المسار", "Note: an HDR source was converted to SDR on this path")) : null, h("button", { onclick: () => download(f, r.item.name) }, L("تنزيل الملف", "Download file")), dim(L("محفوظ أيضًا في المكتبة. HDR لا يُحفظ في هذا المسار.", "Also saved in the library. HDR is not kept on this path.")));
    } catch (e) { job.error = e.name === "AbortError" ? t("cancelled") : String(e.message || e); outBox.replaceChildren(h("p", { className: "bad" }, job.error)); }
    expBtn.disabled = false; cancelBtn.hidden = true; prog.style.display = "none"; paintTasks();
  } }, L("تصدير MP4", "Export MP4")), cancelBtn = h("button", { hidden: true, onclick: () => exp?.abort() }, t("cancel"));

  setTimeout(() => { paintAll(); frame(true); }, 0);
  return [h("h1", {}, L("المونتاج", "Editor")),
    card(canvas, h("div", { className: "row" }, play, seek, clock), tl, inspector),
    card(h("h2", {}, L("إضافة", "Add")), h("div", { className: "row" }, addSel,
      h("button", { onclick: async () => { const it = byId.get(addSel.value); if (!it) return toast(L("المكتبة فارغة", "The library is empty")); const v = document.createElement("video"); v.src = URL.createObjectURL(await store.file(it)); await new Promise(ok => { v.onloadedmetadata = ok; v.onerror = ok; setTimeout(ok, 4000); }); const d = v.duration > 0 && isFinite(v.duration) ? v.duration : 60; URL.revokeObjectURL(v.src); const c = { id: uid(), item: it.id, name: it.name, from: 0, to: d, speed: 1, vol: 1, clean: null }; P.clips.push(c); sel = { kind: "clip", id: c.id }; save(); paintAll(); frame(true); } }, L("إضافة مقطع", "Add clip")),
      h("button", { onclick: () => { const x = { id: uid(), text: L("نص جديد", "New text"), start: now, dur: 3, x: 0.1, y: 0.1, size: 0.07, color: "#ffd400" }; P.texts.push(x); sel = { kind: "text", id: x.id }; save(); paintAll(); frame(true); } }, L("إضافة نص", "Add text")),
      h("button", { onclick: () => imgIn.click() }, L("إضافة صورة", "Add picture")), imgIn,
      h("button", { onclick: () => { if (confirm(L("مسح المشروع؟", "Clear the project?"))) { Object.assign(P, fresh()); sel = null; save(); paintAll(); frame(true); } } }, L("مشروع جديد", "New project")),
      h("button", { title: "Ctrl+Z", onclick: undo }, "↶ " + L("تراجع", "Undo")), h("button", { title: "Ctrl+Y", onclick: redo }, "↷ " + L("إعادة", "Redo")),
      h("button", { onclick: () => download(new Blob([JSON.stringify(P)], { type: "application/json" }), "PureFlash-project.json") }, L("حفظ المشروع كملف", "Save project file")),
      h("button", { onclick: () => projIn.click() }, L("فتح مشروع", "Open project file")), projIn)),
    card(h("h2", {}, L("التصدير", "Export")), h("div", { className: "row" }, sTrans, sRes, sFps, h("label", { className: "chk" }, sSubs, " " + L("حرق الترجمة", "Burn subtitles"))),
      dim(L("الدقة والمعدل بحسب قدرة ترميز هذا الجهاز؛ لا رفع اصطناعي للدقة. التصدير يعمل إطارًا بإطار ويكتب مباشرة إلى القرص.", "Size and rate follow this device's encoder; no artificial upscaling. Export works frame by frame and writes straight to disk.")),
      h("div", { className: "row" }, expBtn, cancelBtn), prog, eta, outBox)];
}
