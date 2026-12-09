// Video editor: clips on a timeline (trim, split, order, speed, volume), text and picture overlays, dip-to-black transitions, subtitles burned in,
// music removal per clip, and an MP4 export by WebCodecs (frame by frame, written straight to disk, never the whole film in RAM).
// Not preserved: HDR (frames pass through a canvas = SDR), the pitch of sped-up audio (it follows the speed).
import * as store from "./store.js";
import { extract } from "./audio.js";
import { lang } from "./i18n.js";
import { Muxer, ArrayBufferTarget, FileSystemWritableFileStreamTarget } from "./vendor/mux/mp4-muxer.mjs";

const L = (ar, en) => lang() === "en" ? en : ar;
const KEY = "pf.project", DIP = 0.4;
const fresh = () => ({ clips: [], texts: [], images: [], trans: "none", subs: true, res: "source", fps: 30 });
const load = () => { try { return { ...fresh(), ...JSON.parse(localStorage.getItem(KEY)) }; } catch { return fresh(); } };
const uid = () => crypto.randomUUID?.() || String(Date.now()) + Math.random().toString(16).slice(2);
const dur = c => Math.max(0.05, (c.to - c.from) / c.speed);
const fmt = s => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

// ------------------------------------------------------------ timeline maths (shared by preview and export)
function layout(P) { let at = 0; return P.clips.map(c => { const o = { c, start: at, end: at + dur(c) }; at = o.end; return o; }); }
const total = P => P.clips.reduce((a, c) => a + dur(c), 0);
function whereIs(lay, t) { return lay.find(o => t >= o.start && t < o.end) || lay[lay.length - 1]; }
const srcTime = (o, t) => o.c.from + (t - o.start) * o.c.speed;
const fadeOf = (P, o, t) => P.trans === "dip" ? Math.max(0, Math.min(1, (t - o.start) / DIP, (o.end - t) / DIP)) : 1;

const imgCache = new Map();
function bitmap(src) {
  if (!imgCache.has(src)) { const i = new Image(); i.src = src; imgCache.set(src, i); }
  return imgCache.get(src);
}
function draw(ctx, W, H, P, o, t, video, cuesOf) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  if (video && video.videoWidth) {
    const s = Math.min(W / video.videoWidth, H / video.videoHeight), w = video.videoWidth * s, h = video.videoHeight * s;
    ctx.globalAlpha = fadeOf(P, o, t); ctx.drawImage(video, (W - w) / 2, (H - h) / 2, w, h); ctx.globalAlpha = 1;
  }
  for (const im of P.images) if (t >= im.start && t < im.start + im.dur) {
    const b = bitmap(im.src); if (b.complete && b.naturalWidth) { const w = im.w * W, h = w * b.naturalHeight / b.naturalWidth; ctx.drawImage(b, im.x * W, im.y * H, w, h); }
  }
  for (const tx of P.texts) if (t >= tx.start && t < tx.start + tx.dur) {
    ctx.font = `700 ${Math.round(tx.size * H)}px system-ui, sans-serif`; ctx.fillStyle = tx.color; ctx.textBaseline = "top"; ctx.shadowColor = "#000"; ctx.shadowBlur = H * 0.01;
    ctx.fillText(tx.text, tx.x * W, tx.y * H); ctx.shadowBlur = 0;
  }
  if (P.subs && o) {
    const st = srcTime(o, t), cues = cuesOf(o.c.item), cue = cues.find(q => st >= q.start && st < q.end);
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

// ------------------------------------------------------------ export
const CODECS = ["avc1.640034", "avc1.640033", "avc1.64002a", "avc1.640028", "avc1.4d0028", "avc1.42001f"];
async function pickVideoConfig(W, H, fps) {
  const bitrate = Math.round(Math.min(80e6, W * H * fps * 0.12));
  for (const codec of CODECS) for (const hw of ["prefer-hardware", "no-preference"]) {
    const cfg = { codec, width: W, height: H, bitrate, framerate: fps, hardwareAcceleration: hw, avc: { format: "avc" } };
    try { if ((await VideoEncoder.isConfigSupported(cfg)).supported) return cfg; } catch {}
  }
  return null;
}
async function audioChunk(file, from, len, speed, vol, fadeIn, fadeOut, outLen) {
  const got = await extract(file, from, len), ch = got.channels, n = ch[0].length;
  const ctx = new OfflineAudioContext(2, Math.max(1, Math.ceil(outLen * 48000)), 48000), buf = ctx.createBuffer(2, n, 48000);
  buf.copyToChannel(ch[0], 0); buf.copyToChannel(ch[1] || ch[0], 1);
  const src = ctx.createBufferSource(), g = ctx.createGain(); src.buffer = buf; src.playbackRate.value = speed; src.connect(g).connect(ctx.destination);
  g.gain.setValueAtTime(vol * (fadeIn ? 0 : 1), 0); if (fadeIn) g.gain.linearRampToValueAtTime(vol, fadeIn);
  if (fadeOut) { g.gain.setValueAtTime(vol, Math.max(0, outLen - fadeOut)); g.gain.linearRampToValueAtTime(0, outLen); }
  src.start(); return ctx.startRendering();
}

export async function exportProject(P, { onProgress, signal, cuesOf, fileOf }) {
  if (!P.clips.length) throw new Error(L("لا توجد مقاطع", "No clips"));
  if (!globalThis.VideoEncoder) throw new Error(L("المتصفح لا يدعم ترميز الفيديو (WebCodecs)", "This browser has no WebCodecs video encoder"));
  const lay = layout(P), T = total(P), media = new Map();
  for (const c of P.clips) if (!media.has(c.item)) {
    const file = await fileOf(c.item), v = document.createElement("video"); v.muted = true; v.preload = "auto"; v.playsInline = true; v.src = URL.createObjectURL(file);
    await new Promise((ok, bad) => { v.onloadedmetadata = ok; v.onerror = () => bad(new Error(L("تعذّر فتح ", "Cannot open ") + file.name)); }); media.set(c.item, { v, file });
  }
  const first = media.get(P.clips[0].item).v; let W = first.videoWidth || 1280, H = first.videoHeight || 720;
  if (P.res !== "source") { const h = +P.res; if (H > h) { W = Math.round(W * h / H); H = h; } }
  W -= W % 2; H -= H % 2;
  const fps = +P.fps || 30, vcfg = first.videoWidth ? await pickVideoConfig(W, H, fps) : null;
  if (!vcfg) throw new Error(L("هذا الجهاز لا يرمّز الفيديو بهذه الدقة والمعدل", "This device cannot encode video at this size and frame rate"));
  const acfgAac = { codec: "mp4a.40.2", sampleRate: 48000, numberOfChannels: 2, bitrate: 192000 };
  const aac = globalThis.AudioEncoder && (await AudioEncoder.isConfigSupported(acfgAac).catch(() => ({}))).supported;
  const acfg = aac ? acfgAac : { codec: "opus", sampleRate: 48000, numberOfChannels: 2, bitrate: 160000 };
  const opfs = navigator.storage?.getDirectory && globalThis.FileSystemFileHandle?.prototype.createWritable;
  const id = uid(); let writable = null, target;
  if (opfs) { const d = await (await navigator.storage.getDirectory()).getDirectoryHandle("media", { create: true }); writable = await (await d.getFileHandle(id, { create: true })).createWritable(); target = new FileSystemWritableFileStreamTarget(writable); }
  else target = new ArrayBufferTarget();
  const muxer = new Muxer({ target, video: { codec: "avc", width: W, height: H, frameRate: fps }, audio: globalThis.AudioEncoder ? { codec: aac ? "aac" : "opus", numberOfChannels: 2, sampleRate: 48000 } : undefined, fastStart: opfs ? false : "in-memory", firstTimestampBehavior: "offset" });
  let fail = null;
  const venc = new VideoEncoder({ output: (c, m) => muxer.addVideoChunk(c, m), error: e => { fail = e; } }); venc.configure(vcfg);
  const aenc = globalThis.AudioEncoder ? new AudioEncoder({ output: (c, m) => muxer.addAudioChunk(c, m), error: e => { fail = e; } }) : null; aenc?.configure(acfg);
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H; const ctx = cv.getContext("2d", { alpha: false });
  const N = Math.ceil(T * fps), t0 = performance.now();
  try {
    // video: every output frame is a seek + draw + encode
    for (let i = 0; i < N; i++) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError"); if (fail) throw fail;
      const t = i / fps, o = whereIs(lay, t), m = media.get(o.c.item), want = Math.min(srcTime(o, t), (m.v.duration || 1e9) - 0.001);
      if (Math.abs(m.v.currentTime - want) > 1 / 240) { m.v.currentTime = want; await new Promise(ok => { const f = () => ok(); m.v.addEventListener("seeked", f, { once: true }); setTimeout(ok, 3000); }); }
      draw(ctx, W, H, P, o, t, m.v.videoWidth ? m.v : null, cuesOf);
      const frame = new VideoFrame(cv, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps) });
      venc.encode(frame, { keyFrame: i % (fps * 2) === 0 }); frame.close();
      while (venc.encodeQueueSize > 6) await new Promise(r => setTimeout(r, 4));
      if (i % 5 === 0) { const p = i / N * 0.85; onProgress?.(p, (performance.now() - t0) / 1000 / Math.max(p, 0.001) * (1 - p)); }
    }
    await venc.flush();
    // audio: per clip in 30 s pieces of the source, mixed through an offline context (speed, volume, dip fades), then encoded
    if (aenc) for (const o of lay) {
      const c = o.c, cleanOk = c.clean && c.from >= c.clean.from - 0.01 && c.to <= c.clean.to + 0.01;
      const file = cleanOk ? await fileOf(c.clean.id) : media.get(c.item).file, base = cleanOk ? c.clean.from : 0, STEP = 30;
      for (let a = c.from; a < c.to - 0.001; a += STEP) {
        if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
        const b = Math.min(c.to, a + STEP), outLen = (b - a) / c.speed, tl0 = o.start + (a - c.from) / c.speed;
        const buf = await audioChunk(file, a - base, b - a, c.speed, c.vol, P.trans === "dip" && a === c.from ? DIP : 0, P.trans === "dip" && b === c.to ? DIP : 0, outLen);
        const n = buf.length, data = new Float32Array(n * 2); data.set(buf.getChannelData(0), 0); data.set(buf.getChannelData(1), n);
        for (let p = 0; p < n; p += 48000) {
          const len = Math.min(48000, n - p), part = new Float32Array(len * 2); part.set(data.subarray(p, p + len), 0); part.set(data.subarray(n + p, n + p + len), len);
          aenc.encode(new AudioData({ format: "f32-planar", sampleRate: 48000, numberOfFrames: len, numberOfChannels: 2, timestamp: Math.round((tl0 + p / 48000) * 1e6), data: part }));
        }
        onProgress?.(0.85 + 0.14 * (o.start + (b - c.from) / c.speed) / T, 0);
      }
      await aenc.flush();
    }
    muxer.finalize();
    let size = 0;
    if (writable) { await writable.close(); writable = null; size = (await (await (await (await navigator.storage.getDirectory()).getDirectoryHandle("media")).getFileHandle(id)).getFile()).size; }
    const item = { id, name: L("مونتاج", "Edit") + " " + new Date().toISOString().slice(0, 16).replace(/[T:]/g, "-") + ".mp4", type: "video/mp4", added: Date.now(), cues: [], size, where: "opfs" };
    if (!writable && target instanceof ArrayBufferTarget) { const blob = new Blob([target.buffer], { type: "video/mp4" }); await store.save(item, new Response(blob).body); } else await store.put(item);
    onProgress?.(1, 0);
    return { item, info: { W, H, fps, codec: vcfg.codec, audio: acfg.codec, seconds: T, took: (performance.now() - t0) / 1000, bitrate: vcfg.bitrate } };
  } catch (e) {
    try { venc.close(); aenc?.close(); } catch {}
    if (writable) { await writable.abort().catch(() => {}); (await navigator.storage.getDirectory().then(d => d.getDirectoryHandle("media"))).removeEntry(id).catch(() => {}); }
    throw e;
  } finally { for (const m of media.values()) URL.revokeObjectURL(m.v.src); }
}

// ------------------------------------------------------------ page
export async function editorPage({ h, card, dim, toast, t, size, download, runClean, paintTasks, local }) {
  const P = load(), items = await store.list(), byId = new Map(items.map(i => [i.id, i]));
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(P)); } catch {} };
  let sel = null, playing = false, now = 0, raf = 0, last = 0, exp = null;
  const vids = new Map();
  const cuesOf = id => (byId.get(id)?.cues || []).filter(c => c.end > c.start);
  const pickable = items.filter(i => /^(video|audio)\//.test(i.type || "") || /\.(mp4|mkv|webm|mov|m4v)$/i.test(i.name));
  const canvas = h("canvas", { width: 960, height: 540, style: "width:100%;background:#000;border-radius:12px;display:block" }), ctx = canvas.getContext("2d");
  const clock = h("span", { className: "dim" }), seek = h("input", { type: "range", min: 0, max: 1000, value: 0, oninput: () => { now = seek.value / 1000 * total(P); frame(true); } });
  const tl = h("div", { style: "position:relative;overflow-x:auto;border:1px solid var(--line);border-radius:12px;padding:6px;background:var(--bg)", dir: "ltr" });
  const inspector = h("div", {}), outBox = h("div", {});
  const PXS = () => Math.max(6, Math.min(40, 900 / Math.max(10, total(P))));

  async function videoFor(c) {
    if (!vids.has(c.item)) { const f = await store.file(byId.get(c.item)), v = document.createElement("video"); v.playsInline = true; v.preload = "auto"; v.src = URL.createObjectURL(f); vids.set(c.item, v); await new Promise(ok => { v.onloadedmetadata = ok; v.onerror = ok; setTimeout(ok, 4000); }); }
    return vids.get(c.item);
  }
  async function frame(seeking) {
    const lay = layout(P); if (!lay.length) { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 960, 540); return paintClock(); }
    now = Math.max(0, Math.min(now, total(P) - 0.001)); const o = whereIs(lay, now), v = await videoFor(o.c), want = srcTime(o, now);
    for (const [id, x] of vids) if (id !== o.c.item && !x.paused) x.pause();
    v.muted = o.c.vol === 0; v.volume = Math.min(1, o.c.vol); v.playbackRate = Math.min(16, Math.max(0.0625, o.c.speed));
    if (seeking || Math.abs(v.currentTime - want) > 0.35) v.currentTime = want;
    if (playing && v.paused) v.play().catch(() => {}); if (!playing && !v.paused) v.pause();
    draw(ctx, 960, 540, P, o, now, v, cuesOf); paintClock();
  }
  function paintClock() { clock.textContent = `${fmt(now)} / ${fmt(total(P))}`; seek.value = total(P) ? Math.round(now / total(P) * 1000) : 0; paintHead(); }
  function loop(ts) { if (!playing) return; now += (ts - last) / 1000; last = ts; if (now >= total(P)) { playing = false; now = 0; vids.forEach(v => v.pause()); } frame(false); raf = requestAnimationFrame(loop); }
  const play = h("button", { className: "primary", onclick: () => { playing = !playing; play.textContent = playing ? "⏸" : "▶"; if (playing) { last = performance.now(); raf = requestAnimationFrame(loop); } else vids.forEach(v => v.pause()); } }, "▶");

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

  const addSel = h("select", {}, ...pickable.map(i => h("option", { value: i.id }, i.name)));
  const imgIn = h("input", { type: "file", accept: "image/*", hidden: true, onchange: async e => { const f = e.target.files[0]; if (!f) return; if (f.size > 4 * 2 ** 20) return toast(L("الصورة أكبر من 4 ميجابايت", "Picture over 4 MB")); const src = await new Promise(ok => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(f); }); const x = { id: uid(), src, start: now, dur: 3, x: 0.05, y: 0.05, w: 0.2 }; P.images.push(x); sel = { kind: "image", id: x.id }; save(); paintAll(); frame(true); } });
  const opt = (v, a, b) => h("option", { value: v }, L(a, b));
  const sTrans = h("select", { onchange: e => { P.trans = e.target.value; save(); frame(true); } }, opt("none", "بلا انتقال", "No transition"), opt("dip", "انتقال عبر الأسود", "Dip to black"));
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
      outBox.replaceChildren(h("video", { src: URL.createObjectURL(f), controls: true, style: "width:100%;border-radius:12px" }), dim(`${i.W}×${i.H} · ${i.fps} fps · ${i.codec} / ${i.audio} · ${fmt(i.seconds)} → ${fmt(i.took)} · ${size(r.item.size)}`), h("button", { onclick: () => download(f, r.item.name) }, L("تنزيل الملف", "Download file")), dim(L("محفوظ أيضًا في المكتبة. HDR لا يُحفظ في هذا المسار.", "Also saved in the library. HDR is not kept on this path.")));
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
      h("button", { onclick: () => { if (confirm(L("مسح المشروع؟", "Clear the project?"))) { Object.assign(P, fresh()); sel = null; save(); paintAll(); frame(true); } } }, L("مشروع جديد", "New project")))),
    card(h("h2", {}, L("التصدير", "Export")), h("div", { className: "row" }, sTrans, sRes, sFps, h("label", { className: "chk" }, sSubs, " " + L("حرق الترجمة", "Burn subtitles"))),
      dim(L("الدقة والمعدل بحسب قدرة ترميز هذا الجهاز؛ لا رفع اصطناعي للدقة. التصدير يعمل إطارًا بإطار ويكتب مباشرة إلى القرص.", "Size and rate follow this device's encoder; no artificial upscaling. Export works frame by frame and writes straight to disk.")),
      h("div", { className: "row" }, expBtn, cancelBtn), prog, eta, outBox)];
}
