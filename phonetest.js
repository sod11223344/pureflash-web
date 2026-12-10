// One-page device check: runs the phone tests by itself and writes a single report to copy or share.
// "Video and export only" (quick) and the full check use the same steps; every step is independent and reports its own result.
import { probe, tuneChoice, engineTier } from "./device.js";
import * as store from "./store.js";
import { Muxer, ArrayBufferTarget } from "./vendor/mux/mp4-muxer.mjs";
import { AacFallback } from "./aacfallback.js";
import { exportProject } from "./editor.js";
import { openVideo } from "./videodec.js";
import { mp4Output, info as avcInfo } from "./avcnorm.js";

const $ = id => document.getElementById(id), out = $("out"), rep = $("rep"), bar = $("bar");
const lines = [], sec = ms => (ms / 1000).toFixed(1) + " s";
function add(name, ok, detail) {
  lines.push(`${ok === null ? "SKIP" : ok ? "PASS" : "FAIL"}  ${name}${detail ? " — " + detail : ""}`);
  const d = document.createElement("div"); d.className = "row2 " + (ok === null ? "skip" : ok ? "pass" : "fail"); d.textContent = (ok === null ? "– " : ok ? "✓ " : "✗ ") + name + (detail ? " · " + detail : ""); out.append(d);
  rep.textContent = lines.join("\n");
}
async function step(name, fn) { const t0 = performance.now(); try { const r = await fn(); add(name, r?.ok ?? true, (r?.d ? r.d + " · " : "") + sec(performance.now() - t0)); } catch (e) { add(name, false, String(e && e.message || e).slice(0, 200)); } }
const hex = (a, n) => [...new Uint8Array(a).subarray(0, n)].map(x => x.toString(16).padStart(2, "0")).join("");
const tryOpen = blob => new Promise(ok => { const v = document.createElement("video"); v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = URL.createObjectURL(blob); v.onloadedmetadata = () => ok("ok " + v.duration.toFixed(2) + " s " + v.videoWidth + "×" + v.videoHeight); v.onerror = () => ok("ERROR " + (v.error ? v.error.code : "?") + (v.error?.message ? " " + v.error.message : "")); setTimeout(() => ok("timeout"), 6000); });

// a 3 s test movie made with the browser's own encoders: moving picture + tone
export async function makeSource() {
  if (!globalThis.VideoEncoder) throw new Error("no VideoEncoder");
  const W = 320, H = 240, fps = 30, N = 90;
  let vc = { codec: "avc1.42001f", width: W, height: H, bitrate: 600000, framerate: fps, avc: { format: "avc" } };
  if (!(await VideoEncoder.isConfigSupported(vc).catch(() => ({}))).supported) { delete vc.avc; if (!(await VideoEncoder.isConfigSupported(vc).catch(() => ({}))).supported) throw new Error("H.264 encode not supported"); }
  const target = new ArrayBufferTarget(), mux = new Muxer({ target, video: { codec: "avc", width: W, height: H, frameRate: fps }, audio: { codec: "aac", numberOfChannels: 2, sampleRate: 48000 }, fastStart: "in-memory", firstTimestampBehavior: "offset" });
  let fail = null; const ve = new VideoEncoder({ output: mp4Output(mux), error: e => { fail = e; } }); ve.configure(vc);
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H; const ctx = cv.getContext("2d");
  for (let i = 0; i < N; i++) { ctx.fillStyle = "#123"; ctx.fillRect(0, 0, W, H); ctx.fillStyle = "#fc0"; ctx.fillRect(10 + i * 3, 80, 60, 60); const f = new VideoFrame(cv, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps) }); ve.encode(f, { keyFrame: i % 30 === 0 }); f.close(); if (fail) throw fail; }
  await ve.flush();
  const ae = new AacFallback({ output: (d, ts, du, m) => mux.addAudioChunkRaw(d, "key", ts, du, m), error: e => { fail = e; } }); await ae.configure({ sampleRate: 48000, numberOfChannels: 2, bitrate: 128000 });
  for (let s = 0; s < 3; s++) { const part = new Float32Array(96000); for (let i = 0; i < 48000; i++) { part[i] = 0.3 * Math.sin(2 * Math.PI * 440 * (s * 48000 + i) / 48000); part[48000 + i] = part[i]; } ae.encode({ numberOfFrames: 48000, timestamp: s * 1e6, copyTo: (d, o) => d.set(part.subarray(o.planeIndex * 48000, (o.planeIndex + 1) * 48000)), close() {} }); }
  await ae.flush(); ae.close(); mux.finalize(); if (fail) throw fail;
  const blob = new Blob([target.buffer], { type: "video/mp4" }), item = { id: "pf-selftest-" + Date.now(), name: "selftest.mp4", type: "video/mp4", added: Date.now(), cues: [], size: blob.size };
  await store.save(item, new Response(blob).body); return item;
}
async function checkFile(item, expect) {
  const f = await store.file(item), o = await tryOpen(f);
  if (!o.startsWith("ok")) throw new Error("the exported file does not open: " + o);
  let audio = "audio not checked"; try { const ab = await new (self.AudioContext || self.webkitAudioContext)().decodeAudioData(await f.arrayBuffer()); let s = 0; const c = ab.getChannelData(0); for (let i = 0; i < c.length; i += 7) s += c[i] * c[i]; const rms = Math.sqrt(s / (c.length / 7)); audio = "audio " + ab.duration.toFixed(2) + " s rms " + rms.toFixed(3); if (rms < 0.005) throw new Error("silent audio"); } catch (e) { if (/silent/.test(e.message)) throw e; audio = "audio decode not available here"; }
  const d = +/ok ([\d.]+)/.exec(o)[1]; if (Math.abs(d - expect) > 0.5) throw new Error(`duration ${d} s, expected ${expect}`);
  return { ok: true, d: `${o}, ${audio}, ${Math.round(f.size / 1024)} KB` };
}
// does our own reader + the WebCodecs decoder accept the file: decodes EVERY frame, and on failure says which frame and what the NAL units look like
async function decodeProbe(file) {
  const i = await openVideo(file); if (!i) return "reader: no (codec or box not accepted)";
  const buf = new Uint8Array(await file.arrayBuffer()), nalOf = k => { const o = i.off[k], z = i.sizes[k], t = []; for (let p = o; p + 4 < o + z && t.length < 6;) { const l = (buf[p] << 24 | buf[p + 1] << 16 | buf[p + 2] << 8 | buf[p + 3]) >>> 0; if (l < 1 || p + 4 + l > o + z) { t.push("bad-len"); break; } t.push(buf[p + 4] & 31); p += 4 + l; } return t.join(","); };
  let n = 0, err = null, sent = 0; const dec = new VideoDecoder({ output: f => { n++; f.close(); }, error: e => { err = e; } }); dec.configure(i.cfg);
  for (let k = 0; k < i.count && !err; k++) {
    dec.decode(new EncodedVideoChunk({ type: i.key[k] ? "key" : "delta", timestamp: Math.round((i.cts[k] - i.shift) * 1e6 / i.ts), data: buf.subarray(i.off[k], i.off[k] + i.sizes[k]) })); sent++;
    if (k % 8 === 7) await new Promise(r => setTimeout(r, 5));
  }
  try { await dec.flush(); } catch (e) { err = err || e; } try { dec.close(); } catch {}
  const keys = [...i.key].reduce((a, v, k) => v ? a.concat(k) : a, []).slice(0, 6).join(",");
  let d = `reader ok ${i.cfg.codec} ${i.w}×${i.h}, ${i.count} frames, keys@${keys}, avcC ${hex(i.cfg.description, 14)}, decoded ${n}/${i.count}`;
  if (err || n < i.count) { const k = Math.min(n, i.count - 1); d += `, FAILED (${err?.message || "short"}) near frame ${k} nal[${nalOf(k)}] size ${i.sizes[k]} key ${i.key[k]}; frame0 nal[${nalOf(0)}]`; }
  return d;
}

async function run(o) {
  $("go").disabled = $("quick").disabled = true; out.replaceChildren(); lines.length = 0; bar.style.display = ""; bar.value = 0;
  lines.push(`PureFlash ${globalThis.PF_VERSION || ""} · ${new Date().toISOString().slice(0, 16)} · ${navigator.userAgent}`);
  const caps = await probe(); let n = 0; const total = 9 + (o.speed ? 1 : 0) + (o.mt ? 1 : 0), tick = () => { bar.value = ++n / total; };
  await step("القدرات", async () => { tick(); return { ok: true, d: `WebGPU ${caps.webgpu}, f16 ${caps.gpuF16}, threads ${caps.threads}, cores ${caps.cores}, memory ${caps.memoryHint}, OPFS ${caps.opfs}, VideoEncoder ${!!globalThis.VideoEncoder}, VideoDecoder ${!!globalThis.VideoDecoder}, AudioEncoder ${!!globalThis.AudioEncoder}, engine ${caps.engine}` }; });
  await step("التخزين", async () => { tick(); const e = await navigator.storage?.estimate?.(); return { ok: !!e, d: e ? `${Math.round(e.usage / 1e6)} MB of ${Math.round(e.quota / 1e6)} MB` : "no estimate" }; });
  await step("تخزين مباشر على القرص (OPFS)", async () => {
    const mode = await store.streamMode(); if (!mode) return { ok: false, d: "غير متاح: الملفات الكبيرة تُبنى في الذاكرة (حد 400 MB)" };
    const id = "pf-selftest-w-" + Date.now(), w = await store.openWritable(id), N = 24, blockMB = 4, blk = new Uint8Array(blockMB << 20);
    for (let i = 0; i < N; i++) { blk.fill(i + 1); await w.write({ type: "write", data: blk, position: i * blk.length }); }
    await w.write({ type: "write", data: new Uint8Array([9, 9, 9]), position: 5 }); await w.close();
    const f = await (await (await (await navigator.storage.getDirectory()).getDirectoryHandle("media")).getFileHandle(id)).getFile(), a = new Uint8Array(await f.slice(0, 8).arrayBuffer()), z = new Uint8Array(await f.slice(f.size - 2).arrayBuffer());
    await (await (await navigator.storage.getDirectory()).getDirectoryHandle("media")).removeEntry(id); tick();
    return { ok: f.size === N * blk.length && a[0] === 1 && a[5] === 9 && z[1] === N, d: `طريقة الكتابة: ${mode}, ${(f.size / 1048576) | 0} MB كُتبت وقُرئت بشكل صحيح` };
  });
  // 1. a known-good MP4 (H.264 baseline, AAC-LC, yuv420p, faststart, made with FFmpeg) shipped with the site
  let ref = null;
  await step("ملف مرجعي صالح: تنزيله وفتحه", async () => {
    const r = await fetch("selftest_ref.mp4", { cache: "no-store" }); if (!r.ok) throw new Error("HTTP " + r.status);
    const blob = new Blob([await r.arrayBuffer()], { type: "video/mp4" }); ref = { id: "pf-selftest-ref-" + Date.now(), name: "selftest_ref.mp4", type: "video/mp4", added: Date.now(), cues: [], size: blob.size };
    await store.save(ref, new Response(blob).body); const f = await store.file(ref), a = await tryOpen(f), b = await tryOpen(blob); tick();
    const dp = await decodeProbe(f).catch(e => "reader error " + e.message); return { ok: a.startsWith("ok") && b.startsWith("ok") && !/FAILED|reader error/.test(dp), d: `من المخزن: ${a}; من الذاكرة: ${b}; ${dp}` };
  });
  // 2. a file made inside the browser by its own encoders
  let src = null;
  await step("إنشاء فيديو اختبار داخل المتصفح (H.264 + AAC)", async () => { src = await makeSource(); tick(); return { ok: true, d: `${Math.round(src.size / 1024)} KB, encoder output ${avcInfo.format}, first bytes ${avcInfo.first}, description ${avcInfo.desc}` }; });
  await step("فتح الفيديو المُنشأ", async () => {
    if (!src) throw new Error("لا فيديو اختبار");
    const f = await store.file(src), bytes = await f.arrayBuffer(), a = await tryOpen(f), b = await tryOpen(new Blob([bytes], { type: "video/mp4" }));
    const at = new TextDecoder().decode(new Uint8Array(bytes, 4, 12)).replace(/[^\x20-\x7e]/g, "."); tick();
    const dp = await decodeProbe(f).catch(e => "reader error " + e.message); return { ok: a.startsWith("ok") && b.startsWith("ok") && !/FAILED|reader error/.test(dp), d: `من المخزن: ${a}; من الذاكرة: ${b}; ${at}; ${dp}` };
  });
  // 3. the real export path on the reference file (the file a user would import), both audio paths
  const made = [], P = item => ({ clips: [{ id: "c1", item: item.id, name: "t", from: 0, to: 3, speed: 1, vol: 1, clean: null }], texts: [{ id: "x", text: "PureFlash", start: 0.5, dur: 1.5, x: 0.1, y: 0.1, size: 0.1, color: "#ffd400" }], images: [], trans: "none", subs: false, res: "source", fps: 30 });
  for (const [label, force, item] of [["تصدير MP4 من الملف المرجعي (المسار العادي)", { noCopy: true }, () => ref], ["تصدير MP4 من الملف المرجعي (مرمّز AAC البديل)", { noCopy: true, wasmAac: true }, () => ref], ["تصدير MP4 من الفيديو المُنشأ", { noCopy: true }, () => src]]) {
    await step(label, async () => {
      const it = item(); if (!it) throw new Error("لا ملف مصدر");
      const r = await exportProject(P(it), { cuesOf: () => [], fileOf: async k => store.file(await store.get(k)), onProgress: () => {}, force }); made.push(r.item);
      const c = await checkFile(r.item, 3); tick(); return { ok: !r.info.noAudio && c.ok, d: `${c.d}, speed ${r.info.speedX.toFixed(1)}×, source reader ${r.info.decoder ? "decoder" : "seek"}${r.info.decoderFallback ? " (decoder failed, fell back: " + r.info.decoderError + ")" : ""}, audio ${r.info.audio}` };
    });
  }
  if (o.speed) await step("سرعة إزالة الموسيقى (10 ثوانٍ)", async () => {
    const ep = caps.webgpu ? "webgpu" : caps.simd ? "wasm" : null; if (!ep) throw new Error("لا يوجد محرك");
    const L = 480000, ch = [new Float32Array(L), new Float32Array(L)]; for (let i = 0; i < L; i++) { const v = 0.2 * Math.sin(i * 0.05) + 0.05 * (Math.random() - 0.5); ch[0][i] = v; ch[1][i] = v * 0.9; }
    const w = new Worker("aiworker.js", { type: "module" });
    const res = await new Promise((ok, no) => { w.onerror = e => no(new Error(e.message || "worker")); w.onmessage = ({ data: m }) => { if (m.type === "done") ok(m); else if (m.type === "error") no(new Error(`${m.stage}: ${m.message}`)); }; w.postMessage({ type: "run", ep, tune: tuneChoice(), window: Math.round(caps.winSec * 48000), channels: ch }, ch.map(c => c.buffer)); });
    w.terminate(); const sp = JSON.parse(localStorage.getItem("pf.speed") || "{}"); sp[ep] = +(res.took / (2 * Math.max(1, 10 / 4))).toFixed(2); localStorage.setItem("pf.speed", JSON.stringify(sp));
    const ti = engineTier(ep); tick(); return { ok: true, d: `${res.took.toFixed(1)} s for 10 s of audio (${ep}); class ${ti.tier}, ${ti.rtf}× real time` };
  });
  if (o.mt) await step("ترجمة اليابانية والإيطالية", async () => {
    const run1 = (pivot, texts) => new Promise((ok, no) => { const w = new Worker("asrworker.js", { type: "module" }); w.onerror = e => no(new Error(e.message)); w.onmessage = ({ data: m }) => { if (m.type === "mt-done") { w.terminate(); ok(m.texts); } else if (m.type === "error") { w.terminate(); no(new Error(m.message)); } }; w.postMessage({ type: "mt", id: 1, texts, pivot, threads: 1, big: false }); });
    const a = await run1("ja", ["今日はとても良い天気ですね。"]), b = await run1("it", ["Non so cosa fare, ma ti prometto che domani ti chiamo."]); tick();
    return { ok: /[؀-ۿ]/.test(a[0] || "") && /[؀-ۿ]/.test(b[0] || ""), d: `${a[0]} | ${b[0]}` };
  });
  for (const it of [src, ref, ...made]) if (it) await store.remove(it).catch(() => {});   // only the files this check made
  add("تنظيف ملفات الاختبار", true, ""); bar.style.display = "none"; $("go").disabled = $("quick").disabled = false; $("copy").hidden = false; $("share").hidden = !navigator.share;
  const fails = lines.filter(l => l.startsWith("FAIL")).length; lines.push(fails ? `النتيجة: ${fails} فشل` : "النتيجة: كل الاختبارات نجحت"); rep.textContent = lines.join("\n");
}
$("quick").onclick = () => run({ speed: false, mt: false });
$("go").onclick = () => run({ speed: $("oSpeed").checked, mt: $("oMt").checked });
$("copy").onclick = async () => { try { await navigator.clipboard.writeText(rep.textContent); $("copy").textContent = "تم النسخ ✓"; } catch { const r = document.createRange(); r.selectNodeContents(rep); getSelection().removeAllRanges(); getSelection().addRange(r); } };
$("share").onclick = () => navigator.share({ title: "PureFlash device check", text: rep.textContent }).catch(() => {});
