// One-page device check: runs every phone test by itself and writes a single report to copy or share.
import { probe, tuneChoice, engineTier } from "./device.js";
import * as store from "./store.js";
import { Muxer, ArrayBufferTarget } from "./vendor/mux/mp4-muxer.mjs";
import { AacFallback } from "./aacfallback.js";
import { exportProject } from "./editor.js";

const $ = id => document.getElementById(id), out = $("out"), rep = $("rep"), bar = $("bar");
const lines = [], sec = ms => (ms / 1000).toFixed(1) + " s";
function add(name, ok, detail) {
  lines.push(`${ok === null ? "SKIP" : ok ? "PASS" : "FAIL"}  ${name}${detail ? " — " + detail : ""}`);
  const d = document.createElement("div"); d.className = "row2 " + (ok === null ? "skip" : ok ? "pass" : "fail"); d.textContent = (ok === null ? "– " : ok ? "✓ " : "✗ ") + name + (detail ? " · " + detail : ""); out.append(d);
  rep.textContent = lines.join("\n");
}
async function step(name, fn) { const t0 = performance.now(); try { const r = await fn(); add(name, r?.ok ?? true, (r?.d ? r.d + " · " : "") + sec(performance.now() - t0)); } catch (e) { add(name, false, String(e && e.message || e).slice(0, 160)); } }

// a 3 s test movie made with the browser's own encoders: moving picture + tone
export async function makeSource() {
  if (!globalThis.VideoEncoder) throw new Error("no VideoEncoder");
  const W = 320, H = 240, fps = 30, N = 90, vc = { codec: "avc1.42001f", width: W, height: H, bitrate: 600000, framerate: fps };
  if (!(await VideoEncoder.isConfigSupported(vc).catch(() => ({}))).supported) throw new Error("H.264 encode not supported");
  const target = new ArrayBufferTarget(), mux = new Muxer({ target, video: { codec: "avc", width: W, height: H, frameRate: fps }, audio: { codec: "aac", numberOfChannels: 2, sampleRate: 48000 }, fastStart: "in-memory", firstTimestampBehavior: "offset" });
  let fail = null; const ve = new VideoEncoder({ output: (c, m) => mux.addVideoChunk(c, m), error: e => { fail = e; } }); ve.configure(vc);
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H; const ctx = cv.getContext("2d");
  for (let i = 0; i < N; i++) { ctx.fillStyle = "#123"; ctx.fillRect(0, 0, W, H); ctx.fillStyle = "#fc0"; ctx.fillRect(10 + i * 3, 80, 60, 60); const f = new VideoFrame(cv, { timestamp: Math.round(i * 1e6 / fps) }); ve.encode(f, { keyFrame: i % 30 === 0 }); f.close(); if (fail) throw fail; }
  await ve.flush();
  const ae = new AacFallback({ output: (d, ts, du, m) => mux.addAudioChunkRaw(d, "key", ts, du, m), error: e => { fail = e; } }); await ae.configure({ sampleRate: 48000, numberOfChannels: 2, bitrate: 128000 });
  for (let s = 0; s < 3; s++) { const part = new Float32Array(96000); for (let i = 0; i < 48000; i++) { part[i] = 0.3 * Math.sin(2 * Math.PI * 440 * (s * 48000 + i) / 48000); part[48000 + i] = part[i]; } ae.encode({ numberOfFrames: 48000, timestamp: s * 1e6, copyTo: (d, o) => d.set(part.subarray(o.planeIndex * 48000, (o.planeIndex + 1) * 48000)), close() {} }); }
  await ae.flush(); ae.close(); mux.finalize(); if (fail) throw fail;
  const blob = new Blob([target.buffer], { type: "video/mp4" }), item = { id: "pf-selftest-" + Date.now(), name: "selftest.mp4", type: "video/mp4", added: Date.now(), cues: [], size: blob.size };
  await store.save(item, new Response(blob).body); return item;
}
async function checkFile(item, expect) {
  const f = await store.file(item), v = document.createElement("video"); v.muted = true; v.src = URL.createObjectURL(f);
  await new Promise((ok, no) => { v.onloadedmetadata = ok; v.onerror = () => no(new Error("the file does not open")); setTimeout(() => no(new Error("timeout opening the file")), 8000); });
  let audio = "not checked"; try { const ab = await new (self.AudioContext || self.webkitAudioContext)().decodeAudioData(await f.arrayBuffer()); let s = 0; const c = ab.getChannelData(0); for (let i = 0; i < c.length; i += 7) s += c[i] * c[i]; audio = "audio " + ab.duration.toFixed(2) + " s rms " + Math.sqrt(s / (c.length / 7)).toFixed(3); if (Math.sqrt(s / (c.length / 7)) < 0.02) throw new Error("silent audio"); } catch (e) { if (/silent/.test(e.message)) throw e; audio = "audio decode not available here"; }
  URL.revokeObjectURL(v.src); if (Math.abs(v.duration - expect) > 0.4) throw new Error(`duration ${v.duration.toFixed(2)} s, expected ${expect}`);
  return { ok: true, d: `${v.videoWidth}×${v.videoHeight}, ${v.duration.toFixed(2)} s, ${audio}, ${Math.round(f.size / 1024)} KB` };
}

$("go").onclick = async () => {
  $("go").disabled = true; out.replaceChildren(); lines.length = 0; bar.style.display = ""; bar.value = 0;
  lines.push(`PureFlash ${globalThis.PF_VERSION || ""} · ${new Date().toISOString().slice(0, 16)} · ${navigator.userAgent}`);
  const caps = await probe(); let n = 0; const total = 7 + ($("oSpeed").checked ? 1 : 0) + ($("oMt").checked ? 1 : 0), tick = () => { bar.value = ++n / total; };
  await step("القدرات", async () => { tick(); return { ok: true, d: `WebGPU ${caps.webgpu}, f16 ${caps.gpuF16}, threads ${caps.threads}, cores ${caps.cores}, memory hint ${caps.memoryHint}, OPFS ${caps.opfs}, VideoEncoder ${!!globalThis.VideoEncoder}, AudioEncoder ${!!globalThis.AudioEncoder}, engine ${caps.engine}, window ${caps.winSec}s` }; });
  await step("التخزين", async () => { tick(); const e = await navigator.storage?.estimate?.(); const p = await navigator.storage?.persist?.().catch(() => false); return { ok: !!e, d: e ? `${Math.round(e.usage / 1e6)} MB of ${Math.round(e.quota / 1e6)} MB, persistent ${p}` : "no estimate" }; });
  let src = null;
  await step("إنشاء فيديو اختبار (ترميز H.264 + AAC)", async () => { src = await makeSource(); tick(); return { ok: true, d: Math.round(src.size / 1024) + " KB" }; });
  await step("فتح فيديو الاختبار في المتصفح", async () => {
    if (!src) throw new Error("لا فيديو اختبار");
    const f = await store.file(src), bytes = await f.arrayBuffer(), tryOpen = blob => new Promise(ok => { const v = document.createElement("video"); v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = URL.createObjectURL(blob); v.onloadedmetadata = () => ok("ok " + v.duration.toFixed(2) + " s"); v.onerror = () => ok("error " + (v.error ? v.error.code + " " + (v.error.message || "") : "?")); setTimeout(() => ok("timeout"), 6000); });
    const a = await tryOpen(f), b2 = await tryOpen(new Blob([bytes], { type: "video/mp4" })), brands = new TextDecoder().decode(new Uint8Array(bytes, 4, 12));
    tick(); return { ok: a.startsWith("ok"), d: `من المخزن: ${a}; من الذاكرة: ${b2}; ${brands.replace(/[^ -~]/g, ".")}; VideoDecoder ${!!globalThis.VideoDecoder}` };
  });
  const P = () => ({ clips: [{ id: "c1", item: src.id, name: "t", from: 0, to: 3, speed: 1, vol: 1, clean: null }], texts: [{ id: "x", text: "PureFlash", start: 0.5, dur: 1.5, x: 0.1, y: 0.1, size: 0.1, color: "#ffd400" }], images: [], trans: "none", subs: false, res: "source", fps: 30 });
  const made = [];
  for (const [label, force] of [["تصدير MP4 (المسار العادي)", { noCopy: true }], ["تصدير MP4 (مرمّز AAC البديل)", { noCopy: true, wasmAac: true }]]) {
    await step(label, async () => {
      if (!src) throw new Error("لا فيديو اختبار");
      let p = 0; const r = await exportProject(P(), { cuesOf: () => [], fileOf: async k => store.file(await store.get(k)), onProgress: x => { p = x; }, force }); made.push(r.item);
      const c = await checkFile(r.item, 3); tick(); return { ok: !r.info.noAudio && c.ok, d: `${c.d}, speed ${r.info.speedX.toFixed(1)}×, audio ${r.info.audio}` };
    });
  }
  if ($("oSpeed").checked) await step("سرعة إزالة الموسيقى (10 ثوانٍ)", async () => {
    const ep = caps.webgpu ? "webgpu" : caps.simd ? "wasm" : null; if (!ep) throw new Error("لا يوجد محرك");
    const L = 480000, ch = [new Float32Array(L), new Float32Array(L)]; for (let i = 0; i < L; i++) { const v = 0.2 * Math.sin(i * 0.05) + 0.05 * (Math.random() - 0.5); ch[0][i] = v; ch[1][i] = v * 0.9; }
    const w = new Worker("aiworker.js", { type: "module" }); let stage = "model";
    const res = await new Promise((ok, no) => { w.onerror = e => no(new Error(e.message || "worker")); w.onmessage = ({ data: m }) => { if (m.type === "stage") { stage = m.stage; bar.value = n / total; } else if (m.type === "done") ok(m); else if (m.type === "error") no(new Error(`${m.stage}: ${m.message}`)); }; w.postMessage({ type: "run", ep, tune: tuneChoice(), window: Math.round(caps.winSec * 48000), channels: ch }, ch.map(c => c.buffer)); });
    w.terminate(); const sp = JSON.parse(localStorage.getItem("pf.speed") || "{}"); sp[ep] = +(res.took / (2 * Math.max(1, 10 / 4))).toFixed(2); localStorage.setItem("pf.speed", JSON.stringify(sp));
    const ti = engineTier(ep); tick(); return { ok: true, d: `${res.took.toFixed(1)} s for 10 s of audio (${ep}); class ${ti.tier}, ${ti.rtf}× real time` };
  });
  if ($("oMt").checked) await step("ترجمة اليابانية والإيطالية", async () => {
    const run = (pivot, texts) => new Promise((ok, no) => { const w = new Worker("asrworker.js", { type: "module" }); w.onerror = e => no(new Error(e.message)); w.onmessage = ({ data: m }) => { if (m.type === "mt-done") { w.terminate(); ok(m.texts); } else if (m.type === "error") { w.terminate(); no(new Error(m.message)); } }; w.postMessage({ type: "mt", id: 1, texts, pivot, threads: 1, big: false }); });
    const a = await run("ja", ["今日はとても良い天気ですね。"]), b = await run("it", ["Non so cosa fare, ma ti prometto che domani ti chiamo."]); tick();
    return { ok: /[؀-ۿ]/.test(a[0] || "") && /[؀-ۿ]/.test(b[0] || ""), d: `${a[0]} | ${b[0]}` };
  });
  for (const it of [src, ...made]) if (it) await store.remove(it).catch(() => {});   // only the files this check made
  add("تنظيف ملفات الاختبار", true, ""); bar.style.display = "none"; $("go").disabled = false; $("copy").hidden = false; $("share").hidden = !navigator.share;
  const fails = lines.filter(l => l.startsWith("FAIL")).length; lines.push(fails ? `النتيجة: ${fails} فشل` : "النتيجة: كل الاختبارات نجحت"); rep.textContent = lines.join("\n");
};
$("copy").onclick = async () => { try { await navigator.clipboard.writeText(rep.textContent); $("copy").textContent = "تم النسخ ✓"; } catch { const r = document.createRange(); r.selectNodeContents(rep); getSelection().removeAllRanges(); getSelection().addRange(r); } };
$("share").onclick = () => navigator.share({ title: "PureFlash device check", text: rep.textContent }).catch(() => {});
