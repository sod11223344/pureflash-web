// Speech recognition in the browser: Whisper Base (multilingual, int8) through Transformers.js, in a worker so the page stays smooth.
import { setupOrt } from "./ai.js";

// A host that limits file size (25 MiB) keeps the larger model files as parts with a .json list: Transformers.js gets them joined.
const realFetch = self.fetch.bind(self);
self.fetch = async (input, init) => {
  const url = typeof input === "string" ? input : input.url;
  if (/\/models\/whisper\/.*\.onnx$/.test(url)) {
    try {
      const m = await realFetch(url + ".json");
      if (m.ok && (m.headers.get("content-type") || "").includes("json")) {
        const parts = (await m.json()).parts, dir = url.slice(0, url.lastIndexOf("/") + 1), bufs = [];
        for (const p of parts) bufs.push(await (await realFetch(dir + p)).arrayBuffer());
        return new Response(new Blob(bufs), { status: 200, headers: { "content-type": "application/octet-stream" } });
      }
    } catch {}
  }
  return realFetch(input, init);
};

let asr = null, pending = null;
const say = m => postMessage(m);

async function load(threads) {
  const ort = await setupOrt(threads);
  const { pipeline, env } = await import("./vendor/whisper/transformers.web.min.js");
  env.allowLocalModels = true; env.allowRemoteModels = false; env.useBrowserCache = false;
  env.localModelPath = new URL("models/whisper/", location.href).href;
  const seen = {};
  return pipeline("automatic-speech-recognition", "whisper-base", {
    device: "wasm", dtype: { encoder_model: "q8", decoder_model_merged: "q8" },
    progress_callback: p => { if (p.status === "progress" && p.file) { seen[p.file] = p.loaded; say({ type: "bytes", n: Object.values(seen).reduce((a, b) => a + b, 0) }); } },
  });
}

let mt = null, mtPending = null;
async function loadMt(threads) {
  const ort = await setupOrt(threads);
  const { pipeline, env } = await import("./vendor/whisper/transformers.web.min.js");
  env.allowLocalModels = true; env.allowRemoteModels = false; env.useBrowserCache = false;
  env.localModelPath = new URL("models/whisper/", location.href).href;
  return pipeline("translation", "opus-mt-en-ar", { device: "wasm", dtype: { encoder_model: "q8", decoder_model_merged: "q8" } });
}

addEventListener("message", async ({ data }) => {
  if (data.type === "mt") {                                   // English -> Arabic, a list of sentences
    try {
      if (!mt) { say({ type: "stage", stage: "model" }); mt ||= await (mtPending ||= loadMt(data.threads)); }
      say({ type: "stage", stage: "process" });
      const out = []; 
      for (let i = 0; i < data.texts.length; i += 8) {
        const r = await mt(data.texts.slice(i, i + 8), { num_beams: 2, max_new_tokens: 200 });
        out.push(...r.map(x => x.translation_text)); say({ type: "progress", p: Math.min(1, (i + 8) / data.texts.length) });
      }
      say({ type: "mt-done", id: data.id, texts: out });
    } catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
    return;
  }
  if (data.type !== "asr") return;
  try {
    if (!asr) { say({ type: "stage", stage: "model" }); asr ||= await (pending ||= load(data.threads)); }
    say({ type: "stage", stage: "process" });
    const opt = { return_timestamps: true, chunk_length_s: 30, stride_length_s: 5, task: "transcribe" };
    if (data.lang) opt.language = data.lang;
    const t0 = performance.now(), out = await asr(data.audio, opt);
    const cues = (out.chunks || []).map(c => ({ start: (c.timestamp[0] ?? 0) + data.offset, end: (c.timestamp[1] ?? c.timestamp[0] + 2) + data.offset, text: c.text.trim() })).filter(c => c.text && !/^[BLANK_AUDIO]$/.test(c.text));
    say({ type: "done", id: data.id, cues, took: (performance.now() - t0) / 1000 });
  } catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
});
