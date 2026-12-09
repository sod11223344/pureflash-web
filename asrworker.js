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

const say = m => postMessage(m);
const asrs = {};   // model name -> pipeline (Base stays loaded when Small is used and the other way round)
async function load(threads, name = "whisper-base", remote = false) {
  const ort = await setupOrt(threads);
  const { pipeline, env } = await import("./vendor/whisper/transformers.web.min.js");
  env.allowLocalModels = !remote; env.allowRemoteModels = !!remote; env.useBrowserCache = !!remote;   // Small comes from huggingface.co on request and is kept in the browser cache
  env.localModelPath = new URL("models/whisper/", location.href).href;
  const seen = {};
  return pipeline("automatic-speech-recognition", remote ? "Xenova/" + name : name, {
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
      const words = s => s.split(/\s+/).filter(Boolean).length;
      // a sentence that comes back far longer than it went in, or stuck in a loop, is retried once with stricter settings, and otherwise left empty (the page keeps the source text)
      const loops = s => /(.{6,}?)\1\1/.test(s) || /(\S+)(\s+\2){3,}/.test(s);
      const letters = s => (s.match(/[\p{L}\p{N}]/gu) || []).length / Math.max(1, s.replace(/\s/g, "").length);
      const bad = (src, tr) => !tr || loops(tr) || tr.length > 6 * src.length + 40 || letters(tr) < 0.75;
      // one sentence at a time: a batch pads the short sentences and the small model then produces junk for them
      // one or two words: the small model invents text for them (and the junk then leaks into the next sentences), so common ones come from a list and the rest keep the source
      const SHORT = { yes: "نعم", yeah: "نعم", no: "لا", okay: "حسنًا", ok: "حسنًا", thanks: "شكرًا", "thank you": "شكرًا لك", hello: "مرحبًا", hi: "مرحبًا", hey: "مرحبًا", bye: "وداعًا", goodbye: "وداعًا", please: "من فضلك", sorry: "آسف", "i'm sorry": "أنا آسف", what: "ماذا؟", why: "لماذا؟", really: "حقًا؟", sure: "بالتأكيد", right: "صحيح", wait: "انتظر", stop: "توقف", "come on": "هيا", oh: "آه", wow: "واو", "good morning": "صباح الخير", "good night": "تصبح على خير", "excuse me": "عفوًا", "of course": "بالطبع" };
      for (let i = 0; i < data.texts.length; i++) {
        const src = data.texts[i], key = src.toLowerCase().replace(/[^\p{L}' ]/gu, "").trim();
        if (words(src) <= 2 && !/\[\d+\]/.test(src)) {
          const q = SHORT[key]; if (q) { out.push(q + (/[?]$/.test(src) && !q.endsWith("؟") ? "؟" : "")); continue; }
          // not in the list: translate it, but only trust a short, clean answer (the model invents text for one or two words); otherwise the source stays
          const r = (await mt([src], { num_beams: 4, max_new_tokens: 24 }))[0].translation_text;
          out.push(r && !bad(src, r) && r.length <= 4 * src.length + 8 && words(r) <= 5 ? r : ""); continue;
        }
        let tr = (await mt([src], data.opts || { num_beams: 2, max_new_tokens: 200 }))[0].translation_text;
        if (bad(src, tr)) {
          tr = (await mt([src], { num_beams: 1, max_new_tokens: 200 }))[0].translation_text;
          if (bad(src, tr)) { tr = ""; mt = null; mtPending = null; mt = await (mtPending = loadMt(data.threads)); }   // a rejected sentence leaves the model in a bad state: load it again
        }
        out.push(tr); if (i % 4 === 3 || i === data.texts.length - 1) say({ type: "progress", p: (i + 1) / data.texts.length });
      }
      say({ type: "mt-done", id: data.id, texts: out });
    } catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
    return;
  }
  if (data.type === "load") {                                  // download (or open from the browser cache) a speech model without transcribing
    try { const name = data.model; if (!asrs[name]) asrs[name] ||= await (asrs[name + "?"] ||= load(data.threads, name, !!data.remote)); say({ type: "loaded", id: data.id }); }
    catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
    return;
  }
  if (data.type !== "asr") return;
  try {
    const name = data.model || "whisper-base";
    if (!asrs[name]) { say({ type: "stage", stage: "model" }); asrs[name] ||= await (asrs[name + "?"] ||= load(data.threads, name, !!data.remote)); }
    const asr = asrs[name];
    say({ type: "stage", stage: "process" });
    const opt = { return_timestamps: true, chunk_length_s: 30, stride_length_s: 5, task: data.task === "translate" ? "translate" : "transcribe", no_repeat_ngram_size: 4 };
    if (data.lang) opt.language = data.lang;
    const padded = new Float32Array(data.audio.length + 24000); padded.set(data.audio);   // 1.5 s of silence at the end: Whisper otherwise drops the last sentence
    const t0 = performance.now(), out = await asr(padded, opt);
    const cues = (out.chunks || []).map(c => ({ start: (c.timestamp[0] ?? 0) + data.offset, end: (c.timestamp[1] ?? c.timestamp[0] + 2) + data.offset, text: c.text.trim() })).filter(c => c.text && !/^[\[(][^\])]*[\])]$/.test(c.text) && !/^[\[(♪\s]*(music|applause|laughter|screaming|silence|blank_audio)/i.test(c.text));
    say({ type: "done", id: data.id, cues, took: (performance.now() - t0) / 1000 });
  } catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
});
