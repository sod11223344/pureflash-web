// Speech recognition in the browser: Whisper Base (multilingual, int8) through Transformers.js, in a worker so the page stays smooth.
import { setupOrt } from "./ai.js";

// A host that limits file size (25 MiB) keeps the larger model files as parts with a .json list: Transformers.js gets them joined.
const realFetch = self.fetch.bind(self);
// Each part is fetched as a Blob (the browser may keep it on disk instead of in memory: iPhone) and retried; a part that still fails raises its own error
// (before: any failure fell back to the plain file name, which does not exist, and the model looked "not found locally").
const partBlob = async u => {
  let last;
  for (let k = 0; k < 4; k++) {
    try { const r = await realFetch(u); if (!r.ok) throw new Error(r.status + " " + u.split("/").slice(-2).join("/")); return await r.blob(); }
    catch (e) { last = e; await new Promise(ok => setTimeout(ok, 500 * (k + 1))); }
  }
  throw new Error("model part could not be downloaded: " + String(last && last.message || last).slice(0, 120));
};
self.fetch = async (input, init) => {
  const url = typeof input === "string" ? input : input.url;
  if (/\/models\/whisper\/.*\.onnx$/.test(url)) {
    let m = null; try { m = await realFetch(url + ".json"); } catch {}
    if (m && m.ok && (m.headers.get("content-type") || "").includes("json")) {
      const parts = (await m.json()).parts, dir = url.slice(0, url.lastIndexOf("/") + 1), bufs = [];
      for (const p of parts) bufs.push(await partBlob(dir + p));
      return new Response(new Blob(bufs), { status: 200, headers: { "content-type": "application/octet-stream" } });
    }
  }
  return realFetch(input, init);
};

const say = m => postMessage(m);
const asrs = {};
// overlapping speech: pyannote segmentation-3.0 (MIT, int8 1.5 MB). Output per ~17 ms frame is one of 7 classes; 4-6 mean two speakers at once.
// It only marks cues (nothing is removed or hidden): a marked line may be missing the quieter voice.
let seg = null;
async function overlapFrames(audio) {
  try {
    const ort = await setupOrt(1);
    seg ||= await ort.InferenceSession.create(new URL("models/overlap/seg.onnx", self.location.href).href, { executionProviders: ["wasm"] });
    const W = 160000, flags = [];
    for (let s = 0; s < audio.length; s += W) {
      const part = audio.subarray(s, Math.min(audio.length, s + W)); if (part.length < 16000) break;
      const o = (await seg.run({ input_values: new ort.Tensor("float32", part, [1, 1, part.length]) })), y = Object.values(o)[0], F = y.dims[1], d = y.data;
      for (let f = 0; f < F; f++) { let b = 0, v = -1e9; for (let k = 0; k < 7; k++) if (d[f * 7 + k] > v) { v = d[f * 7 + k]; b = k; } flags.push({ t: s / 16000 + f * (part.length / 16000) / F, ov: b >= 4 }); }
    }
    return flags;
  } catch { return null; }
}
// one speech model in memory at a time: loading one releases the other first
async function freeOthers(keep) {
  for (const k of Object.keys(asrs)) if (!k.startsWith(keep)) { try { await asrs[k]?.dispose?.(); } catch {} delete asrs[k]; }
}
   // model name -> pipeline (Base stays loaded when Small is used and the other way round)
async function load(threads, name = "whisper-base", remote = false) {
  const ort = await setupOrt(threads);
  const { pipeline, env } = await import("./vendor/whisper/transformers.web.min.js");
  env.useCustomCache = false; env.allowLocalModels = !remote; env.allowRemoteModels = !!remote; env.useBrowserCache = !!remote;   // Small comes from huggingface.co on request and is kept in the browser cache
  env.localModelPath = new URL("models/whisper/", location.href).href;
  const seen = {};
  return pipeline("automatic-speech-recognition", remote ? "Xenova/" + name : name, {
    device: "wasm", dtype: { encoder_model: "q8", decoder_model_merged: "q8" },
    progress_callback: p => { if (p.status === "progress" && p.file) { seen[p.file] = p.loaded; say({ type: "bytes", n: Object.values(seen).reduce((a, b) => a + b, 0) }); } },
  });
}

let mt = null, mtPending = null, mtKind = null;   // one translation model in memory: the light one (built in) or the high-quality one (downloaded on request)
async function loadMt(threads, big) {
  if (mt && mtKind !== (big ? "big" : "light")) { try { await mt.dispose?.(); } catch {} mt = null; mtPending = null; }
  const ort = await setupOrt(threads);
  const { pipeline, env } = await import("./vendor/whisper/transformers.web.min.js");
  env.allowLocalModels = true; env.allowRemoteModels = false; env.useBrowserCache = false;
  const opt = { device: "wasm", dtype: { encoder_model: "q8", decoder_model_merged: "q8" } };
  mtKind = big ? "big" : "light";
  if (big) {
    const m = await import("./mtbig.js");
    if (!(await m.have())) throw new Error("high-quality translation model not downloaded");
    env.useCustomCache = true; env.customCache = await m.customCache(); env.localModelPath = m.ROOT;
    return pipeline("translation", m.NAME, opt);
  }
  env.useCustomCache = false; env.localModelPath = new URL("models/whisper/", location.href).href;
  return pipeline("translation", "opus-mt-en-ar", opt);
}

addEventListener("message", async ({ data }) => {
  if (data.type === "mt") {                                   // English -> Arabic, a list of sentences
    try {
      let texts = data.texts, base = 0;
      if (data.pivot) {                                            // Japanese / Italian: translated to English first (Xenova/opus-mt-XX-en, fetched once and kept in the browser cache), then English -> Arabic
        if (mt) { try { await mt.dispose?.(); } catch {} mt = null; mtPending = null; }
        say({ type: "stage", stage: "model" });
        await setupOrt(data.threads); const { pipeline, env } = await import("./vendor/whisper/transformers.web.min.js");
        env.useCustomCache = false; env.allowLocalModels = false; env.allowRemoteModels = true; env.useBrowserCache = true;
        const seen = {}, pv = await pipeline("translation", "Xenova/opus-mt-" + data.pivot + "-en", { device: "wasm", dtype: { encoder_model: "q8", decoder_model_merged: "q8" },
          progress_callback: q => { if (q.status === "progress" && q.file) { seen[q.file] = q.loaded; say({ type: "dl", n: Object.values(seen).reduce((x, y) => x + y, 0), total: data.pivot === "ja" ? 112e6 : 132e6 }); } } });
        say({ type: "stage", stage: "process" });
        const lp = x => /(.{6,}?)/.test(x) || /(\S+)(\s+){3,}/.test(x), en = [];
        for (let i = 0; i < texts.length; i++) {
          const src = texts[i]; let r = "";
          if (src.trim()) { r = (await pv([src], { num_beams: 2, max_new_tokens: 200 }))[0].translation_text; if (!r || lp(r) || r.length > 8 * src.length + 60) { r = (await pv([src], { num_beams: 1, max_new_tokens: 120 }))[0].translation_text; if (!r || lp(r)) r = ""; } }
          en.push(r); if (i % 4 === 3 || i === texts.length - 1) say({ type: "progress", p: 0.1 + 0.3 * (i + 1) / texts.length });
        }
        try { await pv.dispose?.(); } catch {}
        texts = en; base = 0.4;
      }
      const kind = data.big ? "big" : "light"; if (mt && mtKind !== kind) { try { await mt.dispose?.(); } catch {} mt = null; mtPending = null; }
      if (!mt) { say({ type: "stage", stage: "model" }); mt ||= await (mtPending ||= loadMt(data.threads, data.big)); }
      const PRE = data.big ? ">>ara<< " : "", M = async (s, o) => { const r = await mt([PRE + s], o); if (data.big && !/[()]/.test(s)) for (const x of r) x.translation_text = x.translation_text.replace(/\(([^()]*)\)/g, "$1"); return r; };   // the big model puts names in brackets: removed when the source has none
      say({ type: "stage", stage: "process" });
      const out = []; 
      const words = s => s.split(/\s+/).filter(Boolean).length;
      // a sentence that comes back far longer than it went in, or stuck in a loop, is retried once with stricter settings, and otherwise left empty (the page keeps the source text)
      const loops = s => /(.{6,}?)\1\1/.test(s) || /(\S+)(\s+\2){3,}/.test(s);
      const letters = s => (s.match(/[\p{L}\p{N}]/gu) || []).length / Math.max(1, s.replace(/\s/g, "").length);
      const marks = s => (s.match(/[ً-ْ]/g) || []).length / Math.max(1, (s.match(/\p{L}/gu) || []).length);   // heavy vowel marks = a recited verse the model made up
      const bad = (src, tr) => !tr || (marks(tr) > 0.3 && tr.length > 2 * src.length + 10 && marks(tr) > 3 * marks(src)) || loops(tr) || tr.length > 6 * src.length + 40 || letters(tr) < 0.75;   // vowel marks alone never reject a line: it must also be far longer than its source
      // one sentence at a time: a batch pads the short sentences and the small model then produces junk for them
      // one or two words: the small model invents text for them (and the junk then leaks into the next sentences), so common ones come from a list and the rest keep the source
      const SHORT = { yes: "نعم", yeah: "نعم", no: "لا", okay: "حسنًا", ok: "حسنًا", thanks: "شكرًا", "thank you": "شكرًا لك", hello: "مرحبًا", hi: "مرحبًا", hey: "مرحبًا", bye: "وداعًا", goodbye: "وداعًا", please: "من فضلك", sorry: "آسف", "i'm sorry": "أنا آسف", what: "ماذا؟", why: "لماذا؟", really: "حقًا؟", sure: "بالتأكيد", right: "صحيح", wait: "انتظر", stop: "توقف", "come on": "هيا", oh: "آه", wow: "واو", "good morning": "صباح الخير", "good night": "تصبح على خير", "excuse me": "عفوًا", "of course": "بالطبع" };
      for (let i = 0; i < texts.length; i++) {
        const src = texts[i], key = src.toLowerCase().replace(/[^\p{L}' ]/gu, "").trim();
        if (!src.trim()) { out.push(""); continue; }
        if (words(src) <= 2 && !/\[\d+\]/.test(src)) {
          const q = SHORT[key]; if (q) { out.push(q + (/[?]$/.test(src) && !q.endsWith("؟") ? "؟" : "")); continue; }
          // not in the list: translate it, but only trust a short, clean answer (the model invents text for one or two words); otherwise the source stays
          const r = (await M(src, { num_beams: 4, max_new_tokens: 24 }))[0].translation_text;
          out.push(r && !bad(src, r) && r.length <= 4 * src.length + 8 && words(r) <= 5 ? r : ""); continue;
        }
        let tr = (await M(src, data.opts || { num_beams: 2, max_new_tokens: 200 }))[0].translation_text;
        if (bad(src, tr)) {
          tr = (await M(src, { num_beams: 1, max_new_tokens: 200 }))[0].translation_text;
          if (bad(src, tr)) { tr = ""; mt = null; mtPending = null; mt = await (mtPending = loadMt(data.threads, data.big)); }   // a rejected sentence leaves the model in a bad state: load it again
        }
        out.push(tr); if (i % 4 === 3 || i === texts.length - 1) say({ type: "progress", p: base + (1 - base) * (i + 1) / texts.length });
      }
      say({ type: "mt-done", id: data.id, texts: out });
    } catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
    return;
  }
  if (data.type === "load") {                                  // download (or open from the browser cache) a speech model without transcribing
    try { const name = data.model; if (!asrs[name]) await freeOthers(name); if (!asrs[name]) asrs[name] ||= await (asrs[name + "?"] ||= load(data.threads, name, !!data.remote)); say({ type: "loaded", id: data.id }); }
    catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
    return;
  }
  if (data.type === "free") { await freeOthers(" "); say({ type: "freed", id: data.id }); return; }
  if (data.type !== "asr") return;
  try {
    const name = data.model || "whisper-base"; if (!asrs[name]) await freeOthers(name);
    if (!asrs[name]) { say({ type: "stage", stage: "model" }); asrs[name] ||= await (asrs[name + "?"] ||= load(data.threads, name, !!data.remote)); }
    const asr = asrs[name];
    say({ type: "stage", stage: "process" });
    const opt = { return_timestamps: true, chunk_length_s: 30, stride_length_s: 5, task: data.task === "translate" ? "translate" : "transcribe", no_repeat_ngram_size: 4 };
    if (data.lang) opt.language = data.lang;
    const padded = new Float32Array(data.audio.length + 24000); padded.set(data.audio);   // 1.5 s of silence at the end: Whisper otherwise drops the last sentence
    const t0 = performance.now(), out = await asr(padded, opt);
    const cues = (out.chunks || []).map(c => ({ start: (c.timestamp[0] ?? 0) + data.offset, end: (c.timestamp[1] ?? c.timestamp[0] + 2) + data.offset, text: c.text.replace(/\[(BLANK_AUDIO|MUSIC|Music|Silence)\]/g, "").trim() })).filter(c => c.text && !/^[\[(][^\])]*[\])]$/.test(c.text) && !/^[\[(♪\s]*(music|applause|laughter|screaming|silence|blank_audio)/i.test(c.text));
    // Whisper invents stock phrases over silence or music ("thanks for watching", credits in several languages). Such a line is dropped only when the audio under it is almost silent.
    const STOCK = /^(thanks? for watching|thank you for watching|thank you\.?|subtitles? (by|from)|subtitled by|amara\.org|please subscribe|ご視聴ありがとうございました|ありがとうございました|チャンネル登録|grazie (a tutti )?per (aver )?(guardato|la visione)|sottotitoli (creati )?(da|a cura)|اشترك في القناة|ترجمة\s)/i;
    const rmsAt = (a, b) => { const s = Math.max(0, Math.floor((a - data.offset) * 16000)), e = Math.min(data.audio.length, Math.ceil((b - data.offset) * 16000)); let q = 0; for (let i = s; i < e; i++) q += data.audio[i] * data.audio[i]; return e > s ? Math.sqrt(q / (e - s)) : 0; };
    for (let i = cues.length - 1; i >= 0; i--) { const c = cues[i]; if (STOCK.test(c.text.trim()) && rmsAt(c.start, c.end) < 0.004) cues.splice(i, 1); }
    const fl = data.overlap === false ? null : await overlapFrames(data.audio);
    if (fl && fl.length) for (const c of cues) {
      const a = c.start - data.offset, b = c.end - data.offset; let n = 0, m = 0;
      for (const f of fl) if (f.t >= a && f.t < b) { n++; if (f.ov) m++; }
      if (n && m / n >= 0.25) c.ov = +(m / n).toFixed(2);
    }
    say({ type: "done", id: data.id, cues, took: (performance.now() - t0) / 1000 });
  } catch (e) { say({ type: "error", id: data.id, stage: "model", message: String(e && e.message || e).slice(0, 200) }); }
});
