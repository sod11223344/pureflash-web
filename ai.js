// Music removal on this device: Bandit v2 (ONNX) through onnxruntime-web. Experimental, short clips.
import { stft, istft, BINS } from "./stft.js";
import { log, StageError } from "./log.js";

export const WINDOW = 4 * 48000, HOP = WINDOW * 3 / 4;        // 4 s windows, a quarter overlapping (measured: 4.5x instead of 2.9x on 50 s, SI-SDR 10.3 vs 10.0 dB)
const MODEL = "bandit_core_gpu";                              // folded graph, explicit Split sizes (WebGPU needs this)

async function bytes(name, onBytes) {
  // big files are stored as <= 20 MiB parts (free static hosts refuse larger files); fall back to a single file.
  // One buffer of the final size is filled part by part: no second copy of the model in memory (matters on a phone).
  let parts = null;
  try { const r = await fetch(`models/${name}.json`); if (r.ok && (r.headers.get("content-type") || "").includes("json")) parts = await r.json(); } catch {}
  const list = parts ? parts.parts : [`models/${name}.onnx`];
  let all = parts && parts.size ? new Uint8Array(parts.size) : null, done = 0;
  const out = [];
  for (const p of list) {
    const url = p.startsWith("models/") ? p : `models/${p}`;
    let r;
    try { r = await fetch(url); } catch (e) { throw new StageError("model", `تعذّر تنزيل ${url}`, e); }
    if (!r.ok) throw new StageError("model", `تعذّر تنزيل ${url} (HTTP ${r.status})`);
    const b = new Uint8Array(await r.arrayBuffer());
    if (all) { if (done + b.length > all.length) throw new StageError("model", "حجم النموذج لا يطابق الوصف"); all.set(b, done); } else out.push(b);
    done += b.length; onBytes?.(done);
  }
  if (all) return all;
  all = new Uint8Array(done); let o = 0;
  for (const b of out) { all.set(b, o); o += b.length; }
  return all;
}

// onnxruntime-web, its runtime files (a host may keep the 29 MB runtime in parts) and the thread count; shared by every engine
export async function setupOrt(threads) {
  let ort;
  try { ort = await import("./vendor/ort/ort.all.min.mjs"); } catch (e) { throw new StageError("model", "تعذّر تحميل مكتبة التشغيل", e); }
  const base = new URL("./vendor/ort/", location.href).href, name = "ort-wasm-simd-threaded.jsep";
  let wasm = base + name + ".wasm";
  try {
    const r = await fetch(base + name + ".wasm.json");
    if (r.ok && (r.headers.get("content-type") || "").includes("json")) {
      const blobs = [];
      for (const p of (await r.json()).parts) blobs.push(await (await fetch(base + p)).arrayBuffer());
      wasm = URL.createObjectURL(new Blob(blobs, { type: "application/wasm" }));
    }
  } catch {}
  ort.env.wasm.wasmPaths = { mjs: base + name + ".mjs", wasm };
  ort.env.wasm.numThreads = threads || (crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1);
  return ort;
}

export async function load(ep, { onStatus, onBytes, threads, usePipeline = true, tune } = {}) {
  const ort = await setupOrt(threads);
  if (ep === "webgpu" && usePipeline) {                      // GRU layers on our own WGSL kernels, the rest on WebGPU (see gpugru.js)
    ort.env.wasm.numThreads = 1;
    try {
      onStatus?.("model");
      const { GpuBandit } = await import("./gpugru.js");
      const gb = await GpuBandit.create(ort, { onBytes, onStatus, tune });
      const session = { gb, run: async ({ spec }) => ({ stems: { data: await gb.run(spec.data, spec.dims[3]) } }) };
      return { ort, session, ep, threads: 1, pipeline: true };
    } catch (e) { log("session", "gpu pipeline unavailable, using the plain graph", String(e && e.message || e).slice(0, 160)); }
  }
  onStatus?.("model");
  const model = await bytes(MODEL, onBytes);
  onStatus?.("session");
  log("session", "create", { ep, bytes: model.length, threads: ort.env.wasm.numThreads });
  let session;
  try { session = await ort.InferenceSession.create(model, { executionProviders: [ep], graphOptimizationLevel: "all" }); }
  catch (e) { throw new StageError("session", "تعذّرت تهيئة المحرك (" + String(e && e.message || e).slice(0, 80) + ")", e); }
  log("session", "ready", ep);
  return { ort, session, ep, threads: ort.env.wasm.numThreads };
}

// channels: Float32Array[] at 48 kHz. Returns the same channels with the music taken out (speech + effects).
// shard {k, n}: only every n-th (window, channel) job, starting at k, is computed and the raw sums are returned ({sum, weight} per channel):
// several workers, each with its own GPU pipeline, then share one file (the page JS of one pipeline leaves the GPU idle part of the time).
export async function removeMusic(engine, channels, { onProgress, signal, window: W = WINDOW, hop = W * 3 / 4, shard, stats } = {}) {
  const { ort, session } = engine, n = channels[0].length;
  // windows every `hop` until one reaches the end: the last up to W/2 of the sound used to get no window at all and came back silent
  const starts = []; for (let s = 0; ; s += hop) { starts.push(s); if (s + W >= n) break; }
  // dual-mono (both channels identical, common in old films and phone clips): the model runs once and the result is copied, same output for half the work
  const dual = channels.length === 2 && (() => { const [x, y] = channels; for (let i = 0; i < n; i++) if (Math.abs(x[i] - y[i]) > 1e-5) return false; return true; })();
  const jobs = []; for (const s of starts) for (let c = 0; c < (dual ? 1 : channels.length); c++) jobs.push([s, c]);
  const mine = shard ? jobs.filter((_, i) => i % shard.n === shard.k) : jobs;
  const fade = Float32Array.from({ length: W }, (_, i) => Math.sin(Math.PI * (i + 0.5) / W) ** 2);
  const sum = channels.map(() => new Float32Array(n)), weight = channels.map(() => new Float32Array(n));
  let step = 0;
  // the next window goes to the GPU before the CPU finishes the previous one (inverse STFT + overlap-add), so the two overlap in time
  const launch = ([s, c]) => {
    const piece = new Float32Array(W); piece.set(channels[c].subarray(s, Math.min(n, s + W)));
    let peak = 0; for (let i = 0; i < piece.length; i++) { const v = Math.abs(piece[i]); if (v > peak) peak = v; }
    if (peak < 1e-5) return { s, c, frames: 0, run: Promise.resolve(null) };   // digital silence (-100 dB): nothing to separate
    const ts = performance.now(), { data, frames } = stft(piece); if (stats) stats.stft = (stats.stft || 0) + performance.now() - ts;
    return { s, c, frames, run: session.run({ spec: new ort.Tensor("float32", data, [1, 1, BINS, frames, 2]) }) };
  };
  let next = mine.length ? launch(mine[0]) : null;
  for (let k = 0; k < mine.length; k++) {
    if (signal?.aborted) { next?.run.catch(() => {}); throw new DOMException("cancelled", "AbortError"); }
    const tw = performance.now(), cur = next, res = await cur.run, { s, c, frames } = cur; if (stats) stats.wait = (stats.wait || 0) + performance.now() - tw;
    next = k + 1 < mine.length ? launch(mine[k + 1]) : null;
    if (!res) { const len0 = Math.min(W, n - s); for (let i = 0; i < len0; i++) weight[c][s + i] += fade[i]; step++; onProgress?.(step / mine.length); continue; }
    const out = res.stems.data, per = BINS * frames * 2;
    const ti = performance.now(), speech = istft(out.subarray(0, per), frames, W), sfx = istft(out.subarray(2 * per, 3 * per), frames, W); if (stats) stats.istft = (stats.istft || 0) + performance.now() - ti;
    const len = Math.min(W, n - s);
    for (let i = 0; i < len; i++) { sum[c][s + i] += (speech[i] + sfx[i]) * fade[i]; weight[c][s + i] += fade[i]; }
    step++; onProgress?.(step / mine.length);
  }
  if (dual) { sum[1] = sum[0].slice(); weight[1] = weight[0].slice(); }
  if (shard) return { sum, weight };
  // the fade is tiny but never zero at the outer edges of the first and last window; dividing by it exactly keeps those samples at full level
  return sum.map((ch, c) => { const wt = weight[c]; for (let i = 0; i < n; i++) ch[i] = wt[i] > 0 ? ch[i] / wt[i] : 0; return ch; });
}

export function wav(channels, rate = 48000) {
  const ch = channels.length, n = channels[0].length, v = new DataView(new ArrayBuffer(44 + n * ch * 2));
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * ch * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, ch, true); v.setUint32(24, rate, true); v.setUint32(28, rate * ch * 2, true); v.setUint16(32, ch * 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, n * ch * 2, true);
  for (let i = 0, o = 44; i < n; i++) for (let c = 0; c < ch; c++, o += 2) v.setInt16(o, Math.max(-1, Math.min(1, channels[c][i])) * 32767, true);
  return new Blob([v], { type: "audio/wav" });
}
