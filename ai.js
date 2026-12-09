// Music removal on this device: Bandit v2 (ONNX) through onnxruntime-web. Experimental, short clips.
import { stft, istft, BINS } from "./stft.js";

export const WINDOW = 4 * 48000, HOP = WINDOW / 2;            // 4 s windows, half overlapping
const MODEL = "bandit_core_gpu";                              // folded graph, explicit Split sizes (WebGPU needs this)

async function bytes(name, onBytes) {
  // big files are stored as <= 20 MiB parts (free static hosts refuse larger files); fall back to a single file
  let parts = null;
  try { const r = await fetch(`models/${name}.json`); if (r.ok && (r.headers.get("content-type") || "").includes("json")) parts = await r.json(); } catch {}
  const list = parts ? parts.parts : [`models/${name}.onnx`];
  const out = []; let done = 0;
  for (const p of list) { const b = new Uint8Array(await (await fetch(p.startsWith("models/") ? p : `models/${p}`)).arrayBuffer()); out.push(b); done += b.length; onBytes?.(done); }
  const all = new Uint8Array(out.reduce((s, b) => s + b.length, 0)); let o = 0;
  for (const b of out) { all.set(b, o); o += b.length; }
  return all;
}

export async function load(ep, { onStatus, onBytes } = {}) {
  const ort = await import("./vendor/ort/ort.all.min.mjs");
  const base = new URL("./vendor/ort/", location.href).href, name = "ort-wasm-simd-threaded.jsep";
  ort.env.wasm.wasmPaths = base;
  try {                                                       // a static host may serve the 29 MB runtime in parts
    const r = await fetch(base + name + ".wasm.json");
    if (r.ok && (r.headers.get("content-type") || "").includes("json")) {
      const parts = (await r.json()).parts, blobs = [];
      for (const p of parts) blobs.push(await (await fetch(base + p)).arrayBuffer());
      ort.env.wasm.wasmPaths = { mjs: base + name + ".mjs", wasm: URL.createObjectURL(new Blob(blobs, { type: "application/wasm" })) };
    }
  } catch {}
  ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
  onStatus?.("model");
  const model = await bytes(MODEL, onBytes);
  onStatus?.("session");
  const session = await ort.InferenceSession.create(model, { executionProviders: [ep], graphOptimizationLevel: "all" });
  return { ort, session, ep };
}

// channels: Float32Array[] at 48 kHz. Returns the same channels with the music taken out (speech + effects).
export async function removeMusic(engine, channels, { onProgress, signal } = {}) {
  const { ort, session } = engine, n = channels[0].length;
  const starts = []; for (let s = 0; s === 0 || s + HOP < n; s += HOP) starts.push(s);
  const fade = Float32Array.from({ length: WINDOW }, (_, i) => Math.sin(Math.PI * (i + 0.5) / WINDOW) ** 2);
  const sum = channels.map(() => new Float32Array(n)), weight = new Float32Array(n);
  let step = 0;
  for (const s of starts) {
    for (let c = 0; c < channels.length; c++) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      const piece = new Float32Array(WINDOW); piece.set(channels[c].subarray(s, Math.min(n, s + WINDOW)));
      const { data, frames } = stft(piece);
      const out = (await session.run({ spec: new ort.Tensor("float32", data, [1, 1, BINS, frames, 2]) })).stems.data, per = BINS * frames * 2;
      const speech = istft(out.subarray(0, per), frames, WINDOW), sfx = istft(out.subarray(2 * per, 3 * per), frames, WINDOW);
      const len = Math.min(WINDOW, n - s);
      for (let i = 0; i < len; i++) sum[c][s + i] += (speech[i] + sfx[i]) * fade[i];
      step++; onProgress?.(step / (starts.length * channels.length));
    }
    for (let i = 0, len = Math.min(WINDOW, n - s); i < len; i++) weight[s + i] += fade[i];
  }
  return sum.map(ch => { for (let i = 0; i < n; i++) ch[i] /= Math.max(weight[i], 1e-6); return ch; });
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
