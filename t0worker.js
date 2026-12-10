// T0 worker: speed and memory of LiteCASS-shaped nets with RANDOM weights, through the whole chain
// (STFT, folding, network, mask, inverse STFT, window overlap, data transfer). It measures cost only: these nets separate nothing.
import { setupOrt } from "./ai.js";
import { stft, istft } from "./stft.js";

const HOP = 512, KC = 16, F = 128, SR = 48000;
let BASE = "models/t0/";
const post = m => postMessage(m);
const med = a => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0; };
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
const round = (v, d = 1) => Math.round(v * 10 ** d) / 10 ** d;

function signal(n, off = 0) {           // the formula used by t0_export.py for the reference
  const l = new Float32Array(n), r = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const i = k + off;
    l[k] = 0.5 * Math.sin(2 * Math.PI * 440 * i / 48000) + 0.3 * Math.sin(2 * Math.PI * 3150 * i / 48000 + 1) + 0.1 * Math.sin(i * i / 5000);
    r[k] = 0.4 * Math.sin(2 * Math.PI * 523 * i / 48000) + 0.3 * Math.sin(2 * Math.PI * 2000 * i / 48000 + 0.5) + 0.1 * Math.sin(i * i / 7000);
  }
  return [l, r];
}

async function modelBytes(name) {
  const base = `${BASE}${name}.onnx`;
  try {
    const j = await fetch(base + ".json");
    if (j.ok && (j.headers.get("content-type") || "").includes("json")) {
      const parts = (await j.json()).parts, bufs = [];
      for (const p of parts) bufs.push(new Uint8Array(await (await fetch(BASE + p)).arrayBuffer()));
      let n = 0; for (const b of bufs) n += b.length; const all = new Uint8Array(n); let o = 0; for (const b of bufs) { all.set(b, o); o += b.length; } return all;
    }
  } catch {}
  const r = await fetch(base); if (!r.ok) throw new Error("model file " + name + " HTTP " + r.status);
  return new Uint8Array(await r.arrayBuffer());
}

// one window: n = T * HOP samples per channel; returns stage times in ms and the processed channels
async function window1(ort, sess, xs, T, identity) {
  const n = T * HOP, t0 = performance.now(), S = [stft(xs[0]), stft(xs[1])], frames = S[0].frames;
  const inp = new Float32Array(KC * F * T);
  for (let c = 0; c < 2; c++) {
    const d = S[c].data;
    for (let g = 0; g < 8; g++) for (let f = 0; f < F; f++) {
      const bin = g * F + f, o = ((g * 2 + c) * F + f) * T, b = bin * frames;
      for (let t = 0; t < T; t++) { const re = d[(b + t) * 2], im = d[(b + t) * 2 + 1]; inp[o + t] = Math.sqrt(re * re + im * im); }
    }
  }
  const t1 = performance.now();
  const out = await sess.run({ mag: new ort.Tensor("float32", inp, [1, KC, F, T]) });
  const mask = out.mask.data, t2 = performance.now();
  const y = [];
  for (let c = 0; c < 2; c++) {
    const d = S[c].data, e = new Float32Array(d.length);
    for (let bin = 0; bin < 1025; bin++) {
      const b6 = bin > 1023 ? 1023 : bin, g = b6 >> 7, f = b6 & 127, mo = ((g * 2 + c) * F + f) * T, b = bin * frames;
      for (let t = 0; t < frames; t++) {
        const k = identity ? 1 : 1 - mask[mo + (t < T ? t : T - 1)], i = (b + t) * 2;
        e[i] = d[i] * k; e[i + 1] = d[i + 1] * k;
      }
    }
    y.push(istft(e, frames, n));
  }
  const t3 = performance.now();
  return { y, ms: { stft: t1 - t0, run: t2 - t1, post: t3 - t2, total: t3 - t0 }, maskStats: (() => { let s = 0, q = 0; const m = mask.length; for (let i = 0; i < m; i += 7) { s += mask[i]; q += mask[i] * mask[i]; } const c = Math.ceil(m / 7); return { mean: s / c, std: Math.sqrt(Math.max(0, q / c - (s / c) ** 2)) }; })() };
}

// a long signal processed window after window, each window with a margin on both sides that is thrown away
async function stream(ort, sess, L, R, T, margin, identity, onWin) {
  const n = T * HOP, step = n - 2 * margin, total = L.length, K = Math.ceil(total / step), padLen = (K - 1) * step + n;
  const pl = new Float32Array(padLen), pr = new Float32Array(padLen); pl.set(L, margin); pr.set(R, margin);
  const oL = new Float32Array(total), oR = new Float32Array(total), times = [], t00 = performance.now();
  for (let k = 0; k < K; k++) {
    const w0 = k * step, w = await window1(ort, sess, [pl.subarray(w0, w0 + n), pr.subarray(w0, w0 + n)], T, identity);
    const from = k * step, len = Math.min(step, total - from);
    oL.set(w.y[0].subarray(margin, margin + len), from); oR.set(w.y[1].subarray(margin, margin + len), from);
    times.push(w.ms.total); onWin?.(k + 1, K, w.ms, (performance.now() - t00) / 1000, (k + 1) * step / SR);
  }
  return { out: [oL, oR], times, wall: (performance.now() - t00) / 1000, audio: total / SR, windows: K };
}

onmessage = async ({ data: cfg }) => {
  if (cfg.base) BASE = cfg.base;
  const R = { start: new Date().toISOString(), ep: cfg.ep, models: [], sustained: [], notes: [] };
  try {
    const ort = await setupOrt(1); post({ type: "log", text: "onnxruntime-web ready (" + (ort.env.versions?.web || "?") + ")" });
    R.ort = ort.env.versions?.web || "";
    try { const a = await navigator.gpu?.requestAdapter(); if (a) { const i = a.info || (await a.requestAdapterInfo?.()) || {}; R.gpu = { vendor: i.vendor, arch: i.architecture, device: i.device, f16: a.features.has("shader-f16"), maxBuffer: a.limits.maxBufferSize, maxStorage: a.limits.maxStorageBufferBindingSize }; } else R.gpu = null; } catch (e) { R.gpu = "error " + e.message; }
    R.hw = { cores: navigator.hardwareConcurrency, memGB: navigator.deviceMemory || null, isolated: self.crossOriginIsolated };
    for (const name of cfg.models) {
      const row = { name, windows: [] }; R.models.push(row);
      try {
        post({ type: "log", text: `${name}: loading` });
        let t = performance.now(); const bytes = await modelBytes(name); row.fetchS = round((performance.now() - t) / 1000, 2); row.fileMB = round(bytes.length / 2 ** 20);
        t = performance.now(); const sess = await ort.InferenceSession.create(bytes, { executionProviders: [cfg.ep], graphOptimizationLevel: "all" }); row.createS = round((performance.now() - t) / 1000, 2);
        // correctness against the CPU reference of the same file (T = 96)
        const T0 = 96, n0 = T0 * HOP, xs = signal(n0); t = performance.now(); const first = await window1(ort, sess, xs, T0, false); row.firstRunS = round((performance.now() - t) / 1000, 2);
        const refBuf = new Float32Array(await (await fetch(`${BASE}ref_${name}.bin`)).arrayBuffer()), ref = [refBuf.subarray(0, n0), refBuf.subarray(n0, 2 * n0)];
        let maxAbs = 0, se = 0, sr = 0, nan = 0;
        for (let c = 0; c < 2; c++) for (let i = 0; i < n0; i++) { const v = first.y[c][i], d = v - ref[c][i]; if (!Number.isFinite(v)) nan++; else { maxAbs = Math.max(maxAbs, Math.abs(d)); se += d * d; sr += ref[c][i] * ref[c][i]; } }
        let moved = 0; for (let i = 0; i < n0; i += 11) moved = Math.max(moved, Math.abs(first.y[0][i] - xs[0][i]));
        row.check = { maxAbs: +maxAbs.toExponential(2), relRms: +Math.sqrt(se / Math.max(sr, 1e-12)).toExponential(2), nan, maskStd: round(first.maskStats.std, 3), outDiffersFromInput: round(moved, 3), pass: nan === 0 && maxAbs < 2e-3 && Math.sqrt(se / Math.max(sr, 1e-12)) < 2e-3 && first.maskStats.std > 0.05 && moved > 0.05 };
        post({ type: "log", text: `${name}: check ${row.check.pass ? "PASS" : "FAIL"} maxAbs ${row.check.maxAbs} rel ${row.check.relRms}` });
        for (const T of cfg.windows) {
          const ms = [], parts = { stft: [], run: [], post: [] };
          for (let r = 0; r < cfg.reps + 1; r++) {
            const nT = T * HOP, w = await window1(ort, sess, signal(nT, r * 7919), T, false);
            if (r === 0) continue;                                   // the first run of a new shape pays shader compilation
            ms.push(w.ms.total); parts.stft.push(w.ms.stft); parts.run.push(w.ms.run); parts.post.push(w.ms.post);
          }
          const sec = T * HOP / SR, m = med(ms);
          row.windows.push({ T, sec: round(sec, 2), medMs: Math.round(m), stftMs: Math.round(med(parts.stft)), runMs: Math.round(med(parts.run)), postMs: Math.round(med(parts.post)), rtf: round(sec * 1000 / m, 2) });
          post({ type: "log", text: `${name} T=${T} (${round(sec, 1)} s): ${Math.round(m)} ms, ${round(sec * 1000 / m, 2)}x` });
          post({ type: "result", R });
        }
        if (performance.memory) row.jsHeapMB = Math.round(performance.memory.usedJSHeapSize / 2 ** 20);
        await sess.release();
      } catch (e) { row.error = String(e && e.message || e).slice(0, 300); post({ type: "log", text: `${name}: ERROR ${row.error}` }); }
      post({ type: "result", R });
    }
    // sustained run: a long signal through the whole chain, window after window
    for (const s of cfg.sustained || []) {
      const row = { name: s.model, model: s.model, T: s.T, seconds: s.seconds };
      try {
        const bytes = await modelBytes(s.model), sess = await ort.InferenceSession.create(bytes, { executionProviders: [cfg.ep], graphOptimizationLevel: "all" });
        const margin = 8192, [L, Rr] = signal(Math.round(s.seconds * SR));
        await window1(ort, sess, signal(s.T * HOP), s.T, false);        // warm-up (shader compilation)
        if (s.identity) {                                                 // the chain with the mask forced to "keep everything" must give the input back
          const idn = await stream(ort, sess, L.subarray(0, Math.min(L.length, 6 * SR)), Rr.subarray(0, Math.min(Rr.length, 6 * SR)), s.T, margin, true);
          let mx = 0; for (let i = 0; i < idn.out[0].length; i++) mx = Math.max(mx, Math.abs(idn.out[0][i] - L[i]), Math.abs(idn.out[1][i] - Rr[i]));
          row.identityMaxErr = +mx.toExponential(2); row.identityPass = mx < 1e-3;
        }
        const series = [], res = await stream(ort, sess, L, Rr, s.T, margin, false, (k, K, ms, el, au) => { series.push([au, ms.total]); if (k % 3 === 0 || k === K) post({ type: "prog", model: s.model, k, K, el: round(el, 1), au: round(au, 1), ms: Math.round(ms.total), rtf: round(au / el, 2) }); });
        const third = Math.max(1, Math.floor(res.times.length / 3)), a = res.times.slice(0, third), c = res.times.slice(-third);
        Object.assign(row, { windows: res.windows, wallS: round(res.wall, 1), audioS: round(res.audio, 1), rtf: round(res.audio / res.wall, 2), medMs: Math.round(med(res.times)), p95Ms: Math.round(pct(res.times, 0.95)), maxMs: Math.round(Math.max(...res.times)),
          firstThirdMs: Math.round(med(a)), lastThirdMs: Math.round(med(c)), slowdown: round(med(c) / Math.max(1, med(a)), 2), rtfFirst: round((s.T * HOP - 2 * margin) / SR * 1000 / med(a), 2), rtfLast: round((s.T * HOP - 2 * margin) / SR * 1000 / med(c), 2) });
        if (performance.memory) row.jsHeapMB = Math.round(performance.memory.usedJSHeapSize / 2 ** 20);
        await sess.release();
      } catch (e) { row.error = String(e && e.message || e).slice(0, 300); }
      R.sustained.push(row); post({ type: "result", R }); post({ type: "log", text: `sustained ${s.model}: ${row.error ? "ERROR " + row.error : row.rtf + "x, slowdown " + row.slowdown}` });
    }
  } catch (e) { R.fatal = String(e && e.stack || e).slice(0, 400); }
  R.end = new Date().toISOString(); post({ type: "done", R });
};
