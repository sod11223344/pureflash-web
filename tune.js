// Kernel tuning for the music-removal engine on THIS device: times the real GRU kernels (random weights, one layer of a 2 s window) in several variants,
// checks every variant against the reference one, and stores the fastest correct choice (pf.tune) for the engine. No model download.
import { KERNELS, stepCode, stepDispatch } from "./gpugru.js";

const SEQ = 188, B = 64, U = GPUBufferUsage;
const toHalf = a => { const f = new Float32Array(1), u = new Uint32Array(f.buffer), o = new Uint16Array(a.length + (a.length & 1));
  for (let i = 0; i < a.length; i++) { f[0] = a[i]; const x = u[0], s = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 0xff) - 127 + 15, m = x & 0x7fffff;
    if (e >= 31) o[i] = s | 0x7c00; else if (e <= 0) { o[i] = e < -10 ? s : s | ((m | 0x800000) >> (14 - e)); } else { let h = (e << 10) | (m >> 13); if ((m & 0x1fff) > 0x1000) h++; o[i] = s | h; } }
  return o; };

export const VARIANTS = [
  { id: "s2-R4-f32 (current)", v4: false, split: true, R: 4, half: false },
  { id: "s2-R2-f32", v4: false, split: true, R: 2, half: false },
  { id: "s2-R8-f32", v4: false, split: true, R: 8, half: false },
  { id: "s2-R4-f16", v4: false, split: true, R: 4, half: true },
  { id: "s2-R8-f16", v4: false, split: true, R: 8, half: true },
  { id: "plain-R4-f32", v4: false, split: false, R: 4, half: false },
  { id: "plain-R2-f32", v4: false, split: false, R: 2, half: false },
  { id: "vec4-R1-f32", v4: true, split: true, R: 1, half: false },
  { id: "vec4-R2-f32", v4: true, split: true, R: 2, half: false },
  { id: "vec4-R1-f16", v4: true, split: true, R: 1, half: true },
  { id: "vec4-R2-f16", v4: true, split: true, R: 2, half: true },
  // tiled: every weight read once per step for all 64 rows
  { id: "tile-U1-f32", v5: 1, R: 1, half: false }, { id: "tile-U2-f32", v5: 2, R: 1, half: false }, { id: "tile-U4-f32", v5: 4, R: 1, half: false },
  { id: "tile-U2-f16", v5: 2, R: 1, half: true }, { id: "tile-U4-f16", v5: 4, R: 1, half: true },
];
// diagnosis only (wrong results on purpose): where does the time go? weights from a tiny cached region / no weight loads at all
export const PROBES = [
  { id: "probe vec4-R1 cached", v4: true, split: true, R: 1, half: false, mode: "cached", diag: true },
  { id: "probe tile-U2 cached", v5: 2, R: 1, half: false, mode: "cached", diag: true },
  { id: "probe tile-U2 no weight loads", v5: 2, R: 1, half: false, mode: "alu", diag: true },
];

export async function tune({ onStatus, device, only } = {}) {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }), f16 = adapter.features.has("shader-f16");
  const dev = device || await adapter.requestDevice({ requiredFeatures: f16 ? ["shader-f16"] : [], requiredLimits: { maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 29), maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 29), maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize } });
  const rnd = n => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = (Math.random() - 0.5) * 0.1; return a; };
  const mk = (data, usage = U.STORAGE | U.COPY_DST) => { const b = dev.createBuffer({ size: Math.max(16, data.byteLength + 3 & ~3), usage }); dev.queue.writeBuffer(b, 0, data); return b; };
  const rows = SEQ * B, Rt = rnd(2 * 256 * 768), Wt = rnd(2 * 128 * 768), bW = rnd(2 * 768), bR = rnd(2 * 768), X = rnd(rows * 128);
  const bX = mk(X), bWt = mk(Wt), bBW = mk(bW), bRt = mk(Rt), bRt16 = f16 ? mk(toHalf(Rt)) : null, bBR = mk(bR);
  const bG = dev.createBuffer({ size: 2 * rows * 768 * 4, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST }), bY = dev.createBuffer({ size: SEQ * 2 * B * 256 * 4, usage: U.STORAGE | U.COPY_SRC });
  const ub = mk(new Uint32Array([rows, 128, 768, 0]), U.UNIFORM | U.COPY_DST);
  const sd = new Uint32Array(SEQ * 64); for (let s = 0; s < SEQ; s++) { sd[s * 64] = SEQ; sd[s * 64 + 1] = B; sd[s * 64 + 2] = s; }
  const steps = mk(sd, U.UNIFORM | U.COPY_DST);
  const pipe = (code) => dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code }), entryPoint: "main" } });
  const time = async fn => { await fn(); const t = []; for (let i = 0; i < 3; i++) { const t0 = performance.now(); await fn(); t.push(performance.now() - t0); } return t.sort((a, b) => a - b)[1]; };
  const read = async (buf, size) => { const rb = dev.createBuffer({ size, usage: U.COPY_DST | U.MAP_READ }), e = dev.createCommandEncoder(); e.copyBufferToBuffer(buf, 0, rb, 0, size); dev.queue.submit([e.finish()]); await rb.mapAsync(GPUMapMode.READ); const a = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy(); return a; };
  const out = { gemm: [], step: [] };

  // GEMM: input projection of the whole window
  const gemmRun = async (g4) => {
    const p = pipe(g4 ? KERNELS.GEMM4 : KERNELS.GEMM), bg = dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [bX, bWt, bBW, bG, ub].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const run = async () => { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, bg); g4 ? c.dispatchWorkgroups(3, Math.ceil(rows / 4), 2) : c.dispatchWorkgroups(12, Math.ceil(rows / 64), 2); c.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); };
    const ms = await time(run); const G = await read(bG, 2 * rows * 768 * 4); return { ms, G };
  };
  onStatus?.("GEMM");
  const g0 = await gemmRun(false), g1 = await gemmRun(true);
  let gd = 0; for (let i = 0; i < g0.G.length; i += 997) gd = Math.max(gd, Math.abs(g0.G[i] - g1.G[i]));
  out.gemm = [{ id: "tile16 (current)", ms: +g0.ms.toFixed(1), diff: 0 }, { id: "vec4 rows4", ms: +g1.ms.toFixed(1), diff: +gd.toExponential(1) }];
  out.gemmBest = g1.ms < g0.ms * 0.9 && gd < 1e-3 ? "vec4" : "tile16";

  // recurrence variants on the G just computed
  let ref = null;
  for (const v of [...VARIANTS, ...PROBES]) {
    if (only && !only.includes(v.id)) continue;
    if (v.half && !f16) { out.step.push({ id: v.id, ms: null, note: "no shader-f16" }); continue; }
    onStatus?.(v.id);
    try {
      dev.pushErrorScope("validation");
      const code = stepCode(v), p = pipe(code);
      const groups = []; for (let s = 0; s < SEQ; s++) groups.push(dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bG } }, { binding: 1, resource: { buffer: v.half ? bRt16 : bRt } }, { binding: 2, resource: { buffer: bBR } }, { binding: 3, resource: { buffer: bY } }, { binding: 4, resource: { buffer: steps, offset: s * 256, size: 16 } }] }));
      const err = await dev.popErrorScope(); if (err) throw new Error(err.message.slice(0, 120));
      const run = async () => { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(p); for (let s = 0; s < SEQ; s++) { c.setBindGroup(0, groups[s]); c.dispatchWorkgroups(...stepDispatch(v, B)); } c.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); };
      const ms = await time(run), Y = await read(bY, SEQ * 2 * B * 256 * 4);
      if (!ref && !v.diag) ref = Y; let d = 0; for (let i = 0; i < Y.length; i += 101) d = Math.max(d, Math.abs(Y[i] - ref[i]));
      out.step.push({ id: v.id, ms: +ms.toFixed(1), diff: +d.toExponential(1), cfg: v });
    } catch (e) { out.step.push({ id: v.id, ms: null, note: String(e.message || e).slice(0, 120) }); }
  }
  const ok = out.step.filter(x => x.ms && !x.cfg.diag && x.diff < (x.cfg.half ? 2e-2 : 1e-3)).sort((a, b) => a.ms - b.ms);
  // half precision only when it is clearly faster: the same kernel in f32 within 5 % wins (measured on the A15: 513 vs 498 ms, f32 has zero error)
  let best = ok[0];
  if (best?.cfg.half) { const twin = ok.find(x => !x.cfg.half && x.cfg.v4 === best.cfg.v4 && x.cfg.v5 === best.cfg.v5 && x.cfg.split === best.cfg.split && x.cfg.R === best.cfg.R); if (twin && twin.ms <= best.ms * 1.05) best = twin; }
  const base = out.step[0].ms, g = out.gemmBest === "vec4";
  out.best = best ? { v4: !!best.cfg.v4, v5: best.cfg.v5 || 0, split: best.cfg.split, R: best.cfg.R, half: best.cfg.half, g4: g } : null;
  out.layerMsNow = +(base + g0.ms).toFixed(1); out.layerMsBest = best ? +(best.ms + (g ? g1.ms : g0.ms)).toFixed(1) : null;
  // dispatch overhead and batch scaling: if time hardly grows with more rows, the cost is per dispatch and several windows could share one set of dispatches
  try {
    onStatus?.("dispatch");
    const emptyP = pipe("@group(0) @binding(0) var<storage, read_write> o: array<u32>; @compute @workgroup_size(1) fn main() { o[0] = o[0] + 1u; }"), eg = dev.createBindGroup({ layout: emptyP.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bBR } }] });
    const emptyRun = async () => { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(emptyP); c.setBindGroup(0, eg); for (let s = 0; s < SEQ; s++) c.dispatchWorkgroups(1); c.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); };
    out.dispatchUs = +((await time(emptyRun)) * 1000 / SEQ).toFixed(1);
    const cfg = best ? best.cfg : VARIANTS[0], scale = {};
    for (const bb of cfg.v5 ? [64] : [64, 128]) {
      onStatus?.("batch " + bb);
      const gB = dev.createBuffer({ size: 2 * SEQ * bb * 768 * 4, usage: U.STORAGE }), yB = dev.createBuffer({ size: SEQ * 2 * bb * 256 * 4, usage: U.STORAGE });
      const sd2 = new Uint32Array(SEQ * 64); for (let s = 0; s < SEQ; s++) { sd2[s * 64] = SEQ; sd2[s * 64 + 1] = bb; sd2[s * 64 + 2] = s; }
      const st2 = mk(sd2, U.UNIFORM | U.COPY_DST), p = pipe(stepCode(cfg));
      const gr = []; for (let s = 0; s < SEQ; s++) gr.push(dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: gB } }, { binding: 1, resource: { buffer: cfg.half ? bRt16 : bRt } }, { binding: 2, resource: { buffer: bBR } }, { binding: 3, resource: { buffer: yB } }, { binding: 4, resource: { buffer: st2, offset: s * 256, size: 16 } }] }));
      scale[bb] = +(await time(async () => { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(p); for (let s = 0; s < SEQ; s++) { c.setBindGroup(0, gr[s]); c.dispatchWorkgroups(...stepDispatch(cfg, bb)); } c.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); })).toFixed(1);
      [gB, yB, st2].forEach(b => b.destroy());
    }
    out.batchScale = scale;
  } catch (e) { out.probeError = String(e.message || e).slice(0, 100); }
  [bX, bWt, bBW, bRt, bRt16, bBR, bG, bY, ub, steps].forEach(b => b?.destroy()); if (!device) dev.destroy();
  return out;
}
