// Bandit v2 on the GPU with the 16 GRU layers run by our own WGSL kernels.
// onnxruntime-web cannot run GRU on WebGPU (it falls back to the CPU: 77% of the CPU time is GRU), so the model is cut at its GRU layers
// into 17 sub-graphs (run by onnxruntime-web on WebGPU, tensors stay in GPU memory) and the GRUs between them are computed here.
// The weights are the original ones, only transposed for coalesced reads. Maths: ONNX GRU, bidirectional, linear_before_reset = 1.
import { log, StageError } from "./log.js";

const GEMM = /* wgsl */`
struct P { rows: u32, K: u32, N: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
@group(0) @binding(2) var<storage, read> Bw: array<f32>;
@group(0) @binding(3) var<storage, read_write> G: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let d = wg.z; let row0 = wg.y * 64u; let col0 = wg.x * 64u;
  let tx = li.x; let ty = li.y; let tid = ty * 16u + tx;
  var acc: array<f32, 16>;
  for (var k0 = 0u; k0 < p.K; k0 += 16u) {
    for (var i = 0u; i < 4u; i++) {
      let idx = tid + i * 256u; let r = idx / 16u; let c = idx % 16u; let gr = row0 + r;
      var v = 0.0; if (gr < p.rows) { v = X[gr * p.K + k0 + c]; }
      As[idx] = v;
      let kk = idx / 64u; let nn = idx % 64u;
      Bs[idx] = Wt[(d * p.K + k0 + kk) * p.N + col0 + nn];
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var a: array<f32, 4>; var b: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { a[i] = As[(ty * 4u + i) * 16u + kk]; b[i] = Bs[kk * 64u + tx * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] += a[i] * b[j]; } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let gr = row0 + ty * 4u + i;
    if (gr < p.rows) {
      for (var j = 0u; j < 4u; j++) { let n = col0 + tx * 4u + j; G[(d * p.rows + gr) * p.N + n] = acc[i * 4u + j] + Bw[d * p.N + n]; }
    }
  }
}`;

const STEP = R => /* wgsl */`
struct S { seq: u32, b: u32, step: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> G: array<f32>;
@group(0) @binding(1) var<storage, read> Rt: array<f32>;
@group(0) @binding(2) var<storage, read> bR: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> p: S;
var<workgroup> hs: array<f32, ${R * 256}>;
fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let j = li.x; let d = wg.y; let b0 = wg.x * ${R}u;
  var t = p.step; if (d == 1u) { t = p.seq - 1u - p.step; }
  var tp = 0u; if (p.step > 0u) { if (d == 0u) { tp = t - 1u; } else { tp = t + 1u; } }
  for (var r = 0u; r < ${R}u; r++) {
    var v = 0.0;
    if (p.step > 0u && b0 + r < p.b) { v = Y[((tp * 2u + d) * p.b + b0 + r) * 256u + j]; }
    hs[r * 256u + j] = v;
  }
  workgroupBarrier();
  var az: array<f32, ${R}>; var ar: array<f32, ${R}>; var an: array<f32, ${R}>;
  let base = d * 256u * 768u;
  for (var k = 0u; k < 256u; k++) {
    let o = base + k * 768u + j;
    let wz = Rt[o]; let wr = Rt[o + 256u]; let wn = Rt[o + 512u];
    for (var r = 0u; r < ${R}u; r++) { let h = hs[r * 256u + k]; az[r] += wz * h; ar[r] += wr * h; an[r] += wn * h; }
  }
  let bz = bR[d * 768u + j]; let br = bR[d * 768u + 256u + j]; let bn = bR[d * 768u + 512u + j];
  for (var r = 0u; r < ${R}u; r++) {
    let row = b0 + r;
    if (row < p.b) {
      let g = ((d * p.seq + t) * p.b + row) * 768u;
      let z = sig(G[g + j] + az[r] + bz);
      let rg = sig(G[g + 256u + j] + ar[r] + br);
      let n = tanh(G[g + 512u + j] + rg * (an[r] + bn));
      Y[((t * 2u + d) * p.b + row) * 256u + j] = (1.0 - z) * n + z * hs[r * 256u + j];
    }
  }
}`;

// Same recurrence, K split over 4 thread groups (64 hidden units x 4 K-slices per workgroup): 4x more workgroups, 4x shorter serial loop per thread.
const STEP2 = (R, H) => /* wgsl */`
${H ? "enable f16;" : ""}
struct S { seq: u32, b: u32, step: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> G: array<f32>;
@group(0) @binding(1) var<storage, read> Rt: array<${H ? "f16" : "f32"}>;
@group(0) @binding(2) var<storage, read> bR: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> p: S;
var<workgroup> hs: array<f32, ${R * 256}>;
var<workgroup> part: array<f32, ${4 * 3 * R * 64}>;
fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let d = wg.y; let b0 = wg.x * ${R}u; let jl = li.x % 64u; let ks = li.x / 64u; let j = wg.z * 64u + jl;
  var t = p.step; if (d == 1u) { t = p.seq - 1u - p.step; }
  var tp = 0u; if (p.step > 0u) { if (d == 0u) { tp = t - 1u; } else { tp = t + 1u; } }
  for (var r = 0u; r < ${R}u; r++) {
    var v = 0.0;
    if (p.step > 0u && b0 + r < p.b) { v = Y[((tp * 2u + d) * p.b + b0 + r) * 256u + li.x]; }
    hs[r * 256u + li.x] = v;
  }
  workgroupBarrier();
  var az: array<f32, ${R}>; var ar: array<f32, ${R}>; var an: array<f32, ${R}>;
  let base = d * 256u * 768u;
  for (var k = ks * 64u; k < ks * 64u + 64u; k++) {
    let o = base + k * 768u + j;
    let wz = f32(Rt[o]); let wr = f32(Rt[o + 256u]); let wn = f32(Rt[o + 512u]);
    for (var r = 0u; r < ${R}u; r++) { let h = hs[r * 256u + k]; az[r] += wz * h; ar[r] += wr * h; an[r] += wn * h; }
  }
  for (var r = 0u; r < ${R}u; r++) {
    part[((ks * ${R}u + r) * 3u + 0u) * 64u + jl] = az[r]; part[((ks * ${R}u + r) * 3u + 1u) * 64u + jl] = ar[r]; part[((ks * ${R}u + r) * 3u + 2u) * 64u + jl] = an[r];
  }
  workgroupBarrier();
  if (ks != 0u) { return; }
  let bz = bR[d * 768u + j]; let br = bR[d * 768u + 256u + j]; let bn = bR[d * 768u + 512u + j];
  for (var r = 0u; r < ${R}u; r++) {
    let row = b0 + r;
    if (row < p.b) {
      var sz = bz; var sr = br; var sn = bn;
      for (var q = 0u; q < 4u; q++) {
        sz += part[((q * ${R}u + r) * 3u + 0u) * 64u + jl]; sr += part[((q * ${R}u + r) * 3u + 1u) * 64u + jl]; sn += part[((q * ${R}u + r) * 3u + 2u) * 64u + jl];
      }
      let g = ((d * p.seq + t) * p.b + row) * 768u;
      let z = sig(G[g + j] + sz);
      let rg = sig(G[g + 256u + j] + sr);
      let n = tanh(G[g + 512u + j] + rg * sn);
      Y[((t * 2u + d) * p.b + row) * 256u + j] = (1.0 - z) * n + z * hs[r * 256u + j];
    }
  }
}`;

// ---- variants for phones (Apple A15 measured 28 GFLOPS with the kernels above): 4-wide loads, optional half-precision weights ----
// X (rows,K) f32, Wt (2,K,N) as vec4 along N, 4 rows per thread so each weight load is used four times.
const GEMM4 = /* wgsl */`
struct P { rows: u32, K: u32, N: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Bw: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> G: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let d = wg.z; let n4 = wg.x * 64u + li.x; let row0 = wg.y * 4u; let N4 = p.N / 4u;
  var acc: array<vec4<f32>, 4>;
  for (var k = 0u; k < p.K; k++) {
    let w = Wt[(d * p.K + k) * N4 + n4];
    for (var r = 0u; r < 4u; r++) { let gr = min(row0 + r, p.rows - 1u); acc[r] += X[gr * p.K + k] * w; }
  }
  let b = Bw[d * N4 + n4];
  for (var r = 0u; r < 4u; r++) { if (row0 + r < p.rows) { G[(d * p.rows + row0 + r) * N4 + n4] = acc[r] + b; } }
}`;

// Recurrence with 4 hidden units per thread (vec4 weight loads), K split over 4 thread groups; one workgroup covers all 256 units of R batch rows.
const STEP4 = (R, H) => /* wgsl */`
${H ? "enable f16;" : ""}
struct S { seq: u32, b: u32, step: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> G: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> Rt: array<vec4<${H ? "f16" : "f32"}>>;
@group(0) @binding(2) var<storage, read> bR: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: S;
var<workgroup> hs: array<f32, ${R * 256}>;
var<workgroup> part: array<vec4<f32>, ${4 * 3 * R * 64}>;
fn sig(x: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-x)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let d = wg.y; let b0 = wg.x * ${R}u; let jl = li.x % 64u; let ks = li.x / 64u;
  var t = p.step; if (d == 1u) { t = p.seq - 1u - p.step; }
  var tp = 0u; if (p.step > 0u) { if (d == 0u) { tp = t - 1u; } else { tp = t + 1u; } }
  if (ks == 0u) {
    for (var r = 0u; r < ${R}u; r++) {
      var v = vec4<f32>(0.0);
      if (p.step > 0u && b0 + r < p.b) { v = Y[((tp * 2u + d) * p.b + b0 + r) * 64u + jl]; }
      hs[r * 256u + jl * 4u] = v.x; hs[r * 256u + jl * 4u + 1u] = v.y; hs[r * 256u + jl * 4u + 2u] = v.z; hs[r * 256u + jl * 4u + 3u] = v.w;
    }
  }
  workgroupBarrier();
  var az: array<vec4<f32>, ${R}>; var ar: array<vec4<f32>, ${R}>; var an: array<vec4<f32>, ${R}>;
  let base = d * 256u * 192u;
  for (var k = ks * 64u; k < ks * 64u + 64u; k++) {
    let o = base + k * 192u + jl;
    let wz = vec4<f32>(Rt[o]); let wr = vec4<f32>(Rt[o + 64u]); let wn = vec4<f32>(Rt[o + 128u]);
    for (var r = 0u; r < ${R}u; r++) { let h = hs[r * 256u + k]; az[r] += wz * h; ar[r] += wr * h; an[r] += wn * h; }
  }
  for (var r = 0u; r < ${R}u; r++) {
    part[((ks * ${R}u + r) * 3u + 0u) * 64u + jl] = az[r]; part[((ks * ${R}u + r) * 3u + 1u) * 64u + jl] = ar[r]; part[((ks * ${R}u + r) * 3u + 2u) * 64u + jl] = an[r];
  }
  workgroupBarrier();
  if (ks != 0u) { return; }
  let bz = bR[d * 192u + jl]; let br = bR[d * 192u + 64u + jl]; let bn = bR[d * 192u + 128u + jl];
  for (var r = 0u; r < ${R}u; r++) {
    let row = b0 + r;
    if (row < p.b) {
      var sz = bz; var sr = br; var sn = bn;
      for (var q = 0u; q < 4u; q++) {
        sz += part[((q * ${R}u + r) * 3u + 0u) * 64u + jl]; sr += part[((q * ${R}u + r) * 3u + 1u) * 64u + jl]; sn += part[((q * ${R}u + r) * 3u + 2u) * 64u + jl];
      }
      let g = ((d * p.seq + t) * p.b + row) * 192u;
      let z = sig(G[g + jl] + sz);
      let rg = sig(G[g + 64u + jl] + sr);
      let n = tanh(G[g + 128u + jl] + rg * sn);
      let hp = vec4<f32>(hs[r * 256u + jl * 4u], hs[r * 256u + jl * 4u + 1u], hs[r * 256u + jl * 4u + 2u], hs[r * 256u + jl * 4u + 3u]);
      Y[((t * 2u + d) * p.b + row) * 64u + jl] = (1.0 - z) * n + z * hp;
    }
  }
}`;
// Tiled recurrence: one workgroup computes 4*U hidden units (3 gates) for ALL 64 batch rows of one direction, so every weight is read once per step
// instead of once per row (the row-per-workgroup kernels re-read the whole 0.4 MB matrix 128 times per step). K is walked in chunks of 32 held in workgroup memory.
// mode "cached" / "alu" are for diagnosis only (wrong results): weights read from a tiny region / no weight loads at all.
const STEP5 = (U, H, mode = "normal") => /* wgsl */`
${H ? "enable f16;" : ""}
struct S { seq: u32, b: u32, step: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> G: array<f32>;
@group(0) @binding(1) var<storage, read> Rt: array<${H ? "f16" : "f32"}>;
@group(0) @binding(2) var<storage, read> bR: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> p: S;
const UW = ${4 * U}u; const CW = ${12 * U}u;
var<workgroup> hT: array<f32, 2048>;
var<workgroup> wS: array<f32, ${32 * 12 * U}>;
fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let tid = li.x; let d = wg.y; let jb = wg.x * UW; let row = tid & 63u; let ug = tid >> 6u;
  var t = p.step; if (d == 1u) { t = p.seq - 1u - p.step; }
  var tp = 0u; if (p.step > 0u) { if (d == 0u) { tp = t - 1u; } else { tp = t + 1u; } }
  var az: array<f32, ${U}>; var ar: array<f32, ${U}>; var an: array<f32, ${U}>;
  for (var kc = 0u; kc < 8u; kc++) {
    for (var i = 0u; i < 8u; i++) {
      let idx = tid + i * 256u; let rr = idx >> 5u; let kk = idx & 31u; var v = 0.0;
      if (p.step > 0u && rr < p.b) { v = Y[((tp * 2u + d) * p.b + rr) * 256u + kc * 32u + kk]; }
      hT[kk * 64u + rr] = v;
    }
    for (var i = 0u; i < ${Math.ceil(32 * 12 * U / 256)}u; i++) {
      let idx = tid + i * 256u;
      if (idx < ${32 * 12 * U}u) {
        let kk = idx / CW; let c = idx % CW; let gate = c / UW; let u = c % UW;
        ${mode === "alu" ? "wS[idx] = f32(idx & 15u) * 0.001 + 0.0 * f32(Rt[0]);" : mode === "cached" ? "wS[idx] = f32(Rt[((d * 256u + kc * 32u + kk) * 768u + gate * 256u + jb + u) & 1023u]);" : "wS[idx] = f32(Rt[(d * 256u + kc * 32u + kk) * 768u + gate * 256u + jb + u]);"}
      }
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 32u; kk++) {
      let h = hT[kk * 64u + row];
      for (var u2 = 0u; u2 < ${U}u; u2++) {
        let base = kk * CW + ug * ${U}u + u2;
        az[u2] += wS[base] * h; ar[u2] += wS[base + UW] * h; an[u2] += wS[base + 2u * UW] * h;
      }
    }
    workgroupBarrier();
  }
  if (row < p.b) {
    let g = ((d * p.seq + t) * p.b + row) * 768u;
    for (var u2 = 0u; u2 < ${U}u; u2++) {
      let j = jb + ug * ${U}u + u2;
      var hp = 0.0; if (p.step > 0u) { hp = Y[((tp * 2u + d) * p.b + row) * 256u + j]; }
      let z = sig(G[g + j] + az[u2] + bR[d * 768u + j]);
      let rg = sig(G[g + 256u + j] + ar[u2] + bR[d * 768u + 256u + j]);
      let n = tanh(G[g + 512u + j] + rg * (an[u2] + bR[d * 768u + 512u + j]));
      Y[((t * 2u + d) * p.b + row) * 256u + j] = (1.0 - z) * n + z * hp;
    }
  }
}`;
// code and dispatch size of a recurrence variant; cfg = { v5, v4, split, R, half, mode }
export const stepCode = c => c.v5 ? STEP5(c.v5, c.half, c.mode) : c.v4 ? STEP4(c.R, c.half) : c.split ? STEP2(c.R, c.half) : STEP(c.R, c.half);
export const stepDispatch = (c, b) => c.v5 ? [64 / c.v5, 2, 1] : [Math.ceil(b / c.R), 2, c.split && !c.v4 ? 4 : 1];
export const KERNELS = { GEMM, GEMM4, STEP, STEP2, STEP4, STEP5 };


const U = GPUBufferUsage;
// float32 -> IEEE half bits (round to nearest even), packed into a Uint16Array
function toHalf(a) {
  const f = new Float32Array(1), u = new Uint32Array(f.buffer), out = new Uint16Array(a.length + (a.length & 1));
  for (let i = 0; i < a.length; i++) {
    f[0] = a[i]; const x = u[0], s = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 0xff) - 127 + 15, m = x & 0x7fffff;
    if (e >= 31) out[i] = s | 0x7c00;
    else if (e <= 0) { if (e < -10) out[i] = s; else { m |= 0x800000; const sh = 14 - e; let h = m >> sh; if ((m >> (sh - 1)) & 1 && ((m & ((1 << (sh - 1)) - 1)) || (h & 1))) h++; out[i] = s | h; } }
    else { let h = (e << 10) | (m >> 13); const r = m & 0x1fff; if (r > 0x1000 || (r === 0x1000 && (h & 1))) h++; out[i] = s | h; }
  }
  return out;
}

export class GpuBandit {
  static async create(ort, { base = "models/seg2/", onBytes, onStatus, tune } = {}) {
    const self = new GpuBandit(); self.ort = ort;
    const fetchBytes = async url => {
      let r; try { r = await fetch(url); } catch (e) { throw new StageError("model", `تعذّر تنزيل ${url}`, e); }
      if (!r.ok) throw new StageError("model", `تعذّر تنزيل ${url} (HTTP ${r.status})`);
      return r;
    };
    const get = async (u, kind) => {
      if (kind === "json") return (await fetchBytes(base + u)).json();
      let parts = null;                                   // files over the host's limit are stored as parts with a .json list
      try { const m = await fetch(base + u + ".json"); if (m.ok && (m.headers.get("content-type") || "").includes("json")) parts = (await m.json()).parts; } catch {}
      if (!parts) return new Uint8Array(await (await fetchBytes(base + u)).arrayBuffer());
      const chunks = []; let n = 0;
      for (const p of parts) { const b = new Uint8Array(await (await fetchBytes(base + p)).arrayBuffer()); chunks.push(b); n += b.length; }
      const all = new Uint8Array(n); let o = 0; for (const b of chunks) { all.set(b, o); o += b.length; }
      return all;
    };
    const tm = self.loadMs = { fetch: 0, sessions: [], weights: 0, total: performance.now() };
    self.plan = await get("plan.json", "json");
    let done = 0; const bytes = [], tf = performance.now();
    for (const s of self.plan.segments) { const b = await get(s.file); bytes.push(b); done += b.length; onBytes?.(done); }
    const wts = await get("gru_weights.bin"); onBytes?.(done + wts.length); tm.fetch = performance.now() - tf;
    onStatus?.("session");
    ort.env.webgpu.powerPreference = "high-performance";
    self.sessions = [];
    for (let i = 0; i < bytes.length; i++) {
      const seg = self.plan.segments[i], loc = {};
      for (const o of seg.out) loc[o] = seg.float[o] && o !== "stems" ? "gpu-buffer" : "cpu";
      const ts = performance.now();
      try { self.sessions.push(await ort.InferenceSession.create(bytes[i], { executionProviders: ["webgpu"], graphOptimizationLevel: "all", preferredOutputLocation: loc })); }
      catch (e) { throw new StageError("session", `segment ${i}: ${String(e && e.message || e).slice(0, 100)}`, e); }
      tm.sessions.push(+(performance.now() - ts).toFixed(0)); bytes[i] = null;
    }
    const dev = self.dev = ort.env.webgpu.device;
    if (!dev) throw new StageError("session", "WebGPU device not available");
    const need = 2 * 24064 * 768 * 4;
    if (dev.limits.maxStorageBufferBindingSize < need) throw new StageError("session", "GPU buffer limit too small for the GRU kernels");
    // weights: [Wt (2,128,768), bW (2,768), Rt (2,256,768), bR (2,768)] per GRU, floats
    const mk = (data, usage = U.STORAGE | U.COPY_DST) => { const b = dev.createBuffer({ size: Math.max(16, data.byteLength + 3 & ~3), usage }); dev.queue.writeBuffer(b, 0, data); return b; };
    const f = new Float32Array(wts.buffer, wts.byteOffset, wts.byteLength / 4);
    self.w = self.plan.grus.map(g => {
      let o = g.w / 4; const take = n => { const v = f.subarray(o, o + n); o += n; return mk(v); };
      const r = { Wt: take(2 * 128 * 768), bW: take(2 * 768), Rt: take(2 * 256 * 768), bR: take(2 * 768) };
      if (dev.features.has("shader-f16")) { o = g.w / 4 + 2 * 128 * 768 + 2 * 768; r.Rt16 = mk(toHalf(f.subarray(o, o + 2 * 256 * 768))); }
      return r;
    });
    const mod = code => dev.createShaderModule({ code });
    self.gemm = dev.createComputePipeline({ layout: "auto", compute: { module: mod(GEMM), entryPoint: "main" } });
    self.mod = mod; self.steps = {}; self.R = 4; self.split = true; self.half = false; self.v4 = false; self.v5 = 0; self.g4 = false;
    self.uni = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    self.G = null; self.yieldMs = 0; self.slice = 32;
    Object.assign(self, tune || {});   // measured choice for this device (tune.js), e.g. { v4, R, half, g4, slice }
    if (self.g4) self.gemm = dev.createComputePipeline({ layout: "auto", compute: { module: mod(GEMM4), entryPoint: "main" } });
    // last use of every tensor, to free GPU memory early
    self.last = new Map();
    self.plan.segments.forEach((s, i) => s.in.forEach(n => self.last.set(n, 2 * i)));
    self.plan.grus.forEach((g, k) => self.last.set(g.x, Math.max(self.last.get(g.x) ?? 0, 2 * k + 1)));
    log("session", "gpu pipeline ready", { segments: bytes.length, grus: self.w.length });
    return self;
  }

  stepPipe(R) { const H = this.half && this.dev.features.has("shader-f16"), k = this.v5 ? "t" + this.v5 + (H ? "h" : "") : R + (this.v4 ? "v" : this.split ? "s" : "") + (H ? "h" : ""); return this.steps[k] ||= this.dev.createComputePipeline({ layout: "auto", compute: { module: this.mod(stepCode({ v5: this.v5, v4: this.v4, split: this.split, R, half: H })), entryPoint: "main" } }); }

  gru(k, xt) {
    if (this.v5 && xt.dims[1] !== 64) this.v5 = 0;   // the tiled kernel is written for 64 batch rows
    const R = this.R, step = this.stepPipe(R);
    const dev = this.dev, [seq, b] = xt.dims, rows = seq * b, w = this.w[k];
    const gSize = 2 * rows * 768 * 4;
    if (!this.G || this.G.size < gSize) { this.G?.destroy(); this.G = dev.createBuffer({ size: gSize, usage: U.STORAGE }); }
    // buffers and bind groups are reused from window to window: creating ~3500 of them per window made long runs slower and heavier
    const ySize = seq * 2 * b * 256 * 4, pool = (this.pool ||= new Map()).get(ySize) || (this.pool.set(ySize, []), this.pool.get(ySize));
    const Y = pool.pop() || dev.createBuffer({ size: ySize, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
    const cache = (this.cache ||= new WeakMap()); let perY = cache.get(Y); if (!perY) cache.set(Y, perY = new Map());
    const ukey = "u" + rows, ub = (this.ubs ||= new Map()).get(ukey) || (() => { const u = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }); dev.queue.writeBuffer(u, 0, new Uint32Array([rows, 128, 768, 0])); this.ubs.set(ukey, u); return u; })();
    const skey = seq + "x" + b, steps = (this.stepBufs ||= new Map()).get(skey) || (() => {
      const u = dev.createBuffer({ size: seq * 256, usage: U.UNIFORM | U.COPY_DST }), sd = new Uint32Array(seq * 64);
      for (let s = 0; s < seq; s++) { sd[s * 64] = seq; sd[s * 64 + 1] = b; sd[s * 64 + 2] = s; }
      dev.queue.writeBuffer(u, 0, sd); this.stepBufs.set(skey, u); return u; })();
    const gkey = k + "|" + skey + "|" + R + this.split + this.half + this.v4 + this.v5; let groups = perY.get(gkey);
    if (!groups || groups.G !== this.G) {
      groups = []; groups.G = this.G;
      for (let s = 0; s < seq; s++) groups.push(dev.createBindGroup({ layout: step.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.G } }, { binding: 1, resource: { buffer: (this.half && w.Rt16) ? w.Rt16 : w.Rt } }, { binding: 2, resource: { buffer: w.bR } },
        { binding: 3, resource: { buffer: Y } }, { binding: 4, resource: { buffer: steps, offset: s * 256, size: 16 } }] }));
      perY.set(gkey, groups);
    }
    let enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(this.gemm);
    pass.setBindGroup(0, dev.createBindGroup({ layout: this.gemm.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: xt.gpuBuffer } }, { binding: 1, resource: { buffer: w.Wt } }, { binding: 2, resource: { buffer: w.bW } },
      { binding: 3, resource: { buffer: this.G } }, { binding: 4, resource: { buffer: ub } }] }));
    if (this.g4) pass.dispatchWorkgroups(3, Math.ceil(rows / 4), 2); else pass.dispatchWorkgroups(768 / 64, Math.ceil(rows / 64), 2);
    pass.end(); dev.queue.submit([enc.finish()]);
    // the recurrence is submitted in slices of SLICE steps: the GPU can switch to the page's own drawing between slices
    for (let s0 = 0; s0 < seq; s0 += this.slice) {
      enc = dev.createCommandEncoder(); pass = enc.beginComputePass(); pass.setPipeline(step);
      for (let s = s0; s < Math.min(seq, s0 + this.slice); s++) {
        pass.setBindGroup(0, groups[s]);
        pass.dispatchWorkgroups(...stepDispatch({ v5: this.v5, v4: this.v4, split: this.split, R }, b));
      }
      pass.end(); dev.queue.submit([enc.finish()]);
    }
    return this.ort.Tensor.fromGpuBuffer(Y, { dataType: "float32", dims: [seq, 2, b, 256], dispose: (() => { let d = false; return () => { if (!d) { d = true; pool.push(Y); } }; })() });
  }

  // spec: Float32Array (1,1,1025,frames,2) -> stems Float32Array (3,1,1025,frames,2)
  async run(spec, frames, { onProgress, signal } = {}) {
    const { ort } = this, vals = new Map([["spec", new ort.Tensor("float32", spec, [1, 1, 1025, frames, 2])]]);
    const free = step => { for (const [n, at] of this.last) if (at <= step && vals.has(n)) { vals.get(n).dispose?.(); vals.delete(n); } };
    let result = null;
    for (let i = 0; i < this.sessions.length; i++) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      const seg = this.plan.segments[i], feeds = {};
      for (const n of seg.in) feeds[n] = vals.get(n);
      const t1 = performance.now(), out = await this.sessions[i].run(feeds); if (this.sync) await this.dev.queue.onSubmittedWorkDone(); const t2 = performance.now();
      for (const n of seg.out) vals.set(n, out[n]);
      free(2 * i);
      if (i < this.w.length) { const g = this.plan.grus[i]; vals.set(g.y, this.gru(i, vals.get(g.x))); free(2 * i + 1); }
      if (this.sync) await this.dev.queue.onSubmittedWorkDone();
      const t3 = performance.now(), p = this.prof ||= { seg: 0, gru: 0, seg16: 0, runs: 0 }; if (i === 16) p.seg16 += t2 - t1; else p.seg += t2 - t1; p.gru += t3 - t2; if (this.sync) (p.each ||= {})[i] = ((p.each[i] || 0) + t2 - t1 + 0); if (this.sync) (p.geach ||= {})[i] = ((p.geach[i] || 0) + t3 - t2);
      if (this.yieldMs) { await this.dev.queue.onSubmittedWorkDone(); await new Promise(r => setTimeout(r, this.yieldMs)); }   // let the page draw between GPU bursts
      onProgress?.((i + 1) / this.sessions.length);
    }
    const t4 = performance.now(); result = Float32Array.from(vals.get(this.plan.outputs[0]).data); (this.prof ||= {}).read = (this.prof.read || 0) + performance.now() - t4; this.prof.runs++;
    for (const t of vals.values()) t.dispose?.();
    return result;
  }
}
