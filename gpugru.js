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

const STEP = /* wgsl */`
struct S { seq: u32, b: u32, step: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> G: array<f32>;
@group(0) @binding(1) var<storage, read> Rt: array<f32>;
@group(0) @binding(2) var<storage, read> bR: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> p: S;
var<workgroup> hs: array<f32, 1024>;
fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let j = li.x; let d = wg.y; let b0 = wg.x * 4u;
  var t = p.step; if (d == 1u) { t = p.seq - 1u - p.step; }
  var tp = 0u; if (p.step > 0u) { if (d == 0u) { tp = t - 1u; } else { tp = t + 1u; } }
  for (var r = 0u; r < 4u; r++) {
    var v = 0.0;
    if (p.step > 0u && b0 + r < p.b) { v = Y[((tp * 2u + d) * p.b + b0 + r) * 256u + j]; }
    hs[r * 256u + j] = v;
  }
  workgroupBarrier();
  var az: array<f32, 4>; var ar: array<f32, 4>; var an: array<f32, 4>;
  let base = d * 256u * 768u;
  for (var k = 0u; k < 256u; k++) {
    let o = base + k * 768u + j;
    let wz = Rt[o]; let wr = Rt[o + 256u]; let wn = Rt[o + 512u];
    for (var r = 0u; r < 4u; r++) { let h = hs[r * 256u + k]; az[r] += wz * h; ar[r] += wr * h; an[r] += wn * h; }
  }
  let bz = bR[d * 768u + j]; let br = bR[d * 768u + 256u + j]; let bn = bR[d * 768u + 512u + j];
  for (var r = 0u; r < 4u; r++) {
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

const U = GPUBufferUsage;

export class GpuBandit {
  static async create(ort, { base = "models/seg/", onBytes, onStatus } = {}) {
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
    self.plan = await get("plan.json", "json");
    let done = 0; const bytes = [];
    for (const s of self.plan.segments) { const b = await get(s.file); bytes.push(b); done += b.length; onBytes?.(done); }
    const wts = await get("gru_weights.bin"); onBytes?.(done + wts.length);
    onStatus?.("session");
    ort.env.webgpu.powerPreference = "high-performance";
    self.sessions = [];
    for (let i = 0; i < bytes.length; i++) {
      const seg = self.plan.segments[i], loc = {};
      for (const o of seg.out) loc[o] = seg.float[o] && o !== "stems" ? "gpu-buffer" : "cpu";
      try { self.sessions.push(await ort.InferenceSession.create(bytes[i], { executionProviders: ["webgpu"], graphOptimizationLevel: "all", preferredOutputLocation: loc })); }
      catch (e) { throw new StageError("session", `segment ${i}: ${String(e && e.message || e).slice(0, 100)}`, e); }
      bytes[i] = null;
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
      return { Wt: take(2 * 128 * 768), bW: take(2 * 768), Rt: take(2 * 256 * 768), bR: take(2 * 768) };
    });
    const mod = code => dev.createShaderModule({ code });
    self.gemm = dev.createComputePipeline({ layout: "auto", compute: { module: mod(GEMM), entryPoint: "main" } });
    self.step = dev.createComputePipeline({ layout: "auto", compute: { module: mod(STEP), entryPoint: "main" } });
    self.uni = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    self.G = null; self.yieldMs = 0; self.slice = 32;
    // last use of every tensor, to free GPU memory early
    self.last = new Map();
    self.plan.segments.forEach((s, i) => s.in.forEach(n => self.last.set(n, 2 * i)));
    self.plan.grus.forEach((g, k) => self.last.set(g.x, Math.max(self.last.get(g.x) ?? 0, 2 * k + 1)));
    log("session", "gpu pipeline ready", { segments: bytes.length, grus: self.w.length });
    return self;
  }

  gru(k, xt) {
    const dev = this.dev, [seq, b] = xt.dims, rows = seq * b, w = this.w[k];
    const gSize = 2 * rows * 768 * 4;
    if (!this.G || this.G.size < gSize) { this.G?.destroy(); this.G = dev.createBuffer({ size: gSize, usage: U.STORAGE }); }
    const ySize = seq * 2 * b * 256 * 4, Y = dev.createBuffer({ size: ySize, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
    const ub = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    dev.queue.writeBuffer(ub, 0, new Uint32Array([rows, 128, 768, 0]));
    const steps = dev.createBuffer({ size: seq * 256, usage: U.UNIFORM | U.COPY_DST });
    const sd = new Uint32Array(seq * 64); for (let s = 0; s < seq; s++) { sd[s * 64] = seq; sd[s * 64 + 1] = b; sd[s * 64 + 2] = s; }
    dev.queue.writeBuffer(steps, 0, sd);
    let enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(this.gemm);
    pass.setBindGroup(0, dev.createBindGroup({ layout: this.gemm.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: xt.gpuBuffer } }, { binding: 1, resource: { buffer: w.Wt } }, { binding: 2, resource: { buffer: w.bW } },
      { binding: 3, resource: { buffer: this.G } }, { binding: 4, resource: { buffer: ub } }] }));
    pass.dispatchWorkgroups(768 / 64, Math.ceil(rows / 64), 2);
    pass.end(); dev.queue.submit([enc.finish()]);
    // the recurrence is submitted in slices of SLICE steps: the GPU can switch to the page's own drawing between slices
    for (let s0 = 0; s0 < seq; s0 += this.slice) {
      enc = dev.createCommandEncoder(); pass = enc.beginComputePass(); pass.setPipeline(this.step);
      for (let s = s0; s < Math.min(seq, s0 + this.slice); s++) {
        pass.setBindGroup(0, dev.createBindGroup({ layout: this.step.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: this.G } }, { binding: 1, resource: { buffer: w.Rt } }, { binding: 2, resource: { buffer: w.bR } },
          { binding: 3, resource: { buffer: Y } }, { binding: 4, resource: { buffer: steps, offset: s * 256, size: 16 } }] }));
        pass.dispatchWorkgroups(Math.ceil(b / 4), 2);
      }
      pass.end(); dev.queue.submit([enc.finish()]);
    }
    ub.destroy(); setTimeout(() => steps.destroy(), 0);
    return this.ort.Tensor.fromGpuBuffer(Y, { dataType: "float32", dims: [seq, 2, b, 256], dispose: () => Y.destroy() });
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
      const out = await this.sessions[i].run(feeds);
      for (const n of seg.out) vals.set(n, out[n]);
      free(2 * i);
      if (i < this.w.length) { const g = this.plan.grus[i]; vals.set(g.y, this.gru(i, vals.get(g.x))); free(2 * i + 1); }
      if (this.yieldMs) { await this.dev.queue.onSubmittedWorkDone(); await new Promise(r => setTimeout(r, this.yieldMs)); }   // let the page draw between GPU bursts
      onProgress?.((i + 1) / this.sessions.length);
    }
    result = Float32Array.from(vals.get(this.plan.outputs[0]).data);
    for (const t of vals.values()) t.dispose?.();
    return result;
  }
}
