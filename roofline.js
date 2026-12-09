// Measured ceilings of this GPU as WebGPU exposes it (not theoretical numbers): arithmetic rate, workgroup-memory rate, global-memory rate, and the latencies of
// submit / read-back. Each rate is the slope between two workloads of different size, so fixed latency cancels out.
// Uses its own small device; run it with the page idle.
const U = GPUBufferUsage;

const FMA = (H, W) => /* wgsl */`
${H ? "enable f16;" : ""}
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> n: vec4<u32>;
@compute @workgroup_size(${W})
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  ${H ? "let m = vec4<f16>(a[0]); let c = vec4<f16>(a[1]);" : "let m = a[0]; let c = a[1];"}
  ${H ? "var x0 = vec4<f16>(a[2]) + vec4<f16>(f16(f32(g.x) * 0.0001));" : "var x0 = a[2] + vec4<f32>(f32(g.x) * 0.0001);"}
  var x1 = x0 * ${H ? "f16(0.9)" : "0.9"}; var x2 = x0 * ${H ? "f16(0.8)" : "0.8"}; var x3 = x0 * ${H ? "f16(0.7)" : "0.7"};
  var x4 = x0 * ${H ? "f16(0.6)" : "0.6"}; var x5 = x0 * ${H ? "f16(0.5)" : "0.5"}; var x6 = x0 * ${H ? "f16(0.4)" : "0.4"}; var x7 = x0 * ${H ? "f16(0.3)" : "0.3"};
  for (var i = 0u; i < n.x; i++) {
    x0 = fma(x0, m, c); x1 = fma(x1, m, c); x2 = fma(x2, m, c); x3 = fma(x3, m, c); x4 = fma(x4, m, c); x5 = fma(x5, m, c); x6 = fma(x6, m, c); x7 = fma(x7, m, c);
  }
  let s = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
  o[g.x] = vec4<f32>(s);
}`;

const LDS = `
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> n: vec4<u32>;
var<workgroup> t: array<vec4<f32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  t[l.x] = a[l.x & 63u] + vec4<f32>(f32(l.x));
  workgroupBarrier();
  var s0 = vec4<f32>(0.0); var s1 = vec4<f32>(0.0); var s2 = vec4<f32>(0.0); var s3 = vec4<f32>(0.0);
  var j = l.x;
  for (var i = 0u; i < n.x; i++) { s0 += t[j & 255u]; s1 += t[(j + 1u) & 255u]; s2 += t[(j + 2u) & 255u]; s3 += t[(j + 3u) & 255u]; j += 4u; }
  o[g.x] = s0 + s1 + s2 + s3;
}`;

const MEM = `
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> n: vec4<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var s = vec4<f32>(0.0); let total = n.y; let stride = n.z;
  for (var i = 0u; i < n.x; i++) { s += a[(g.x + i * stride) % total]; }
  o[g.x] = s;
}`;

export async function roofline({ onStatus } = {}) {
  const adapter = await navigator.gpu.requestAdapter(); if (!adapter) throw new Error("no WebGPU");
  const f16 = adapter.features.has("shader-f16"), ts = adapter.features.has("timestamp-query");
  const dev = await adapter.requestDevice({ requiredFeatures: [...(f16 ? ["shader-f16"] : []), ...(ts ? ["timestamp-query"] : [])], requiredLimits: { maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 26), maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 26) } });
  const out = { features: [...adapter.features], f16, timestamps: ts, fma: {}, lds: null, mem: null, latency: {} };
  const MB64 = 1 << 26, inB = dev.createBuffer({ size: MB64, usage: U.STORAGE | U.COPY_DST });
  dev.queue.writeBuffer(inB, 0, new Float32Array(Array.from({ length: 1024 }, (_, i) => i < 4 ? 0.5 : i < 8 ? 0.25 : 0.5)));
  const oB = dev.createBuffer({ size: 1 << 25, usage: U.STORAGE | U.COPY_SRC });
  const un = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
  const pipe = code => { const m = dev.createShaderModule({ code }); m.getCompilationInfo?.().then(i => { for (const x of i.messages) if (x.type === "error") (out.errors ||= []).push(x.message.slice(0, 120)); }); return dev.createComputePipeline({ layout: "auto", compute: { module: m, entryPoint: "main" } }); };
  let lastV = null; const rbk = dev.createBuffer({ size: 16, usage: U.MAP_READ | U.COPY_DST });
  const run = async (p, groups, args) => {
    dev.pushErrorScope("validation"); dev.queue.writeBuffer(un, 0, new Uint32Array(args));
    const bg = dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: inB } }, { binding: 1, resource: { buffer: oB } }, { binding: 2, resource: { buffer: un } }] });
    const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, bg); c.dispatchWorkgroups(groups); c.end(); e.copyBufferToBuffer(oB, 0, rbk, 0, 16);
    const t0 = performance.now(); dev.queue.submit([e.finish()]); await rbk.mapAsync(GPUMapMode.READ); lastV = new Float32Array(rbk.getMappedRange().slice(0)); rbk.unmap(); const dt = performance.now() - t0; const er = await dev.popErrorScope(); if (er) (out.errors ||= []).push(String(er.message).slice(0, 160)); return dt;
  };
  // the GPU clock rises only under load: burn about 0.4 s before each measurement
  const warm = async p => { const t0 = performance.now(); while (performance.now() - t0 < 400) await run(p, 512, [1024, 0, 0, 0]); };
  const med = async f => { await f(); const t = []; for (let i = 0; i < 3; i++) t.push(await f()); return t.sort((a, b) => a - b)[1]; };
  // slope between iters1 and iters2: work per unit / seconds
  const slope = async (p, groups, mk, work, i1 = 1024, i2 = 4096) => { await warm(warmP); const t1 = await med(() => run(p, groups, mk(i1))), t2 = await med(() => run(p, groups, mk(i2))); return { ms1: +t1.toFixed(1), ms2: +t2.toFixed(1), rate: t2 > t1 * 1.2 ? +(work * (i2 - i1) / ((t2 - t1) / 1000) / 1e9).toFixed(1) : null }; };

  const warmP = pipe(FMA(false, 64));
  onStatus?.("latency");
  const empty = pipe("@group(0) @binding(0) var<storage, read_write> o: array<u32>; @compute @workgroup_size(1) fn main() { o[0] = 1u; }");
  const tiny = [];
  for (let i = 0; i < 12; i++) { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(empty); c.setBindGroup(0, dev.createBindGroup({ layout: empty.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: oB } }] })); c.dispatchWorkgroups(1); c.end(); const t0 = performance.now(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); tiny.push(performance.now() - t0); }
  tiny.sort((a, b) => a - b); out.latency.submitWaitMs = +tiny[6].toFixed(2);
  const rb = dev.createBuffer({ size: 16, usage: U.MAP_READ | U.COPY_DST }), rbt = [];
  for (let i = 0; i < 12; i++) { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(empty); c.setBindGroup(0, dev.createBindGroup({ layout: empty.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: oB } }] })); c.dispatchWorkgroups(1); c.end(); e.copyBufferToBuffer(oB, 0, rb, 0, 16); const t0 = performance.now(); dev.queue.submit([e.finish()]); await rb.mapAsync(GPUMapMode.READ); rb.getMappedRange(); rb.unmap(); rbt.push(performance.now() - t0); }
  rbt.sort((a, b) => a - b); out.latency.readbackMs = +rbt[6].toFixed(2);

  for (const [name, H] of [["f32", false], ["f16", true]]) {
    if (H && !f16) continue;
    onStatus?.("fma " + name);
    const p = pipe(FMA(H, 64));
    for (const threads of [8192, 32768, 131072]) {
      const groups = threads / 64;
      out.fma[name + " " + threads] = await slope(p, groups, it => [it, 0, 0, 0], threads * 8 * 4 * 2);       // 8 vec4 fma per iteration = 64 flop
    }
    // proof that the arithmetic really ran: thread 0 starts at sum 2.6 and the recurrence x = x*0.5 + 0.25 converges to 0.5 per register, so 8 registers give 4.0 only if the loop executed
    await run(p, 8, [300, 0, 0, 0]); out.verify = out.verify || {}; out.verify[name] = +lastV[0].toFixed(4);
  }
  onStatus?.("workgroup memory");
  out.lds = await slope(pipe(LDS), 512, it => [it, 0, 0, 0], 512 * 256 * 64);   // bytes read per iteration; reported as GB/s
  onStatus?.("global memory");
  out.mem = await slope(pipe(MEM), 1024, it => [it, MB64 / 16, 262144, 0], 262144 * 16, 16, 64);
  out.note = "fma rate is GFLOPS (fma counted as 2); lds and mem are GB/s; rates come from the slope between two workloads";
  inB.destroy(); oB.destroy(); dev.destroy();
  return out;
}
export { FMA as FMA_CODE };
