// Is the engine's output right, and are its timings real? Deterministic 2 s test signal, output compared with a reference made on the PC with the
// untuned engine (golden.json), end-to-end timing with the result read back (a read cannot finish before the GPU work it depends on), a check that
// "queue finished" really means finished, device-lost / error counters, and the effect of the GPU power state (idle, then a burn of continuous load).
export const N = 96000, STRIDE = 2999;
export function makeInput() {                       // mulberry32: same samples everywhere
  let a = 12345; const rnd = () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const x = new Float32Array(N); for (let i = 0; i < N; i++) x[i] = 0.2 * Math.sin(i * 0.031) * Math.sin(i * 0.0002) + 0.1 * Math.sin(i * 0.17) + (rnd() - 0.5) * 0.03 + (i % 24000 < 600 ? 0.15 * (rnd() - 0.5) : 0);
  return x;
}
export function summarise(out, frames) {            // 3 stems: rms of each and every 997th value
  const per = 1025 * frames * 2, rms = [0, 1, 2].map(k => { let s = 0; for (let i = 0; i < per; i++) s += out[k * per + i] ** 2; return Math.sqrt(s / per); });
  const pts = []; for (let i = 0; i < out.length; i += STRIDE) pts.push(+out[i].toPrecision(5));
  return { frames, rms, pts, nan: out.some(v => !Number.isFinite(v)) };
}
export function compare(s, g) {
  if (!g || s.frames !== g.frames) return { error: "reference missing or frame count differs" };
  let e = 0, n = 0; for (let i = 0; i < Math.min(s.pts.length, g.pts.length); i++) { e += (s.pts[i] - g.pts[i]) ** 2; n += g.pts[i] ** 2; }
  return { relErr: +Math.sqrt(e / Math.max(n, 1e-12)).toExponential(2), rmsRatio: s.rms.map((v, i) => +(v / Math.max(g.rms[i], 1e-12)).toFixed(4)), nan: s.nan, zeroOutput: s.rms.every(v => v === 0) };
}
export async function validate({ onStatus, tune } = {}) {
  const ai = await import("./ai.js"), { stft } = await import("./stft.js"), { FMA_CODE } = await import("./roofline.js");
  const golden = await fetch(new URL("golden.json", location.href)).then(r => r.ok ? r.json() : null).catch(() => null);
  const res = { runs: [], golden: !!golden };
  onStatus?.("load");
  const eng = await ai.load("webgpu", { tune: tune || null }), gb = eng.session.gb, dev = gb.dev;
  let lost = null, errs = []; dev.lost.then(i => { lost = i.reason + ": " + String(i.message).slice(0, 80); }); dev.addEventListener("uncapturederror", e => errs.push(String(e.error?.message || e).slice(0, 100)));
  const x = makeInput(), { data, frames } = stft(x);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const once = async label => {
    onStatus?.(label); const t0 = performance.now(), out = await gb.run(data, frames), ms = performance.now() - t0;
    res.runs.push({ label, ms: Math.round(ms), ...compare(summarise(out, frames), golden) });
  };
  // continuous load on the engine's own device (the power state / clock hypothesis)
  const burn = async ms => {
    const p = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: FMA_CODE(false, 64) }), entryPoint: "main" } });
    const a = dev.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), o = dev.createBuffer({ size: 1 << 22, usage: GPUBufferUsage.STORAGE }), u = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(a, 0, new Float32Array(1024).fill(0.5)); dev.queue.writeBuffer(u, 0, new Uint32Array([2048, 0, 0, 0]));
    const bg = dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: a } }, { binding: 1, resource: { buffer: o } }, { binding: 2, resource: { buffer: u } }] });
    const t0 = performance.now(); let n = 0; while (performance.now() - t0 < ms) { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, bg); c.dispatchWorkgroups(1024); c.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); n++; }
    [a, o, u].forEach(b => b.destroy()); return n;
  };
  // does "queue finished" mean finished? the same burst timed with onSubmittedWorkDone and with a read-back
  const probe = async () => {
    const p = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: FMA_CODE(false, 64) }), entryPoint: "main" } });
    const a = dev.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), o = dev.createBuffer({ size: 1 << 22, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), u = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), rb = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(a, 0, new Float32Array(1024).fill(0.5)); dev.queue.writeBuffer(u, 0, new Uint32Array([4096, 0, 0, 0]));
    const bg = dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: a } }, { binding: 1, resource: { buffer: o } }, { binding: 2, resource: { buffer: u } }] });
    const mk = rd => { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, bg); c.dispatchWorkgroups(2048); c.end(); if (rd) e.copyBufferToBuffer(o, 0, rb, 0, 16); return e.finish(); };
    await burn(300); const r = {};
    for (let k = 0; k < 2; k++) {
      let t0 = performance.now(); dev.queue.submit([mk(false)]); await dev.queue.onSubmittedWorkDone(); r.doneMs = Math.round(performance.now() - t0);
      t0 = performance.now(); dev.queue.submit([mk(true)]); await rb.mapAsync(GPUMapMode.READ); rb.getMappedRange(); rb.unmap(); r.readMs = Math.round(performance.now() - t0);
    }
    [a, o, u, rb].forEach(b => b.destroy()); return r;
  };
  res.syncProbe = await probe();
  onStatus?.("compile"); await gb.run(data, frames);      // not recorded: pipelines and bind groups are built here
  await sleep(5000); await once("cold (after 5 s idle)"); await once("run 2"); await once("run 3");
  onStatus?.("burn"); res.burnRuns = await burn(1500); await once("after 1.5 s continuous load"); await once("run 5");
  await sleep(5000); await once("after 5 s idle again");
  res.lost = lost; res.errors = errs.slice(0, 5); res.tune = tune || null;
  return res;
}
