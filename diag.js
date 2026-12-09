// Device diagnostics: what this phone/computer can really do for PureFlash, measured here, without downloading the models.
// Runs only small probes (a few MB at most, the 29 MB ONNX runtime is the only big file and is cached afterwards).
// Every result is saved on the device so the same page can be run again after an OS update and compared.
import { lang } from "./i18n.js";
import { windowSeconds, isIOS } from "./device.js";
const L = (ar, en) => lang() === "en" ? en : ar;

// numbers measured on the development PC (RTX-class GPU, 16 cores, Chrome) with this same page; used only to scale the estimates
const REF = { gemm: 0, stepUs: 0, wasmLayerMs: 0, gpuEngineX: 3.86, wasmEngineX: 0.30 };
Object.assign(REF, JSON.parse(localStorage.getItem("pf.diagref") || "null") || { gemm: 235, stepUs: 47, wasmLayerMs: 390 });

// measured by the owner on an iPhone 13 (A15, 4 GB), iOS 18.6.2 with the experimental WebGPU switch on, 2026-12-09
const PHONE_REF = { gemm: 28, gruGpuMs: 294.3, gruWasmMs: 1028, ortMs: 141, maxBufferMB: 256, estX: 0.23 };
const KEY = "pf.diag", CRASH = "pf.diag.run";
const sizeMB = n => n >= 1 << 30 ? (n / (1 << 30)).toFixed(2) + " GiB" : Math.round(n / (1 << 20)) + " MiB";
const wait = ms => new Promise(r => setTimeout(r, ms));
const GEMM_N = 1024;
const GEMM = `
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
var<workgroup> As: array<f32, 256>;
var<workgroup> Bs: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let row = wg.y * 16u + li.y; let col = wg.x * 16u + li.x; var acc = 0.0;
  for (var t = 0u; t < ${GEMM_N / 16}u; t++) {
    As[li.y * 16u + li.x] = A[row * ${GEMM_N}u + t * 16u + li.x];
    Bs[li.y * 16u + li.x] = B[(t * 16u + li.y) * ${GEMM_N}u + col];
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) { acc += As[li.y * 16u + k] * Bs[k * 16u + li.x]; }
    workgroupBarrier();
  }
  C[row * ${GEMM_N}u + col] = acc;
}`;
// one recurrent step like the GRU layers: 64 rows x 256 inputs x 768 outputs, each step needs the previous one (so steps cannot overlap)
const STEP = `
@group(0) @binding(0) var<storage, read> R: array<f32>;
@group(0) @binding(1) var<storage, read> hin: array<f32>;
@group(0) @binding(2) var<storage, read_write> hout: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let b = g.x / 768u; let j = g.x % 768u; if (b >= 64u) { return; }
  var s = 0.0;
  for (var k = 0u; k < 256u; k++) { s += hin[b * 768u + k] * R[k * 768u + j]; }
  hout[b * 768u + j] = tanh(s * 0.05);
}`;

export async function diagPage({ h, card, dim }) {
  const R = { at: Date.now(), tests: {} }, out = h("div"), status = h("p", { className: "dim" });
  const crashed = sessionStorage.getItem(CRASH);
  if (crashed) { sessionStorage.removeItem(CRASH); localStorage.setItem("pf.diag.crash", JSON.stringify({ at: Date.now(), where: crashed })); }
  const lastCrash = JSON.parse(localStorage.getItem("pf.diag.crash") || "null");
  const row = (k, v, cls) => h("tr", {}, h("td", {}, k), h("td", { dir: "ltr", className: cls || "" }, String(v)));
  const table = (title, rows) => card(h("h2", {}, title), h("table", {}, ...rows.map(r => row(...r))));
  const show = (id, title, rows) => { const old = out.querySelector("#d-" + id), n = table(title, rows); n.id = "d-" + id; old ? old.replaceWith(n) : out.append(n); };
  const save = () => { const all = JSON.parse(localStorage.getItem(KEY) || "[]").filter(x => x.at !== R.at); all.push(R); localStorage.setItem(KEY, JSON.stringify(all.slice(-6))); };
  const mark = s => sessionStorage.setItem(CRASH, s), unmark = () => sessionStorage.removeItem(CRASH);
  let adapter = null;

  // ---------- 1. what the browser reports
  async function info() {
    const ua = navigator.userAgent, ver = (ua.match(/Version\/(\d+(?:\.\d+)*)/) || [])[1] || "", iosUA = (ua.match(/OS (\d+[_.]\d+(?:[_.]\d+)?)/) || [])[1]?.replace(/_/g, ".") || "";
    const est = await navigator.storage?.estimate?.().catch(() => null);
    const i = R.info = {
      ua, safari: ver, iosInUA: iosUA, platform: navigator.platform, touch: navigator.maxTouchPoints, cores: navigator.hardwareConcurrency || 0, deviceMemory: navigator.deviceMemory || null,
      isolated: !!globalThis.crossOriginIsolated, sab: typeof SharedArrayBuffer === "function", simd: typeof WebAssembly === "object",
      webcodecsVideo: typeof VideoEncoder === "function", webcodecsAudio: typeof AudioEncoder === "function", opfs: !!navigator.storage?.getDirectory, battery: typeof navigator.getBattery === "function",
      storage: est ? `${sizeMB(est.usage)} / ${sizeMB(est.quota)}` : "?", screen: `${screen.width}x${screen.height}@${devicePixelRatio}`,
    };
    const rows = [[L("إصدار Safari", "Safari version"), ver || "?"], [L("نظام iOS في الـUA (مجمّد في iOS 26+)", "iOS in UA (frozen on iOS 26+)"), iosUA || "—"], ["platform", i.platform + " · touch " + i.touch],
      [L("أنوية / ذاكرة مُبلَّغ عنها", "cores / reported memory"), `${i.cores} / ${i.deviceMemory ?? L("غير مُعلَن (Safari لا يبلّغ)", "not reported (Safari hides it)")}`],
      [L("معزول الأصل / SharedArrayBuffer (خيوط wasm)", "cross-origin isolated / SharedArrayBuffer (wasm threads)"), `${i.isolated} / ${i.sab}`],
      ["WebCodecs video / audio", `${i.webcodecsVideo} / ${i.webcodecsAudio}`], ["OPFS", i.opfs], [L("تخزين", "storage"), i.storage], [L("واجهة البطارية", "Battery API"), i.battery ? "yes" : L("غير متاحة (لا قياس للبطارية/الحرارة في Safari)", "not available (no battery/thermal readout in Safari)")]];
    try {
      adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
      const ios = isIOS(), vNum = parseFloat(ver) || 0;
      if (!navigator.gpu) rows.push(["WebGPU", L("غير متاح", "not available"), "bad"], ...(ios ? [[L("تفعيل تجريبي", "experimental switch"), L("في iOS 18: الإعدادات ← التطبيقات ← Safari ← متقدّم ← Feature Flags ← WebGPU ثم أعد تشغيل Safari. تجريبي وغير مضمون؛ شغّل هذه الصفحة بعده قبل أي تحديث. تأكد من المسار على جهازك فقد يختلف.", "iOS 18: Settings > Apps > Safari > Advanced > Feature Flags > WebGPU, then restart Safari. Experimental and not guaranteed: run this page afterwards, before any update. The path may differ on your device.")]] : []));
      else if (!adapter) rows.push(["WebGPU", L("لا يوجد محوّل", "no adapter"), "bad"]);
      else {
        const l = adapter.limits, f = [...adapter.features], inf = adapter.info || (await adapter.requestAdapterInfo?.().catch(() => null)) || {};
        R.gpu = { features: f, limits: Object.fromEntries(["maxBufferSize", "maxStorageBufferBindingSize", "maxComputeWorkgroupStorageSize", "maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupSizeX", "maxStorageBuffersPerShaderStage", "maxBindGroups", "maxComputeWorkgroupsPerDimension"].map(k => [k, l[k]])), info: { vendor: inf.vendor, architecture: inf.architecture, device: inf.device, description: inf.description } };
        const need = 2 * 24064 * 768 * 4, ok = (c) => c ? "ok" : "bad";
        rows.push(["WebGPU", L("متاح", "available") + (ios && vNum && vNum < 26 ? L(" (تجريبي: Safari أقدم من 26)", " (experimental: Safari older than 26)") : ""), "ok"], [L("الشريحة (كما يبلّغ المتصفح)", "GPU (as reported)"), `${inf.vendor || "?"} ${inf.architecture || ""} ${inf.description || ""}`.trim()],
          ["shader-f16", f.includes("shader-f16"), f.includes("shader-f16") ? "ok" : ""], [L("ميزات", "features"), f.join(" ")],
          ["maxBufferSize", sizeMB(l.maxBufferSize), ok(l.maxBufferSize >= need)], ["maxStorageBufferBindingSize", `${sizeMB(l.maxStorageBufferBindingSize)} (${L("المحرك يحتاج", "engine needs")} ${sizeMB(need)})`, ok(l.maxStorageBufferBindingSize >= need)],
          ["maxComputeWorkgroupStorageSize", `${l.maxComputeWorkgroupStorageSize} (${L("يحتاج", "needs")} 16384)`, ok(l.maxComputeWorkgroupStorageSize >= 16384)], ["maxComputeInvocationsPerWorkgroup", `${l.maxComputeInvocationsPerWorkgroup} (${L("يحتاج", "needs")} 256)`, ok(l.maxComputeInvocationsPerWorkgroup >= 256)]);
        R.gpu.engineLimitsOk = l.maxStorageBufferBindingSize >= need && l.maxBufferSize >= need && l.maxComputeWorkgroupStorageSize >= 16384 && l.maxComputeInvocationsPerWorkgroup >= 256;
      }
    } catch (e) { rows.push(["WebGPU", String(e.message || e), "bad"]); }
    const ws = windowSeconds({ ios: isIOS(), memoryHint: navigator.deviceMemory, webgpu: !!adapter, gpuBuffer: adapter?.limits.maxStorageBufferBindingSize, mobile: isIOS() || /Android/.test(ua) });
    rows.push([L("نافذة الفصل التلقائية", "automatic separation window"), `${ws} s (${L("ذاكرة الرسوميات للمحرك ≈", "engine graphics memory ≈")} ${ws === 2 ? "0.6" : ws === 3 ? "0.9" : "1.1"} GB)`]);
    show("info", L("١. ما يبلّغ عنه المتصفح", "1. What the browser reports"), rows); save();
  }

  // ---------- 2. raw GPU speed
  async function device(extra) {
    const l = adapter.limits, want = { maxStorageBufferBindingSize: Math.min(l.maxStorageBufferBindingSize, 1 << 30), maxBufferSize: Math.min(l.maxBufferSize, 1 << 30) };
    return adapter.requestDevice({ requiredLimits: want, requiredFeatures: extra && adapter.features.has("shader-f16") ? ["shader-f16"] : [] });
  }
  async function gpuBench() {
    if (!adapter) return show("gpu", L("٢. سرعة كرت الشاشة", "2. GPU speed"), [["WebGPU", L("غير متاح", "not available"), "bad"]]);
    const dev = await device(false); let lost = null; dev.lost.then(i => { lost = i.message || i.reason; });
    const N = GEMM_N, bytes = N * N * 4, U = GPUBufferUsage, mk = (u, n = bytes) => dev.createBuffer({ size: n, usage: u });
    const A = mk(U.STORAGE | U.COPY_DST), B = mk(U.STORAGE | U.COPY_DST), C = mk(U.STORAGE);
    const rnd = new Float32Array(N * N); for (let i = 0; i < rnd.length; i++) rnd[i] = Math.random() - 0.5; dev.queue.writeBuffer(A, 0, rnd); dev.queue.writeBuffer(B, 0, rnd);
    const gp = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: GEMM }), entryPoint: "main" } });
    const gbg = dev.createBindGroup({ layout: gp.getBindGroupLayout(0), entries: [A, B, C].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const runGemm = async n => { const e = dev.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(gp); p.setBindGroup(0, gbg); for (let i = 0; i < n; i++) p.dispatchWorkgroups(N / 16, N / 16); p.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); };
    await runGemm(2); const t0 = performance.now(); await runGemm(10); const gemm = 10 * 2 * N ** 3 / ((performance.now() - t0) / 1000) / 1e9;
    // dependent steps
    const Rb = mk(U.STORAGE | U.COPY_DST, 256 * 768 * 4), H0 = mk(U.STORAGE | U.COPY_DST, 64 * 768 * 4), H1 = mk(U.STORAGE, 64 * 768 * 4);
    dev.queue.writeBuffer(Rb, 0, rnd.subarray(0, 256 * 768)); dev.queue.writeBuffer(H0, 0, rnd.subarray(0, 64 * 768));
    const sp = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: STEP }), entryPoint: "main" } });
    const bg = (a, b) => dev.createBindGroup({ layout: sp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: Rb } }, { binding: 1, resource: { buffer: a } }, { binding: 2, resource: { buffer: b } }] }), g1 = bg(H0, H1), g2 = bg(H1, H0);
    const runSteps = async () => { const e = dev.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(sp); for (let i = 0; i < 376; i++) { p.setBindGroup(0, i % 2 ? g2 : g1); p.dispatchWorkgroups(768); } p.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); };
    await runSteps(); const t1 = performance.now(); for (let i = 0; i < 5; i++) await runSteps(); const layerMs = (performance.now() - t1) / 5, stepUs = layerMs * 1000 / 376;
    [A, B, C, Rb, H0, H1].forEach(b => b.destroy()); dev.destroy();
    R.tests.gpu = { gemmGflops: Math.round(gemm), stepUs: +stepUs.toFixed(1), layerMs: +layerMs.toFixed(1), lost };
    show("gpu", L("٢. سرعة كرت الشاشة (بلا نماذج)", "2. GPU speed (no models)"), [[L("ضرب مصفوفات 1024 (fp32)", "1024 matmul (fp32)"), `${Math.round(gemm)} GFLOPS`], [L("خطوة متسلسلة (شبه GRU)", "dependent step (GRU-like)"), `${stepUs.toFixed(1)} µs`],
      [L("طبقة 376 خطوة", "376-step layer"), `${layerMs.toFixed(1)} ms`], [L("فقدان الجهاز", "device lost"), lost || L("لا", "no"), lost ? "bad" : "ok"]]); save();
  }

  // ---------- 3. onnxruntime-web WebGPU with our first segment (2.3 MB)
  async function ortGpu() {
    const rows = [], base = new URL("models/seg2/", location.href).href;
    try {
      const t0 = performance.now(), { setupOrt } = await import("./ai.js"), ort = await setupOrt(1); rows.push([L("تحميل مكتبة ORT", "load ORT"), `${((performance.now() - t0) / 1000).toFixed(1)} s`]);
      const plan = await (await fetch(base + "plan.json")).json(), seg = plan.segments[0], bytes = new Uint8Array(await (await fetch(base + seg.file)).arrayBuffer());
      const loc = {}; for (const o of seg.out) loc[o] = seg.float[o] && o !== "stems" ? "gpu-buffer" : "cpu";
      ort.env.webgpu.powerPreference = "high-performance";
      const t1 = performance.now(), s = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"], graphOptimizationLevel: "all", preferredOutputLocation: loc }); rows.push([L("إنشاء جلسة WebGPU (الجزء 0)", "create WebGPU session (segment 0)"), `${(performance.now() - t1).toFixed(0)} ms`, "ok"]);
      const T = 376, x = new Float32Array(1025 * T * 2); for (let i = 0; i < x.length; i++) x[i] = (Math.random() - 0.5) * 0.1;
      const feed = () => ({ spec: new ort.Tensor("float32", x, [1, 1, 1025, T, 2]) });
      let r = await s.run(feed()); Object.values(r).forEach(t => t.dispose?.());
      const t2 = performance.now(); r = await s.run(feed()); await 0; const ms = performance.now() - t2; Object.values(r).forEach(t => t.dispose?.());
      const dev = ort.env.webgpu.device;
      rows.push([L("تشغيل الجزء 0 (نافذة 4 ث)", "run segment 0 (4 s window)"), `${ms.toFixed(0)} ms`, "ok"], ["GPUDevice.adapterInfo", dev && "adapterInfo" in dev ? "yes" : L("غير موجود (يحتاج إصلاح ORT)", "missing (needs ORT workaround)"), dev && "adapterInfo" in dev ? "ok" : "bad"],
        [L("حدود الجهاز التي استخدمها ORT", "device limits ORT got"), dev ? `buffer ${sizeMB(dev.limits.maxBufferSize)} · binding ${sizeMB(dev.limits.maxStorageBufferBindingSize)}` : "?"]);
      R.tests.ort = { ok: true, runMs: Math.round(ms), adapterInfo: dev && "adapterInfo" in dev };
    } catch (e) { rows.push([L("فشل", "failed"), String(e.message || e).slice(0, 300), "bad"]); R.tests.ort = { ok: false, error: String(e.message || e).slice(0, 300) }; }
    show("ort", L("٣. ONNX Runtime + WebGPU (أول جزء من المحرك)", "3. ONNX Runtime + WebGPU (first engine segment)"), rows); save();
  }

  // ---------- 4. the same layer on wasm (the fallback path)
  async function wasm() {
    const rows = [];
    try {
      const { setupOrt } = await import("./ai.js"), ort = await setupOrt(); rows.push([L("خيوط wasm", "wasm threads"), ort.env.wasm.numThreads]);
      const s = await ort.InferenceSession.create(new URL("models/diag/gru_op_376.onnx", location.href).href, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      const b = 64, x = new Float32Array(376 * b * 128); for (let i = 0; i < x.length; i++) x[i] = Math.random() - 0.5;
      const feed = () => ({ [s.inputNames[0]]: new ort.Tensor("float32", x, [376, b, 128]) });
      await s.run(feed()); const t0 = performance.now(); await s.run(feed()); const ms = performance.now() - t0;
      R.tests.wasm = { layerMs: Math.round(ms), threads: ort.env.wasm.numThreads };
      rows.push([L("طبقة GRU واحدة (376 خطوة، دفعة 64)", "one GRU layer (376 steps, batch 64)"), `${Math.round(ms)} ms`], [L("نافذة كاملة ≈ ١٦ طبقة", "full window ≈ 16 layers"), `${(16 * ms / 1000).toFixed(1)} s ${L("لكل 4 ثوانٍ أحادية", "per 4 s mono")}`]);
    } catch (e) { rows.push([L("فشل", "failed"), String(e.message || e).slice(0, 300), "bad"]); R.tests.wasm = { ok: false, error: String(e.message || e).slice(0, 300) }; }
    show("wasm", L("٤. مسار WASM (بديل بلا WebGPU)", "4. WASM path (fallback without WebGPU)"), rows); save();
  }

  // ---------- 5. memory ramps (can reload the page on iPhone: the progress is kept and reported afterwards)
  async function memory() {
    const rows = [], ok = [];
    for (const mb of [128, 256, 512, 768, 1024]) {
      mark(`wasm memory ${mb} MB`);
      try { const pages = mb * 16; const m = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: !!globalThis.crossOriginIsolated }); new Uint8Array(m.buffer)[mb * 1048576 - 1] = 1; ok.push(mb); }
      catch { break; }
      await wait(50);
    }
    unmark(); rows.push([L("ذاكرة wasm مشتركة", "shared wasm memory"), ok.length ? `${ok[ok.length - 1]} MB ✓` : "✕", ok.length ? "ok" : "bad"]);
    let gpuOk = 0;
    if (adapter) {
      const dev = await device(false), bufs = [], step = 64, cap = 1280, U = GPUBufferUsage;
      try {
        for (let mb = step; mb <= cap; mb += step) {
          mark(`gpu buffers ${mb} MB`); dev.pushErrorScope("out-of-memory");
          const b = dev.createBuffer({ size: step << 20, usage: U.STORAGE | U.COPY_DST }); bufs.push(b);
          const e = dev.createCommandEncoder(); e.clearBuffer(b); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone();
          const err = await dev.popErrorScope(); if (err) break; gpuOk = mb;
        }
      } catch { /* stops */ }
      bufs.forEach(b => b.destroy()); dev.destroy(); unmark();
      rows.push([L("مخزّنات GPU (بخطوة 64 MB حتى 1.25 GB)", "GPU buffers (64 MB steps up to 1.25 GB)"), `${gpuOk} MB ✓`, gpuOk >= 1216 ? "ok" : "bad"]);
    }
    rows.push([L("المحرك (مقيس على الكمبيوتر)", "engine (measured on the PC)"), L("مخزّنات GPU: 198 MB بعد التحميل، قمة 1124 MB أثناء نافذة 4 ث؛ أكبر مخزن 148 MB؛ + نحو 0.3 GB للجافاسكربت وwasm. إجمالي ≈ 1.5 GB. تنهي iOS عملية الصفحة عند ≈ 2 GB (1.5 GB ناعمة) حسب تقارير", "GPU buffers: 198 MB after load, peak 1124 MB during a 4 s window; largest buffer 148 MB; plus about 0.3 GB JS/wasm. Total ≈ 1.5 GB. iOS ends the page process at about 2 GB (1.5 GB soft) according to reports")]);
    R.tests.memory = { wasmMB: ok[ok.length - 1] || 0, gpuMB: gpuOk }; show("mem", L("٥. حدود الذاكرة", "5. Memory limits"), rows); save();
  }

  // ---------- 6. sustained load (thermal throttling shows as falling throughput)
  async function sustained() {
    if (!adapter) return;
    const dev = await device(false), N = GEMM_N, U = GPUBufferUsage, bytes = N * N * 4, mk = u => dev.createBuffer({ size: bytes, usage: u });
    const A = mk(U.STORAGE | U.COPY_DST), B = mk(U.STORAGE | U.COPY_DST), C = mk(U.STORAGE); const rnd = new Float32Array(N * N).fill(0.01); dev.queue.writeBuffer(A, 0, rnd); dev.queue.writeBuffer(B, 0, rnd);
    const gp = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: GEMM }), entryPoint: "main" } });
    const bgp = dev.createBindGroup({ layout: gp.getBindGroupLayout(0), entries: [A, B, C].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const series = [], T = 45, t0 = performance.now(); let last = t0, done = 0;
    while (performance.now() - t0 < T * 1000) {
      const e = dev.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(gp); p.setBindGroup(0, bgp); for (let i = 0; i < 8; i++) p.dispatchWorkgroups(N / 16, N / 16); p.end(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); done += 8;
      const now = performance.now(); if (now - last >= 5000) { series.push(Math.round(done * 2 * N ** 3 / ((now - last) / 1000) / 1e9)); done = 0; last = now; status.textContent = `${Math.round((now - t0) / 1000)} / ${T} s · ${series.at(-1)} GFLOPS`; }
    }
    [A, B, C].forEach(b => b.destroy()); dev.destroy();
    const drop = series.length > 1 ? Math.round(100 * (1 - series.at(-1) / series[0])) : 0;
    R.tests.sustained = { series, dropPct: drop }; show("hot", L("٦. حمل مستمر 45 ثانية", "6. 45 s sustained load"), [["GFLOPS / 5 s", series.join(" → ")], [L("هبوط الأداء (مؤشر على الحرارة)", "throughput drop (thermal proxy)"), `${drop}%`, drop > 25 ? "bad" : "ok"], [L("بطارية/حرارة", "battery/heat"), L("لا يقيسهما Safari: راقب نسبة البطارية يدويًا قبل/بعد", "Safari cannot read them: note the battery % by hand before/after")]]); save(); status.textContent = "";
  }

  // ---------- 9. kernel tuning for this device
  async function tuneTest() {
    if (!adapter) return;
    const { tune } = await import("./tune.js"), r = await tune({ device: await device(true), onStatus: x => { status.textContent = x; } });
    R.tests.tune = r; status.textContent = "";
    const rows = [...r.gemm.map(g => ["GEMM " + g.id, `${g.ms} ms ${g.diff ? "· diff " + g.diff : ""}`]), ...r.step.map(x => [x.id, x.ms ? `${x.ms} ms · diff ${x.diff}` : (x.note || "—")]),
      ...(r.dispatchUs != null ? [[L("زمن الإرسال الفارغ", "empty dispatch"), `${r.dispatchUs} µs`], [L("خطوات الطبقة: دفعة 64 / 128", "layer steps: batch 64 / 128"), `${r.batchScale?.[64]} / ${r.batchScale?.[128]} ms`]] : []), [L("الطبقة الآن / الأفضل", "layer now / best"), `${r.layerMsNow} / ${r.layerMsBest ?? "—"} ms`, r.layerMsBest && r.layerMsBest < r.layerMsNow * 0.9 ? "ok" : ""], [L("الاختيار", "choice"), JSON.stringify(r.best)]];
    show("tune", L("٩. ضبط النواة لهذا الجهاز (طبقة نافذة 2 ث)", "9. Kernel tuning for this device (one 2 s layer)"), rows); save();
    const box = out.querySelector("#d-tune");
    box.append(h("div", { className: "row" },
      h("button", { className: "primary", disabled: !r.best, onclick: () => { localStorage.setItem("pf.tune", JSON.stringify(r.best)); status.textContent = L("طُبّق: يسري على الإزالة التالية", "Applied: used from the next removal"); } }, L("استخدم الأسرع", "Use the fastest")),
      h("button", { onclick: () => { localStorage.removeItem("pf.tune"); status.textContent = L("أُعيد الافتراضي", "Defaults restored"); } }, L("إعادة الافتراضي", "Restore defaults"))));
  }

  // ---------- 10. the whole engine (downloads about 160 MB once through the site cache; asks first)
  async function fullEngine() {
    if (!adapter) return;
    const ai = await import("./ai.js"), { tuneChoice } = await import("./device.js"), ws = windowSeconds({ ios: isIOS(), memoryHint: navigator.deviceMemory, webgpu: true, gpuBuffer: adapter.limits.maxStorageBufferBindingSize, mobile: isIOS() });
    let live = 0, peak = 0; const sizes = new WeakMap(), cb = GPUDevice.prototype.createBuffer, dd = GPUBuffer.prototype.destroy;
    GPUDevice.prototype.createBuffer = function (d) { const b = cb.call(this, d); sizes.set(b, d.size); live += d.size; if (live > peak) peak = live; return b; };
    GPUBuffer.prototype.destroy = function () { const s = sizes.get(this); if (s) { live -= s; sizes.delete(this); } return dd.call(this); };
    const rows = []; mark("full engine load");
    try {
      const t0 = performance.now(), eng = await ai.load("webgpu", { tune: tuneChoice(), onStatus: s => { status.textContent = String(s); } }), tl = (performance.now() - t0) / 1000;
      mark("full engine run"); const n = 48000 * 10, x = new Float32Array(n); for (let i = 0; i < n; i++) x[i] = 0.2 * Math.sin(i * 0.031) * Math.sin(i * 0.0002) + 0.1 * Math.sin(i * 0.17) + (Math.random() - 0.5) * 0.03;
      await ai.removeMusic(eng, [x.subarray(0, 48000 * 2)], { window: ws * 48000 });       // warm-up
      const t1 = performance.now(); await ai.removeMusic(eng, [x], { window: ws * 48000 }); const tr = (performance.now() - t1) / 1000;
      R.tests.full = { loadS: +tl.toFixed(1), runS: +tr.toFixed(1), rtf: +(10 / tr).toFixed(2), peakMB: Math.round(peak / 1e6), liveMB: Math.round(live / 1e6), window: ws, tune: tuneChoice() };
      rows.push([L("تحميل المحرك", "engine load"), `${tl.toFixed(1)} s`], [L("10 ثوانٍ صوت (أحادي)", "10 s of audio (mono)"), `${tr.toFixed(1)} s → ${(10 / tr).toFixed(2)}× ${L("من زمن الصوت", "real time")}`, 10 / tr >= 0.5 ? "ok" : ""],
        [L("ذروة ذاكرة GPU", "peak GPU memory"), `${Math.round(peak / 1e6)} MB`], [L("نافذة / ضبط", "window / tuning"), `${ws} s / ${JSON.stringify(tuneChoice())}`]);
      unmark();
    } catch (e) { rows.push([L("فشل", "failed"), String(e.message || e).slice(0, 200), "bad"]); R.tests.full = { ok: false, error: String(e.message || e).slice(0, 200) }; unmark(); }
    GPUDevice.prototype.createBuffer = cb; GPUBuffer.prototype.destroy = dd;
    show("full", L("١٠. المحرك الكامل (صوت تجريبي)", "10. Whole engine (test sound)"), rows); save(); status.textContent = "";
  }

  // ---------- 11. where the time goes: every ORT segment, every GRU layer, read-back, STFT/ISTFT, load phases, warnings (one 2 s window, synchronised after each part)
  async function profile() {
    if (!adapter) return;
    const ai = await import("./ai.js"), { tuneChoice } = await import("./device.js"), { stft } = await import("./stft.js");
    const logs = [], keep = { warn: console.warn, error: console.error, log: console.log }, grab = k => (...a) => { const t = a.map(String).join(" "); if (/webgpu|cpu|assigned|fallback|unsupported|not support/i.test(t)) logs.push(k + ": " + t.slice(0, 160)); keep[k].apply(console, a); };
    console.warn = grab("warn"); console.error = grab("error"); console.log = grab("log");
    mark("profile load");
    const gpuProf = []; let mapA = 0, wbN = 0, lostInfo = null; const devErrs = []; const m0 = GPUBuffer.prototype.mapAsync, w0 = GPUQueue.prototype.writeBuffer;
    try {
      const ort0 = await ai.setupOrt(); ort0.env.webgpu.profiling = { mode: "default", ondata: d => gpuProf.push(d) };
      GPUBuffer.prototype.mapAsync = function (...a) { mapA++; return m0.apply(this, a); }; GPUQueue.prototype.writeBuffer = function (...a) { wbN++; return w0.apply(this, a); };
      const tl0 = performance.now(), eng = await ai.load("webgpu", { tune: tuneChoice(), onStatus: s => { status.textContent = String(s); } }), loadS = (performance.now() - tl0) / 1000, gb = eng.session.gb;
      const dev = gb.dev, lim = dev.limits; dev.lost.then(i => { lostInfo = i.reason; }); dev.addEventListener("uncapturederror", e => devErrs.push(String(e.error?.message || e).slice(0, 100)));
      mark("profile run");
      const n = 96000, x = new Float32Array(n); for (let i = 0; i < n; i++) x[i] = 0.2 * Math.sin(i * 0.031) * Math.sin(i * 0.0002) + 0.1 * Math.sin(i * 0.17) + (Math.random() - 0.5) * 0.03;
      const ts = performance.now(), { data, frames } = stft(x), stftMs = performance.now() - ts;
      await gb.run(data, frames);                                   // warm-up (pipelines, bind groups)
      const per = []; gb.sessions.forEach((ss, i) => { const o = ss.run.bind(ss); ss.run = async f => { const a = mapA, b = wbN, c = gpuProf.length; const r = await o(f); await new Promise(z => setTimeout(z, 0)); const ks = gpuProf.slice(c); per[i] = { reads: mapA - a, uploads: wbN - b, kernels: ks.length, gpuMs: +ks.reduce((t, k) => t + (k.endTime - k.startTime) / 1e6, 0).toFixed(1), top: Object.entries(ks.reduce((m, k) => { m[k.kernelType] = (m[k.kernelType] || 0) + (k.endTime - k.startTime) / 1e6; return m; }, {})).sort((x, y) => y[1] - x[1]).slice(0, 4).map(([n, v]) => n + " " + v.toFixed(1)) }; return r; }; });
      const g0 = gpuProf.length; gb.prof = null; gb.sync = true; const t0 = performance.now(); const out = await gb.run(data, frames); const total = performance.now() - t0; gb.sync = false;
      GPUBuffer.prototype.mapAsync = m0; GPUQueue.prototype.writeBuffer = w0; await new Promise(z => setTimeout(z, 400));
      const allK = gpuProf.slice(g0), gpuTot = +allK.reduce((t, k) => t + (k.endTime - k.startTime) / 1e6, 0).toFixed(0), byType = Object.entries(allK.reduce((m, k) => { m[k.kernelType] = (m[k.kernelType] || 0) + (k.endTime - k.startTime) / 1e6; return m; }, {})).sort((x, y) => y[1] - x[1]).slice(0, 8).map(([n, v]) => n +  + v.toFixed(0));
      const { istft } = await import("./stft.js"), ti = performance.now(); istft(out.subarray(0, 1025 * frames * 2), frames, n); const istftMs = performance.now() - ti;
      const p = gb.prof, seg = p.each, gru = p.geach, segs = Object.keys(seg).map(k => +seg[k].toFixed(0)), grus = Object.keys(gru).map(k => +gru[k].toFixed(0));
      const sumSeg = segs.reduce((a, b) => a + b, 0), sumGru = grus.reduce((a, b) => a + b, 0);
      R.tests.profile = { loadS: +loadS.toFixed(1), loadParts: { fetchS: +(gb.loadMs.fetch / 1000).toFixed(1), sessionsMs: gb.loadMs.sessions }, totalMs: Math.round(total), segMs: segs, gruMs: grus, readMs: Math.round(p.read || 0), stftMs: Math.round(stftMs), istftMs: Math.round(istftMs),
        limits: { wgStorage: lim.maxComputeWorkgroupStorageSize, invocations: lim.maxComputeInvocationsPerWorkgroup, buffer: lim.maxBufferSize, binding: lim.maxStorageBufferBindingSize, x: lim.maxComputeWorkgroupSizeX }, adapterInfo: "adapterInfo" in dev, warnings: logs.slice(0, 3), tune: tuneChoice(),
        ort: per.map(q => q && [q.reads, q.uploads, q.kernels, q.gpuMs]), ortGpuTotalMs: gpuTot, ortKernels: allK.length, ortNonZeroKernels: allK.filter(k => k.endTime > k.startTime).length, outRms: Math.sqrt(out.reduce((t, v) => t + v * v, 0) / out.length), outFinite: out.every(Number.isFinite), lost: lostInfo, devErrors: devErrs.slice(0, 3), ortByType: byType };
      const pct = v => `${(100 * v / total).toFixed(0)}%`;
      show("prof", L("١١. أين يذهب الوقت (نافذة 2 ث، مزامنة بعد كل جزء)", "11. Where the time goes (one 2 s window, synchronised after each part)"), [
        [L("المجموع", "total"), `${Math.round(total)} ms`], [L("أجزاء ORT الـ17", "17 ORT parts"), `${sumSeg} ms (${pct(sumSeg)}) · ${segs.join(" ")}`],
        [L("طبقات GRU الـ16 (GEMM + خطوات)", "16 GRU layers (GEMM + steps)"), `${sumGru} ms (${pct(sumGru)}) · ${grus.join(" ")}`],
        [L("قراءة النتيجة من GPU", "read-back from GPU"), `${Math.round(p.read || 0)} ms (${pct(p.read || 0)})`], [L("STFT / ISTFT على المعالج", "STFT / ISTFT on the CPU"), `${Math.round(stftMs)} / ${Math.round(istftMs)} ms`],
        [L("تحميل المحرك", "engine load"), `${loadS.toFixed(1)} s · ${L("تنزيل/قراءة", "fetch")} ${(gb.loadMs.fetch / 1000).toFixed(1)} s · ${L("جلسات ORT", "ORT sessions")} ${gb.loadMs.sessions.join(" ")} ms`],
        [L("حدود جهاز ORT", "ORT device limits"), `workgroup storage ${lim.maxComputeWorkgroupStorageSize} · invocations ${lim.maxComputeInvocationsPerWorkgroup} · buffer ${sizeMB(lim.maxBufferSize)}`],
        [L("أجزاء ORT: وقت نوى GPU الفعلي (مجموع) مقابل زمن الجدار", "ORT parts: real GPU kernel time (sum) vs wall time"), `${gpuTot} ms vs ${sumSeg} ms · ${allK.length} kernels (${allK.filter(k => k.endTime > k.startTime).length} with a non-zero timestamp) · ${byType.join(", ")}`],
        [L("سلامة الإخراج / فقدان الجهاز / أخطاء", "output sane / device lost / errors"), `rms ${Math.sqrt(out.reduce((t, v) => t + v * v, 0) / out.length).toExponential(2)} · finite ${out.every(Number.isFinite)} · lost ${lostInfo} · ${devErrs.join("; ") || "none"}`, lostInfo || devErrs.length ? "bad" : "ok"],
        [L("قراءات GPU→CPU لكل جزء", "GPU→CPU reads per part"), per.map((q, i) => q ? `${i}:${q.reads}` : "").join(" ")],
        [L("تحذيرات ORT (سقوط إلى CPU؟)", "ORT warnings (CPU fallback?)"), logs.length ? logs.slice(0, 6).join(" | ") : L("لا شيء", "none"), logs.length ? "bad" : "ok"]]); unmark();
    } catch (e) { show("prof", L("١١. أين يذهب الوقت", "11. Where the time goes"), [[L("فشل", "failed"), String(e.message || e).slice(0, 200), "bad"]]); unmark(); }
    GPUBuffer.prototype.mapAsync = m0; GPUQueue.prototype.writeBuffer = w0;
    console.warn = keep.warn; console.error = keep.error; console.log = keep.log; save(); status.textContent = "";
  }

  // ---------- 12. measured ceilings of the GPU (arithmetic, workgroup memory, global memory, submit and read-back latency); about 20 s, no download
  async function ceilings() {
    if (!adapter) return;
    mark("ceilings");
    try {
      const { roofline } = await import("./roofline.js"), r = await roofline({ onStatus: s => { status.textContent = String(s); } });
      R.tests.ceilings = r; const f = k => r.fma[k] ? (r.fma[k].rate ?? "?") + " GFLOPS" : "-";
      show("roof", L("١٢. سقوف الأداء المقيسة للـGPU", "12. Measured ceilings of the GPU"), [
        [L("حسابي f32 (خيوط 8k / 32k / 131k)", "arithmetic f32 (8k / 32k / 131k threads)"), `${f("f32 8192")} · ${f("f32 32768")} · ${f("f32 131072")}`],
        [L("حسابي f16", "arithmetic f16"), r.f16 ? `${f("f16 8192")} · ${f("f16 32768")} · ${f("f16 131072")}` : L("غير مدعوم", "not supported")],
        [L("ذاكرة مجموعة العمل", "workgroup memory"), `${r.lds?.rate ?? "?"} GB/s`], [L("الذاكرة العامة (قراءة)", "global memory (read)"), `${r.mem?.rate ?? "?"} GB/s`],
        [L("إرسال + انتظار", "submit + wait"), `${r.latency.submitWaitMs} ms`], [L("إرسال + قراءة GPU→CPU", "submit + read-back"), `${r.latency.readbackMs} ms`, r.latency.readbackMs > 20 ? "bad" : "ok"],
        [L("تحقق أن الحساب نُفّذ (المتوقع 4.0)", "proof the arithmetic ran (expected 4.0)"), `f32 ${r.verify?.f32} · f16 ${r.verify?.f16}`, r.verify?.f32 > 3.99 && r.verify?.f32 < 4.01 ? "ok" : "bad"],
        [L("ميزات GPU (SIMD/مصفوفات؟)", "GPU features (subgroups / matrix?)"), r.features.join(" ")],
        ...(r.errors ? [[L("أخطاء", "errors"), r.errors.join(" | "), "bad"]] : [])]); unmark();
    } catch (e) { show("roof", L("١٢. سقوف الأداء", "12. Ceilings"), [[L("فشل", "failed"), String(e.message || e).slice(0, 200), "bad"]]); unmark(); }
    save(); status.textContent = "";
  }

  // ---------- 13. is the engine right and are the timings real (golden output, end-to-end timing, power state); downloads about 160 MB once, takes a minute or two
  async function validateEngine() {
    if (!adapter) return;
    mark("validate");
    try {
      const { validate } = await import("./validate.js"), { tuneChoice } = await import("./device.js"), t = tuneChoice(), r = await validate({ tune: t, onStatus: s => { status.textContent = String(s); } });
      R.tests.validate = r;
      show("val", L("١٣. التحقق من المحرك (إخراج مرجعي وزمن حقيقي)", "13. Engine validation (reference output, real timing)"), [
        [L("مرجع الكمبيوتر موجود", "PC reference present"), String(r.golden), r.golden ? "ok" : "bad"],
        [L("«انتهى الطابور» مقابل القراءة (نفس العمل)", "queue-finished vs read-back (same work)"), `${r.syncProbe.doneMs} ms vs ${r.syncProbe.readMs} ms`, r.syncProbe.doneMs < r.syncProbe.readMs * 0.6 ? "bad" : "ok"],
        ...r.runs.map(x => [x.label, `${x.ms} ms · relErr ${x.relErr} · rms× ${x.rmsRatio?.join("/")} · nan ${x.nan} · zero ${x.zeroOutput}${x.error ? " · " + x.error : ""}`, x.relErr != null && x.relErr < 5e-3 && !x.nan && !x.zeroOutput ? "ok" : "bad"]),
        [L("فقدان الجهاز / أخطاء", "device lost / errors"), `${r.lost} / ${r.errors.join("; ") || "none"}`, r.lost || r.errors.length ? "bad" : "ok"],
        [L("ضبط النواة", "kernel tuning"), JSON.stringify(r.tune)]]); unmark();
    } catch (e) { show("val", L("١٣. التحقق", "13. Validation"), [[L("فشل", "failed"), String(e.message || e).slice(0, 200), "bad"]]); unmark(); }
    save(); status.textContent = "";
  }

  // ---------- 7. estimate and comparison
  function estimate() {
    const g = R.tests.gpu, w = R.tests.wasm, rows = [];
    if (g) { const f = Math.min(g.gemmGflops / REF.gemm, REF.stepUs / g.stepUs); rows.push([L("المحرك على WebGPU (تقدير)", "WebGPU engine (estimate)"), `${(REF.gpuEngineX * f).toFixed(2)}× ${L("من زمن الصوت", "real time")}`, f >= 0.25 ? "ok" : "bad"]); R.estimate = { gpuX: +(REF.gpuEngineX * f).toFixed(2) }; }
    if (w && w.layerMs) { const x = REF.wasmEngineX * REF.wasmLayerMs / w.layerMs; rows.push([L("مسار WASM (تقدير)", "WASM path (estimate)"), `${x.toFixed(2)}×`]); (R.estimate ||= {}).wasmX = +x.toFixed(2); }
    rows.push([L("مرجع iPhone 13 (A15، iOS 18.6.2 مع WebGPU التجريبي)", "iPhone 13 reference (A15, iOS 18.6.2, experimental WebGPU)"), `GEMM ${PHONE_REF.gemm} · GRU gpu ${PHONE_REF.gruGpuMs} ms · wasm ${PHONE_REF.gruWasmMs} ms · ORT ${PHONE_REF.ortMs} ms · ${PHONE_REF.estX}×`]);
    rows.push([L("ملاحظة", "note"), L("تقدير بقياس نسبي إلى كمبيوتر التطوير؛ ليس ضمانًا. التجربة الفعلية على 20 ثانية من فيلم هي الحكم.", "Relative to the development PC; not a guarantee. A real 20 s clip is the final test.")]);
    show("est", L("٧. تقدير السرعة", "7. Speed estimate"), rows);
    const all = JSON.parse(localStorage.getItem(KEY) || "[]");
    if (all.length > 1) {
      const a = all.at(-2), b = all.at(-1), pick = r => ({ Safari: r.info?.safari, GEMM: r.tests?.gpu?.gemmGflops, "step µs": r.tests?.gpu?.stepUs, "wasm layer ms": r.tests?.wasm?.layerMs, "ORT": r.tests?.ort?.ok, "wasm MB": r.tests?.memory?.wasmMB, "GPU MB": r.tests?.memory?.gpuMB, "drop %": r.tests?.sustained?.dropPct, "est GPU×": r.estimate?.gpuX });
      const pa = pick(a), pb = pick(b); show("cmp", L("٨. مقارنة بالتشغيل السابق", "8. Compared with the previous run"), Object.keys(pb).map(k => [k, `${pa[k] ?? "—"}  →  ${pb[k] ?? "—"}`]));
    }
    save();
  }

  const heavy = new Set(["memory", "sustained", "tuneTest", "fullEngine", "profile", "ceilings", "validateEngine"]);
  const run = (fn, label) => async e => { if (heavy.has(fn.name) && !confirm(L("هذا اختبار ثقيل: قد يبطئ الجهاز أو يعيد تحميل الصفحة. تابع؟", "This is a heavy test: it may slow the device or reload the page. Continue?"))) return; const b = e.target; b.disabled = true; status.textContent = label; try { await fn(); } catch (err) { status.textContent = String(err.message || err); } b.disabled = false; if (fn !== sustained) status.textContent = ""; estimate(); };
  const safe = async () => { await info(); await gpuBench(); await ortGpu(); await wasm(); };
  const copy = () => { navigator.clipboard?.writeText(JSON.stringify(R, null, 1)); status.textContent = L("نُسخ التقرير", "Report copied"); };
  await info();
  return [h("h1", {}, L("تشخيص الجهاز", "Device diagnostics")),
    card(dim(L("يقيس هذا الجهاز فعليًا دون تنزيل النماذج. الاختبارات الآمنة تنزّل نحو 5 ميجابايت فقط (ومكتبة التشغيل 29 ميجابايت مرة واحدة). تُحفَظ النتائج لتقارنها بعد تحديث النظام.", "Measures this device for real without downloading the models. The safe tests fetch about 5 MB (plus the 29 MB runtime once). Results are saved so you can compare after an OS update.")),
      lastCrash ? h("p", { className: "bad" }, L("آخر مرة انتهت الصفحة (انهيار/إعادة تحميل) أثناء: ", "Last time the page died during: ") + lastCrash.where) : null,
      h("div", { className: "row" },
        h("button", { className: "primary", onclick: run(safe, L("جارٍ القياس…", "Measuring…")) }, L("١–٤ اختبارات آمنة", "1–4 safe tests")),
        h("button", { onclick: run(memory, L("اختبار الذاكرة…", "Memory test…")) }, L("٥ حدود الذاكرة (قد تعيد تحميل الصفحة)", "5 memory limits (may reload the page)")),
        h("button", { onclick: run(tuneTest, L("ضبط النواة…", "Tuning…")) }, L("٩ ضبط النواة (نحو دقيقة)", "9 Kernel tuning (about a minute)")),
        h("button", { onclick: run(fullEngine, L("المحرك الكامل…", "Whole engine…")) }, L("١٠ المحرك الكامل (تنزيل نحو 160 MB مرة واحدة)", "10 Whole engine (downloads about 160 MB once)")),
        h("button", { onclick: run(profile, L("تحليل مفصل…", "Profiling…")) }, L("١١ تحليل مفصل لأين يذهب الوقت (تنزيل نحو 160 MB مرة واحدة)", "11 Where the time goes (downloads about 160 MB once)")),
        h("button", { onclick: run(ceilings, L("سقوف الأداء…", "Ceilings…")) }, L("١٢ سقوف الأداء المقيسة (نحو 20 ثانية، بلا تنزيل)", "12 Measured ceilings (about 20 s, no download)")),
        h("button", { onclick: run(validateEngine, L("تحقق المحرك…", "Validating…")) }, L("١٣ التحقق من المحرك (مرجع + زمن حقيقي، نحو دقيقة)", "13 Validate engine (reference + real timing, about a minute)")),
        h("button", { onclick: run(sustained, L("حمل مستمر…", "Sustained load…")) }, L("٦ حمل 45 ثانية", "6 45 s load")),
        h("button", { onclick: copy }, L("نسخ التقرير", "Copy report"))), status),
    out];
}
