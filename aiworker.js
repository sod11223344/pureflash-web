// Music removal runs here so the page stays smooth: model loading, STFT, inference and overlap-add never touch the main thread.
import * as ai from "./ai.js";

let engine = null, cancelled = false;
const say = m => postMessage(m);

addEventListener("message", async ({ data }) => {
  if (data.type === "cancel") { cancelled = true; return; }
  if (data.type !== "run") return;
  cancelled = false;
  let stage = "model";
  try {
    if (!engine || engine.ep !== data.ep || (data.threads && engine.threads !== data.threads)) { say({ type: "stage", stage: "model" }); engine = await ai.load(data.ep, { threads: data.threads, tune: data.tune, onBytes: n => say({ type: "bytes", n }) }); }
    if (data.tune && engine.session.gb) Object.assign(engine.session.gb, data.tune);
    stage = "process"; say({ type: "stage", stage });
    const t0 = performance.now();
    const clean = await ai.removeMusic(engine, data.channels, { window: data.window || undefined, hop: data.hop || undefined, shard: data.shard, signal: { get aborted() { return cancelled; } }, onProgress: p => say({ type: "progress", p }) });
    if (data.shard) say({ type: "done", raw: clean, took: (performance.now() - t0) / 1000 }, [...clean.sum, ...clean.weight].map(c => c.buffer));
    else say({ type: "done", prof: { ...engine.session.gb?.prof, ...engine.prof }, channels: clean, took: (performance.now() - t0) / 1000 }, clean.map(c => c.buffer));
  } catch (e) {
    say({ type: "error", stage: e.stage || stage, name: e.name, message: String(e && e.message || e) });
  }
});
