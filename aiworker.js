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
    if (!engine || engine.ep !== data.ep || (data.threads && engine.threads !== data.threads)) { say({ type: "stage", stage: "model" }); engine = await ai.load(data.ep, { threads: data.threads, onBytes: n => say({ type: "bytes", n }) }); }
    stage = "process"; say({ type: "stage", stage });
    const t0 = performance.now();
    const clean = await ai.removeMusic(engine, data.channels, { hop: data.hop || undefined, signal: { get aborted() { return cancelled; } }, onProgress: p => say({ type: "progress", p }) });
    say({ type: "done", channels: clean, took: (performance.now() - t0) / 1000 }, clean.map(c => c.buffer));
  } catch (e) {
    say({ type: "error", stage: e.stage || stage, name: e.name, message: String(e && e.message || e) });
  }
});
