// Diagnostic log kept on the device (also across a crashed tab) so it can be copied and sent. No file contents, only technical facts.
const KEY = "pf.log", MAX = 400;
let lines = [];
try { lines = JSON.parse(localStorage.getItem(KEY) || "[]"); } catch {}
const t0 = Date.now();

export const STAGES = ["read", "container", "decode", "model", "session", "process"];

export class StageError extends Error {
  constructor(stage, message, cause) { super(message); this.stage = stage; this.cause = cause; }
}

function save() { try { localStorage.setItem(KEY, JSON.stringify(lines.slice(-MAX))); } catch {} }

const IN_WORKER = typeof window === "undefined";      // a worker has no localStorage: its lines go to the page, which keeps the log

export function log(stage, message, data) {
  if (IN_WORKER) { try { postMessage({ type: "log", stage, message, data }); } catch {} return; }
  let extra = "";
  if (data !== undefined) { try { extra = " " + (typeof data === "string" ? data : JSON.stringify(data)); } catch { extra = " [data]"; } }
  lines.push(`${new Date().toISOString().slice(11, 23)} [${stage}] ${message}${extra}`.slice(0, 600));
  if (lines.length > MAX) lines = lines.slice(-MAX);
  save();
}

export function logError(stage, e) {
  log(stage, `ERROR ${e && e.name || "Error"}: ${e && e.message || e}`, e && e.stack ? e.stack.split("\n").slice(0, 3).join(" | ") : undefined);
}

export function header(extra = {}) {
  return [`PureFlash Web ${self.PF_VERSION || "?"}`, navigator.userAgent, `screen ${screen.width}x${screen.height} dpr ${devicePixelRatio}`,
    `secure ${isSecureContext} isolated ${self.crossOriginIsolated} cores ${navigator.hardwareConcurrency || "?"} mem ${navigator.deviceMemory || "?"}`,
    caps(),
    Object.entries(extra).map(([k, v]) => `${k} ${v}`).join(" ")].filter(Boolean).join("\n");
}

// What this browser can do, in one line: the first thing to read when something fails on a phone.
function caps() {
  const ok = f => { try { return !!f(); } catch { return false; } }, v = document.createElement("video");
  const simd = ok(() => WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])));
  const flags = { webgpu: "gpu" in navigator, sab: typeof SharedArrayBuffer !== "undefined", simd, wasmThreads: ok(() => new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true })),
    audioCtx: !!(self.AudioContext || self.webkitAudioContext), offscreen: typeof OffscreenCanvas !== "undefined", webcodecs: "VideoDecoder" in self, mse: !!(self.MediaSource || self.ManagedMediaSource),
    mp4: v.canPlayType('video/mp4; codecs="avc1.42E01E, mp4a.40.2"') || "no", webm: v.canPlayType('video/webm; codecs="vp9, opus"') || "no", hevc: v.canPlayType('video/mp4; codecs="hvc1"') || "no",
    standalone: !!(navigator.standalone || matchMedia("(display-mode: standalone)").matches), sw: "serviceWorker" in navigator, opfs: !!(navigator.storage && navigator.storage.getDirectory), idb: "indexedDB" in self };
  return "caps " + Object.entries(flags).map(([k, x]) => `${k}=${x === true ? 1 : x === false ? 0 : x}`).join(" ");
}
async function probe() {
  const out = [];
  try { const a = await navigator.gpu.requestAdapter(); out.push(a ? `gpu ${a.info && (a.info.vendor + "/" + a.info.architecture) || "?"} f16=${a.features.has("shader-f16")} maxBuf=${Math.round(a.limits.maxStorageBufferBindingSize / 1048576)}MB` : "gpu none"); } catch (e) { out.push("gpu error " + (e && e.message)); }
  try { const s = await navigator.storage.estimate(); out.push(`storage ${Math.round(s.usage / 1048576)}/${Math.round(s.quota / 1048576)}MB`); } catch {}
  log("page", out.join(" | "));
}
export const dump = extra => header(extra) + "\n---\n" + lines.join("\n");
export function clear() { lines = []; save(); }

addEventListener("error", e => log("page", `error ${e.message} @${(e.filename || "").split("/").pop()}:${e.lineno}`));
addEventListener("unhandledrejection", e => log("page", `unhandled ${e.reason && e.reason.message || e.reason}`));
if (!IN_WORKER) probe();
log("page", `start ${self.PF_VERSION || "?"} +${Date.now() - t0}ms`);
