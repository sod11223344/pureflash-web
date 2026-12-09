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
    Object.entries(extra).map(([k, v]) => `${k} ${v}`).join(" ")].filter(Boolean).join("\n");
}

export const dump = extra => header(extra) + "\n---\n" + lines.join("\n");
export function clear() { lines = []; save(); }

addEventListener("error", e => log("page", `error ${e.message} @${(e.filename || "").split("/").pop()}:${e.lineno}`));
addEventListener("unhandledrejection", e => log("page", `unhandled ${e.reason && e.reason.message || e.reason}`));
log("page", `start ${self.PF_VERSION || "?"} +${Date.now() - t0}ms`);
