// What this browser can really do, measured here rather than guessed from its name.
import { stft, istft, testSignal, BINS } from "./stft.js";

// smallest module using a SIMD instruction
const SIMD = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);

// Seconds of audio per separation window. Measured on 12 cinematic scenes with the real engine (GPU buffers peak / SI-SDR vs speech+effects):
// 4 s 1124 MB / 9.7 dB, 3 s 906 MB / 16.0 dB, 2 s 601 MB / 11.0 dB. Phones and low-memory devices use 2 s (iOS ends a page near 1.5-2 GB), everything else keeps 4 s.
// A person can force 2, 3 or 4 in Settings.
// kernel choice measured on this device by the tuning test (tune.js); null = defaults
export const tuneChoice = () => { try { return JSON.parse(localStorage.getItem("pf.tune") || "null"); } catch { return null; } };
export const isIOS = () => /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
export function windowSeconds(r) {
  const forced = +localStorage.getItem("pf.win");
  if (forced === 2 || forced === 3 || forced === 4) return forced;
  const small = r.ios || (r.memoryHint && r.memoryHint <= 4) || (r.webgpu && r.gpuBuffer && r.gpuBuffer < 1 << 29 && r.mobile);
  return small ? 2 : 4;
}

// Engine tier from this device's own measurement (seconds of work per 4 s of one audio channel, stored after every run as pf.speed[engine]).
// real-time factor = audio seconds / work seconds for stereo. Tier 1 (>= 1.5): whole files on the device. Tier 2 (0.3 to 1.5): long files take longer than the film;
// run them in the background or on the computer. Tier 3 (< 0.3): short clips only, long files go to the computer. null = not measured yet.
export function engineTier(ep) {
  let sp = {}; try { sp = JSON.parse(localStorage.getItem("pf.speed") || "{}"); } catch {}
  const per = sp[ep]; if (!per) return null;
  const rtf = 4 / (2 * per);
  return { rtf: +rtf.toFixed(2), tier: rtf >= 1.5 ? 1 : rtf >= 0.3 ? 2 : 3 };
}

export async function probe() {
  const r = {
    secure: isSecureContext,
    wasm: typeof WebAssembly === "object",
    simd: typeof WebAssembly === "object" && WebAssembly.validate(SIMD),
    threads: typeof SharedArrayBuffer === "function" && globalThis.crossOriginIsolated === true,
    cores: navigator.hardwareConcurrency || 0,
    memoryHint: navigator.deviceMemory || null,
    webgpu: false, gpuBuffer: 0, gpuF16: false,
    webcodecs: typeof VideoEncoder === "function" && typeof AudioDecoder === "function",
    opfs: !!navigator.storage?.getDirectory && !!globalThis.FileSystemFileHandle?.prototype.createWritable,
    recorder: typeof MediaRecorder === "function" && !!(HTMLMediaElement.prototype.captureStream || HTMLMediaElement.prototype.mozCaptureStream),
    serviceWorker: "serviceWorker" in navigator && isSecureContext,
  };
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (adapter) {
      r.webgpu = true;
      r.gpuBuffer = adapter.limits.maxStorageBufferBindingSize;
      r.gpuF16 = adapter.features.has("shader-f16");
    }
  } catch { /* stays false */ }
  r.ios = isIOS();
  r.mobile = r.ios || /Android/.test(navigator.userAgent);
  r.winSec = windowSeconds(r);
  // the engine a local model would use here (phones: WebGPU first, the wasm GRU path is about 0.3x real time even on a 16-core PC)
  r.engine = r.mobile && r.webgpu ? "webgpu" : r.threads && r.simd && r.cores >= 6 ? "wasm-simd-threads" : r.webgpu ? "webgpu" : r.simd && r.threads ? "wasm-simd-threads" : r.simd ? "wasm-simd" : "none";
  return r;
}

// Parity of our spectrogram with PyTorch (reference file made by tools/stft_reference.py).
export async function checkSTFT() {
  const ref = await (await fetch("stft_reference.json")).json();
  const x = testSignal(ref.length);
  const t0 = performance.now();
  const { data, frames } = stft(x);
  const back = istft(data, frames, x.length);
  const ms = performance.now() - t0;
  let worst = 0;
  for (const [f, t, re, im] of ref.points) {
    const o = (f * frames + t) * 2;
    worst = Math.max(worst, Math.abs(data[o] - re), Math.abs(data[o + 1] - im));
  }
  let sig = 0, err = 0;
  for (let i = 0; i < x.length; i++) { sig += x[i] ** 2; err += (x[i] - back[i]) ** 2; }
  return { frames, bins: BINS, worst, roundTripDb: 10 * Math.log10(sig / (err + 1e-30)), ms };
}
