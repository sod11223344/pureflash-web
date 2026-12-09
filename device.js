// What this browser can really do, measured here rather than guessed from its name.
import { stft, istft, testSignal, BINS } from "./stft.js";

// smallest module using a SIMD instruction
const SIMD = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);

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
  // the engine a local model would use here
  r.engine = r.threads && r.simd && r.cores >= 6 ? "wasm-simd-threads" : r.webgpu ? "webgpu" : r.simd && r.threads ? "wasm-simd-threads" : r.simd ? "wasm-simd" : "none";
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
