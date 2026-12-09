// The spectrogram Bandit v2 expects (Hann 2048, hop 512, reflect padding, window-normalised), and its inverse.
// Layout matches the exported ONNX core: [1, 1, 1025 bins, T frames, (real, imag)].
export const N = 2048, HOP = 512, BINS = N / 2 + 1;
const WIN = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N));
const NORM = Math.sqrt(WIN.reduce((s, w) => s + w * w, 0));
const COS = Float64Array.from({ length: N / 2 }, (_, i) => Math.cos(2 * Math.PI * i / N));
const SIN = Float64Array.from({ length: N / 2 }, (_, i) => Math.sin(2 * Math.PI * i / N));

function fft(re, im, inverse) {
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const step = N / len;
    for (let i = 0; i < N; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const c = COS[k * step], s = inverse ? SIN[k * step] : -SIN[k * step];
        const a = i + k, b = a + len / 2;
        const tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}

export function stft(x) {
  const pad = N / 2, n = x.length, frames = 1 + Math.floor(n / HOP);
  const at = i => i < 0 ? x[-i] : i >= n ? x[2 * n - 2 - i] : x[i];
  const out = new Float32Array(BINS * frames * 2), re = new Float64Array(N), im = new Float64Array(N);
  for (let t = 0; t < frames; t++) {
    for (let i = 0; i < N; i++) { re[i] = at(t * HOP - pad + i) * WIN[i]; im[i] = 0; }
    fft(re, im, false);
    for (let f = 0; f < BINS; f++) {
      const o = (f * frames + t) * 2;
      out[o] = re[f] / NORM; out[o + 1] = im[f] / NORM;
    }
  }
  return { data: out, frames };
}

export function istft(data, frames, length) {
  const pad = N / 2, total = N + HOP * (frames - 1);
  const y = new Float64Array(total), w = new Float64Array(total), re = new Float64Array(N), im = new Float64Array(N);
  for (let t = 0; t < frames; t++) {
    for (let f = 0; f < BINS; f++) {
      const o = (f * frames + t) * 2;
      re[f] = data[o] * NORM; im[f] = data[o + 1] * NORM;
      if (f > 0 && f < N / 2) { re[N - f] = re[f]; im[N - f] = -im[f]; }
    }
    im[0] = 0; im[N / 2] = 0;
    fft(re, im, true);
    for (let i = 0; i < N; i++) { y[t * HOP + i] += re[i] / N * WIN[i]; w[t * HOP + i] += WIN[i] * WIN[i]; }
  }
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) out[i] = y[i + pad] / Math.max(w[i + pad], 1e-11);
  return out;
}

// A fixed test signal, the same formula the PyTorch reference was made with.
export const testSignal = (n = 16384) => Float32Array.from({ length: n }, (_, i) =>
  0.5 * Math.sin(2 * Math.PI * 440 * i / 48000) + 0.3 * Math.sin(2 * Math.PI * 3150 * i / 48000 + 1) + 0.1 * Math.sin(i * i / 5000));
