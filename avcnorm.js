// Safety net for H.264 encoder output. MP4 needs length-prefixed NAL units plus an avcC record. A browser that returns Annex B (start codes, no description)
// would give a file that no player opens (iPhone: Error 4). This turns such chunks into the MP4 form, and reports what the encoder really produced.
// A length-prefixed (AVC) sample is a chain of 4-byte lengths that ends exactly at the end of the data. Only data that is NOT such a chain and starts with a start code is Annex B.
// (Checking the first bytes alone is wrong: an AVC NAL of 256-511 bytes begins 00 00 01 xx, which looks like a start code.)
const isAvcChain = d => { let p = 0; while (p + 4 <= d.length) { const l = (d[p] << 24 | d[p + 1] << 16 | d[p + 2] << 8 | d[p + 3]) >>> 0; if (l < 1 || p + 4 + l > d.length) return false; p += 4 + l; } return p === d.length; };
const isStart = d => !isAvcChain(d) && ((d.length > 3 && d[0] === 0 && d[1] === 0 && d[2] === 1) || (d.length > 4 && d[0] === 0 && d[1] === 0 && d[2] === 0 && d[3] === 1));
function nals(d) {
  const out = []; let i = 0, s = -1;
  while (i + 2 < d.length) {
    if (d[i] === 0 && d[i + 1] === 0 && d[i + 2] === 1) { if (s >= 0) { let e = i; while (e > s && d[e - 1] === 0) e--; out.push(d.subarray(s, e)); } s = i + 3; i += 3; } else i++;
  }
  if (s >= 0) out.push(d.subarray(s));
  return out;
}
function avcC(sps, pps) {
  const n = 7 + 2 + sps.length + 1 + 2 + pps.length, o = new Uint8Array(n); let p = 0;
  o.set([1, sps[1], sps[2], sps[3], 0xff, 0xe1], p); p += 6; o[p++] = sps.length >> 8; o[p++] = sps.length & 255; o.set(sps, p); p += sps.length;
  o[p++] = 1; o[p++] = pps.length >> 8; o[p++] = pps.length & 255; o.set(pps, p); return o;
}
export const info = { format: null, first: "", desc: "" };
const hex = (a, n) => [...a.subarray(0, n)].map(x => x.toString(16).padStart(2, "0")).join("");

// returns an output(chunk, meta) function for VideoEncoder that feeds muxer.addVideoChunk with MP4-form data
export function mp4Output(muxer) {
  let sps = null, pps = null, sent = false;
  return (chunk, meta) => {
    const d = new Uint8Array(chunk.byteLength); chunk.copyTo(d);
    if (!info.format) { info.format = isStart(d) ? "annexb" : "avc"; info.first = hex(d, 24); info.desc = meta?.decoderConfig?.description ? hex(new Uint8Array(meta.decoderConfig.description.buffer || meta.decoderConfig.description), 40) : "none"; }
    if (!isStart(d)) { muxer.addVideoChunk(chunk, meta); return; }
    const parts = nals(d), keep = [];
    for (const n of parts) { const t = n[0] & 31; if (t === 7) sps = n.slice(); else if (t === 8) pps = n.slice(); else if (t !== 9) keep.push(n); }
    let size = 0; for (const n of keep) size += 4 + n.length;
    const body = new Uint8Array(size); let p = 0; for (const n of keep) { body[p++] = n.length >>> 24; body[p++] = n.length >>> 16 & 255; body[p++] = n.length >>> 8 & 255; body[p++] = n.length & 255; body.set(n, p); p += n.length; }
    const c = new EncodedVideoChunk({ type: chunk.type, timestamp: chunk.timestamp, duration: chunk.duration ?? undefined, data: body });
    let m = meta;
    if (!sent && sps && pps) { m = { ...(meta || {}), decoderConfig: { ...(meta?.decoderConfig || {}), codec: `avc1.${hex(sps.subarray(1), 3)}`, description: avcC(sps, pps) } }; sent = true; }
    muxer.addVideoChunk(c, m);
  };
}
