// Matroska / WebM (MKV, WebM, MKA) audio without reading the whole file: the header, track list and seek index (Cues) are
// read once per file, then only the clusters around the asked-for time are read (File.slice, a window at a time).
// Gives the audio track's raw packets with their times; decoding is done by audio.js.
import { StageError } from "./log.js";
import { lang } from "./i18n.js";

const say = (a, e) => (lang() === "ar" ? a : e);
const ID = { EBML: 0x1A45DFA3, Segment: 0x18538067, SeekHead: 0x114D9B74, Seek: 0x4DBB, SeekID: 0x53AB, SeekPos: 0x53AC, Info: 0x1549A966, Scale: 0x2AD7B1, Duration: 0x4489,
  Tracks: 0x1654AE6B, Entry: 0xAE, Number: 0xD7, Type: 0x83, Codec: 0x86, Private: 0x63A2, Default: 0x88, Enabled: 0xB9, Lang: 0x22B59C, Name: 0x536E, DefDur: 0x23E383, Delay: 0x56AA,
  Audio: 0xE1, Rate: 0xB5, OutRate: 0x78B5, Channels: 0x9F, Depth: 0x6264, Encodings: 0x6D80, Encoding: 0x6240, Compression: 0x5034, CompAlgo: 0x4254, CompSettings: 0x4255, Encryption: 0x5035,
  Cues: 0x1C53BB6B, CuePoint: 0xBB, CueTime: 0xB3, CuePos: 0xB7, CueCluster: 0xF1, Cluster: 0x1F43B675, Timecode: 0xE7, SimpleBlock: 0xA3, BlockGroup: 0xA0, Block: 0xA1 };
// elements that end an unknown-size cluster (the next top-level element)
const TOP = new Set([ID.Cluster, ID.Cues, ID.SeekHead, ID.Info, ID.Tracks, 0x1254C367, 0x1043A770, 0x1941A469, ID.Segment, ID.EBML]);

// file reader with one cached window: many small reads near each other cost one slice
class Src {
  constructor(file) { this.file = file; this.at = 0; this.buf = new Uint8Array(0); }
  async get(pos, len, win = 1 << 20) {
    if (pos >= this.at && pos + len <= this.at + this.buf.length) return this.buf.subarray(pos - this.at, pos - this.at + len);
    const end = Math.min(this.file.size, pos + Math.max(len, win));
    try { this.buf = new Uint8Array(await this.file.slice(pos, end).arrayBuffer()); } catch (e) { throw new StageError("read", say("تعذّرت قراءة الملف من التخزين", "The file could not be read"), e); }
    this.at = pos;
    return this.buf.subarray(0, Math.min(len, this.buf.length));
  }
}

// variable-length integers: an element id keeps its marker bits, a size loses them (all ones = unknown size)
function vint(b, p, keep) {
  const first = b[p]; if (first === undefined) return null;
  let len = 1; while (len <= 8 && !(first & (0x80 >> (len - 1)))) len++;
  if (len > 8 || p + len > b.length) return null;
  let v = keep ? first : first & (0xff >> len), ones = (first & (0xff >> len)) === (0xff >> len);
  for (let i = 1; i < len; i++) { v = v * 256 + b[p + i]; if (b[p + i] !== 0xff) ones = false; }
  return { v, len, unknown: !keep && ones };
}
function head(b, p) {
  const id = vint(b, p, true); if (!id) return null;
  const sz = vint(b, p + id.len, false); if (!sz) return null;
  return { id: id.v, size: sz.unknown ? -1 : sz.v, hl: id.len + sz.len };
}
function* kids(b, s, e) {
  let p = s;
  while (p < e) { const h = head(b, p); if (!h || h.size < 0 || p + h.hl + h.size > e) return; yield { id: h.id, s: p + h.hl, e: p + h.hl + h.size }; p += h.hl + h.size; }
}
const uint = (b, x) => { let v = 0; for (let i = x.s; i < x.e; i++) v = v * 256 + b[i]; return v; };
const flt = (b, x) => { const d = new DataView(b.buffer, b.byteOffset + x.s, x.e - x.s); return x.e - x.s === 4 ? d.getFloat32(0) : x.e - x.s === 8 ? d.getFloat64(0) : 0; };
const str = (b, x) => String.fromCharCode(...b.subarray(x.s, x.e)).replace(/\0+$/, "");

function parseTracks(b, s, e) {
  const out = [];
  for (const t of kids(b, s, e)) {
    if (t.id !== ID.Entry) continue;
    const k = { num: 0, type: 0, codec: "", priv: null, def: true, on: true, lang: "eng", name: "", rate: 8000, ch: 1, depth: 0, strip: null, enc: null };
    for (const x of kids(b, t.s, t.e)) {
      if (x.id === ID.Number) k.num = uint(b, x); else if (x.id === ID.Type) k.type = uint(b, x); else if (x.id === ID.Codec) k.codec = str(b, x);
      else if (x.id === ID.Private) k.priv = b.slice(x.s, x.e); else if (x.id === ID.Default) k.def = !!uint(b, x); else if (x.id === ID.Enabled) k.on = !!uint(b, x);
      else if (x.id === ID.Lang) k.lang = str(b, x); else if (x.id === ID.Name) k.name = str(b, x); else if (x.id === ID.DefDur) k.defDur = uint(b, x); else if (x.id === ID.Delay) k.delay = uint(b, x) / 1e9;
      else if (x.id === ID.Audio) for (const a of kids(b, x.s, x.e)) {
        if (a.id === ID.Rate) k.rate = flt(b, a); else if (a.id === ID.OutRate) k.outRate = flt(b, a); else if (a.id === ID.Channels) k.ch = uint(b, a); else if (a.id === ID.Depth) k.depth = uint(b, a);
      }
      else if (x.id === ID.Encodings) for (const en of kids(b, x.s, x.e)) for (const c of kids(b, en.s, en.e)) {
        if (c.id === ID.Encryption) k.enc = "encrypted";
        if (c.id === ID.Compression) { let algo = 0, set = null; for (const z of kids(b, c.s, c.e)) { if (z.id === ID.CompAlgo) algo = uint(b, z); if (z.id === ID.CompSettings) set = b.slice(z.s, z.e); } if (algo === 3) k.strip = set; else k.enc = "compressed/" + algo; }
      }
    }
    out.push(k);
  }
  return out;
}

const CODECS = [[/^A_AAC/, "aac"], [/^A_OPUS$/, "opus"], [/^A_VORBIS$/, "vorbis"], [/^A_FLAC$/, "flac"], [/^A_MPEG\/L3$/, "mp3"], [/^A_AC3/, "ac3"], [/^A_EAC3$/, "eac3"], [/^A_PCM\/(INT\/LIT|FLOAT\/IEEE)$/, "pcm"]];
export const kindOf = codec => (CODECS.find(([re]) => re.test(codec)) || [])[1] || null;

// pick the audio track: the default one among those that can be decoded, else the first that can
export function pickTrack(tracks) {
  const audio = tracks.filter(t => t.type === 2 && t.on), ok = audio.filter(t => kindOf(t.codec) && !t.enc);
  return { track: ok.find(t => t.def) || ok[0] || null, audio };
}

const cache = new Map();   // one index per file (name, size, date): the Studio asks for many pieces of the same film
const keyOf = f => `${f.name}|${f.size}|${f.lastModified}`;

export async function openMkv(file) {
  const key = keyOf(file); if (cache.has(key)) return cache.get(key);
  const p = index(file); cache.set(key, p); if (cache.size > 4) cache.delete(cache.keys().next().value);
  p.catch(() => cache.delete(key));
  return p;
}

async function index(file) {
  const src = new Src(file);
  let b = await src.get(0, 64), h = head(b, 0);
  if (!h || h.id !== ID.EBML) throw new StageError("container", say("ليس ملف MKV/WebM صالحًا", "Not a valid MKV/WebM file"));
  let p = h.hl + h.size; b = await src.get(p, 16); h = head(b, 0);
  if (!h || h.id !== ID.Segment) throw new StageError("container", say("ملف MKV بلا محتوى (Segment)", "MKV file without a Segment"));
  const seg = p + h.hl, segEnd = h.size < 0 ? file.size : Math.min(file.size, seg + h.size);
  const m = { seg, scale: 1e6, duration: 0, tracks: null, cues: null, firstCluster: 0 }, seek = {};
  const readEl = async (pos, id) => {
    const hb = await src.get(pos, 16), hh = head(hb, 0); if (!hh || hh.id !== id || hh.size < 0) return null;
    if (hh.size > 64 * 2 ** 20) throw new StageError("container", say("فهرس ملف MKV أكبر من المسموح", "The MKV index is too large"));
    return { b: (await src.get(pos + hh.hl, hh.size)).slice(), n: hh.size };
  };
  const use = (id, el) => {
    if (!el) return;
    const { b: d, n } = el;
    if (id === ID.Info) for (const x of kids(d, 0, n)) { if (x.id === ID.Scale) m.scale = uint(d, x) || 1e6; if (x.id === ID.Duration) m.duration = flt(d, x); }
    if (id === ID.Tracks) m.tracks = parseTracks(d, 0, n);
    if (id === ID.SeekHead) for (const s of kids(d, 0, n)) if (s.id === ID.Seek) { let sid = 0, sp = -1; for (const x of kids(d, s.s, s.e)) { if (x.id === ID.SeekID) sid = uint(d, x); if (x.id === ID.SeekPos) sp = uint(d, x); } if (sp >= 0 && !seek[sid]) seek[sid] = seg + sp; }
    if (id === ID.Cues) {
      const pts = new Map();
      for (const c of kids(d, 0, n)) if (c.id === ID.CuePoint) {
        let t = -1; const at = [];
        for (const x of kids(d, c.s, c.e)) { if (x.id === ID.CueTime) t = uint(d, x); if (x.id === ID.CuePos) for (const y of kids(d, x.s, x.e)) if (y.id === ID.CueCluster) at.push(seg + uint(d, y)); }
        if (t >= 0) for (const a of at) if (!pts.has(a) || pts.get(a) > t) pts.set(a, t);
      }
      m.cues = [...pts].map(([pos, t]) => ({ pos, t: t * m.scale / 1e9 })).sort((a, c) => a.t - c.t);
    }
  };
  // top level up to the first cluster
  p = seg;
  for (let guard = 0; p < segEnd && guard < 256; guard++) {
    b = await src.get(p, 16); h = head(b, 0); if (!h) break;
    if (h.id === ID.Cluster) { m.firstCluster = p; break; }
    if (h.size < 0) break;
    if (h.id === ID.Info || h.id === ID.Tracks || h.id === ID.SeekHead || h.id === ID.Cues) use(h.id, await readEl(p, h.id));
    p += h.hl + h.size;
  }
  for (const id of [ID.Info, ID.Tracks, ID.Cues]) {
    const done = id === ID.Info ? m.duration : id === ID.Tracks ? m.tracks : m.cues;
    if (!done && seek[id] && seek[id] < file.size) use(id, await readEl(seek[id], id).catch(() => null));
  }
  if (m.duration) m.duration = m.duration * m.scale / 1e9;
  if (!m.tracks) throw new StageError("container", say("ملف MKV بلا قائمة مسارات", "MKV file without a track list"));
  if (!m.firstCluster) throw new StageError("container", say("ملف MKV ناقص (لا توجد بيانات بعد الترويسة)", "The MKV file is incomplete (no data after the header)"));
  // a seek index that does not point at clusters (or none at all): list the clusters by walking their headers
  if (m.cues && m.cues.length) {
    const c = m.cues[Math.floor(m.cues.length / 2)], hb = await src.get(c.pos, 16, 4096), hh = head(hb, 0);
    if (!hh || hh.id !== ID.Cluster) m.cues = null;
  } else m.cues = null;
  if (!m.cues) m.cues = await walk(file, m.firstCluster, segEnd, m.scale);
  m.segEnd = segEnd;
  return m;
}

// cluster positions and times from their headers (files with no Cues: phone and browser recordings, some downloads)
async function walk(file, p, end, scale) {
  const src = new Src(file), out = [];
  while (p < end) {
    const b = await src.get(p, 32, 1 << 16), h = head(b, 0);
    if (!h) break;
    if (h.id !== ID.Cluster) { if (h.size < 0) break; p += h.hl + h.size; continue; }
    const t = await clusterTime(src, p + h.hl);
    if (t != null) out.push({ pos: p, t: t * scale / 1e9 });
    if (h.size >= 0) { p += h.hl + h.size; continue; }
    p = await skipUnknown(src, p + h.hl, end);   // live recordings: the cluster's size is not written, walk its children
  }
  if (!out.length) throw new StageError("container", say("لم أجد بيانات صوت في ملف MKV", "No media data found in the MKV file"));
  return out;
}
async function clusterTime(src, p) {
  const b = await src.get(p, 24, 1 << 16);
  for (const x of kids(b, 0, b.length)) if (x.id === ID.Timecode) return uint(b, x);
  const h = head(b, 0); if (h && h.id === ID.Timecode) return uint(b.subarray(h.hl), { s: 0, e: h.size });
  return null;
}
async function skipUnknown(src, p, end) {
  while (p < end) { const b = await src.get(p, 16), h = head(b, 0); if (!h || TOP.has(h.id) || h.size < 0) return p; p += h.hl + h.size; }
  return end;
}

// frames of one block (lacing: none, Xiph, fixed or EBML); header-stripped tracks get their stripped bytes back
export function frames(b, strip) {
  const tn = vint(b, 0, false), e = b.length, out = [];
  let p = tn.len + 3;
  const lacing = (b[tn.len + 2] >> 1) & 3, sizes = [];
  if (!lacing) sizes.push(e - p);
  else {
    const n = b[p++] + 1;
    if (lacing === 1) for (let i = 0; i < n - 1; i++) { let v = 0, c; do { c = b[p++]; v += c; } while (c === 255); sizes.push(v); }
    else if (lacing === 3) {
      let x = vint(b, p, false); sizes.push(x.v); p += x.len;
      for (let i = 1; i < n - 1; i++) { x = vint(b, p, false); p += x.len; sizes.push(sizes[i - 1] + x.v - (2 ** (7 * x.len - 1) - 1)); }
    }
    else { const each = (e - p) / n; for (let i = 0; i < n - 1; i++) sizes.push(each); }
    sizes.push(e - p - sizes.reduce((a, c) => a + c, 0));
  }
  for (const sz of sizes) {
    if (sz < 0 || p + sz > e) break;
    const f = b.subarray(p, p + sz); p += sz;
    if (!strip) { out.push(f.slice()); continue; }
    const g = new Uint8Array(strip.length + sz); g.set(strip); g.set(f, strip.length); out.push(g);
  }
  return out;
}

// the track's packets from time t0 to t1 (seconds): [{ ts, data }], ts set on the first frame of each block
export async function packets(file, m, track, t0, t1) {
  const src = new Src(file), cues = m.cues, out = [];
  let lo = 0, hi = cues.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (cues[mid].t <= t0) lo = mid; else hi = mid - 1; }
  let p = cues[lo].pos;
  const block = async (bs, be, ctime) => {   // -> true once past t1
    const hb = await src.get(bs, 12), tn = vint(hb, 0, false);
    if (!tn || tn.v !== track.num) return false;
    const rel = (hb[tn.len] << 8 | hb[tn.len + 1]) << 16 >> 16, ts = (ctime + rel) * m.scale / 1e9 - (track.delay || 0);   // CodecDelay: the encoder's start padding
    if (ts >= t1) return true;
    if (ts >= t0) frames(await src.get(bs, be - bs), track.strip).forEach((data, i) => out.push({ ts: i ? NaN : ts, data }));
    return false;
  };
  while (p < m.segEnd) {
    let b = await src.get(p, 16), h = head(b, 0);
    if (!h) break;
    if (h.id !== ID.Cluster) { if (h.size < 0) break; p += h.hl + h.size; continue; }   // Cues, Tags, Void ... between clusters
    const cs = p + h.hl, ce = h.size < 0 ? m.segEnd : Math.min(m.segEnd, cs + h.size);
    let ctime = 0, q = cs, past = false;
    while (q < ce && !past) {
      b = await src.get(q, 16); const k = head(b, 0);
      if (!k || k.size < 0 || (h.size < 0 && TOP.has(k.id))) break;
      const ds = q + k.hl, de = ds + k.size;
      if (k.id === ID.Timecode) { ctime = uint(await src.get(ds, k.size), { s: 0, e: k.size }); past = ctime * m.scale / 1e9 > t1 + 1; }
      else if (k.id === ID.SimpleBlock) past = await block(ds, de, ctime);
      else if (k.id === ID.BlockGroup) for (let g = ds; g < de;) {
        const gh = head(await src.get(g, 16), 0); if (!gh || gh.size < 0) break;
        if (gh.id === ID.Block) { past = await block(g + gh.hl, g + gh.hl + gh.size, ctime); break; }
        g += gh.hl + gh.size;
      }
      q = de;
    }
    if (past) break;
    p = h.size < 0 ? q : cs + h.size;
  }
  return out;
}
