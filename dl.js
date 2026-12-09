// Link import. A browser page can read exactly two kinds of links:
//  1. direct media files whose server allows cross-origin reads (CORS): downloaded here in 8 MB pieces, resumable, never held in RAM;
//  2. oEmbed endpoints of some platforms (title, author, thumbnail only: no media, no duration, no qualities).
// Platform pages (YouTube, TikTok, Instagram, X, Facebook) do not allow reading their video streams from another site; that part needs the
// computer's download engine (see the bridge). Nothing here bypasses access control or DRM.
import * as store from "./store.js";

export const tune = { piece: 8 * 1048576 };
const MAX_RUNNING = 3, KEY = "pf.dl";

export const PLATFORM_OF = [
  ["youtube", /(^|\.)(youtube\.com|youtu\.be|youtube-nocookie\.com)$/i], ["tiktok", /(^|\.)tiktok\.com$/i], ["instagram", /(^|\.)instagram\.com$/i],
  ["x", /(^|\.)(x\.com|twitter\.com)$/i], ["facebook", /(^|\.)(facebook\.com|fb\.watch|fb\.com)$/i]];
export const platform = u => { try { const h = new URL(u).hostname; return (PLATFORM_OF.find(([, re]) => re.test(h)) || [])[0] || null; } catch { return null; } };

// Pull the first link out of shared text ("Look at this https://… !").
export const findUrl = text => { const m = /https?:\/\/[^\s<>"'،]+/i.exec(text || ""); return m ? m[0].replace(/[.,)\]}]+$/, "") : ""; };

const text = x => { const e = document.createElement("textarea"); e.innerHTML = String(x || ""); return e.value.replace(/\s+/g, " ").trim(); };
const OEMBED = {
  youtube: u => "https://www.youtube.com/oembed?format=json&url=" + encodeURIComponent(u),
  tiktok: u => "https://www.tiktok.com/oembed?url=" + encodeURIComponent(u),
  x: u => "https://publish.twitter.com/oembed?omit_script=1&url=" + encodeURIComponent(u),
};
// Instagram and Facebook require an app token for oEmbed and send no CORS headers: no information can be read from a page.

export async function info(url) {
  const p = platform(url);
  if (p) {
    let out = { kind: "platform", platform: p };
    if (OEMBED[p]) try {
      const r = await fetch(OEMBED[p](url), { referrerPolicy: "no-referrer", credentials: "omit" });
      if (r.ok) { const j = await r.json(); Object.assign(out, { title: text(j.title || (j.html || "").replace(/<[^>]+>/g, " ")).slice(0, 140), author: j.author_name, thumb: j.thumbnail_url }); }
    } catch {}
    if (!out.title || !out.thumb) try {                                        // the site's own tiny worker reads the page's public link-preview tags
      const r = await api("/api/info", url);
      if (r.ok) { const j = await r.json(); out.title ||= text(j.title); out.thumb ||= j.thumb; out.description = text(j.description); out.pageStatus = j.status; out.hasVideoTag = j.video; }
    } catch {}
    if (!out.title && !out.thumb) out.limited = true;
    return out;
  }
  return probe(url);
}

// Size, type and range support of a direct file.
export async function probe(url) {
  let r;
  try { r = await fetch(url, { referrerPolicy: "no-referrer", credentials: "omit" }); }       // Content-Length is readable cross-origin; Content-Range is not (unless exposed)
  catch { return viaWorker(url); }                                              // CORS or network: try the site's relay (media files only)
  const type = (r.headers.get("content-type") || "").split(";")[0], total = +r.headers.get("content-length") || 0;
  try { await r.body?.cancel(); } catch {}
  if (!r.ok) return { kind: "http", status: r.status };
  if (!/^(video|audio)\/|octet-stream/.test(type)) return { kind: "notmedia", type };
  let ranges = false;
  try { const q = await fetch(url, { headers: { Range: "bytes=0-0" }, referrerPolicy: "no-referrer", credentials: "omit" }); ranges = q.status === 206; await q.body?.cancel(); } catch {}
  return { kind: "media", type: type === "application/octet-stream" ? guessType(url) : type, total, ranges: ranges && total > 0 };
}
async function viaWorker(url) {
  try {
    const q = await api("/api/media", url, { Range: "bytes=0-0" });
    const type = (q.headers.get("content-type") || "").split(";")[0], cr = /\/(\d+)$/.exec(q.headers.get("content-range") || "");
    try { await q.body?.cancel(); } catch {}
    if (!q.ok || !/^(video|audio)\/|octet-stream/.test(type) || !cr) return { kind: "blocked" };
    return { kind: "media", type: type === "application/octet-stream" ? guessType(url) : type, total: +cr[1], ranges: q.status === 206, via: true };
  } catch { return { kind: "blocked" }; }
}
const guessType = u => /\.(mp3|m4a|aac|wav|flac|ogg|opus)(\?|$)/i.test(u) ? "audio/mp4" : "video/mp4";

// Proof of work for the site's worker: 12 leading zero bits of SHA-256(ts|path|url|nonce). A browser needs ~0.1-0.4 s; a bulk script pays it per request.
async function pow(path, target, bits = 12) {
  const ts = Date.now(), enc = new TextEncoder();
  for (let n = 0; ; n++) {
    const d = new Uint8Array(await crypto.subtle.digest("SHA-256", enc.encode(`${ts}|${path}|${target}|${n}`)));
    let ok = true; for (let i = 0, k = bits; k > 0 && ok; i++, k -= 8) ok = k >= 8 ? d[i] === 0 : (d[i] >> (8 - k)) === 0;
    if (ok) return `${ts}.${n}`;
  }
}
async function api(path, target, headers = {}) {
  let r = await fetch(`${path}?url=${encodeURIComponent(target)}`, { headers: { ...headers, "x-pf-pow": await pow(path, target) } });
  const bits = +r.headers.get("x-pf-bits");
  if (r.status === 403 && bits > 12) r = await fetch(`${path}?url=${encodeURIComponent(target)}`, { headers: { ...headers, "x-pf-pow": await pow(path, target, bits) } });   // the worker is busy: it asked for more work
  return r;
}

// ---------------------------------------------------------------- jobs (state survives a reload: the pieces are on disk)
const jobs = new Map(), listeners = new Set();
const saved = () => { try { return JSON.parse(localStorage.getItem(KEY) || "[]"); } catch { return []; } };
const persist = () => {
  try { localStorage.setItem(KEY, JSON.stringify([...jobs.values()].filter(j => j.state !== "done").map(({ id, url, name, type, total, done, pieces, ranges, via, state }) =>
    ({ id, url, name, type, total, done, pieces, ranges, via, state: state === "running" || state === "queued" ? "paused" : state })))); } catch {}
};
const emit = () => { persist(); listeners.forEach(f => f()); };
export const onChange = f => { listeners.add(f); return () => listeners.delete(f); };
export const list = () => [...jobs.values()];
for (const r of saved()) jobs.set(r.id, { ...r, speed: 0, abort: null });

export function add(url, meta) {
  const id = crypto.randomUUID?.() || String(Date.now()) + Math.random().toString(16).slice(2);
  const name = decodeURIComponent((new URL(url).pathname.split("/").pop() || "media")) || "media";
  jobs.set(id, { id, url, name, type: meta.type, total: meta.total || 0, done: 0, pieces: 0, ranges: !!meta.ranges, via: !!meta.via, state: "queued", speed: 0, abort: null });
  emit(); pump(); return id;
}
export const pause = id => { const j = jobs.get(id); if (j?.abort) j.abort.abort(); else if (j?.state === "queued") { j.state = "paused"; emit(); } };
export const resume = id => { const j = jobs.get(id); if (j && (j.state === "paused" || j.state === "error")) { j.state = "queued"; j.error = ""; emit(); pump(); } };
export async function cancel(id) {
  const j = jobs.get(id); if (!j) return;
  j.cancelled = true; j.abort?.abort(); jobs.delete(id); emit();
  await removePieces(id, j.pieces + 1).catch(() => {});
}

function pump() {
  const running = list().filter(j => j.state === "running").length;
  let free = MAX_RUNNING - running;
  for (const j of list()) if (free > 0 && j.state === "queued") { free--; run(j); }
}

async function dir() { return (await navigator.storage.getDirectory()).getDirectoryHandle("media", { create: true }); }
async function removePieces(id, n) { const d = await dir(); for (let i = 0; i < n; i++) await d.removeEntry(`${id}.${i}`).catch(() => {}); }

async function run(j) {
  j.state = "running"; j.abort = new AbortController(); j.error = ""; emit();
  const d = await dir().catch(() => null);
  if (!d) { j.state = "error"; j.error = "storage"; emit(); return; }          // no OPFS: the page falls back to a plain streamed import
  let last = performance.now(), lastBytes = j.done;
  const tick = n => { const now = performance.now(); if (now - last > 800) { j.speed = (n - lastBytes) / ((now - last) / 1000); last = now; lastBytes = n; emit(); } };
  try {
    if (!j.ranges) { j.done = 0; j.pieces = 0; }                                  // without Range support a stop means starting over
    while (!j.total || j.done < j.total) {
      const from = j.done, to = j.total ? Math.min(j.total, from + tune.piece) - 1 : null;
      let r; try { r = await (j.via ? api("/api/media", j.url, { Range: `bytes=${from}-${to ?? ""}`, }) : fetch(j.url, { signal: j.abort.signal, referrerPolicy: "no-referrer", credentials: "omit", headers: j.ranges ? { Range: `bytes=${from}-${to ?? ""}` } : {} })); } catch (e) { if (e.name === "TypeError" && !j.via && j.done === 0) { j.via = true; continue; } throw e; }   // no CORS from the site itself: go through the Worker (media only)
      if (!r.ok) throw Object.assign(new Error("HTTP " + r.status), { code: "http" });
      if (j.ranges && r.status !== 206) throw Object.assign(new Error("range"), { code: "range" });
      const h = await d.getFileHandle(`${j.id}.${j.pieces}`, { create: true }), w = await h.createWritable();
      let got = 0;
      try {
        const rd = r.body.getReader();
        for (;;) { const { done, value } = await rd.read(); if (done) break; await w.write(value); got += value.byteLength; tick(j.done + got); }
        await w.close();
      } catch (e) { await w.abort().catch(() => {}); throw e; }
      j.done += got; j.pieces++; emit();
      if (!j.ranges || !got) break;                                                // one stream, or an empty answer: finished
    }
    if (j.total && j.done < j.total && j.ranges) throw Object.assign(new Error("short"), { code: "http" });
    await finish(j);
  } catch (e) {
    if (j.cancelled) return;
    if (j.abort?.signal.aborted) j.state = "paused";
    else { j.state = "error"; j.error = e.name === "QuotaExceededError" ? "space" : e.code || "network"; }
    j.speed = 0; j.abort = null; emit(); pump();
  }
}

async function finish(j) {
  const item = { id: j.id, name: j.name, type: j.type, added: Date.now(), cues: [], size: j.done, where: "parts", pieces: j.pieces };
  await store.put(item);
  j.state = "done"; j.speed = 0; j.abort = null; jobs.delete(j.id); listeners.forEach(f => f()); persist(); pump();
  window.dispatchEvent(new CustomEvent("pf-download-done", { detail: item }));
}
