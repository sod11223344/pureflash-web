// The library stays on this device. Big files go to OPFS when the browser can write it in pieces,
// otherwise into IndexedDB (works everywhere, including plain-http pages on a home network).
const DB = "pureflash", VERSION = 1;

const open = () => new Promise((ok, bad) => {
  const r = indexedDB.open(DB, VERSION);
  r.onupgradeneeded = () => { r.result.createObjectStore("items", { keyPath: "id" }); r.result.createObjectStore("blobs"); };
  r.onsuccess = () => ok(r.result);
  r.onerror = () => bad(r.error);
});

async function tx(store, mode, work) {
  const db = await open();
  return new Promise((ok, bad) => {
    const t = db.transaction(store, mode);
    const request = work(t.objectStore(store));
    t.oncomplete = () => { db.close(); ok(request && request.result); };
    t.onerror = t.onabort = () => { db.close(); bad(t.error); };
  });
}

async function opfsDir() {
  if (!navigator.storage?.getDirectory) return null;
  try { return await (await navigator.storage.getDirectory()).getDirectoryHandle("media", { create: true }); }
  catch { return null; }
}

// How can a big file be written to disk here? "main" = FileSystemWritableFileStream; "worker" = synchronous access handle in a worker (Safari); null = not at all (IndexedDB / memory).
let modeP = null;
export function streamMode() {
  return modeP || (modeP = (async () => {
    if (!navigator.storage?.getDirectory) return null;
    if (globalThis.FileSystemFileHandle?.prototype.createWritable) return "main";
    if (typeof Worker === "undefined") return null;
    return await new Promise(ok => {
      let w; const end = v => { try { w?.terminate(); } catch {} ok(v); };
      try { w = new Worker("opfswriter.js"); } catch { return ok(null); }
      const t = setTimeout(() => end(null), 5000);
      w.onmessage = ({ data: m }) => { clearTimeout(t); end(m.t === "ok" && m.v ? "worker" : null); }; w.onerror = () => { clearTimeout(t); end(null); };
      w.postMessage({ t: "probe", id: 0 });
    });
  })());
}
// A writer with the same write({type,data,position}) / close / abort surface as FileSystemWritableFileStream, whichever way the browser allows.
export async function openWritable(id) {
  const mode = await streamMode(); if (!mode) return null;
  if (mode === "main") return await (await (await opfsDir()).getFileHandle(id, { create: true })).createWritable();
  const w = new Worker("opfswriter.js"); let seq = 0, err = null; const waits = new Map();
  w.onmessage = ({ data: m }) => { const r = waits.get(m.id); waits.delete(m.id); if (m.t === "err") { err = new Error(m.e); r?.[1](err); } else r?.[0](m); };
  w.onerror = e => { err = new Error(e.message || "writer worker"); for (const r of waits.values()) r[1](err); };
  const call = (msg, tr) => new Promise((ok, no) => { const i = ++seq; waits.set(i, [ok, no]); w.postMessage({ ...msg, id: i }, tr || []); });
  await call({ t: "open", name: id });
  return {
    write(c) { if (err) return Promise.reject(err); const d = c.data instanceof Uint8Array ? c.data.slice() : new Uint8Array(c.data.buffer ? c.data.buffer.slice(c.data.byteOffset, c.data.byteOffset + c.data.byteLength) : c.data); w.postMessage({ t: "write", pos: c.position, data: d }, [d.buffer]); return Promise.resolve(); },
    async close() { try { await call({ t: "close" }); if (err) throw err; } finally { w.terminate(); } },
    async abort() { try { await call({ t: "abort" }); } catch {} w.terminate(); },
  };
}

export const list = async () => (await tx("items", "readonly", s => s.getAll())).sort((a, b) => b.added - a.added);
export const get = id => tx("items", "readonly", s => s.get(id));
export const put = item => tx("items", "readwrite", s => s.put(item));

export async function room() {
  const e = await navigator.storage?.estimate?.();
  return e ? { used: e.usage || 0, quota: e.quota || 0 } : null;
}

// Copy a stream (a picked file or a download) into local storage, reporting bytes written.
export async function save(item, stream, onBytes, signal) {
  const mode = await streamMode(), dir = mode ? await opfsDir() : null;
  let done = 0;
  const count = new TransformStream({ transform(chunk, out) { done += chunk.byteLength; onBytes?.(done); out.enqueue(chunk); } });
  if (dir) {
    let sink = null;
    try {
      sink = await openWritable(item.id); const rd = stream.pipeThrough(count, { signal }).getReader(); let pos = 0;
      for (;;) { const { value, done: fin } = await rd.read(); if (fin) break; await sink.write({ type: "write", data: value, position: pos }); pos += value.byteLength; }
      await sink.close();
    } catch (e) { await sink?.abort?.().catch(() => {}); await dir.removeEntry(item.id).catch(() => {}); throw e; }
    item.where = "opfs";
  } else {
    const blob = await new Response(stream.pipeThrough(count, { signal })).blob();
    await tx("blobs", "readwrite", s => s.put(blob, item.id));
    item.where = "idb";
  }
  item.size = done;
  await put(item);
  return item;
}

export async function file(item) {
  let blob;
  if (item.where === "parts") {                                 // a resumable download: pieces on disk, joined lazily (no copy, no RAM)
    const d = await opfsDir(), parts = [];
    for (let i = 0; i < item.pieces; i++) parts.push(await (await d.getFileHandle(`${item.id}.${i}`)).getFile());
    return new File(parts, item.name, { type: item.type });
  }
  if (item.where === "opfs") blob = await (await (await opfsDir()).getFileHandle(item.id)).getFile();
  else blob = await tx("blobs", "readonly", s => s.get(item.id));
  return new File([blob], item.name, { type: item.type });
}

export async function remove(item) {
  if (item.where === "parts") { const d = await opfsDir(); for (let i = 0; i < item.pieces; i++) await d?.removeEntry(`${item.id}.${i}`).catch(() => {}); }
  else if (item.where === "opfs") await (await opfsDir())?.removeEntry(item.id).catch(() => {});
  else await tx("blobs", "readwrite", s => s.delete(item.id));
  await tx("items", "readwrite", s => s.delete(item.id));
}

// Leftovers in the media folder: files of failed or cancelled imports/exports that no library item (and no unfinished download) points to.
export async function orphans() {
  const d = await opfsDir(); if (!d) return { files: [], bytes: 0 };
  const items = await list(), keep = new Set();
  for (const i of items) { keep.add(i.id); if (i.where === "parts") for (let k = 0; k < i.pieces; k++) keep.add(`${i.id}.${k}`); }
  let jobs = []; try { jobs = Object.values(JSON.parse(localStorage.getItem("pf.dl") || "{}")); if (Array.isArray(JSON.parse(localStorage.getItem("pf.dl") || "[]"))) jobs = JSON.parse(localStorage.getItem("pf.dl") || "[]"); } catch {}
  const live = new Set(jobs.map(j => j && j.id).filter(Boolean)), files = []; let bytes = 0;
  for await (const [name, h] of d.entries()) {
    if (keep.has(name) || live.has(name.split(".")[0])) continue;
    const f = await h.getFile().catch(() => null); files.push(name); bytes += f ? f.size : 0;
  }
  return { files, bytes };
}
export async function purgeOrphans(files) { const d = await opfsDir(); for (const n of files) await d?.removeEntry(n).catch(() => {}); }
// Half-written files of exports/imports that were cut short (page closed, tab killed) are removed automatically once they are old enough that no live job can own them.
export async function purgeStale(minAgeMs = 6 * 3600e3) {
  const d = await opfsDir(); if (!d) return { n: 0, bytes: 0 };
  const o = await orphans(); let n = 0, bytes = 0;
  for (const name of o.files) {
    try { const f = await (await d.getFileHandle(name)).getFile(); if (Date.now() - f.lastModified < minAgeMs) continue; await d.removeEntry(name); n++; bytes += f.size; } catch {}
  }
  return { n, bytes };
}
