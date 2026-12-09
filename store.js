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
  if (!navigator.storage?.getDirectory || !globalThis.FileSystemFileHandle?.prototype.createWritable) return null;
  try { return await (await navigator.storage.getDirectory()).getDirectoryHandle("media", { create: true }); }
  catch { return null; }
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
  const dir = await opfsDir();
  let done = 0;
  const count = new TransformStream({ transform(chunk, out) { done += chunk.byteLength; onBytes?.(done); out.enqueue(chunk); } });
  if (dir) {
    const handle = await dir.getFileHandle(item.id, { create: true });
    try { await stream.pipeThrough(count, { signal }).pipeTo(await handle.createWritable(), { signal }); }
    catch (e) { await dir.removeEntry(item.id).catch(() => {}); throw e; }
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
