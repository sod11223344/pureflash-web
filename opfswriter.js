// Writes a file into the origin-private file system from a worker with a synchronous access handle.
// Safari (iPhone) has no FileSystemWritableFileStream on the main thread, but supports this path; it lets large exports and imports go to disk instead of memory.
let h = null, dir = null, name = "";
onmessage = async ({ data: m }) => {
  try {
    if (m.t === "open") {
      dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("media", { create: true }); name = m.name;
      h = await (await dir.getFileHandle(name, { create: true })).createSyncAccessHandle(); h.truncate(0); postMessage({ t: "ok", id: m.id });
    } else if (m.t === "write") { h.write(m.data, { at: m.pos }); }
    else if (m.t === "close") { h.flush(); h.close(); h = null; postMessage({ t: "ok", id: m.id }); }
    else if (m.t === "abort") { try { h?.close(); } catch {} h = null; await dir?.removeEntry(name).catch(() => {}); postMessage({ t: "ok", id: m.id }); }
    else if (m.t === "probe") {
      const d = await (await navigator.storage.getDirectory()).getDirectoryHandle("media", { create: true }), f = await d.getFileHandle(".probe", { create: true }), a = await f.createSyncAccessHandle();
      a.truncate(0); a.write(new Uint8Array([1, 2, 3, 4]), { at: 0 }); a.flush(); const b = new Uint8Array(4); a.read(b, { at: 0 }); a.close(); await d.removeEntry(".probe").catch(() => {});
      postMessage({ t: "ok", id: m.id, v: b.join() === "1,2,3,4" });
    }
  } catch (e) { postMessage({ t: "err", id: m.id, e: String(e && e.message || e) }); }
};
