// High-quality English -> Arabic translation (opus-mt-tc-big-en-ar, CC-BY-4.0, int8, about 306 MB). Downloaded only when the user asks, kept in Cache Storage,
// opened from there by transformers.js through a custom cache (files over the host's 25 MB limit are stored as parts and joined here).
const CACHE = "pureflash-mtbig-1";
const BASE = new URL("models/mtbig/opus-mt-tc-big-en-ar/", self.location.href).href;
const SMALL = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"];
const BIG = ["onnx/encoder_model_quantized.onnx", "onnx/decoder_model_merged_quantized.onnx"];
export const SIZE = 306e6, ROOT = new URL("models/mtbig/", self.location.href).href, NAME = "opus-mt-tc-big-en-ar";

export async function have() { try { return !!(await (await caches.open(CACHE)).match(BASE + "done")); } catch { return false; } }
export async function remove() { await caches.delete(CACHE); }

async function pull(url, c, onBytes, signal) {
  const r = await fetch(url, { signal }); if (!r.ok) throw new Error(`${url.split("/").pop()}: HTTP ${r.status}`);
  const chunks = [], rd = r.body.getReader();
  for (;;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); onBytes(value.length); }
  await c.put(url, new Response(new Blob(chunks), { headers: { "content-type": r.headers.get("content-type") || "application/octet-stream" } }));
}
export async function download(onBytes = () => {}, signal) {
  await remove(); const c = await caches.open(CACHE);
  try {
    for (const f of SMALL) await pull(BASE + f, c, onBytes, signal);
    for (const f of BIG) {
      let parts = [f];
      try { const m = await fetch(BASE + f + ".json", { signal }); if (m.ok && (m.headers.get("content-type") || "").includes("json")) parts = (await m.json()).parts; } catch (e) { if (e.name === "AbortError") throw e; }
      const dir = f.includes("/") ? f.slice(0, f.lastIndexOf("/") + 1) : "";
      const names = parts.map(p => p.startsWith(dir) ? p : dir + p);
      for (const p of names) await pull(BASE + p, c, onBytes, signal);
      await c.put(BASE + f + ".json", new Response(JSON.stringify({ parts: names })));
    }
    await c.put(BASE + "done", new Response("1"));
  } catch (e) { await remove(); throw e; }
}
// the object transformers.js uses as env.customCache (match/put of the Web Cache API)
export async function customCache() {
  const c = await caches.open(CACHE);
  return {
    async match(req) {
      const url = typeof req === "string" ? req : req.url; if (!url.startsWith(BASE)) return undefined;
      const rel = url.slice(BASE.length);
      if (SMALL.includes(rel)) return c.match(url);
      if (BIG.includes(rel)) {
        const list = await c.match(url + ".json"); if (!list) return undefined;
        const blobs = []; for (const p of (await list.json()).parts) blobs.push(await (await c.match(BASE + p)).blob());
        const blob = new Blob(blobs); return new Response(blob, { headers: { "content-type": "application/octet-stream", "content-length": String(blob.size) } });
      }
      return undefined;
    },
    async put() {},
  };
}
