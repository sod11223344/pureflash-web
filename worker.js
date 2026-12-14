// Runs only for /api/*; everything else is static assets. Nothing is stored; no media of the five platforms is relayed.
//  /api/info?url=  public link-preview tags (title/picture/description) of a public page on an allowed platform
//  /api/media?url= relays up to 16 MB per call of a direct media file that sends no CORS headers (Range required), to this site's pages only
// Abuse limits (the Origin/Sec-Fetch headers are only a hint, any script can forge them):
//  - a small proof of work bound to the request (12 bits of SHA-256, valid 2 minutes): cheap for a browser, costly for a bulk script
//  - per-IP counters per minute kept in the edge cache (approximate, not shared between data centres)
//  - the target must be a public https host name: no credentials, no IP literals, no odd ports, no private/internal names, redirects re-checked, max 3
//  - media only (video/audio), at most 16 MB per call, no platform hosts
const PLATFORMS = /(^|\.)(youtube\.com|youtu\.be|googlevideo\.com|tiktok\.com|tiktokcdn\.com|instagram\.com|cdninstagram\.com|fbcdn\.net|x\.com|twitter\.com|twimg\.com|facebook\.com|fb\.watch)$/i;
const MAXBYTES = 16 * 1048576, BITS = 12, LIMIT = { info: 20, media: 90 }, BUSY = 400, DAILY = 30000;   // BUSY: requests/minute seen by this data centre before the proof gets harder; DAILY: hard stop per data centre per day (free plan: 100k/day for the whole account)
const json = (o, s = 200, h = {}) => new Response(JSON.stringify(o), { status: s, headers: { "content-type": "application/json", "cache-control": "no-store", ...h } });
const meta = (html, key) => { const m = new RegExp(`<meta[^>]+(?:property|name)=["']${key}["'][^>]*content=["']([^"']*)["']`, "i").exec(html) || new RegExp(`<meta[^>]+content=["']([^"']*)["'][^>]+(?:property|name)=["']${key}["']`, "i").exec(html); return m ? m[1].replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#39;|&#x27;|&#039;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">") : ""; };

function safeTarget(raw, selfHost) {
  let x; try { x = new URL(raw); } catch { return null; }
  if (x.protocol !== "https:" || x.username || x.password || (x.port && x.port !== "443")) return null;
  const h = x.hostname.toLowerCase();
  if (!h.includes(".") || h.startsWith("[") || /^[\d.]+$/.test(h) || /^0x/i.test(h) || /\.(local|localhost|internal|lan|home|corp|intranet)$/.test(h)) return null;
  if (h === selfHost || /(^|\.)(workers\.dev|pages\.dev|cloudflare\.com|cloudflare-dns\.com)$/.test(h)) return null;
  return x;
}
async function sha(s) { return new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s))); }
const zeroBits = (d, n) => { let i = 0; for (; n >= 8; n -= 8) if (d[i++] !== 0) return false; return n === 0 || (d[i] >> (8 - n)) === 0; };
async function powOk(req, path, target, bits) {
  const [ts, nonce] = (req.headers.get("x-pf-pow") || "").split(".");
  if (!ts || !nonce || nonce.length > 20 || Math.abs(Date.now() - +ts) > 120000) return false;
  return zeroBits(await sha(`${ts}|${path}|${target}|${nonce}`), bits);
}
async function tick(name, ttl) {
  const key = new Request(`https://rl.invalid/${name}`), c = caches.default, hit = await c.match(key), n = (hit ? +(await hit.text()) : 0) + 1;
  await c.put(key, new Response(String(n), { headers: { "cache-control": "max-age=" + ttl } })); return n;
}
async function limited(req, kind) {
  const ip = req.headers.get("cf-connecting-ip") || "unknown", key = new Request(`https://rl.invalid/${kind}/${ip}/${Math.floor(Date.now() / 60000)}`);
  const c = caches.default, hit = await c.match(key), n = hit ? +(await hit.text()) : 0;
  if (n >= LIMIT[kind]) return true;
  await c.put(key, new Response(String(n + 1), { headers: { "cache-control": "max-age=70" } }));
  return false;
}
async function follow(target, init, selfHost, allowPlatform) {
  let x = safeTarget(target, selfHost);
  for (let hop = 0; hop < 4; hop++) {
    if (!x || (!allowPlatform && PLATFORMS.test(x.hostname))) return null;
    const r = await fetch(x, { ...init, redirect: "manual" });
    if (r.status >= 300 && r.status < 400 && r.headers.get("location")) { x = safeTarget(new URL(r.headers.get("location"), x).href, selfHost); continue; }
    return r;
  }
  return null;
}

export default {
  async fetch(req) {
    const u = new URL(req.url);
    if (req.method !== "GET") return json({ error: "method" }, 405);
    if (req.headers.get("sec-fetch-site") && req.headers.get("sec-fetch-site") !== "same-origin") return json({ error: "same-origin only" }, 403);
    const org = req.headers.get("origin"); let orgHost = null; try { orgHost = org && new URL(org).host; } catch {}   // "Origin: null" (sandboxed frames, some redirects) is not a URL: refuse it instead of crashing
    if (org && orgHost !== u.host) return json({ error: "origin" }, 403);
    const kind = u.pathname === "/api/info" ? "info" : u.pathname === "/api/media" ? "media" : null;
    if (!kind) return json({ error: "not found" }, 404);
    const target = u.searchParams.get("url") || "";
    if (target.length > 2000) return json({ error: "bad url" }, 400);
    const day = new Date().toISOString().slice(0, 10), minute = Math.floor(Date.now() / 60000);
    if (await tick("day/" + day, 90000) > DAILY) return json({ error: "daily budget reached, try tomorrow" }, 503, { "retry-after": "3600" });
    const busy = (await tick("min/" + minute, 70)) > BUSY, bits = busy ? BITS + 4 : BITS;   // under a flood every request costs 16x more work
    if (!(await powOk(req, u.pathname, target, bits))) return json({ error: "proof of work required" }, 403, { "x-pf-bits": String(bits) });
    if (await limited(req, kind)) return json({ error: "rate limit" }, 429, { "retry-after": "60" });
    const x = safeTarget(target, u.hostname); if (!x) return json({ error: "bad url" }, 400);
    if (kind === "info") {
      if (!PLATFORMS.test(x.hostname) || /(googlevideo|cdn|fbcdn|twimg)/.test(x.hostname)) return json({ error: "platform not allowed" }, 400);
      try {
        const r = await follow(target, { headers: { "user-agent": "Mozilla/5.0 (compatible; PureFlashLinkPreview/1.0)", "accept-language": "en", accept: "text/html" } }, u.hostname, true);
        if (!r) return json({ error: "blocked target" }, 400);
        const html = (await r.text()).slice(0, 400000);
        return json({ status: r.status, title: meta(html, "og:title") || meta(html, "twitter:title"), description: meta(html, "og:description").slice(0, 300), thumb: meta(html, "og:image") || meta(html, "twitter:image"), video: !!meta(html, "og:video") || !!meta(html, "og:video:url"), site: meta(html, "og:site_name"), type: meta(html, "og:type") });
      } catch { return json({ error: "fetch failed" }, 502); }
    }
    if (PLATFORMS.test(x.hostname)) return json({ error: "platform streams are not relayed" }, 403);
    const m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.get("range") || "");
    if (!m) return json({ error: "Range: bytes=a-b required" }, 416);
    const a = +m[1], b = Math.min(m[2] === "" ? a + MAXBYTES - 1 : +m[2], a + MAXBYTES - 1);
    const r = await follow(target, { headers: { range: `bytes=${a}-${b}` } }, u.hostname, false);
    if (!r) return json({ error: "blocked target" }, 400);
    const type = (r.headers.get("content-type") || "").split(";")[0];
    if (!r.ok && r.status !== 206) return json({ error: "upstream " + r.status }, 502);
    if (!/^(video|audio)\/|octet-stream/.test(type)) return json({ error: "not media", type }, 415);
    const out = new Headers({ "content-type": type, "cache-control": "no-store", "access-control-expose-headers": "content-range,accept-ranges,content-length", "x-content-type-options": "nosniff" });
    for (const k of ["content-length", "content-range", "accept-ranges"]) if (r.headers.get(k)) out.set(k, r.headers.get(k));
    if (+out.get("content-length") > MAXBYTES + 1) return json({ error: "too large for one call" }, 413);
    return new Response(r.body, { status: r.status, headers: out });
  },
};
