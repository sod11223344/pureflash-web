// Runs only for /api/*; everything else is static assets. Nothing is stored, no media of the five platforms is relayed.
//  /api/info?url=  public link-preview data (Open Graph title/picture/description) of a public page on an allowed platform
//  /api/media?url= streams a direct media file (video/audio) that lacks CORS headers, to this site only, GET with Range, never saved
const PLATFORMS = /(^|\.)(youtube\.com|youtu\.be|tiktok\.com|instagram\.com|x\.com|twitter\.com|facebook\.com|fb\.watch)$/i;
const json = (o, s = 200) => new Response(JSON.stringify(o), { status: s, headers: { "content-type": "application/json", "cache-control": "no-store" } });
const meta = (html, key) => { const m = new RegExp(`<meta[^>]+(?:property|name)=["']${key}["'][^>]*content=["']([^"']*)["']`, "i").exec(html) || new RegExp(`<meta[^>]+content=["']([^"']*)["'][^>]+(?:property|name)=["']${key}["']`, "i").exec(html); return m ? m[1].replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#39;|&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">") : ""; };
const bad = u => { try { const x = new URL(u); return !/^https?:$/.test(x.protocol) || /^(localhost|127\.|10\.|192\.168\.|169\.254\.|\[)/.test(x.hostname) || x.port && !["80", "443"].includes(x.port); } catch { return true; } };

export default {
  async fetch(req, env) {
    const u = new URL(req.url);
    if (req.method !== "GET" && req.method !== "HEAD") return json({ error: "method" }, 405);
    if (req.headers.get("sec-fetch-site") && req.headers.get("sec-fetch-site") !== "same-origin") return json({ error: "same-origin only" }, 403);
    const target = u.searchParams.get("url") || "";
    if (bad(target)) return json({ error: "bad url" }, 400);
    const host = new URL(target).hostname;
    if (u.pathname === "/api/info") {
      if (!PLATFORMS.test(host)) return json({ error: "platform not allowed" }, 400);
      try {
        const r = await fetch(target, { headers: { "user-agent": "Mozilla/5.0 (compatible; PureFlashLinkPreview/1.0)", "accept-language": "en", accept: "text/html" }, redirect: "follow", cf: { cacheTtl: 0 } });
        const html = (await r.text()).slice(0, 400000);
        return json({ status: r.status, final: r.url, title: meta(html, "og:title") || meta(html, "twitter:title"), description: meta(html, "og:description").slice(0, 300), thumb: meta(html, "og:image") || meta(html, "twitter:image"),
          video: !!meta(html, "og:video") || !!meta(html, "og:video:url"), site: meta(html, "og:site_name"), type: meta(html, "og:type") });
      } catch (e) { return json({ error: "fetch failed" }, 502); }
    }
    if (u.pathname === "/api/media") {
      if (PLATFORMS.test(host)) return json({ error: "platform streams are not relayed" }, 403);
      const h = new Headers(); if (req.headers.get("range")) h.set("range", req.headers.get("range"));
      const r = await fetch(target, { headers: h, redirect: "follow" });
      const type = (r.headers.get("content-type") || "").split(";")[0];
      if (!r.ok && r.status !== 206) return json({ error: "upstream " + r.status }, 502);
      if (!/^(video|audio)\/|octet-stream/.test(type)) return json({ error: "not media", type }, 415);
      const out = new Headers({ "content-type": type, "cache-control": "no-store", "access-control-expose-headers": "content-range,accept-ranges,content-length" });
      for (const k of ["content-length", "content-range", "accept-ranges"]) if (r.headers.get(k)) out.set(k, r.headers.get(k));
      return new Response(r.body, { status: r.status, headers: out });
    }
    return json({ error: "not found" }, 404);
  },
};
