// Offline use: the app's own files are kept; the computer API is never cached.
importScripts("version.js");
const CACHE = "pureflash-web-" + self.PF_VERSION;   // a new version number = a new cache; older ones are deleted on activation
const BIG = "pureflash-engine-1";          // engine files: cached on first use, kept across app updates
const FILES = ["./", "index.html", "styles.css", "boot.js", "app.js", "i18n.js", "store.js", "subs.js", "device.js", "stft.js",
  "stft_reference.json", "ai.js", "audio.js", "log.js", "version.js", "manifest.webmanifest", "icons/icon-180.png", "icons/icon-192.png", "icons/icon-512.png"];

self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener("activate", e => e.waitUntil(caches.keys()
  .then(keys => Promise.all(keys.filter(k => k !== CACHE && k !== BIG).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.includes("/api/")) return;
  if (/\/(vendor|models)\//.test(url.pathname)) {                // large engine files: cache first, never the page as a stand-in
    e.respondWith(caches.open(BIG).then(async c => {
      const hit = await c.match(e.request, { ignoreSearch: true });
      if (hit) return hit;
      const r = await fetch(e.request);
      if (r.ok && r.status === 200) c.put(e.request, r.clone()).catch(() => {});
      return r;
    }));
    return;
  }
  // newest when online, cached when not
  e.respondWith(fetch(e.request).then(r => {
    if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); }
    return r;
  }).catch(() => caches.match(e.request, { ignoreSearch: true }).then(r => r || (e.request.mode === "navigate" ? caches.match("index.html") : Response.error()))));
});
