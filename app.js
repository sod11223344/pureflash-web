import * as store from "./store.js";
import * as dl from "./dl.js";
import { editorPage } from "./editor.js";
import { diagPage } from "./diag.js";
import { parse, seconds, stamp, toSRT, toVTT } from "./subs.js";
import { probe, checkSTFT, tuneChoice, engineTier } from "./device.js";
import { t, setLang, lang } from "./i18n.js";
import { log, logError, dump, clear } from "./log.js";

const $ = s => document.querySelector(s);
const view = $("#view");
const AUDIO_LIMIT_S = 15 * 60, AUDIO_LIMIT_BYTES = 300 * 2 ** 20;
const local = new Map();          // running jobs of this device: id -> {title, p, abort, error, done}
let bridge = { there: false, paired: false }, timer = 0, current = null;

// ------------------------------------------------------------ small helpers
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== "list") el[k] = v;
    else el.setAttribute(k, v);
  }
  el.append(...kids.flat().filter(k => k !== null && k !== undefined && k !== false));
  return el;
}
const card = (...kids) => h("div", { className: "card" }, ...kids);
const dim = text => h("p", { className: "dim" }, text);
// wrapped in isolation marks so "9.5 MB" keeps its order inside Arabic text
const size = n => "⁨" + (n > 2 ** 30 ? `${(n / 2 ** 30).toFixed(1)} GB` : n > 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${Math.ceil(n / 1024)} KB`) + "⁩";
const clock = s => stamp(s || 0).slice(0, 8);
function toast(text) {
  const box = $("#toast");
  box.replaceChildren(h("span", {}, text));
  clearTimeout(box._t);
  box._t = setTimeout(() => box.replaceChildren(), 3200);
}
function download(blob, name) {
  const a = h("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
const base = name => name.replace(/\.[^.]+$/, "");

async function api(path, options = {}) {
  const r = await fetch("api/" + path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || r.status);
  return body;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
async function hello() {
  try { const r = await api("hello"); bridge = { there: r.bridge, paired: r.paired }; }
  catch { bridge = { there: false, paired: false }; }      // static hosting: no computer engine, everything else works
  $("#badge").textContent = bridge.paired ? t("badge_pc") : t("badge_local");
}

// ------------------------------------------------------------ importing
async function importStream(name, type, stream, total) {
  const item = { id: crypto.randomUUID?.() || String(Date.now()) + Math.random().toString(16).slice(2), name, type, added: Date.now(), cues: [], size: 0 };
  const abort = new AbortController();
  const job = { title: name, p: 0, abort };
  local.set(item.id, job);
  navigator.storage?.persist?.();
  try {
    await store.save(item, stream, n => { job.p = total ? n / total : 0; paintTasks(); }, abort.signal);
    job.done = true;
    return item;
  } catch (e) {
    job.error = abort.signal.aborted ? t("cancelled") : e.name === "QuotaExceededError" ? t("no_room") : String(e.message || e);
    toast(job.error);
    return null;
  } finally { paintTasks(); }
}

async function importFiles(files) {
  let last = null;
  for (const f of files) {
    if (!/^(video|audio)\//.test(f.type) && !/\.(mkv|mp4|m4v|mov|webm|mp3|m4a|wav|flac|ogg|opus|aac)$/i.test(f.name)) { toast(t("not_media")); continue; }
    const free = await store.room();
    if (free && free.quota - free.used < f.size * 1.05) { toast(t("no_room")); continue; }
    toast(t("importing"));
    last = await importStream(f.name, f.type, f.stream(), f.size) || last;
  }
  if (last) location.hash = "#item/" + last.id;
}

const PLATFORMS = /(^|\.)(youtube\.com|youtu\.be|tiktok\.com|instagram\.com|twitter\.com|x\.com|facebook\.com|fb\.watch)$/i;
async function importLink(text) {
  let url;
  try { url = new URL(text.trim()); if (!/^https?:$/.test(url.protocol)) throw 0; }
  catch { return toast(t("bad_link")); }
  if (PLATFORMS.test(url.hostname)) {                       // a browser cannot read these pages: the paired computer's download engine can
    if (!bridge.paired) return toast(t("platform_link"));
    try { await post("job", { kind: "link", url: url.href }); toast(t("queued")); location.hash = "#tasks"; }
    catch (e) { toast(e.message); }
    return;
  }
  try {
    const r = await fetch(url, { referrerPolicy: "no-referrer", credentials: "omit" });
    const type = r.headers.get("content-type") || "";
    if (!r.ok || !/^(video|audio)\/|octet-stream/.test(type)) return toast(t("link_not_media"));
    const name = decodeURIComponent(url.pathname.split("/").pop() || "media") || "media";
    const item = await importStream(name, type, r.body, +r.headers.get("content-length") || 0);
    if (item) location.hash = "#item/" + item.id;
  } catch { toast(t("link_cors")); }
}

// ------------------------------------------------------------ links and downloads
const dlRows = h("div", {});
const fmtSpeed = b => b > 1048576 ? (b / 1048576).toFixed(1) + " MB/s" : Math.round(b / 1024) + " KB/s";
function paintDownloads() {
  dlRows.replaceChildren(...dl.list().map(j => {
    const pct = j.total ? Math.round(100 * j.done / j.total) : 0;
    return h("div", { className: "item" }, h("span", { className: "name" }, h("bdi", {}, j.name)),
      h("span", { className: "tag" }, j.state === "error" ? t("dl_err_" + j.error) : `${t("dl_" + j.state)} ${j.total ? pct + "%" : size(j.done)}${j.state === "running" && j.speed ? " · " + fmtSpeed(j.speed) : ""}`),
      j.state === "running" || j.state === "queued" ? h("button", { onclick: () => dl.pause(j.id) }, t("dl_pause")) : h("button", { onclick: () => dl.resume(j.id) }, t("dl_resume")),
      h("button", { "aria-label": t("cancel"), onclick: () => dl.cancel(j.id) }, "✕"));
  }));
}
dl.onChange(() => { paintDownloads(); paintTasks?.(); });
window.addEventListener("pf-download-done", e => { toast(t("dl_done") + " " + e.detail.name); if (!location.hash.startsWith("#item")) render(); });

const linkKeep = { value: "" }, linkOut = h("div", {});          // survives a re-render of the page
let fromShare = (() => { const s = new URLSearchParams(location.search); return dl.findUrl([s.get("url"), s.get("text"), s.get("title")].filter(Boolean).join(" ")); })();
function linkCard() {
  const link = h("input", { type: "url", className: "grow", placeholder: "https://…", dir: "ltr", value: linkKeep.value, oninput: () => { linkKeep.value = link.value; } }), out = linkOut;
  const go = async () => {
    const url = dl.findUrl(link.value) || link.value.trim();
    try { new URL(url); } catch { return toast(t("bad_link")); }
    link.value = url; out.replaceChildren(dim(t("working")));
    const i = await dl.info(url);
    if (i.kind === "media") {
      const room = await store.room();
      out.replaceChildren(dim(`${i.type} · ${i.total ? size(i.total) : "?"} · ${i.ranges ? t("dl_resumable") : t("dl_noresume")}`),
        h("div", { className: "row" }, h("button", { className: "primary", onclick: async () => {
          if (room && i.total && room.quota - room.used < i.total * 1.05) return toast(t("no_room"));
          if (!navigator.storage?.getDirectory || !globalThis.FileSystemFileHandle?.prototype.createWritable) return importLink(url);   // iPhone: plain streamed import
          navigator.storage?.persist?.(); dl.add(url, i); out.replaceChildren(); link.value = "";
        } }, t("dl_start"))));
    } else if (i.kind === "platform") {
      const rows = [];
      if (i.thumb) rows.push(h("img", { src: i.thumb, alt: "", referrerPolicy: "no-referrer", style: "max-width:160px;border-radius:8px" }));
      if (i.title) rows.push(h("div", {}, h("bdi", {}, i.title), i.author ? dim(i.author) : null));
      rows.push(dim(t(i.limited || i.error ? "dl_platform_noinfo" : "dl_platform_info")), dim(t("dl_platform_limit")));
      if (bridge.paired) rows.push(h("button", { className: "primary", onclick: () => importLink(url) }, t("dl_send_pc")));
      out.replaceChildren(...rows);
    } else out.replaceChildren(dim(t(i.kind === "blocked" ? "link_cors" : i.kind === "notmedia" ? "link_not_media" : "dl_http")));
  };
  if (fromShare) { const u = fromShare; fromShare = ""; link.value = linkKeep.value = u; setTimeout(go, 300); history.replaceState(null, "", location.pathname + location.hash); }
  paintDownloads();
  return card(h("h2", {}, t("link_title")), h("div", { className: "row" }, link, h("button", { onclick: go }, t("fetch"))), out, dlRows, dim(t("link_note")));
}

// ------------------------------------------------------------ pages
function home() {
  const input = h("input", { type: "file", accept: "video/*,audio/*,.mkv", multiple: true, hidden: true, onchange: e => importFiles(e.target.files) });
  const drop = h("div", { className: "drop card" },
    h("h2", {}, t("drop_title")), dim(t("drop_note")),
    h("button", { className: "primary", onclick: () => input.click() }, t("choose_file")), input);
  for (const ev of ["dragover", "dragleave", "drop"]) drop.addEventListener(ev, e => {
    e.preventDefault();
    drop.classList.toggle("over", ev === "dragover");
    if (ev === "drop") importFiles(e.dataTransfer.files);
  });
  return [h("h1", {}, t("home")), drop, linkCard(),
    card(h("h2", {}, t("status_title")), h("table", {}, ...[["f_local", "works"], ["f_subs", "works"], ["f_audio", "limited"], ["f_pc", "with_pc"], ["f_ai", "limited"], ["f_platforms", "not_ready"]]
      .map(([f, s]) => h("tr", {}, h("td", {}, t(f)), h("td", { className: s === "works" ? "ok" : s === "not_ready" ? "bad" : "dim" }, t(s))))))];
}

async function library() {
  const items = await store.list();
  let theirs = [];
  if (bridge.paired) try { theirs = (await api("items")).filter(i => !i.parent && !items.some(l => l.remote === i.id)); } catch {}
  const fetchBack = i => async e => {
    e.currentTarget.disabled = true;
    const r = await fetch(`api/item/${i.id}/file`);
    const kind = i.kind === "audio" ? "audio/mp4" : "video/mp4";
    const saved = await importStream(i.title + (i.kind === "audio" ? ".m4a" : ".mp4"), kind, r.body, +r.headers.get("content-length") || 0);
    if (saved) { saved.remote = i.id; await store.put(saved); render(); }
  };
  const en = document.documentElement.lang === "en", box = h("div"), usage = dim(""), list = h("div");
  const row = i => h("div", { className: "item" },
    h("a", { href: "#item/" + i.id, className: "btn" }, t("open")),
    h("span", { className: "name" }, h("bdi", {}, i.name)),
    h("span", { className: "tag" }, size(i.size)),
    h("button", { "aria-label": en ? "Rename" : "إعادة تسمية", title: en ? "Rename" : "إعادة تسمية", onclick: async () => { const n = prompt(en ? "New name" : "الاسم الجديد", i.name); if (n && n.trim() && n.trim() !== i.name) { i.name = n.trim(); await store.put(i); paint(); } } }, "✎"),
    h("button", { "aria-label": t("delete"), onclick: async () => { if (confirm(t("delete_q"))) { await store.remove(i); render(); } } }, "✕"));
  const find = h("input", { type: "search", placeholder: en ? "Search the library" : "بحث في المكتبة", oninput: () => paint(), style: "width:100%" });
  const paint = () => { const q = find.value.trim().toLowerCase(); list.replaceChildren(...items.filter(i => !q || i.name.toLowerCase().includes(q)).map(row)); if (q && !list.children.length) list.append(dim(en ? "No match" : "لا نتيجة")); };
  const libTools = () => [find, usage];
  paint();
  navigator.storage?.estimate?.().then(e => { if (e?.quota) usage.textContent = (en ? "Stored here: " : "المخزَّن في هذا المتصفح: ") + size(e.usage || 0) + (en ? " of about " : " من نحو ") + size(e.quota) + (en ? ` · ${items.length} items` : ` · ${items.length} عنصرًا`); }).catch(() => {});
  return [h("h1", {}, t("library")), theirs.length ? card(h("h2", {}, t("pc_library")), ...theirs.map(i => h("div", { className: "item" },
    h("span", { className: "name" }, h("bdi", {}, i.title)), h("span", { className: "tag" }, size(i.size)), h("button", { onclick: fetchBack(i) }, t("bring_here"))))) : null,
    items.length ? card(...libTools()) : null,
    card(items.length ? [list] : dim(t("empty")))].filter(Boolean);
}
async function itemPage(id, tab = "subs") {
  const item = await store.get(id);
  if (!item) return [h("h1", {}, t("library")), card(dim(t("empty")))];
  const url = URL.createObjectURL(await store.file(item));
  const video = h("video", { src: url, controls: true, playsInline: true, preload: "metadata" });
  const line = h("div", { className: "cue-now", dir: "auto" });
  video.addEventListener("timeupdate", () => {
    line.textContent = item.cues.filter(c => video.currentTime >= c.start && video.currentTime < c.end).map(c => c.text).join("\n");
  });
  video.addEventListener("error", () => toast(t("cant_play")));
  current = { item, video, url };
  const panel = h("div");
  const tabs = h("div", { className: "tabs" }, ...["subs", "cut", "ai"].map(k =>
    h("button", { "aria-pressed": String(k === tab), onclick: e => { tab = k; [...tabs.children].forEach(b => b.setAttribute("aria-pressed", String(b === e.currentTarget))); fill(); } }, t("tab_" + k))));
  const fill = () => panel.replaceChildren(...(tab === "subs" ? subsPanel(item, video) : tab === "cut" ? cutPanel(item, video) : aiPanel(item, video, url)));
  fill();
  return [h("h1", {}, h("bdi", {}, base(item.name))), h("div", { className: "split" }, h("div", {}, h("div", { className: "stage" }, video, line)), h("div", {}, tabs, panel))];
}

function subsPanel(item, video) {
  const rows = h("div");
  const save = () => store.put(item);
  const draw = () => {
    rows.replaceChildren(...item.cues.slice(0, 400).map((c, i) => {
      const time = key => h("input", { value: clock(c[key]) + stamp(c[key]).slice(8), dir: "ltr", inputMode: "numeric", "aria-label": t(key),
        onchange: e => { const v = seconds(e.target.value); if (v !== null) { c[key] = v; save(); } else e.target.value = stamp(c[key]); } });
      return h("div", { className: "cue" + (c.ov ? " ov" : "") }, time("start"), time("end"), c.ov ? h("span", { className: "ovmark", title: t("ov_tip"), "aria-label": t("ov_tip") }, "⇄") : null,
        h("textarea", { value: c.text, dir: "auto", rows: 1, onfocus: () => { video.currentTime = c.start + 0.01; }, oninput: e => { c.text = e.target.value; save(); } }),
        h("button", { "aria-label": t("delete"), onclick: () => { item.cues.splice(i, 1); save(); draw(); } }, "✕"));
    }), item.cues.length > 400 ? dim(t("first_400")) : "");
  };
  draw();
  const pick = h("input", { type: "file", accept: ".srt,.vtt", hidden: true, onchange: async e => {
    const cues = parse(await e.target.files[0].text());
    if (!cues.length) return toast(t("bad_subs"));
    item.cues = cues; save(); draw(); toast(t("loaded_n").replace("{n}", cues.length));
  } });
  const out = (fn, ext) => () => item.cues.length ? download(new Blob([fn(item.cues)], { type: "text/plain;charset=utf-8" }), `${base(item.name)}.${ext}`) : toast(t("no_cues"));
  return [card(h("div", { className: "row" },
    h("button", { onclick: () => pick.click() }, t("load_subs")), pick,
    h("button", { onclick: () => { item.cues.push({ start: video.currentTime, end: video.currentTime + 2, text: t("new_line") }); item.cues.sort((a, b) => a.start - b.start); save(); draw(); } }, t("add_line")),
    h("button", { onclick: () => { for (const c of item.cues) { c.start = Math.max(0, c.start - 0.5); c.end = Math.max(0.1, c.end - 0.5); } save(); draw(); } }, "−0.5s"),
    h("button", { onclick: () => { for (const c of item.cues) { c.start += 0.5; c.end += 0.5; } save(); draw(); } }, "+0.5s"),
    h("button", { onclick: out(toSRT, "srt") }, "SRT ↓"), h("button", { onclick: out(toVTT, "vtt") }, "VTT ↓")),
    dim(t("subs_note"))), card(rows)];
}

function cutPanel(item, video) {
  const marks = { a: 0, b: 0 };
  const shown = h("p", { className: "dim" });
  const paint = () => { shown.textContent = `${t("from")} ${clock(marks.a)} · ${t("to")} ${clock(marks.b || video.duration)}`; };
  paint();
  video.addEventListener("loadedmetadata", paint);
  const range = () => [marks.a, marks.b > marks.a ? marks.b : video.duration];
  const canRecord = !!(video.captureStream || video.mozCaptureStream) && typeof MediaRecorder === "function";
  return [card(h("h2", {}, t("part")), h("div", { className: "row" },
    h("button", { onclick: () => { marks.a = video.currentTime; paint(); } }, t("mark_in")),
    h("button", { onclick: () => { marks.b = video.currentTime; paint(); } }, t("mark_out"))), shown),
    card(h("h2", {}, t("audio_wav")), h("button", { className: "primary", onclick: () => exportWav(item, ...range()) }, t("export_audio")), dim(t("wav_note"))),
    card(h("h2", {}, t("video_part")), h("button", { disabled: !canRecord, onclick: () => recordPart(item, video, ...range()) }, t("export_video")),
      dim(t(canRecord ? "record_note" : "record_no")))];
}

async function exportWav(item, a, b) {
  if (!(b > a)) return toast(t("pick_range"));
  if (item.size > AUDIO_LIMIT_BYTES || current.video.duration > AUDIO_LIMIT_S) return toast(t("too_long"));
  toast(t("working"));
  const ctx = new OfflineAudioContext(2, 1, 48000);
  let audio;
  try { audio = await ctx.decodeAudioData(await (await store.file(item)).arrayBuffer()); }
  catch { return toast(t("cant_decode")); }
  const from = Math.floor(a * audio.sampleRate), to = Math.min(audio.length, Math.floor(b * audio.sampleRate));
  const ch = Math.min(2, audio.numberOfChannels), n = to - from;
  const buf = new DataView(new ArrayBuffer(44 + n * ch * 2));
  const text = (o, s) => [...s].forEach((c, i) => buf.setUint8(o + i, c.charCodeAt(0)));
  text(0, "RIFF"); buf.setUint32(4, 36 + n * ch * 2, true); text(8, "WAVEfmt "); buf.setUint32(16, 16, true);
  buf.setUint16(20, 1, true); buf.setUint16(22, ch, true); buf.setUint32(24, audio.sampleRate, true);
  buf.setUint32(28, audio.sampleRate * ch * 2, true); buf.setUint16(32, ch * 2, true); buf.setUint16(34, 16, true);
  text(36, "data"); buf.setUint32(40, n * ch * 2, true);
  const data = Array.from({ length: ch }, (_, c) => audio.getChannelData(c));
  for (let i = 0, o = 44; i < n; i++) for (let c = 0; c < ch; c++, o += 2) buf.setInt16(o, Math.max(-1, Math.min(1, data[c][from + i])) * 32767, true);
  download(new Blob([buf], { type: "audio/wav" }), `${base(item.name)} ${Math.round(a)}-${Math.round(b)}.wav`);
  toast(t("done"));
}

async function recordPart(item, video, a, b) {
  if (!(b > a)) return toast(t("pick_range"));
  const type = ["video/mp4;codecs=avc1,mp4a", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm"].find(m => MediaRecorder.isTypeSupported(m));
  const id = "rec" + Date.now(), job = { title: t("export_video") + " · " + item.name, p: 0 };
  video.currentTime = a;
  await new Promise(ok => video.addEventListener("seeked", ok, { once: true }));
  await video.play();
  const rec = new MediaRecorder((video.captureStream || video.mozCaptureStream).call(video), { mimeType: type, videoBitsPerSecond: 8e6 });
  const chunks = [];
  let cancelled = false;
  job.abort = { abort: () => { cancelled = true; if (rec.state !== "inactive") rec.stop(); } };
  local.set(id, job);
  rec.ondataavailable = e => chunks.push(e.data);
  const watch = setInterval(() => {
    job.p = (video.currentTime - a) / (b - a);
    if ((video.currentTime >= b || video.ended) && rec.state !== "inactive") rec.stop();
    paintTasks();
  }, 100);
  rec.onstop = () => {
    clearInterval(watch); video.pause();
    job.done = !cancelled; job.error = cancelled ? t("cancelled") : "";
    if (!cancelled) download(new Blob(chunks, { type }), `${base(item.name)} part.${type.includes("mp4") ? "mp4" : "webm"}`);
    paintTasks();
  };
  rec.start(1000);
  toast(t("recording"));
}

// ------------------------------------------------------------ AI: this device (not ready) and the paired computer (works)
function aiPanel(item, video, localUrl) {
  const box = h("div");
  const draw = async () => {
    const parts = [await deviceCard(item, video), asrCard(item, video), mtCard(item)];
    if (!bridge.there) parts.push(card(h("h2", {}, t("pc_engine")), dim(t("pc_absent"))));
    else if (!bridge.paired) {
      const code = h("input", { inputMode: "numeric", maxLength: 6, className: "grow", dir: "ltr", placeholder: "000000" });
      parts.push(card(h("h2", {}, t("pc_engine")), dim(t("pair_note")), h("div", { className: "row" }, code,
        h("button", { className: "primary", onclick: async () => {
          try { await post("pair", { code: code.value }); await hello(); draw(); } catch { toast(t("wrong_code")); }
        } }, t("pair")))));
    } else parts.push(await pcCard(item, video, localUrl, draw));
    box.replaceChildren(...parts);
  };
  draw();
  return [box];
}

// ---- speech recognition on this device: Whisper Base (multilingual) in a worker, the whole file in 60 s pieces
let asrWorker = null;
// proactive memory guard (memguard.js): before a model loads, the page adds up what it already holds; if the new model would not fit in half of the device memory,
// idle models are released first (only when no other task is running) and the task is refused instead of risking the device. While it runs, growth is watched.
const heldMB = () => (asrWorker ? (asrModel().model ? 700 : 300) : 0) + workers.length * 800;
async function room(need, id, ctl, job) {
  const mem = await import("./memguard.js"); let g = await mem.check(need, heldMB());
  if (!g.ok && ![...local].some(([k, j]) => k !== id && !j.done && !j.error)) {
    asrWorker?.terminate(); asrWorker = null; workers.forEach(w => w.terminate()); workers.length = 0; g = await mem.check(need ? need : 0, 0);
  }
  if (!g.ok) throw new Error(t("mem_low").replace("{u}", g.used).replace("{l}", g.limit));
  mem.watch(() => { toast(t("mem_stop")); ctl.abort(); }, () => job.done || job.error);
}
function toMono16k(chans) {
  const n = Math.floor(chans[0].length / 3), out = new Float32Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (const c of chans) s += c[3 * i] + c[3 * i + 1] + c[3 * i + 2]; out[i] = s / (3 * chans.length); }
  return out;
}
// Speech model choice: Base is built into the site; Small (about 250 MB) is fetched from huggingface.co only when the user asks, and kept in the browser cache.
const SMALL_URL = /whisper-small/;
const asrModel = () => localStorage.getItem("pf.asrModel") === "small" ? { model: "whisper-small", remote: true } : {};
// Small is not refused by device type: it needs 4+ cores and, where the browser tells (Chrome), 4+ GB. Safari does not tell, so a trial flag is set while the model loads or runs;
// if the page was killed meanwhile (out of memory) the flag is still there next time and Small is switched off for this device.
const trial = { on: () => localStorage.setItem("pf.smallTrial", String(Date.now())), off: () => localStorage.removeItem("pf.smallTrial") };
if (localStorage.getItem("pf.smallTrial")) { localStorage.setItem("pf.smallBad", "1"); localStorage.setItem("pf.asrModel", "base"); trial.off(); }
const smallOk = () => !localStorage.getItem("pf.smallBad") && (navigator.deviceMemory || 4) >= 4 && (navigator.hardwareConcurrency || 2) >= 4;
const isIos = () => /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
async function smallState() { try { const c = await caches.open("transformers-cache"); const keys = await c.keys(); return keys.filter(k => SMALL_URL.test(k.url)).length >= 2; } catch { return false; } }
function modelsCard() {
  const state = h("p", { className: "dim" }), bar = h("progress", { max: 250e6, value: 0, style: "width:100%;display:none" }), pick = h("input", { type: "checkbox" });
  const get = h("button", { className: "primary" }, t("mdl_get")), del = h("button", {}, t("mdl_del"));
  const paint = async () => {
    const have = await smallState(), ok = smallOk();
    get.hidden = have; del.hidden = !have; get.disabled = !ok; pick.disabled = !have; pick.checked = have && localStorage.getItem("pf.asrModel") === "small";
    state.textContent = have ? t("mdl_have") : ok ? t("mdl_note") + (isIos() ? " " + t("mdl_ios") : "") : t("mdl_weak");
  };
  pick.onchange = () => { localStorage.setItem("pf.asrModel", pick.checked ? "small" : "base"); toast(t("done")); };
  get.onclick = async () => {
    if (!confirm(t("mdl_confirm"))) return;
    const mem = await import("./memguard.js"), g0 = await mem.check(asrWorker ? 0 : 700, heldMB());
    if (!g0.ok) return toast(t("mem_low").replace("{u}", g0.used).replace("{l}", g0.limit));
    const est = await navigator.storage?.estimate?.().catch(() => null);                // a browser cannot see free RAM, but it can see free storage: refuse before a half download
    if (est && est.quota - est.usage < 450e6) return toast(t("mdl_space"));
    get.disabled = true; bar.style.display = ""; navigator.storage?.persist?.(); trial.on();
    try {
      asrWorker ||= new Worker("asrworker.js", { type: "module" }); const w = asrWorker;
      await new Promise((ok, bad) => { w.onerror = e => bad(new Error(e.message || "worker")); w.onmessage = ({ data: m }) => { if (m.type === "bytes") bar.value = m.n; else if (m.type === "loaded") ok(); else if (m.type === "error") bad(new Error(m.message)); }; w.postMessage({ type: "load", id: 1, model: "whisper-small", remote: true, threads: 2 }); });
      localStorage.setItem("pf.asrModel", "small"); toast(t("done"));
    } catch (e) { toast(String(e.message || e).slice(0, 120)); }
    trial.off(); asrWorker?.terminate(); asrWorker = null;   // the worker (and the model in it) is released; the file stays in the browser cache
    bar.style.display = "none"; get.disabled = false; paint();
  };
  del.onclick = async () => { const c = await caches.open("transformers-cache"); for (const k of await c.keys()) if (SMALL_URL.test(k.url)) await c.delete(k); localStorage.setItem("pf.asrModel", "base"); asrWorker?.terminate(); asrWorker = null; toast(t("done")); paint(); };
  paint();
  return card(h("h2", {}, t("mdl_title")), dim(t("mdl_base")), state, bar, h("div", { className: "row" }, get, del), h("label", { className: "chk" }, pick, " " + t("mdl_use")));
}

// high-quality translation model: optional download (about 306 MB) from this site, kept in the browser, used only when switched on
function mtBigCard() {
  const en = lang() === "en", state = h("p", { className: "dim" }), bar = h("progress", { max: 306e6, value: 0, style: "width:100%;display:none" }), pick = h("input", { type: "checkbox" });
  const get = h("button", { className: "primary" }, en ? "Download (about 306 MB)" : "تنزيل (نحو 306 MB)"), del = h("button", {}, en ? "Delete" : "حذف");
  const paint = async () => {
    const m = await import("./mtbig.js"), have = await m.have();
    get.hidden = have; del.hidden = !have; pick.disabled = !have; pick.checked = have && localStorage.getItem("pf.mtbig") === "1";
    state.textContent = have ? (en ? "Downloaded. The light model is used unless the box below is ticked." : "منزَّل. يُستخدم النموذج الخفيف ما لم تفعّل الخيار أدناه.") : (en ? "Not downloaded. Downloads only when you press the button; the light model keeps working." : "غير منزَّل. لا يُنزَّل إلا بضغطك على الزر، ويبقى النموذج الخفيف يعمل.");
  };
  pick.onchange = () => { localStorage.setItem("pf.mtbig", pick.checked ? "1" : "0"); toast(t("done")); };
  get.onclick = async () => {
    if (!confirm(en ? "Download about 306 MB from this site and keep it on this device?" : "تنزيل نحو 306 MB من هذا الموقع وحفظها على هذا الجهاز؟")) return;
    const est = await navigator.storage?.estimate?.().catch(() => null);
    if (est && est.quota - est.usage < 700e6) return toast(t("mdl_space"));
    get.disabled = true; bar.value = 0; bar.style.display = ""; navigator.storage?.persist?.();
    try { let n = 0; await (await import("./mtbig.js")).download(k => { n += k; bar.value = n; }); toast(t("done")); } catch (e) { toast(String(e.message || e).slice(0, 120)); }
    bar.style.display = "none"; get.disabled = false; paint();
  };
  del.onclick = async () => { await (await import("./mtbig.js")).remove(); localStorage.setItem("pf.mtbig", "0"); asrWorker?.terminate(); asrWorker = null; toast(t("done")); paint(); };
  paint();
  return card(h("h2", {}, en ? "High-quality translation (English to Arabic)" : "ترجمة عالية الجودة (إنجليزي إلى عربي)"), dim(en ? "opus-mt-tc-big-en-ar (CC-BY-4.0): better on human references (chrF +4 to +7) and on dialogue context, about twice as slow, about 0.9 GB of memory while translating. Never loaded together with the light model." : "opus-mt-tc-big-en-ar (CC-BY-4.0): أفضل على المراجع البشرية (chrF بزيادة 4 إلى 7) وفي سياق الحوار، وأبطأ نحو مرتين، ونحو 0.9 GB من الذاكرة أثناء الترجمة. لا يُحمَّل مع النموذج الخفيف معًا."), state, bar, h("div", { className: "row" }, get, del), h("label", { className: "chk" }, pick, " " + (en ? "Use it for translation" : "استخدمه في الترجمة")));
}

function asrCard(item, video) {
  const langs = [["ar", "العربية"], ["en", "English"], ["fr", "Français"], ["es", "Español"], ["de", "Deutsch"], ["it", "Italiano"], ["tr", "Türkçe"], ["ru", "Русский"], ["ja", "日本語"], ["zh", "中文"]];
  const lang = h("select", {}, h("option", { value: "" }, t("auto")), ...langs.map(([v, l]) => h("option", { value: v }, l)));
  const toEn = h("input", { type: "checkbox" });
  const btn = h("button", { className: "primary", onclick: async () => {
    if (item.cues.length && !confirm(t("replace_subs"))) return;
    btn.disabled = true;
    const id = "asr" + Date.now(), ctl = new AbortController(), job = { title: t("asr_job") + " · " + item.name, p: 0, abort: ctl };
    local.set(id, job); toast(t("working"));
    let stage = "read"; const usesSmall = !!asrModel().model; if (usesSmall) trial.on();
    try {
      await room(asrWorker ? 0 : usesSmall ? 700 : 300, id, ctl, job);
      const { extract } = await import("./audio.js"), file = await store.file(item), total = video.duration || 0, STEP = 60, cues = [], t0 = performance.now();
      if (!(total > 0)) throw new Error(t("pick_range"));
      asrWorker ||= new Worker("asrworker.js", { type: "module" });
      ctl.signal.addEventListener("abort", () => { asrWorker?.terminate(); asrWorker = null; });
      // a transcription that was cut short (page closed, battery, error) keeps what it had: the next run offers to continue from there
      let from0 = 0;
      if (item.asr && item.asr.at > 0 && item.asr.at < total - 1 && confirm((document.documentElement.lang === "en" ? "Continue the interrupted transcription from " : "استئناف التفريغ المتوقف من الدقيقة ") + (item.asr.at / 60).toFixed(1) + (document.documentElement.lang === "en" ? " min?" : "؟"))) { from0 = item.asr.at; cues.push(...item.asr.cues); }
      for (let at = from0; at < total - 1; at += STEP) {
        if (ctl.signal.aborted) throw new DOMException("cancelled", "AbortError");
        stage = "decode";
        const got = await extract(file, at, Math.min(STEP, total - at), { onStage: s => { stage = s; } }), audio = toMono16k(got.channels);
        stage = "process";
        const w = asrWorker, res = await new Promise((ok, bad) => {
          ctl.signal.addEventListener("abort", () => bad(new DOMException("cancelled", "AbortError")), { once: true });
          w.onerror = e => bad(new Error(e.message || "worker"));
          w.onmessage = ({ data: m }) => {
            if (m.type === "log") log(m.stage, m.message, m.data);
            else if (m.type === "stage") { stage = m.stage; job.stage = m.stage; paintTasks(); }
            else if (m.type === "done") ok(m);
            else if (m.type === "error") bad(Object.assign(new Error(m.message), { stage: m.stage }));
          };
          w.postMessage({ type: "asr", id, audio, offset: at, lang: lang.value || null, task: toEn.checked ? "translate" : "transcribe", ...asrModel() }, [audio.buffer]);
        });
        cues.push(...res.cues); item.asr = { at: at + STEP, cues: cues.slice() }; await store.put(item).catch(() => {});
        job.p = Math.min(1, (at + STEP) / total); job.stage = "process";
        job.eta = (performance.now() - t0) / 1000 / job.p * (1 - job.p); paintTasks();
      }
      const clean = cues.filter((c, i) => !(i >= 2 && c.text === cues[i - 1].text && c.text === cues[i - 2].text));   // a repeating loop on silence is dropped
      item.cues = clean.sort((x, y) => x.start - y.start); delete item.asr; await store.put(item);
      job.done = true; log("process", "asr done", { cues: clean.length, seconds: +((performance.now() - t0) / 1000).toFixed(1), audio: Math.round(total) });
      toast(t("loaded_n").replace("{n}", clean.length));
    } catch (e) {
      const st = e.stage || stage; logError(st, e);
      job.error = e.name === "AbortError" ? t("cancelled") : `${t("fail_at")} «${t("stage_" + st)}»: ${String(e.message || e).slice(0, 140)}`; toast(job.error);
    } finally { if (usesSmall) { trial.off(); asrWorker?.terminate(); asrWorker = null; } btn.disabled = false; paintTasks(); }   // Small is released when the job ends
  } }, t("asr_run"));
  return card(h("h2", {}, t("asr_title")), dim(t("asr_note")), h("div", { className: "row" }, lang, h("label", { className: "chk" }, toEn, " " + t("asr_to_en"))), h("div", { className: "row" }, btn));
}

// ---- translation on this device: sentences are joined from the recognised pieces, translated as a whole (context), then cut back
// onto the original timings in proportion to the source words. English -> Arabic only (opus-mt-en-ar, int8).
function sentenceUnits(cues) {
  const units = []; let cur = [];
  cues.forEach((c, i) => {
    if (cur.length && (cur.length >= 4 || c.start - cues[cur[cur.length - 1]].end > 1)) { units.push(cur); cur = []; }
    cur.push(i);
    if (/[.!?…؟。！？](["')\]」』])*$/.test(c.text.trim()) && !/(?:Mr|Mrs|Ms|Dr|Prof)\.$/i.test(c.text.trim())) { units.push(cur); cur = []; }
  });
  if (cur.length) units.push(cur);
  return units;
}
function splitByWeight(text, weights) {
  if (weights.length === 1) return [text];
  const words = text.split(/\s+/).filter(Boolean), total = weights.reduce((a, b) => a + b, 0) || 1, out = []; let from = 0, acc = 0;
  weights.forEach((w, k) => {
    acc += w;
    const to = k === weights.length - 1 ? words.length : Math.max(from + 1, Math.min(words.length - (weights.length - k - 1), Math.round(words.length * acc / total)));
    out.push(words.slice(from, to).join(" ")); from = to;
  });
  return out;
}
// source language of a transcript, from the text itself: Japanese by script, Italian/English by common words (null = English or unknown)
const IT_W = new Set("il lo la le gli un una che di è non per sono ho ma con del della questo questa anche come più mi ti si cosa fare molto perché quando dove siamo hai ha era essere tutto niente ciao grazie".split(" "));
const EN_W = new Set("the and is are was you that this with for have not what but they his her from there will would about just it's i'm don't".split(" "));
function detectSrc(cues) {
  const s = cues.map(c => c.orig ?? c.text).join(" "), n = s.replace(/\s/g, "").length || 1;
  if ((s.match(/[぀-ヿ一-鿿]/g) || []).length > 0.2 * n) return "ja";
  if ((s.match(/[؀-ۿ]/g) || []).length > 0.5 * n) return "ar";
  const w = s.toLowerCase().match(/[a-zàèéìòù']+/g) || [], it = w.filter(x => IT_W.has(x)).length, en = w.filter(x => EN_W.has(x)).length;
  return it >= 3 && it > en * 1.2 ? "it" : null;
}
function mtCard(item) {
  const btn = h("button", { className: "primary", onclick: async () => {
    if (!item.cues.length) return toast(t("no_cues_mt"));
    const srcLang = detectSrc(item.cues); if (srcLang === "ar") return toast(document.documentElement.lang === "en" ? "The text is already Arabic" : "النص عربي أصلًا");
    btn.disabled = true;
    const id = "mt" + Date.now(), ctl = new AbortController(), job = { title: t("mt_job") + " · " + item.name, p: 0, abort: ctl };
    local.set(id, job); toast(t("working"));
    let stage = "model";
    try {
      // high-quality model: only when downloaded and switched on, and only if it fits (the light model is the fallback)
      let big = localStorage.getItem("pf.mtbig") === "1" && await (await import("./mtbig.js")).have();
      if (big) { const mem = await import("./memguard.js"), g = await mem.check(900, heldMB()); if (!g.ok) { big = false; toast(t("mem_low").replace("{u}", g.used).replace("{l}", g.limit)); } }
      asrWorker ||= new Worker("asrworker.js", { type: "module" });
      ctl.signal.addEventListener("abort", () => { asrWorker?.terminate(); asrWorker = null; });
      // numbers are swapped for [1], [2]... before translating and put back afterwards: the small model otherwise rewrites them ("9.30" -> "30/9")
      const units = sentenceUnits(item.cues), nums = [], texts = units.map((u, k) => {
        nums[k] = []; return u.map(i => (item.cues[i].orig ?? item.cues[i].text)).join(" ").replace(/\d+(?:[.,:]\d+)*/g, m => `[${nums[k].push(m)}]`);
      });
      const t0 = performance.now(), w = asrWorker;
      const res = await new Promise((ok, bad) => {
        ctl.signal.addEventListener("abort", () => bad(new DOMException("cancelled", "AbortError")), { once: true });
        w.onerror = e => bad(new Error(e.message || "worker"));
        w.onmessage = ({ data: m }) => {
          if (m.type === "log") log(m.stage, m.message, m.data);
          else if (m.type === "stage") { stage = m.stage; job.stage = m.stage; paintTasks(); }
          else if (m.type === "dl") { const f = Math.min(1, m.n / m.total), el = (performance.now() - t0) / 1000; job.stage = "model"; job.p = 0.1 * f; job.eta = f > 0.02 ? el / f * (1 - f) : 0; paintTasks(); }   // first-time download of the extra translation model
          else if (m.type === "progress") { job.p = m.p; job.eta = (performance.now() - t0) / 1000 / Math.max(m.p, 0.01) * (1 - m.p); paintTasks(); }
          else if (m.type === "mt-done") ok(m.texts);
          else if (m.type === "error") bad(Object.assign(new Error(m.message), { stage: m.stage }));
        };
        w.postMessage({ type: "mt", id, texts, big, pivot: srcLang === "ja" || srcLang === "it" ? srcLang : null });
      });
      units.forEach((u, k) => {
        if (!res[k]) return;                                            // the model failed or looped on this sentence: the source text stays
        let tr = res[k]; const lost = [];
        nums[k].forEach((n, j) => { const tag = `[${j + 1}]`; if (tr.includes(tag)) tr = tr.split(tag).join(n); else lost.push(n); });
        if (lost.length) tr += ` (${lost.join(" ")})`;                 // a number the model dropped is never lost
        const parts = splitByWeight(tr, u.map(i => Math.max(1, (item.cues[i].orig ?? item.cues[i].text).length)));
        u.forEach((i, j) => { const c = item.cues[i]; c.orig ??= c.text; c.text = parts[j] || c.orig; });
      });
      await store.put(item); job.done = true; log("process", "mt done", { units: units.length, seconds: +((performance.now() - t0) / 1000).toFixed(1) });
      toast(t("loaded_n").replace("{n}", item.cues.length));
    } catch (e) {
      const st = e.stage || stage; logError(st, e);
      job.error = e.name === "AbortError" ? t("cancelled") : `${t("fail_at")} «${t("stage_" + st)}»: ${String(e.message || e).slice(0, 140)}`; toast(job.error);
    } finally { btn.disabled = false; paintTasks(); }
  } }, t("mt_run"));
  const back = h("button", { onclick: async () => { for (const c of item.cues) if (c.orig !== undefined) { c.text = c.orig; delete c.orig; } await store.put(item); toast(t("done")); } }, t("mt_back"));
  return card(h("h2", {}, t("mt_title")), dim(t("mt_note")), h("div", { className: "row" }, btn, back));
}

// ---- music removal on this device (Bandit v2 through onnxruntime-web): short clips
const workers = [];
// A/B listening: the original (the video) and the processed clip play together, one is muted; switching keeps the position
function abBox(video, url, from, seconds) {
  const proc = new Audio(url); let side = "proc", iv = 0;
  const bA = h("button", { onclick: () => { side = "orig"; apply(); } }, t("ab_orig")), bB = h("button", { onclick: () => { side = "proc"; apply(); } }, t("ab_proc"));
  const apply = () => { video.muted = side === "proc"; proc.muted = side !== "proc"; bA.className = side === "orig" ? "primary" : ""; bB.className = side === "proc" ? "primary" : ""; };
  const stop = () => { clearInterval(iv); video.pause(); proc.pause(); video.muted = false; };
  const play = h("button", { onclick: async () => {
    stop(); video.currentTime = from; proc.currentTime = 0; apply();
    await Promise.all([video.play(), proc.play()]);
    iv = setInterval(() => {
      if (video.paused || video.currentTime > from + seconds) return stop();
      if (Math.abs(proc.currentTime - (video.currentTime - from)) > 0.08) proc.currentTime = video.currentTime - from;
    }, 250);
  } }, "▶ " + t("ab_play"));
  apply();
  return h("div", { className: "row" }, play, bA, bB);
}

// engine by measurement: every finished run stores seconds per 4 s window for the engine used; once both are known the faster wins.
// Before that: WebGPU (GRU on our own kernels, measured 1.2 s/window on the test PC) when a GPU adapter is really there, else threaded or single-thread wasm.
// Shared by the clip test and the Studio, so a browser that has navigator.gpu but no usable adapter falls back to wasm in both.
async function pickEngine() {
  const caps = await probe();
  let speed = {}; try { speed = JSON.parse(localStorage.getItem("pf.speed") || "{}"); } catch {}
  const cpuOk = caps.wasm && (caps.threads || !caps.webgpu);
  const ep = caps.webgpu && cpuOk && speed.webgpu && speed.wasm ? (speed.webgpu <= speed.wasm ? "webgpu" : "wasm") : caps.webgpu ? "webgpu" : caps.wasm ? "wasm" : null;
  return { caps, speed, ep };
}

async function deviceCard(item, video) {
  const { caps, speed, ep } = await pickEngine();
  const secs = h("select", {}, ...(caps.mobile ? [10] : [10, 20, 30]).map(v => h("option", { value: v }, `${v} ${t("sec")}`)));
  const result = h("div");
  // honest time estimate from this device's own last measurement (seconds of work per 4 s of stereo audio); none until one run has finished
  const est = dim(""), estPaint = () => {
    const per = speed[ep]; if (!per) { est.textContent = ""; return; }
    const work = +secs.value / 4 * per * 2, x = work / +secs.value, en = document.documentElement.lang === "en", m = Math.round(x * 60);
    est.textContent = en ? `Last measured on this device: ${secs.value} s of audio takes about ${Math.round(work)} s` + (x > 1 ? ` (${x.toFixed(1)}× slower than real time; one hour of film would take about ${m} min)` : "") : `آخر قياس على هذا الجهاز: ${secs.value} ثانية صوت تستغرق نحو ${Math.round(work)} ثانية` + (x > 1 ? ` (أبطأ ${x.toFixed(1)}× من الزمن الحقيقي؛ ساعة فيلم تحتاج نحو ${m} دقيقة)` : "");
  };
  secs.onchange = estPaint; estPaint();
  const tierBox = dim(""), tierPaint = () => {
    const ti = engineTier(ep), en = document.documentElement.lang === "en"; if (!ti) { tierBox.textContent = ""; return; }
    tierBox.textContent = ti.tier === 1 ? (en ? `Device class 1: ${ti.rtf}× real time. Whole files can be processed here.` : `مستوى الجهاز 1: ${ti.rtf}× من الزمن الحقيقي. يمكن معالجة ملفات كاملة هنا.`)
      : ti.tier === 2 ? (en ? `Device class 2: ${ti.rtf}× real time. Long files take longer than the film: keep the page open, or process them on the computer.` : `مستوى الجهاز 2: ${ti.rtf}× من الزمن الحقيقي. الملفات الطويلة تستغرق أطول من الفيلم: أبقِ الصفحة مفتوحة أو عالجها على الكمبيوتر.`)
      : (en ? `Device class 3: ${ti.rtf}× real time. Use short clips here (up to 30 s); process whole films with PureFlash on the computer.` : `مستوى الجهاز 3: ${ti.rtf}× من الزمن الحقيقي. استخدم هنا مقاطع قصيرة (حتى 30 ثانية)؛ عالج الأفلام الكاملة ببرنامج PureFlash على الكمبيوتر.`);
  };
  tierPaint();
  const run = h("button", { className: "primary", disabled: !ep, onclick: async () => {
    run.disabled = true; result.replaceChildren();
    const id = "ai" + Date.now(), ctl = new AbortController(), job = { title: t("ondev_job") + " · " + item.name, p: 0, abort: ctl };
    local.set(id, job); toast(t("ondev_loading"));
    let stage = "read";
    try {
      await room(workers.length ? 0 : 800, id, ctl, job);
      const ai = await import("./ai.js"), { extract } = await import("./audio.js");
      log("process", "start", { name: item.name, size: item.size, at: +video.currentTime.toFixed(1), secs: +secs.value, ep });
      const startAt = video.currentTime, got = await extract(await store.file(item), startAt, +secs.value, { onStage: s => { stage = s; } });
      const chans = got.channels, seconds = chans[0].length / 48000, nch = chans.length;
      stage = "model";
      const N = 1;   // measured: a second GPU pipeline adds <10% once the GPU is the limit, for twice the memory
      while (workers.length < N) workers.push(new Worker("aiworker.js", { type: "module" }));
      const tRun = performance.now(), prog = new Array(N).fill(0), loaded = new Array(N).fill(0);
      ctl.signal.addEventListener("abort", () => workers.forEach(w => w.postMessage({ type: "cancel" })));
      const parts = await Promise.all(workers.slice(0, N).map((w, k) => new Promise((ok, bad) => {
        w.onerror = e => { workers.length = 0; bad(Object.assign(new Error(e.message || "worker"), { stage })); };
        w.onmessage = ({ data: m }) => {
          if (m.type === "log") log(m.stage, m.message, m.data);
          else if (m.type === "stage") { stage = m.stage; job.stage = stage; }
          else if (m.type === "bytes") { loaded[k] = m.n; job.p = Math.min(0.05, loaded.reduce((x, y) => x + y, 0) / 3e9 / N); paintTasks(); }
          else if (m.type === "progress") { prog[k] = m.p; const p = prog.reduce((x, y) => x + y, 0) / N; job.p = 0.05 + p * 0.95; job.eta = (performance.now() - tRun) / Math.max(p, 0.01) * (1 - p) / 1000; paintTasks(); }
          else if (m.type === "done") ok(m);
          else if (m.type === "error") bad(Object.assign(new Error(m.message), { stage: m.stage, name: m.name }));
        };
        const copy = N === 1 ? chans : chans.map(c => c.slice());
        w.postMessage({ type: "run", ep, tune: tuneChoice(), window: Math.round(caps.winSec * 48000), shard: N > 1 ? { k, n: N } : undefined, channels: copy }, copy.map(c => c.buffer));
      })));
      let clean;
      if (N === 1) clean = { channels: parts[0].channels, took: parts[0].took };
      else {
        const len = parts[0].raw.sum[0].length;
        clean = { took: Math.max(...parts.map(p => p.took)), channels: parts[0].raw.sum.map((_, c) => {
          const out = new Float32Array(len);
          for (let n = 0; n < len; n++) { let s = 0, wgt = 0; for (const p of parts) { s += p.raw.sum[c][n]; wgt += p.raw.weight[c][n]; } out[n] = wgt > 0 ? s / wgt : 0; }
          return out; }) };
      }
      const took = clean.took, perWin = took / (nch * Math.max(1, seconds / 4));   // seconds of work per 4 s of audio per channel, whatever the window size
      speed[ep] = +perWin.toFixed(2); localStorage.setItem("pf.speed", JSON.stringify(speed)); estPaint(); tierPaint();
      const blob = ai.wav(clean.channels), url = URL.createObjectURL(blob);
      log("process", "done", { seconds, took: +took.toFixed(1), ep });
      job.done = true; paintTasks();
      result.replaceChildren(h("audio", { src: url, controls: true }), abBox(video, url, startAt, seconds), dim(`${seconds.toFixed(0)} ${t("sec")} → ${took.toFixed(0)} ${t("sec")} · ${ep}`),
        h("button", { onclick: () => download(blob, `${base(item.name)} no-music.wav`) }, "WAV ↓"));
    } catch (e) {
      const st = e.stage || stage;
      logError(st, e);
      job.error = e.name === "AbortError" ? t("cancelled") : `${t("fail_at")} «${t("stage_" + st)}»: ${String(e.message || e).slice(0, 140)}`;
      toast(job.error);
    } finally { run.disabled = false; paintTasks(); }
  } });
  return card(h("h2", {}, t("on_device")), dim(ep ? `${t("engine_is")} ${ep}` : t("no_engine")),
    h("div", { className: "row" }, secs, run.appendChild(document.createTextNode(t("ondev_run"))) && run), est, tierBox, result,
    caps.mobile ? h("p", { className: "bad" }, document.documentElement.lang === "en" ? "Experimental on phones: measured on an iPhone 13, 10 s of audio took about 2 minutes (0.08× real time). Not meant for whole films: use the computer for those." : "تجريبي على الهواتف: على iPhone 13 استغرقت معالجة 10 ثوانٍ نحو دقيقتين (0.08× من الزمن الحقيقي). غير مخصص للأفلام الكاملة: استخدم الكمبيوتر لها.") : null,
    dim(t("ondev_note")), !caps.threads && ep === "wasm" ? dim(t("single_thread")) : "");
}

async function upload(item) {
  const file = await store.file(item);
  const job = { title: t("sending") + " · " + item.name, p: 0 };
  local.set("up" + item.id, job);
  const name = /\.[a-z0-9]{2,4}$/i.test(item.name) ? item.name : item.name + (item.type.startsWith("audio") ? ".m4a" : ".mp4");
  return new Promise((ok, bad) => {
    const x = new XMLHttpRequest();
    x.open("POST", "api/upload?name=" + encodeURIComponent(name));
    x.upload.onprogress = e => { job.p = e.loaded / e.total; paintTasks(); };
    x.onload = () => {
      const r = JSON.parse(x.responseText || "{}");
      if (x.status === 200) { job.done = true; paintTasks(); ok(r); } else { job.error = r.error; paintTasks(); bad(new Error(r.error)); }
    };
    x.onerror = () => { job.error = t("lost"); paintTasks(); bad(new Error(t("lost"))); };
    job.abort = { abort: () => { x.abort(); job.error = t("cancelled"); paintTasks(); } };
    x.send(file);
  });
}

async function pcCard(item, video, localUrl, redraw) {
  let items = [], status = {};
  try { [items, status] = await Promise.all([api("items"), api("status")]); }
  catch { await hello(); return card(dim(t("lost"))); }
  const remote = items.find(i => i.id === item.remote);
  const rows = [h("h2", {}, t("pc_engine")), dim(`${t("pc_free")} ${size(status.free)}`)];
  if (!remote) {
    rows.push(h("button", { className: "primary", onclick: async e => {
      e.currentTarget.disabled = true;
      try { item.remote = (await upload(item)).id; await store.put(item); } catch (err) { toast(err.message); }
      redraw();
    } }, t("send_pc")), dim(t("send_note")));
    return card(...rows);
  }
  const start = body => async () => {
    try { const r = await post("job", { item: remote.id, ...body }); toast(r.cached ? t("already") : t("queued")); if (!r.cached) location.hash = "#tasks"; else redraw(); }
    catch (e) { toast(e.message); }
  };
  rows.push(h("div", { className: "row" },
    h("button", { disabled: !status.separation, className: remote.stems ? "" : "primary", onclick: start({ kind: "separate" }) }, t("remove_music")),
    h("button", { disabled: !status.subtitles || !status.translation, onclick: start({ kind: "subtitles", target: "ar" }) }, t("translate_ar"))));
  if (remote.subtitles) rows.push(h("button", { onclick: async () => {
    const text = await (await fetch(`api/item/${remote.id}/subtitles.srt`)).text();
    item.cues = parse(text); await store.put(item); toast(t("loaded_n").replace("{n}", item.cues.length)); render();
  } }, t("bring_subs")));
  if (remote.stems) rows.push(h("div", { className: "row" },
    h("button", { onclick: start({ kind: "export" }) }, t("make_video")),
    h("button", { onclick: start({ kind: "export", audio: true }) }, t("make_audio"))));
  const results = items.filter(i => i.parent === remote.id);
  const play = (src, label) => h("button", { onclick: e => {
    const at = video.currentTime, playing = !video.paused;
    video.src = src; video.currentTime = at; if (playing) video.play();
    toast(label);
  } }, label);
  for (const r of results) rows.push(h("div", { className: "item" }, h("span", { className: "name" }, h("bdi", {}, r.title)),
    play(`api/item/${r.id}/file`, t("processed")), h("a", { className: "btn", href: `api/item/${r.id}/file?download=1`, download: "" }, "↓")));
  if (results.length) rows.push(play(localUrl, t("original")));
  if (!remote.stems) rows.push(dim(t("pc_flow")));
  return card(...rows);
}

// ------------------------------------------------------------ tasks
async function tasksPage() {
  const list = h("div", { id: "tasklist" });
  setTimeout(paintTasks, 0);
  return [h("h1", {}, t("tasks")), list];
}

async function paintTasks() {
  const list = $("#tasklist");
  if (!list) return;
  const downloads = dl.list().map(j => card(h("div", { className: "row" }, h("span", { className: "grow" }, h("bdi", {}, j.name)),
    h("span", { className: j.state === "error" ? "bad" : "dim" }, j.state === "error" ? t("dl_err_" + j.error) : t("dl_" + j.state) + (j.total ? " " + Math.round(100 * j.done / j.total) + "%" : "") + (j.speed ? " · " + fmtSpeed(j.speed) : "")),
    j.state === "running" || j.state === "queued" ? h("button", { onclick: () => dl.pause(j.id) }, t("dl_pause")) : h("button", { onclick: () => dl.resume(j.id) }, t("dl_resume")), h("button", { onclick: () => dl.cancel(j.id) }, t("cancel"))),
    h("progress", { max: 1, value: j.total ? j.done / j.total : 0 })));
  const mine = [...local.entries()].reverse().map(([id, j]) => card(
    h("div", { className: "row" }, h("span", { className: "grow" }, h("bdi", {}, j.title)),
      h("span", { className: j.error ? "bad" : j.done ? "ok" : "dim" }, j.error || (j.done ? t("done") : (j.stage ? t("stage_" + j.stage) + " · " : "") + Math.round(j.p * 100) + "%" + (j.eta ? ` · ${t("left")} ${clock(j.eta)}` : ""))),
      !j.done && !j.error && j.abort ? h("button", { onclick: () => j.abort.abort() }, t("cancel")) : null),
    h("progress", { max: 1, value: j.done ? 1 : j.p || 0 })));
  let theirs = [];
  if (bridge.paired) {
    try {
      theirs = (await api("jobs")).reverse().slice(0, 20).map(j => {
        const act = a => h("button", { onclick: async () => { await post(`job/${j.id}/${a}`, {}); paintTasks(); } }, t(a));
        const eta = j.eta ? ` · ${t("left")} ${clock(j.eta)}` : "";
        const speed = j.speed_x ? ` · ${j.speed_x.toFixed(1)}×` : "";
        return card(h("div", { className: "row" }, h("span", { className: "grow" }, h("bdi", {}, `${t("job_" + j.type)} · ${j.title}`)),
          h("span", { className: j.status === "failed" ? "bad" : j.status === "done" ? "ok" : "dim" },
            `${t("st_" + j.status)}${j.status === "running" ? ` ${Math.round(j.progress * 100)}%${speed}${eta}` : j.code ? ` (${j.code})` : ""}`),
          ["running", "queued", "paused"].includes(j.status) ? act("cancel") : null,
          ["paused", "failed", "cancelled"].includes(j.status) ? act("resume") : null),
          h("progress", { max: 1, value: j.progress || 0 }));
      });
    } catch { await hello(); }
  }
  list.replaceChildren(...(mine.length || theirs.length || downloads.length ? [...downloads, ...theirs, ...mine] : [card(dim(t("no_tasks")))]));
}

function pairBox() {
  const code = h("input", { inputMode: "numeric", maxLength: 6, className: "grow", dir: "ltr", placeholder: "000000" });
  return h("div", {}, dim(t("pair_note")), h("div", { className: "row" }, code, h("button", { className: "primary", onclick: async () => {
    try { await post("pair", { code: code.value }); await hello(); render(); } catch { toast(t("wrong_code")); }
  } }, t("pair"))));
}

// ------------------------------------------------------------ settings and device report
function tempBox(space) {
  const out = h("p", { className: "dim" }), btn = h("button", {}, t("tmp_clean"));
  btn.onclick = async () => {
    const o = await store.orphans(); if (!o.files.length) return (out.textContent = t("tmp_none"));
    out.textContent = `${o.files.length} · ${size(o.bytes)}`;
    if (!confirm(t("tmp_confirm").replace("{n}", o.files.length).replace("{s}", size(o.bytes)))) return;
    await store.purgeOrphans(o.files); out.textContent = t("done"); store.room().then(r => { if (r) space.textContent = `${t("used")} ${size(r.used)} / ${size(r.quota)}`; });
  };
  return h("div", {}, h("div", { className: "row" }, btn), out);
}
async function settings() {
  const theme = h("select", { value: "", onchange: e => { localStorage.setItem("pf.theme", e.target.value); location.reload(); } },
    ...["system", "dark", "light"].map(v => h("option", { value: v }, t("theme_" + v))));
  theme.value = localStorage.getItem("pf.theme") || "system";
  const language = h("select", { onchange: e => { setLang(e.target.value); location.reload(); } }, h("option", { value: "ar" }, "العربية"), h("option", { value: "en" }, "English"));
  language.value = lang();
  const report = h("table"), check = h("p", { className: "dim" }), space = h("p", { className: "dim" });
  probe().then(r => {
    const yes = v => h("td", { className: v ? "ok" : "bad" }, v ? "✓" : "✕");
    report.replaceChildren(...["secure", "webgpu", "wasm", "simd", "threads", "webcodecs", "opfs", "serviceWorker", "recorder"]
      .map(k => h("tr", {}, h("td", {}, t("cap_" + k)), yes(r[k]))),
      h("tr", {}, h("td", {}, t("cap_cores")), h("td", { dir: "ltr" }, `${r.cores}${r.memoryHint ? ` · ≥${r.memoryHint} GB` : ""}`)),
      h("tr", {}, h("td", {}, t("cap_win")), h("td", { dir: "ltr" }, `${r.winSec} s`)),
      h("tr", {}, h("td", {}, t("cap_engine")), h("td", { dir: "ltr" }, r.engine + (r.webgpu ? ` · buffer ${size(r.gpuBuffer)}${r.gpuF16 ? " · f16" : ""}` : ""))));
  });
  store.room().then(r => { space.textContent = r ? `${t("used")} ${size(r.used)} / ${size(r.quota)}` : t("unknown"); });
  return [h("h1", {}, t("settings")),
    card(h("div", { className: "row" }, h("span", { className: "grow" }, t("theme")), theme), h("div", { className: "row" }, h("span", { className: "grow" }, t("language")), language)),
    bridge.there ? card(h("h2", {}, t("pc_engine")), bridge.paired ? h("p", { className: "ok" }, t("badge_pc")) : pairBox()) : null,
    modelsCard(),
    card(h("h2", {}, t("storage")), space, dim(t("storage_note")), tempBox(space)),
    card(h("h2", {}, t("device")), report,
      h("button", { onclick: async () => {
        check.textContent = t("working");
        try { const r = await checkSTFT(); check.textContent = `STFT: ${t("max_error")} ${r.worst.toExponential(1)} · ${t("round_trip")} ${r.roundTripDb.toFixed(0)} dB · ${r.ms.toFixed(0)} ms`; }
        catch (e) { check.textContent = String(e.message || e); }
      } }, t("run_check")), check),
    speedCard(),
    card(h("h2", {}, lang() === "en" ? "Device diagnostics" : "تشخيص الجهاز"), dim(lang() === "en" ? "Measure WebGPU, memory and speed on this device without downloading the models; compare before and after a system update." : "قياس WebGPU والذاكرة والسرعة على هذا الجهاز دون تنزيل النماذج، ومقارنته قبل التحديث وبعده."), h("a", { href: "#diag", className: "btn" }, lang() === "en" ? "Open" : "فتح")),
    winCard(),
    mtBigCard(),
    diagCard(),
    card(h("h2", {}, t("privacy")), dim(t("privacy_note")), h("a", { href: "licenses.html", className: "dim" }, t("licences"))),
    card(h("h2", {}, document.documentElement.lang === "en" ? "Device check" : "فحص الجهاز"), dim(document.documentElement.lang === "en" ? "Runs every compatibility test (export, audio encoder, storage, speed) and gives one report." : "يشغّل كل اختبارات التوافق (التصدير، ترميز الصوت، التخزين، السرعة) ويعطيك تقريرًا واحدًا."), h("a", { href: "phonetest.html", className: "btn" }, document.documentElement.lang === "en" ? "Open device check" : "فتح فحص الجهاز"))];
}

// separation window: automatic (4 s, or 2 s on phones and 4 GB devices) or forced; shorter windows need about half the GPU memory
function winCard() {
  const en = lang() === "en", cur = localStorage.getItem("pf.win") || "auto";
  const sel = h("select", { onchange: () => { sel.value === "auto" ? localStorage.removeItem("pf.win") : localStorage.setItem("pf.win", sel.value); toast(en ? "Saved: applies to the next removal" : "تم الحفظ: يسري على الإزالة التالية"); } },
    ...[["auto", en ? "Automatic (recommended)" : "تلقائي (موصى به)"], ["2", en ? "2 s: least memory" : "2 ثانية: أقل ذاكرة"], ["3", en ? "3 s" : "3 ثوانٍ"], ["4", en ? "4 s: the original setting" : "4 ثوانٍ: الإعداد الأصلي"]].map(([v, l]) => h("option", { value: v, selected: v === cur }, l)));
  return card(h("h2", {}, en ? "Music removal window" : "نافذة إزالة الموسيقى"), dim(en ? "Shorter windows use about half the graphics memory (4 s about 1.1 GB, 2 s about 0.6 GB on the test PC) so phones do not run out; changing it affects only the next removal." : "النوافذ الأقصر تستهلك نحو نصف ذاكرة الرسوميات (4 ثوانٍ نحو 1.1 GB و2 ثانية نحو 0.6 GB على كمبيوتر الاختبار) كي لا تنفد ذاكرة الجوال. التغيير يخص الإزالة التالية فقط."), sel);
}

// measures this device: one 4 s window per engine (the second run, after warm-up); the faster engine is used from then on
function speedCard() {
  const out = h("p", { className: "dim", dir: "ltr" });
  const show = () => { const s = JSON.parse(localStorage.getItem("pf.speed") || "{}"); out.textContent = Object.entries(s).map(([k, v]) => `${k}: ${v} s / 4 s`).join("  ·  "); };
  show();
  const btn = h("button", { onclick: async () => {
    btn.disabled = true; const caps = await probe(), speed = {};
    const sr = 48000, ch = new Float32Array(4 * sr);
    for (let i = 0; i < ch.length; i++) { const x = i / sr; ch[i] = 0.2 * Math.sin(2 * Math.PI * 220 * x) + 0.15 * Math.sin(2 * Math.PI * 330 * x) + (Math.sin(2 * Math.PI * 3 * x) > 0.3 ? 0.2 * Math.sin(2 * Math.PI * (150 + 60 * Math.sin(2 * Math.PI * 2 * x)) * x) : 0); }
    for (const ep of [caps.webgpu && "webgpu", caps.wasm && (caps.threads || !caps.webgpu) && "wasm"].filter(Boolean)) {
      out.textContent = `${t("working")} ${ep}…`;
      const w = new Worker("aiworker.js", { type: "module" });
      const run = () => new Promise((ok, bad) => { w.onmessage = ({ data: m }) => { if (m.type === "done") ok(m.took); if (m.type === "error") bad(new Error(m.message)); if (m.type === "log") log(m.stage, m.message, m.data); }; w.postMessage({ type: "run", ep, window: Math.round(caps.winSec * 48000), channels: [ch.slice()] }); });
      try { await run(); speed[ep] = +(await run()).toFixed(2); } catch (e) { logError("process", e); }
      w.terminate();
    }
    if (Object.keys(speed).length) localStorage.setItem("pf.speed", JSON.stringify(speed));
    show(); btn.disabled = false;
  } }, t("measure"));
  return card(h("h2", {}, t("speed")), dim(t("speed_note")), btn, out);
}

// the log is plain text kept on the device: copy it and send it when something fails
function diagCard() {
  const box = h("textarea", { readOnly: true, rows: 8, dir: "ltr", className: "grow" });
  const fill = () => { box.value = dump(); };
  fill();
  return card(h("h2", {}, t("diag")), dim(`${t("version")}: ${self.PF_VERSION || "?"}`), dim(t("diag_note")), box,
    h("div", { className: "row" },
      h("button", { className: "primary", onclick: async () => {
        fill();
        try { await navigator.clipboard.writeText(box.value); toast(t("copied")); }
        catch { box.focus(); box.select(); box.setSelectionRange(0, box.value.length); toast(t("copy_manual")); }
      } }, t("copy_log")),
      h("button", { onclick: () => { clear(); fill(); } }, t("clear_log")),
      h("button", { onclick: async () => {
        for (const k of await caches.keys()) await caches.delete(k);
        for (const r of await navigator.serviceWorker.getRegistrations()) await r.unregister();
        location.reload();
      } }, t("refresh_app"))));
}

// music removal for one editor clip: the range is cut into 90 s pieces with 1 s margins (cropped afterwards), run on the GPU/WASM engine, and kept as a library sound.
// Neighbouring pieces are blended over their first half second (both are estimates of the same sound), so no click is left at the joins.
async function runClean(it, c) {
  const { extract } = await import("./audio.js"), file = await store.file(it), { caps, ep } = await pickEngine();
  if (!ep) throw new Error(t("no_engine"));
  const id = "clean" + Date.now(), ctl = new AbortController(), job = { title: t("job_separate") + " · " + it.name, p: 0, abort: ctl };
  local.set(id, job); paintTasks();
  const PIECE = 90, M = 1, FADE = 24000, total = Math.max(1, Math.round((c.to - c.from) * 48000)), t0 = performance.now();
  try {
    await room(workers.length ? 0 : 800, id, ctl, job);
    while (workers.length < 1) workers.push(new Worker("aiworker.js", { type: "module" }));
    const w = workers[0];
    ctl.signal.addEventListener("abort", () => w.postMessage({ type: "cancel" }));
    // the WAV is written while it is produced (header first, then 16-bit pieces): a film-length result never sits in memory
    const hdr = new DataView(new ArrayBuffer(44)), put = (o, s) => [...s].forEach((ch, i) => hdr.setUint8(o + i, ch.charCodeAt(0)));
    put(0, "RIFF"); hdr.setUint32(4, 36 + total * 4, true); put(8, "WAVEfmt "); hdr.setUint32(16, 16, true); hdr.setUint16(20, 1, true); hdr.setUint16(22, 2, true); hdr.setUint32(24, 48000, true); hdr.setUint32(28, 192000, true); hdr.setUint16(32, 4, true); hdr.setUint16(34, 16, true); put(36, "data"); hdr.setUint32(40, total * 4, true);
    let a = c.from, written = 0, started = false, tail = null;   // tail: the previous piece's result just after its end, per channel
    const body = new ReadableStream({ async pull(ctrl) {
      if (ctl.signal.aborted) throw new DOMException("cancelled", "AbortError");
      if (!started) { started = true; ctrl.enqueue(new Uint8Array(hdr.buffer)); return; }
      if (written >= total) return ctrl.close();
      const b = Math.min(c.to, a + PIECE), s0 = Math.max(0, a - M), got = await extract(file, s0, b + M - s0);
      const chans = got.channels.length > 1 ? got.channels : [got.channels[0], got.channels[0].slice()];
      const res = await new Promise((ok, bad) => {
        w.onerror = e => bad(new Error(e.message || "worker"));
        w.onmessage = ({ data: m }) => {
          if (m.type === "log") log(m.stage, m.message, m.data);
          else if (m.type === "progress") { job.p = Math.min(0.99, (written / total) + m.p * (b - a) * 48000 / total); const el = (performance.now() - t0) / 1000; job.eta = el / Math.max(job.p, 0.01) * (1 - job.p); paintTasks(); }
          else if (m.type === "done") ok(m);
          else if (m.type === "error") bad(new Error(m.message));
        };
        w.postMessage({ type: "run", ep, tune: tuneChoice(), window: Math.round(caps.winSec * 48000), channels: chans }, chans.map(x => x.buffer));
      });
      const off = Math.round((a - s0) * 48000), len = Math.min(total - written, Math.round((b - a) * 48000)), out = new Int16Array(len * 2);
      const ch = k => res.channels[Math.min(k, res.channels.length - 1)], X = tail ? Math.min(tail[0].length, len) : 0;
      for (let i = 0; i < len; i++) for (let k = 0; k < 2; k++) {
        let v = ch(k)[off + i] || 0;
        if (i < X) { const g = (i + 0.5) / X; v = tail[k][i] * (1 - g) + v * g; }
        out[i * 2 + k] = Math.max(-1, Math.min(1, v)) * 32767;
      }
      const after = Math.min(FADE, ch(0).length - (off + len));
      tail = after > 0 ? [0, 1].map(k => ch(k).slice(off + len, off + len + after)) : null;
      ctrl.enqueue(new Uint8Array(out.buffer)); written += len; a = b;
    } });
    const it2 = { id: crypto.randomUUID(), name: base(it.name) + " (no music).wav", type: "audio/wav", added: Date.now(), cues: [] };
    await store.save(it2, body, null, ctl.signal);
    c.clean = { id: it2.id, from: c.from, to: c.to }; job.done = true;
  } catch (e) { job.error = e.name === "AbortError" ? t("cancelled") : String(e.message || e); throw e; }
  finally { paintTasks(); }
}

// ------------------------------------------------------------ router
const ICONS = {
  home: "M3 11 12 4l9 7M5 10v10h14V10", editor: "M4 6h16v12H4zM8 6v12M16 6v12M4 10h4M16 10h4M4 14h4M16 14h4", library: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
  tasks: "M9 6h11M9 12h11M9 18h11M4 6h1M4 12h1M4 18h1", settings: "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M5 19l2-2M17 7l2-2",
};
function nav(page) {
  $("#nav").replaceChildren(...Object.entries(ICONS).map(([k, d]) => {
    const a = h("a", { href: "#" + k });
    a.innerHTML = `<svg viewBox="0 0 24 24"><path d="${d}"/></svg>`;
    a.append(t(k));
    if (k === page || (page === "item" && k === "library")) a.setAttribute("aria-current", "page");
    return a;
  }));
}

let turn = 0;
async function render() {
  const [page, id] = (location.hash.slice(1) || "home").split("/");
  const mine = ++turn;
  nav(page);
  clearInterval(timer);
  if (current) { current.video.pause(); URL.revokeObjectURL(current.url); current = null; }
  const pages = { home, editor: () => editorPage({ h, card, dim, toast, t, size, download, runClean, paintTasks, local }), library, tasks: tasksPage, settings, diag: () => diagPage({ h, card, dim }), item: () => itemPage(id) };
  let nodes;
  try { nodes = await (pages[page] || home)(); }
  catch (e) { nodes = [card(h("p", { className: "bad" }, String(e.message || e)))]; }
  if (mine !== turn) return;
  view.replaceChildren(...[].concat(nodes).flat().filter(n => n !== null && n !== undefined && n !== false));
  view.classList.remove("in"); void view.offsetWidth; view.classList.add("in");
  if (page === "tasks") timer = setInterval(paintTasks, 1000);
}

// bolts behind everything, placed once
for (let i = 0; i < 18; i++) {
  const b = document.createElement("i");
  b.style.cssText = `left:${(i * 53) % 97}%;top:${(i * 31) % 93}%;transform:rotate(${(i % 5) * 9 - 18}deg) scale(${0.6 + (i % 4) * 0.25})`;
  $("#bolts").append(b);
}
addEventListener("hashchange", render);
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => e.preventDefault());
setTimeout(() => $("#strike")?.remove(), 1500);
if ("serviceWorker" in navigator && isSecureContext) {
  // a new version replaces the old one at once; if something is running (a job or an export) a button waits for the user instead of reloading under it
  const had = !!navigator.serviceWorker.controller;
  const reloadNow = () => { const last = +sessionStorage.getItem("pf.rl") || 0; if (Date.now() - last < 60000) return; sessionStorage.setItem("pf.rl", String(Date.now())); location.reload(); };
  const busy = () => [...local.values()].some(j => !j.done && !j.error);
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (!had) return;
    if (!busy()) return reloadNow();
    const bar = h("div", { className: "card", style: "position:fixed;inset:auto 12px 76px 12px;z-index:50;display:flex;gap:8px;align-items:center" }, h("span", { className: "grow" }, t("update_ready")), h("button", { className: "primary", onclick: () => { sessionStorage.removeItem("pf.rl"); reloadNow(); } }, t("update_now")));
    document.body.append(bar);
  });
  const recheck = () => navigator.serviceWorker.getRegistration().then(r => r?.update()).catch(() => {});
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") recheck(); });
  setInterval(recheck, 10 * 60 * 1000);
  navigator.serviceWorker.register("sw.js", { updateViaCache: "none" }).then(r => r.update()).catch(e => log("page", "service worker " + (e && e.message)));
}
const first = hello();
render();
setTimeout(() => store.purgeStale().catch(() => {}), 8000);   // remove leftovers of cut-short exports/imports (older than 6 h, owned by no job)                                    // the page is drawn at once; the computer check never delays it
first.then(() => { if (bridge.there) render(); });
