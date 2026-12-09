// SRT / VTT reading and writing. No DOM here, so it can be reused by a future mobile app.
const TIME = /(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})/;

export function seconds(text) {
  const m = TIME.exec(String(text).trim());
  if (!m) return null;
  return (+(m[1] || 0)) * 3600 + (+m[2]) * 60 + (+m[3]) + (+m[4].padEnd(3, "0")) / 1000;
}

export function stamp(t, comma = true) {
  let ms = Math.max(0, Math.round(t * 1000));
  const p = (n, w = 2) => String(n).padStart(w, "0");
  const h = Math.floor(ms / 3600000); ms %= 3600000;
  const m = Math.floor(ms / 60000); ms %= 60000;
  return `${p(h)}:${p(m)}:${p(Math.floor(ms / 1000))}${comma ? "," : "."}${p(ms % 1000, 3)}`;
}

export function parse(text) {
  const cues = [];
  for (const block of text.replace(/^﻿/, "").replace(/\r/g, "").split(/\n{2,}/)) {
    const lines = block.split("\n");
    const i = lines.findIndex(l => l.includes("-->"));
    if (i < 0) continue;
    const [a, b] = lines[i].split("-->").map(seconds);
    const body = lines.slice(i + 1).join("\n").replace(/<[^>]*>/g, "").trim();
    if (a !== null && b !== null && b > a && body) cues.push({ start: a, end: b, text: body });
  }
  return cues.sort((x, y) => x.start - y.start);
}

export const toSRT = cues => cues.map((c, i) => `${i + 1}\n${stamp(c.start)} --> ${stamp(c.end)}\n${c.text}\n`).join("\n");
export const toVTT = cues => "WEBVTT\n\n" + cues.map(c => `${stamp(c.start, false)} --> ${stamp(c.end, false)}\n${c.text}\n`).join("\n");
