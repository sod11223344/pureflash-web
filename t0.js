// T0 page v2: every step runs in its own fresh worker (ended afterwards, so GPU/wasm/session memory is returned), every result is saved at once,
// and a step that was running when the page reloaded is recorded as "crashed" and skipped on resume instead of looping.
const $ = id => document.getElementById(id);
const KEY = "pf.t0v2";
const MODELS = ["2u_1M", "1u_1M", "2u_2.3M", "1u_2.3M", "2u_4M", "1u_4M", "2u_9M", "1u_9M"];
const SUST = { "2u_1M": { T: 192, seconds: 120, identity: true }, "2u_2.3M": { T: 192, seconds: 90 }, "2u_4M": { T: 96, seconds: 45 }, "2u_9M": { T: 192, seconds: 45 } };
const WIN_STEPS = [["base", [96, 192]], ["w384", [384]], ["w752", [752]]];
let S = load(), worker = null, stopFlag = false, running = false;
function load() { try { const s = JSON.parse(localStorage.getItem(KEY)); if (s && s.steps) return s; } catch {} return { steps: {}, models: {}, env: null, events: [], autorun: false, pending: null, started: new Date().toISOString() }; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch {} }
const sid = (m, k) => m + "|" + k;
const stepsOf = m => [...WIN_STEPS.map(x => x[0]), ...(SUST[m] ? ["sust"] : [])];
const ev = t => { S.events.push(new Date().toISOString().slice(11, 19) + " " + t); if (S.events.length > 60) S.events.shift(); };

// a step interrupted by a reload: record it
if (S.pending) { const p = S.pending; S.steps[p.id] = { status: "crashed", note: "page reloaded during this step; last event: " + (p.last || "start"), at: new Date().toISOString() }; ev("CRASH " + p.id + " (" + (p.last || "start") + ")"); S.pending = null; save(); }

function render() {
  const cell = (m, k, T) => { const w = S.models[m]?.windows?.find(x => x.T === T), st = S.steps[sid(m, k)]; if (w) return `${w.rtf}× <small>${w.medMs} ms</small>`; return st && st.status !== "ok" ? `<span class="bad">${st.status}</span>` : "–"; };
  const chip = (lab, v) => `<span class="chip"><small>${lab}</small> ${v}</span>`;
  const win = (m, k, T, lab) => { const w = S.models[m]?.windows?.find(x => x.T === T), st = S.steps[sid(m, k)]; return chip(lab, w ? `<b>${w.rtf}×</b> <small>${w.medMs}ms</small>` : st && st.status !== "ok" ? `<span class="bad">${st.status}</span>` : "–"); };
  $("tbl").innerHTML = MODELS.map(m => {
    const d = S.models[m] || {}, chk = d.check ? (d.check.pass ? '<span class="ok">PASS</span>' : '<span class="bad">FAIL</span>') : "–", ss = S.steps[sid(m, "sust")];
    const sus = SUST[m] ? chip(`مستمر T=${SUST[m].T}`, ss?.status === "ok" ? `<b>${d.sust.rtf}×</b> <small>${d.sust.rtfFirst}→${d.sust.rtfLast}</small>` : ss ? `<span class="bad">${ss.status}</span>` : "–") : "";
    return `<div class="mc" dir="ltr"><div class="mh"><b>${m}</b><button data-m="${m}" class="rm">تشغيل</button></div><div class="chips">${chip("check", chk)}${win(m, "base", 96, "1s")}${win(m, "base", 192, "2s")}${win(m, "w384", 384, "4s")}${win(m, "w752", 752, "8s")}${sus}</div></div>`;
  }).join("");
  document.querySelectorAll(".rm").forEach(b => b.onclick = () => start([b.dataset.m], true));
  $("rep").textContent = report(); $("copy").hidden = false; $("share").hidden = !navigator.share;
}
function report() {
  const L = [`PureFlash ${globalThis.PF_VERSION || ""} T0 v2 · started ${S.started} · ${navigator.userAgent}`];
  if (S.env) L.push(`ep ${$("ep").value}, ort ${S.env.ort}, gpu ${JSON.stringify(S.env.gpu)}, hw ${JSON.stringify(S.env.hw)}`);
  for (const m of MODELS) {
    const d = S.models[m]; if (!d && !stepsOf(m).some(k => S.steps[sid(m, k)])) continue;
    L.push(`${m}: ${d ? `file ${d.fileMB} MB, fetch ${d.fetchS} s, create ${d.createS} s${d.firstRunS ? ", first run " + d.firstRunS + " s" : ""}` : ""}`);
    if (d?.check) L.push(`   check vs CPU reference: ${d.check.pass ? "PASS" : "FAIL"} maxAbs ${d.check.maxAbs} relRms ${d.check.relRms} nan ${d.check.nan} maskStd ${d.check.maskStd} changed ${d.check.outDiffersFromInput}`);
    for (const x of (d?.windows || []).sort((a, b) => a.T - b.T)) L.push(`   T=${x.T} (${x.sec} s): ${x.medMs} ms = stft ${x.stftMs} + run(+readback) ${x.runMs} + mask/istft ${x.postMs}; ${x.rtf}x`);
    if (d?.sust) { const s = d.sust; L.push(`   sustained T=${s.T}: ${s.audioS} s audio in ${s.wallS} s = ${s.rtf}x, windows ${s.windows}, median ${s.medMs} ms, p95 ${s.p95Ms}, max ${s.maxMs}, first third ${s.rtfFirst}x, last third ${s.rtfLast}x, slowdown ${s.slowdown}${s.identityMaxErr !== undefined ? `, identity err ${s.identityMaxErr} ${s.identityPass ? "PASS" : "FAIL"}` : ""}`); }
    for (const k of stepsOf(m)) { const st = S.steps[sid(m, k)]; if (st && st.status !== "ok") L.push(`   step ${k}: ${st.status.toUpperCase()} ${st.note || ""}`); }
  }
  const bad = S.events.filter(e => /LOST|GPUERR|JSERR|CRASH/.test(e)); if (bad.length) L.push("events: " + bad.join(" | "));
  return L.join("\n");
}

function runStep(m, k) {
  return new Promise(done => {
    const id = sid(m, k), cfg = { model: m, ep: $("ep").value, reps: 3, base: new URLSearchParams(location.search).get("base") || undefined };
    if (k === "base") { cfg.check = true; cfg.windows = [96, 192]; } else if (k === "sust") cfg.sustained = { ...SUST[m] }; else cfg.windows = [Number(k.slice(1))];
    S.pending = { id, last: "start" }; save();
    const w = worker = new Worker("t0worker.js", { type: "module" }); let status = "ok", note = "", last = 0;
    let fin = false, wd = null; const IDLE = Number(new URLSearchParams(location.search).get("idle")) || 60000;
    const arm = () => { clearTimeout(wd); wd = setTimeout(() => { if (fin) return; status = "timeout"; note = `no progress for ${IDLE / 1000} s at: ${S.pending?.last || "start"}`; ev(`TIMEOUT ${id} ${note}`); end(); }, IDLE); };
    arm();
    const d = () => (S.models[m] ||= { windows: [] });
    const end = () => { if (fin) return; fin = true; clearTimeout(wd); try { w.terminate(); } catch {} if (worker === w) worker = null; S.steps[id] = { status, note, at: new Date().toISOString() }; S.pending = null; save(); render(); setTimeout(done, 400); };
    w.onmessage = ({ data: x }) => {
      const t = x.type; if (fin) return; arm();
      if (t === "env") S.env = { ort: x.ort, gpu: x.gpu, hw: x.hw };
      else if (t === "model") Object.assign(d(), { fileMB: x.fileMB, fetchS: x.fetchS, createS: x.createS });
      else if (t === "tick") {}
      else if (t === "begin") { S.pending.last = x.kind + (x.T ? " " + x.T : ""); }
      else if (t === "check") { d().check = x.check; d().firstRunS = x.firstRunS; }
      else if (t === "win") { d().windows = (d().windows || []).filter(q => q.T !== x.w.T).concat(x.w); }
      else if (t === "sust") d().sust = x.row;
      else if (t === "prog") { S.pending.last = `sust ${x.k}/${x.K}`; if (Date.now() - last > 1500) { last = Date.now(); $("live").textContent = `${m}: ${x.k}/${x.K} · ${x.au} s in ${x.el} s · ${x.rtf}× · ${x.ms} ms`; } }
      else if (t === "lost") { ev(`LOST ${id} ${x.reason} ${x.message}`); status = "devicelost"; note = x.reason + " " + x.message; }
      else if (t === "gpuerror") { ev(`GPUERR ${id} ${x.message}`); note += " gpu:" + x.message; }
      else if (t === "jserror") ev(`JSERR ${id} ${x.message}`);
      else if (t === "fail") { status = "error"; note = x.message; ev(`ERR ${id} ${x.message}`); return end(); }
      else if (t === "done") return end();
      save();
      if (t !== "prog") $("live").textContent = `${m} · ${k}`;
    };
    w.postMessage(cfg);
    w.onerror = e => { status = "error"; note = "worker error " + (e.message || ""); end(); };
  });
}

async function start(models, force) {
  if (running) return; running = true; stopFlag = false; S.autorun = true; save();
  $("full").disabled = true; $("stop").hidden = false; $("bar").style.display = "";
  outer: for (const m of models) for (const k of stepsOf(m)) {
    if (stopFlag) break outer;
    const st = S.steps[sid(m, k)];
    if (st && (st.status === "ok" || (!force && (st.status === "crashed" || st.status === "error" || st.status === "devicelost" || st.status === "timeout")))) continue;   // successful steps are never repeated; failed ones only on an explicit retry
    if (force && st && st.status === "ok") continue;
    if (force) delete S.steps[sid(m, k)];
    $("live").textContent = `${m} · ${k}…`; await runStep(m, k);
  }
  running = false; S.autorun = false; save(); $("full").disabled = false; $("stop").hidden = true; $("bar").style.display = "none"; $("live").textContent = stopFlag ? "stopped" : "finished"; render();
}
$("full").onclick = () => start(MODELS, false);
$("retry").onclick = () => { for (const [i, v] of Object.entries(S.steps)) if (v.status !== "ok") delete S.steps[i]; save(); start(MODELS, false); };
$("stop").onclick = () => { stopFlag = true; try { worker?.terminate(); } catch {} if (S.pending) { delete S.steps[S.pending.id]; S.pending = null; } running = false; S.autorun = false; save(); $("stop").hidden = true; $("full").disabled = false; $("bar").style.display = "none"; $("live").textContent = "stopped"; render(); };
$("reset").onclick = () => { if (confirm("مسح كل النتائج المحفوظة؟")) { localStorage.removeItem(KEY); location.reload(); } };
$("copy").onclick = async () => { try { await navigator.clipboard.writeText($("rep").textContent); $("copy").textContent = "تم النسخ ✓"; } catch { const r = document.createRange(); r.selectNodeContents($("rep")); getSelection().removeAllRanges(); getSelection().addRange(r); } };
$("share").onclick = () => navigator.share({ title: "PureFlash T0", text: $("rep").textContent }).catch(() => {});
render();
if (S.autorun) { $("live").textContent = "استئناف تلقائي بعد إعادة التحميل (النتائج الناجحة لا تُعاد)…"; setTimeout(() => start(MODELS, false), 1500); }
