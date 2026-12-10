// T0 page: runs t0worker.js and shows one report. Results are saved after every step, so a crash or reload keeps what was measured.
const $ = id => document.getElementById(id);
let w = null;
const ALL = ["2u_1M", "1u_1M", "2u_2.3M", "1u_2.3M", "2u_4M", "1u_4M", "2u_9M", "1u_9M"];
const PRESETS = {
  quick: { models: ["2u_1M", "2u_2.3M", "2u_4M"], windows: [96, 192], reps: 2, sustained: [{ model: "2u_2.3M", T: 192, seconds: 30, identity: true }] },
  full: { models: ALL, windows: [96, 192, 384, 752], reps: 3, sustained: [{ model: "2u_1M", T: 192, seconds: 120, identity: true }, { model: "2u_2.3M", T: 192, seconds: 180 }, { model: "2u_4M", T: 192, seconds: 180 }, { model: "2u_9M", T: 192, seconds: 60 }] },
};
function render(R) {
  if (!R) return;
  const rows = R.models.map(m => {
    const w = m.windows || [], g = T => w.find(x => x.T === T);
    const c = m.check ? (m.check.pass ? '<span class="ok">PASS</span>' : '<span class="bad">FAIL</span>') : (m.error ? '<span class="bad">ERR</span>' : "…");
    const cell = T => g(T) ? `${g(T).rtf}× <small>(${g(T).medMs} ms)</small>` : "–";
    return `<tr><td>${m.name}</td><td>${m.fileMB ?? ""}</td><td>${m.createS ?? ""}</td><td>${c}</td><td>${cell(96)}</td><td>${cell(192)}</td><td>${cell(384)}</td><td>${cell(752)}</td><td>${m.error ? m.error.slice(0, 60) : ""}</td></tr>`;
  }).join("");
  const sus = R.sustained.map(s => `<tr><td>${s.name}</td><td>${s.audioS ?? ""} s</td><td>${s.rtf ?? ""}×</td><td>${s.rtfFirst ?? ""}→${s.rtfLast ?? ""}</td><td>${s.slowdown ?? ""}</td><td>${s.p95Ms ?? ""}/${s.maxMs ?? ""}</td><td>${s.identityMaxErr !== undefined ? (s.identityPass ? '<span class="ok">' : '<span class="bad">') + s.identityMaxErr + "</span>" : ""}</td><td>${s.error || ""}</td></tr>`).join("");
  $("tbl").innerHTML = `<h3>سرعة النافذة (أضعاف الزمن الحقيقي، وسيط)</h3><table><tr><th>النموذج</th><th>MB</th><th>إنشاء</th><th>مقارنة</th><th>1.0 s</th><th>2.0 s</th><th>4.1 s</th><th>8.0 s</th><th></th></tr>${rows}</table>` +
    (sus ? `<h3>اختبار مستمر</h3><table><tr><th>النموذج</th><th>الصوت</th><th>السرعة</th><th>أول→آخر ثلث</th><th>تباطؤ</th><th>p95/أقصى ms</th><th>خطأ التطابق</th><th></th></tr>${sus}</table>` : "");
  const L = [`PureFlash ${globalThis.PF_VERSION || ""} T0 · ${R.start} · ${navigator.userAgent}`, `ep ${R.ep}, ort ${R.ort}, gpu ${JSON.stringify(R.gpu)}, hw ${JSON.stringify(R.hw)}`];
  for (const m of R.models) {
    L.push(`${m.name}: file ${m.fileMB} MB, fetch ${m.fetchS} s, create ${m.createS} s, first run ${m.firstRunS} s, jsHeap ${m.jsHeapMB ?? "n/a"} MB` + (m.error ? `, ERROR ${m.error}` : ""));
    if (m.check) L.push(`   check vs CPU reference: ${m.check.pass ? "PASS" : "FAIL"} maxAbs ${m.check.maxAbs} relRms ${m.check.relRms} nan ${m.check.nan} maskStd ${m.check.maskStd} changed ${m.check.outDiffersFromInput}`);
    for (const x of m.windows || []) L.push(`   T=${x.T} (${x.sec} s): ${x.medMs} ms = stft ${x.stftMs} + run(+readback) ${x.runMs} + mask/istft ${x.postMs}; ${x.rtf}x`);
  }
  for (const s of R.sustained) L.push(`sustained ${s.name} T=${s.T}: ${s.error ? "ERROR " + s.error : `${s.audioS} s audio in ${s.wallS} s = ${s.rtf}x, windows ${s.windows}, median ${s.medMs} ms, p95 ${s.p95Ms}, max ${s.maxMs}, first third ${s.rtfFirst}x, last third ${s.rtfLast}x, slowdown ${s.slowdown}, identity err ${s.identityMaxErr ?? "n/a"} ${s.identityPass === undefined ? "" : s.identityPass ? "PASS" : "FAIL"}, jsHeap ${s.jsHeapMB ?? "n/a"} MB`}`);
  if (R.fatal) L.push("FATAL " + R.fatal);
  if (R.end) L.push("end " + R.end);
  $("rep").textContent = L.join("\n"); $("copy").hidden = false; $("share").hidden = !navigator.share;
  try { localStorage.setItem("pf.t0", JSON.stringify(R)); } catch {}
}
function run(preset) {
  $("quick").disabled = $("full").disabled = true; $("stop").hidden = false; $("bar").style.display = ""; $("live").textContent = "…";
  w = new Worker("t0worker.js", { type: "module" });
  w.onmessage = ({ data: m }) => {
    if (m.type === "log") $("live").textContent = m.text;
    else if (m.type === "prog") $("live").textContent = `${m.model}: ${m.k}/${m.K} · ${m.au} s of audio in ${m.el} s · ${m.rtf}× · window ${m.ms} ms`;
    else if (m.type === "result" || m.type === "done") render(m.R);
    if (m.type === "done") finish();
  };
  w.onerror = e => { $("live").textContent = "worker error: " + (e.message || ""); finish(); };
  w.postMessage({ ...PRESETS[preset], ep: $("ep").value, base: new URLSearchParams(location.search).get("base") || undefined });
}
function finish() { try { w?.terminate(); } catch {} $("quick").disabled = $("full").disabled = false; $("stop").hidden = true; $("bar").style.display = "none"; }
$("quick").onclick = () => run("quick"); $("full").onclick = () => run("full"); $("stop").onclick = () => { finish(); $("live").textContent = "stopped"; };
$("copy").onclick = async () => { try { await navigator.clipboard.writeText($("rep").textContent); $("copy").textContent = "تم النسخ ✓"; } catch { const r = document.createRange(); r.selectNodeContents($("rep")); getSelection().removeAllRanges(); getSelection().addRange(r); } };
$("share").onclick = () => navigator.share({ title: "PureFlash T0", text: $("rep").textContent }).catch(() => {});
try { const old = JSON.parse(localStorage.getItem("pf.t0") || "null"); if (old) { render(old); $("live").textContent = "التقرير المحفوظ من آخر تشغيل (يبقى حتى لو أُغلقت الصفحة)."; } } catch {}
