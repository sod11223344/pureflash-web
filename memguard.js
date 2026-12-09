// Memory guard, checked BEFORE a model is loaded and again while it works. A page cannot read the free RAM of the computer, so it works from what it can see:
// the device class (navigator.deviceMemory, capped at 8 GB by browsers; unknown = assume 4 GB), the memory this page already uses (Chrome: measureUserAgentSpecificMemory,
// which counts workers and wasm too) and the known cost of each model (measured here: Base 0.3 GB, Small 0.7 GB, music engine 0.8 GB per worker).
// Rule: this site never plans to hold more than half of the device memory, so the rest stays free for the system and other apps.
export const COST = { base: 300, small: 700, engine: 800, translate: 400, overlap: 60 };   // MB

export const limitMB = () => Math.round((navigator.deviceMemory || 4) * 1024 * 0.5);

export async function usedMB() {
  try {
    if (crossOriginIsolated && performance.measureUserAgentSpecificMemory) return Math.round((await performance.measureUserAgentSpecificMemory()).bytes / 1048576);
  } catch {}
  return performance.memory ? Math.round(performance.memory.totalJSHeapSize / 1048576) : 0;
}

// before loading: { ok, used, need, limit }
export async function check(needMB, heldMB = 0) {   // heldMB: models this page already keeps loaded (workers are not visible to the browser's own counter)
  const used = Math.max(await usedMB(), 0) + heldMB, limit = limitMB();
  return { ok: used + needMB <= limit, used, need: needMB, limit };
}

// while working: calls onTrip once if the page grows past the limit (checked every few seconds); returns a stop function
export function watch(onTrip, finished = () => false) {
  let alive = true, busy = false;
  const id = setInterval(async () => {
    if (!alive || busy) return; if (finished()) { alive = false; clearInterval(id); return; } busy = true;
    const used = await usedMB(), limit = limitMB(); busy = false;
    if (alive && used > limit * 1.15) { alive = false; clearInterval(id); onTrip({ used, limit }); }
  }, 3000);
  return () => { alive = false; clearInterval(id); };
}
