// One of a bench page's two threads, chosen by `role` at init:
// - "sim": every instrument's laws (bench_core.js), one frame at a time on
//   the audio clock. Each frame's landings go to the draw worker over `port`
//   and its audio to the page's player over `audio`; the speakers' cones and
//   the speed go to the page.
// - "draw": each screen's texel and phosphor laws (scope_core.js), chasing
//   whatever landings have arrived, as the scope page's draw worker does.
import { Bench, loadKinds } from "./bench_core.js";
import { loadStages, Scope } from "./scope_core.js";

const PASS_MS = 40;
let role = null, port = null, audio = null, bench = null, screen = null;
const bytes = f => fetch(f).then(r => {
  if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
  return r.arrayBuffer();
});
const fail = err => postMessage({ type: "error", role, message: String(err && err.stack || err) });

// ---- sim
let simMs = 0, simFrames = 0, statAt = 0, displayAt = 0;
function simTick() {
  const t0 = performance.now();
  try {
    const { screens, audio: sound, displays } = bench.frame();
    for (const [placement, hit] of Object.entries(screens)) port.postMessage({ placement, hit }, [hit.buffer]);
    if (audio) audio.postMessage({ l: sound[0], r: sound[1] }, [sound[0].buffer, sound[1].buffer]);
    if (t0 - displayAt > 50) { postMessage({ type: "displays", values: displays }); displayAt = t0; }
    simMs += performance.now() - t0; simFrames++;
    if (t0 - statAt > 1000) {
      postMessage({ type: "sim", ms: simMs / Math.max(simFrames, 1),
        realtime: (simFrames * bench.S / bench.rate) / ((t0 - statAt) / 1000) });
      simMs = 0; simFrames = 0; statAt = t0;
    }
  } catch (err) { fail(err); return; }
  const period = (bench.S / bench.rate) * 1000;
  setTimeout(simTick, Math.max(0, period - (performance.now() - t0)));
}

// ---- draw
const queue = [];
let drawing = false, dropped = 0, perFrameMs = 20;
function drawPass() {
  if (!queue.length) { drawing = false; return; }
  drawing = true;
  try {
    const t0 = performance.now();
    let batches = queue.splice(0);
    const fit = Math.max(1, Math.floor(PASS_MS / perFrameMs));
    let joined = true;
    if (batches.length > fit) { dropped += batches.length - fit; batches = batches.slice(-fit); joined = false; }
    screen.scope.deposit(batches, joined);
    perFrameMs = 0.8 * perFrameMs + 0.2 * (performance.now() - t0) / batches.length;
    const rect = screen.scope.paint();
    const stats = { placement: screen.placement, ms: performance.now() - t0, batches: batches.length, dropped };
    if (rect) postMessage({ type: "frame", rect, ...stats }, [rect.rgba.buffer]);
  } catch (err) { fail(err); }
  setTimeout(drawPass, 0);
}

// What arrives while the stages load (a setting, a cable, the floppy the
// page starts with) is held and applied once the laws are ready.
let ready = false;
const held = [];
onmessage = ({ data: m }) => {
  if (m.type === "init") init(m).then(() => { ready = true; held.splice(0).forEach(apply); }, fail);
  else if (ready) apply(m);
  else held.push(m);
};

async function init(m) {
  role = m.role; port = m.port;
  const pkg = await fetch("bench.json").then(r => r.json());
  if (role === "sim") {
    bench = new Bench(pkg, await loadKinds(pkg, bytes), m.rate);
    for (const [name, v] of Object.entries(m.settings)) bench.set(name, v);
    bench.rebind(m.cables);
    postMessage({ type: "ready", role, frame: bench.S });
    statAt = performance.now();
    simTick();
  } else {
    const sc = pkg.screens[0];
    if (!sc) return;
    const stages = await loadStages(sc.manifest, bytes);
    const scope = new Scope(stages, sc.manifest, sc.panel, m.rate);
    scope.persist = true;
    for (const [name, v] of Object.entries(m.settings)) {
      const [p, c] = name.split("/");
      if (p === sc.placement && typeof v === "number") scope.knobs[c] = v;
    }
    screen = { placement: sc.placement, scope };
    port.onmessage = ({ data }) => { if (data.placement === sc.placement) { queue.push(data.hit); if (!drawing) drawPass(); } };
    postMessage({ type: "ready", role, grid: sc.grid });
  }
}

function apply(m) {
  try {
    if (m.type === "audio") {
      audio = m.port;
    } else if (m.type === "set") {
      if (bench) bench.set(m.name, m.value);
      if (screen) { const [p, c] = m.name.split("/"); if (p === screen.placement && typeof m.value === "number") screen.scope.knobs[c] = m.value; }
    } else if (m.type === "cables") {
      if (bench) bench.rebind(m.cables);
    } else if (m.type === "media") {
      if (bench) bench.load(m.name, m.medium);
    }
  } catch (err) { fail(err); }
}
