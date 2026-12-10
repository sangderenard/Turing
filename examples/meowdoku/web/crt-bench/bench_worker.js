// One thread of a bench page, chosen by `role` at init:
// - "host": a share of the bench's instruments (bench_host.js), each a
//   process of the network, their edges to the other threads over the
//   MessagePorts the page hands it.
// - "draw": a screen's texel and phosphor laws (scope_core.js), chasing
//   whatever landings arrive, as the scope page's draw worker does.
import { loadKinds } from "./bench_core.js";
import { Host } from "./bench_host.js";
import { loadStages, Scope } from "./scope_core.js";

const PASS_MS = 40;
let role = null, host = null, screen = null;
const bytes = f => fetch(f).then(r => {
  if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
  return r.arrayBuffer();
});
const fail = err => postMessage({ type: "error", role, message: String(err && err.stack || err) });

// ---- host: its share of the network, and a report a second
let statAt = 0;
function report() {
  const now = performance.now();
  if (host && statAt) {
    const span = now - statAt, frames = Object.fromEntries(host.frames);
    postMessage({ type: "stats", busy: host.busyMs / span, frames, seconds: span / 1000, frame: host.pkg.frame });
    host.busyMs = 0; for (const p of host.frames.keys()) host.frames.set(p, 0);
  }
  statAt = now;
  setTimeout(report, 1000);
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

// What arrives while the stages load is held and applied once they are ready.
let ready = false;
const held = [];
onmessage = ({ data: m }) => {
  if (m.type === "init") init(m).then(() => { ready = true; held.splice(0).forEach(apply); }, fail);
  else if (ready) apply(m);
  else held.push(m);
};

async function init(m) {
  role = m.role;
  const pkg = await fetch("bench.json").then(r => r.json());
  if (role === "host") {
    const keys = [...new Set(pkg.steps.filter(s => m.placements.includes(s.placement)).map(s => s.key))];
    host = new Host(pkg, await loadKinds(pkg, bytes, keys), m.placements, m.rate, { post: msg => postMessage(msg) });
    for (const [name, v] of Object.entries(m.settings)) set(name, v);
    postMessage({ type: "ready", role, placements: m.placements });
    report();
  } else {
    const sc = pkg.screens[0];
    if (!sc) return;
    const stages = await loadStages(sc.manifest, bytes);
    const scope = new Scope(stages, sc.manifest, sc.panel, m.rate);
    scope.persist = true;
    screen = { placement: sc.placement, scope };
    for (const [name, v] of Object.entries(m.settings)) set(name, v);
    m.port.onmessage = ({ data }) => { if (data.placement === sc.placement) { queue.push(data.hit); if (!drawing) drawPass(); } };
    postMessage({ type: "ready", role, grid: sc.grid });
  }
}

function set(name, value) {
  const [p, c] = name.split("/");
  if (typeof value !== "number") return;
  host?.processes.get(p)?.set(c, value);
  if (screen && p === screen.placement) screen.scope.knobs[c] = value;
}

function apply(m) {
  try {
    if (m.type === "wire") host.wire(m.edges, m.ports);
    else if (m.type === "screen") host.screen = m.port;
    else if (m.type === "audio") host.playInto(m.placement, m.channel, m.port);
    else if (m.type === "audio-off") host.stopPlaying();
    else if (m.type === "set") set(m.name, m.value);
    else if (m.type === "media") host?.processes.get(m.placement)?.load(m.name, m.medium);
  } catch (err) { fail(err); }
}
