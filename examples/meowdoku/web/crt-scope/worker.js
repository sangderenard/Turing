// One of the scope's two threads, chosen by `role` at init:
// - "sim": the law from timebase to landing, on the audio clock. It never
//   waits for the screen: each frame's landings go straight to the draw
//   worker over `port` (a MessageChannel; the buffer is transferred).
// - "draw": deposits whatever landings have arrived (texel law, then one
//   phosphor step over the time they span) and paints. Each pass takes only
//   as many of the newest frames as fit PASS_MS at the measured cost of one,
//   and counts the older ones as dropped: the screen chases the beam.
// Neither waits on the other. (A shared ring would need the page to be
// cross-origin isolated, which the site's static pages are not.)
import { loadStages, Scope } from "./scope_core.js";

const PASS_MS = 40;   // a draw pass's time budget
let scope = null, role = null, port = null;
const bytes = f => fetch(f).then(r => {
  if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
  return r.arrayBuffer();
});
const knobs = () => ({ ...scope.knobs });
const fail = err => postMessage({ type: "error", role, message: String(err && err.stack || err) });

// ---- sim: audio ring, paced by the audio clock
const RING = 1 << 15, ringL = new Float32Array(RING), ringR = new Float32Array(RING);
let head = 0, heard = 0, rate = 48000;
const level = [0, 0];
let simMs = 0, simFrames = 0, statAt = 0;
function simTick() {
  const t0 = performance.now();
  try {
    const n = scope.S + 1, left = new Float32Array(n), right = new Float32Array(n);
    if (t0 - heard < 200) {   // audio flowing: the newest n samples
      for (let i = 0; i < n; i++) { const j = (head - n + i + RING) % RING; left[i] = ringL[j]; right[i] = ringR[j]; }
    }
    for (let i = 0; i < n; i++) { level[0] = Math.max(level[0], Math.abs(left[i])); level[1] = Math.max(level[1], Math.abs(right[i])); }
    const hit = scope.simulate(left, right);
    port.postMessage(hit, [hit.buffer]);
    simMs += performance.now() - t0; simFrames++;
    if (t0 - statAt > 1000) {
      postMessage({ type: "sim", frames: simFrames * 1000 / (t0 - statAt || 1), ms: simMs / Math.max(simFrames, 1),
        realtime: (simFrames * scope.S / rate) / ((t0 - statAt) / 1000), anode: scope.state.anode_voltage, level: [...level] });
      simMs = 0; simFrames = 0; statAt = t0; level[0] = level[1] = 0;
    }
  } catch (err) { fail(err); }
  // One frame of audio is S samples of real time: run no faster than that,
  // and as fast as the law allows when it is slower.
  const period = (scope.S / rate) * 1000;
  setTimeout(simTick, Math.max(0, period - (performance.now() - t0)));
}

// ---- draw: chase the landings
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
    scope.deposit(batches, joined);
    perFrameMs = 0.8 * perFrameMs + 0.2 * (performance.now() - t0) / batches.length;
    const rect = scope.paint();   // only the rectangle that changed, or null
    const stats = { ms: performance.now() - t0, batches: batches.length, dropped, window: 2 * scope.window + 1,
      stepped: scope.dirty.length };
    if (rect) postMessage({ type: "frame", rect, ...stats }, [rect.rgba.buffer]);
    else postMessage({ type: "frame", rect: null, ...stats });
  } catch (err) { fail(err); }
  setTimeout(drawPass, 0);
}

onmessage = async ({ data: m }) => {
  try {
    if (m.type === "init") {
      role = m.role; port = m.port; rate = m.rate;
      const [manifest, panel] = await Promise.all(
        ["stages.json", "panel.json"].map(f => fetch(f).then(r => r.json())));
      const stages = await loadStages(manifest, bytes);
      scope = new Scope(stages, manifest, panel, rate);
      if (role === "sim") {
        scope.autofocus();
        postMessage({ type: "ready", role, grid: panel.grid, samples: panel.samples,
          controls: panel.controls, knobs: knobs(),
          bytes: manifest.stages.reduce((a, s) => a + s.bytes, 0), compiler: manifest.compiler });
        statAt = performance.now();
        simTick();
      } else {
        port.onmessage = ({ data }) => { queue.push(data); if (!drawing) drawPass(); };
        postMessage({ type: "ready", role });
      }
    } else if (m.type === "audio") {
      for (let i = 0; i < m.l.length; i++) { ringL[head] = m.l[i]; ringR[head] = m.r[i]; head = (head + 1) % RING; }
      heard = performance.now();
    } else if (!scope) {
      return;   // a control before the stages have loaded
    } else if (m.type === "knob") {
      scope.knobs[m.name] = m.value;
    } else if (m.type === "knobs") {
      Object.assign(scope.knobs, m.knobs);
    } else if (m.type === "modes") {
      // the X-Y button is the amplifier board's X-Y switch
      scope.freeRun = m.freeRun; if ("xy_mode" in scope.knobs) scope.knobs.xy_mode = m.xy ? 1 : 0;
      if (scope.persist !== m.persist) { scope.persist = m.persist; scope.clear(); }
    } else if (m.type === "autofocus") {
      scope.autofocus();
      postMessage({ type: "knobs", knobs: knobs() });
    } else if (m.type === "clear") {
      scope.clear();
    }
  } catch (err) { fail(err); }
};
