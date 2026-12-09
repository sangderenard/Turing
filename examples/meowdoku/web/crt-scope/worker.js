// Runs the scope's frames off the page's thread.
import { loadStages, Scope } from "./scope_core.js";

let scope = null;
const bytes = f => fetch(f).then(r => {
  if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
  return r.arrayBuffer();
});
const knobs = () => ({ ...scope.knobs });

onmessage = async ({ data: m }) => {
  try {
    if (m.type === "init") {
      const [manifest, panel] = await Promise.all(
        ["stages.json", "panel.json"].map(f => fetch(f).then(r => r.json())));
      const stages = await loadStages(manifest, bytes);
      scope = new Scope(stages, manifest, panel, m.rate);
      scope.autofocus();
      postMessage({ type: "ready", grid: panel.grid, samples: panel.samples,
        controls: panel.controls, knobs: knobs(),
        bytes: manifest.stages.reduce((a, s) => a + s.bytes, 0), compiler: manifest.compiler });
    } else if (m.type === "frame") {
      const t0 = performance.now();
      const lum = scope.frame(m.left, m.right);
      const rgba = new Uint8ClampedArray(lum.length * 4);
      scope.paint(lum, rgba);
      postMessage({ type: "frame", rgba, ms: performance.now() - t0, window: 2 * scope.window + 1,
        anode: scope.state.anode_voltage }, [rgba.buffer]);
    } else if (m.type === "knob") {
      scope.knobs[m.name] = m.value;
    } else if (m.type === "modes") {
      scope.freeRun = m.freeRun; scope.xy = m.xy;
      if (scope.persist !== m.persist) { scope.persist = m.persist; scope.clear(); }
    } else if (m.type === "autofocus") {
      scope.autofocus();
      postMessage({ type: "knobs", knobs: knobs() });
    } else if (m.type === "clear") {
      scope.clear();
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.stack || err) });
  }
};
