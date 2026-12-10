// Gradient-probe calibration panel (2026-12-02): reads the tumbling-E chart in the Phong frame
// with the frozen probes and shows, per parameter, which way it should move to make the chart
// register better. It only reads; Step moves every parameter one bounded step along its arrow.
// Display-side arrows come from one frame (marble_vision_probes.displayGradients); scene-side
// arrows nudge the existing Studio controls +/- and restore them (no parallel parameter store).
import {readEyeChart,lumaReader,displayGradients,EYE_CHART_REFERENCE} from './marble_vision_probes.js';

export const PROBE_STEP_STOPS = .25;
export const SCENE_PROBE_CONTROLS = Object.freeze([
  {id: 'phong-exposure', label: 'Phong exposure', kind: 'ev'},
  {id: 'light-strength-left', label: 'Key left strength', kind: 'level'},
  {id: 'light-strength-right', label: 'Key right strength', kind: 'level'},
]);

const nextFrames = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));

export function mountVisionProbePanel(doc, container, {canvas, viewerEye, eyeCurve, frame = nextFrames}) {
  const el = (tag, id, text) => {const node = doc.createElement(tag); if (id) node.id = id; if (text) node.textContent = text; return node;};
  const read = el('button', 'vision-probe-read', 'Read eye chart'); read.type = 'button';
  const scene = el('button', 'vision-probe-scene', 'Measure scene arrows'); scene.type = 'button';
  const step = el('button', 'vision-probe-step', 'Step along arrows'); step.type = 'button';
  const out = el('pre', 'vision-probe-output', 'Add the eye chart (Gobos: Add eye chart), aim the camera at it, then Read eye chart.');
  out.setAttribute('role', 'status'); out.style.whiteSpace = 'pre-wrap';
  container.append(read, scene, step, out);
  let arrows = [], last = null, busy = false;

  function capture() {
    const off = doc.createElement('canvas'); off.width = canvas.width; off.height = canvas.height;
    const context = off.getContext('2d', {willReadFrequently: true}); context.drawImage(canvas, 0, 0);
    return {off, image: {data: context.getImageData(0, 0, off.width, off.height).data, width: off.width, height: off.height}};
  }
  async function corners(off) {
    if (typeof BarcodeDetector === 'undefined') throw Error('This browser has no QR detection (BarcodeDetector), so the chart cannot be registered here.');
    const codes = await new BarcodeDetector({formats: ['qr_code']}).detect(off);
    const code = codes.find(c => c.rawValue === EYE_CHART_REFERENCE.qr.payload);
    if (!code || code.cornerPoints?.length !== 4) throw Error('The eye chart QR is not visible at a readable size.');
    return code.cornerPoints.map(({x, y}) => ({x, y}));
  }
  async function score() {
    const {off, image} = capture(), c = await corners(off);
    return {image, corners: c, reading: readEyeChart(lumaReader(image), c)};
  }
  const describe = () => {
    if (!last) return;
    const r = last.reading, lines = [
      `Chart reads ${r.readRows}/8 rows (acuity ${r.acuity.toFixed(2)}); ink/paper ${r.tone.measuredStops.toFixed(2)} stops of the authored ${r.tone.authoredStops.toFixed(2)}.`,
      `Row legibility: ${r.legibility.map(v => v.toFixed(2)).join(' ')}`,
      ...arrows.map(a => `${Math.abs(a.gradient) < 1e-3 ? '·' : a.gradient > 0 ? '↑' : '↓'} ${a.name}: ${a.gradient >= 0 ? '+' : ''}${a.gradient.toFixed(3)} per stop (now ${a.value.toFixed(2)})`),
    ];
    out.textContent = lines.join('\n');
  };
  async function guarded(task) {
    if (busy) return; busy = true;
    try {await task();} catch (error) {out.textContent = error.message || String(error);} finally {busy = false;}
  }
  read.addEventListener('click', () => guarded(async () => {
    last = await score();
    const eye = {gainStops: viewerEye.stops ?? 0, weights: eyeCurve.weights};
    const display = displayGradients(last.image, last.corners, eye, PROBE_STEP_STOPS);
    arrows = arrows.filter(a => a.scene).concat(display.map((g, k) => ({...g, scene: false,
      apply: d => {if (k === 0) viewerEye.stops = (viewerEye.stops ?? 0) + d; else eyeCurve.nudge(k - 1, d);}})));
    describe();
  }));
  scene.addEventListener('click', () => guarded(async () => {
    const measured = [];
    for (const control of SCENE_PROBE_CONTROLS) {
      const input = doc.getElementById(control.id); if (!input) continue;
      const original = input.value, v = Number(original), lo = Number(input.min), hi = Number(input.max);
      const at = d => control.kind === 'ev' ? v + d : v * 2 ** d;
      if (control.kind === 'level' && !(v > 0)) continue;   // an off light has no stops to move
      const set = value => {input.value = String(Math.max(lo, Math.min(hi, value))); input.dispatchEvent(new Event('input', {bubbles: true}));};
      const values = [];
      try {
        for (const d of [PROBE_STEP_STOPS, -PROBE_STEP_STOPS]) {set(at(d)); await frame(); values.push((await score()).reading.objective);}
      } finally {input.value = original; input.dispatchEvent(new Event('input', {bubbles: true}));}
      measured.push({name: control.label, value: v, scene: true, gradient: (values[0] - values[1]) / (2 * PROBE_STEP_STOPS),
        apply: d => {const now = Number(input.value); input.value = String(Math.max(lo, Math.min(hi, control.kind === 'ev' ? now + d : now * 2 ** d))); input.dispatchEvent(new Event('input', {bubbles: true}));}});
    }
    await frame(); last = await score();
    arrows = arrows.filter(a => !a.scene).concat(measured);
    describe();
  }));
  step.addEventListener('click', () => guarded(async () => {
    const top = Math.max(0, ...arrows.map(a => Math.abs(a.gradient)));
    if (!(top > 1e-3)) {out.textContent += '\nNo arrow to follow: the chart already registers as well as these parameters allow.'; return;}
    for (const a of arrows) if (Math.abs(a.gradient) > 1e-3) a.apply(PROBE_STEP_STOPS * a.gradient / top);
    arrows = []; out.textContent += '\nStepped. Read again to see the new arrows.';
  }));
  return {read: () => read.click(), get arrows() {return arrows.map(({apply, ...a}) => a);}};
}
