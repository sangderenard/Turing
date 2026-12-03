// Line-chart calibration on ray photos (modes studio-lines and studio-focal-plane, calibration
// round-up 2026-12-02). The chart is registered through its known pose and the ray camera's own
// law (pixel <- fwd + right fu + up fv, right = fwd x world-up), not by QR detection, so it works
// on any ray photo and on browsers without BarcodeDetector. The tilt rig measured this
// registration at 0.023 mm rms (1536 px).
import {goboRotation, GOBO_THICKNESS} from './marble_studio_gobos.js';
import {lumaReader} from './marble_vision_probes.js';
import {readFocus, readDistortion, readStar, LINE_CHART_REFERENCE} from './marble_line_chart_probes.js';

export const isLineChart = gobo => !!(gobo?.enabled && gobo.artwork?.rectangles?.some(r => r.id.startsWith('star-')) &&
  gobo.artwork.rectangles.some(r => r.id.startsWith('grate-')));

const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => { const n = Math.hypot(...a); return a.map(v => v / n); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// Card-normalised (u, v) -> world metres, exactly as the gobo artwork is built
// (marble_studio_gobos.js) and placed (Studio units about the object centre, unitM per unit).
export function chartToWorld({gobo, unitM, objectCenter}) {
  return (u, v) => goboRotation(gobo, [u * gobo.width, v * gobo.height, GOBO_THICKNESS / 2 + 0.001])
    .map((p, i) => objectCenter[i] + (p + [gobo.x, gobo.y, gobo.z][i]) * unitM);
}

export function cameraBasis(camera) {
  const fwd = norm(sub(camera.target_m, camera.eye_m)), right = norm(cross(fwd, [0, 1, 0])), up = cross(right, fwd);
  return {fwd, right, up};
}

// Registration is only exact for the plain rectilinear square sensor it is written for.
export function assertRegistrable(camera) {
  if ((camera.tilt_shift ?? [0, 0]).some(Boolean)) throw Error('Set lens shift to zero for line-chart calibration');
  if ((camera.lens_projection ?? 'rectilinear') !== 'rectilinear') throw Error('Line-chart calibration needs a rectilinear lens');
  if (camera.compound_focal_length_m !== undefined) throw Error('Line-chart calibration needs a thin lens, not a compound lens');
  if ((camera.width ?? camera.resolution) !== (camera.height ?? camera.resolution)) throw Error('Line-chart calibration needs a square sensor');
}

export function projector(camera) {
  const {fwd, right, up} = cameraBasis(camera), t = Math.tan(camera.fov_degrees * Math.PI / 360), res = camera.resolution;
  return p => { const d = sub(p, camera.eye_m), z = dot(d, fwd);
    return {x: (dot(d, right) / z / t + 1) / 2 * res, y: (1 - dot(d, up) / z / t) / 2 * res}; };
}

// The QR symbol corners (top-left, top-right, bottom-right, bottom-left) in pixels.
export function chartCorners(pose, camera) {
  const world = chartToWorld(pose), project = projector(camera), [l, b, r, t] = LINE_CHART_REFERENCE.qr.symbolBounds;
  return [[l, t], [r, t], [r, b], [l, b]].map(([u, v]) => project(world(u, v)));
}

// The lens tilt that puts the focal plane on the chart: z - x tan(ty) - y tan(tx) = focus with the
// chart's depth growing along its own x (yaw) and y (pitch) in camera coordinates.
export function matchedLensTilt(pose, camera) {
  const world = chartToWorld(pose), {fwd, right, up} = cameraBasis(camera), o = world(0, 0);
  const cx = norm(sub(world(1, 0), o)), cy = norm(sub(world(0, 1), o));
  return [Math.atan2(dot(cy, fwd), dot(cy, up)), Math.atan2(dot(cx, fwd), dot(cx, right))];
}

// Raw linear sensor [H,W,3] -> display-encoded grey RGBA for the probes (contrast-invariant, so
// exposure is only normalised to the 99.5th percentile).
export function lumaFromLinear(array) {
  const [height, width] = array.shape, n = width * height, lum = new Float64Array(n);
  for (let i = 0; i < n; i++) lum[i] = .2126 * array.data[i * 3] + .7152 * array.data[i * 3 + 1] + .0722 * array.data[i * 3 + 2];
  const sorted = Float64Array.from(lum).sort(), white = sorted[Math.min(n - 1, Math.floor(.995 * n))] || 1;
  const data = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const c = Math.min(1, Math.max(0, lum[i] / white)), e = c <= .0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - .055;
    data.fill(Math.round(e * 255), i * 4, i * 4 + 3); data[i * 4 + 3] = 255;
  }
  return {data, width, height};
}

export function readLineChart(array, corners) {
  const read = lumaReader(lumaFromLinear(array));
  const focus = readFocus(read, corners), distortion = readDistortion(read, corners), star = readStar(read, corners);
  const s = focus.gratings.map(g => g.sharpness);
  return {focus, distortion, star, meanSharpness: s.reduce((a, v) => a + v, 0) / s.length,
    resolvedRadius: Math.max(...star.map(q => q.resolvedRadius))};
}

// Focal-plane gate: every outer grating column (|x| > .1, off the tilt pivot) is sharpest at the
// matched tilt. `runs` = [{scale, reading}] in sweep order.
export function focalPlaneGate(runs) {
  const columns = new Map();
  for (const {scale, reading} of runs) for (const g of reading.focus.gratings) if (Math.abs(g.x) > .1) {
    const key = g.x.toFixed(3), list = columns.get(key) ?? new Map();
    list.set(scale, [...(list.get(scale) ?? []), g.sharpness]); columns.set(key, list);
  }
  const peaks = [...columns].map(([x, list]) => {
    const best = [...list].map(([scale, v]) => [scale, v.reduce((a, b) => a + b, 0) / v.length]).reduce((a, b) => b[1] > a[1] ? b : a);
    return {x: Number(x), peakScale: best[0]};
  });
  return {peaks, passed: peaks.length > 0 && peaks.every(p => p.peakScale === 1)};
}
