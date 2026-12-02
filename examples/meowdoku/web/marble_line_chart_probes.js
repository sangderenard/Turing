// Distortion and focal-plane probes for the line chart (2026-12-02). Frozen, read-only: every
// expected value comes from evaluating the authored artwork itself at the same card points, so
// nothing is a hand-tuned ideal. Registration is the chart's QR (symbol corners by default).
import {studioLineChartArtwork} from './marble_studio_grid.js';
import {qrCardToImage} from './marble_calibration_map.js';

const {artwork: ART, reference: REF} = studioLineChartArtwork();
export const LINE_CHART_REFERENCE = REF;
const INK = .025, PAPER = .9;
const GRID = [...new Set(REF.lines.map(l => l.at))];   // black paint and white plaster reflectance, as the eye chart's tone probe

// The authored card at a point: ink inside any stroke (rotations included), paper elsewhere.
export function authoredCard(u, v) {
  for (const r of ART.rectangles) {
    const a = -(r.angle ?? 0), dx = u - r.x, dy = v - r.y;
    const x = dx * Math.cos(a) - dy * Math.sin(a), y = dx * Math.sin(a) + dy * Math.cos(a);
    if (Math.abs(x) <= r.width / 2 && Math.abs(y) <= r.height / 2) return INK;
  }
  return PAPER;
}

const mapper = (corners, quietZone) => qrCardToImage(corners, quietZone ? REF.qr.bounds : REF.qr.symbolBounds);
// Bilinear between pixel centres: line centroids need sub-pixel positions (nearest-pixel
// sampling quantised a pinhole render's grid to 0.073 mm rms on a 600 px card).
const sampler = (read, toImage) => (u, v) => {
  const p = toImage(u, v), x = p.x - .5, y = p.y - .5, x0 = Math.floor(x), y0 = Math.floor(y), tx = x - x0, ty = y - y0;
  const at = (i, j) => read(i + .5, j + .5);
  return (at(x0, y0) * (1 - tx) + at(x0 + 1, y0) * tx) * (1 - ty) + (at(x0, y0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1) * tx) * ty;
};

// Modulation of a profile at a given number of cycles over its length, relative to its mean.
function modulation(values, cycles) {
  let re = 0, im = 0, mean = 0;
  values.forEach((v, i) => {const ph = 2 * Math.PI * cycles * (i + .5) / values.length; re += v * Math.cos(ph); im += v * Math.sin(ph); mean += v;});
  mean /= values.length;
  return mean > 0 ? 2 * Math.hypot(re, im) / values.length / mean : 0;
}

// Distortion: at points along every grid line, the perpendicular darkness centroid's offset from
// where the projective map puts the line, in card units (x 64 = mm on the 64 mm card).
// The profile window (+-half) stays inside the clear band around each line (gratings start
// 0.0075 from it) and points within 0.008 of a crossing line are skipped.
export function readDistortion(read, corners, {quietZone = false, spacing = .03, half = .005, samples = 41} = {}) {
  const at = sampler(read, mapper(corners, quietZone)), points = [];
  for (const line of REF.lines) {
    for (let s = line.from + .01; s <= line.to - .01; s += spacing) {
      if (GRID.some(g => Math.abs(s - g) < .008)) continue;
      const profile = [], offsets = [];
      for (let k = 0; k < samples; k++) {
        const d = -half + 2 * half * k / (samples - 1);
        offsets.push(d);
        profile.push(line.axis === 'v' ? at(line.at + d, s) : at(s, line.at + d));
      }
      const paper = Math.max(...profile), dark = profile.map(v => paper - v), mass = dark.reduce((a, b) => a + b, 0);
      if (!(mass > 0)) continue;
      const offset = dark.reduce((a, w, k) => a + w * offsets[k], 0) / mass;
      points.push({axis: line.axis, at: line.at, along: s, offset});
    }
  }
  const rms = Math.sqrt(points.reduce((a, p) => a + p.offset ** 2, 0) / Math.max(1, points.length));
  const max = Math.max(0, ...points.map(p => Math.abs(p.offset)));
  return {points, rmsMm: rms * REF.widthMm, maxMm: max * REF.widthMm};
}

// One grating's sharpness: measured modulation at its bar frequency over the authored one.
function gratingSharpness(at, g, rows = 5, samples = 64) {
  const measure = sample => {
    let total = 0;
    for (let r = 0; r < rows; r++) {
      const along = (r / (rows - 1) - .5) * g.size * .6, profile = [];
      for (let k = 0; k < samples; k++) {
        const across = ((k + .5) / samples - .5) * 4 * g.pitch;
        profile.push(g.orientation === 'vertical' ? sample(g.x + across, g.y + along) : sample(g.x + along, g.y + across));
      }
      total += modulation(profile, 4);
    }
    return total / rows;
  };
  const ideal = measure(authoredCard);
  return ideal > 0 ? measure(at) / ideal : 0;
}

// Focus across the field: per grating sharpness, a plane fitted per orientation (its slope is a
// tilted focal plane), and tangential/sagittal differences at each field point.
export function readFocus(read, corners, {quietZone = false} = {}) {
  const at = sampler(read, mapper(corners, quietZone));
  const gratings = REF.gratings.map(g => ({...g, sharpness: gratingSharpness(at, g)}));
  const plane = orientation => {
    const rows = gratings.filter(g => g.orientation === orientation);
    // Least squares s = a + b x + c y (3x3 normal equations).
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], y = [0, 0, 0];
    for (const g of rows) {const f = [1, g.x, g.y]; for (let i = 0; i < 3; i++) {y[i] += f[i] * g.sharpness; for (let j = 0; j < 3; j++) A[i][j] += f[i] * f[j];}}
    const det = m => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(A);
    if (Math.abs(D) < 1e-12) return {mean: 0, slopeX: 0, slopeY: 0};
    const solve = k => det(A.map((row, i) => row.map((v, j) => j === k ? y[i] : v))) / D;
    return {mean: solve(0), slopeX: solve(1), slopeY: solve(2)};
  };
  const pairs = [];
  for (const g of gratings.filter(g => g.orientation === 'vertical')) {
    const h = gratings.find(o => o.orientation === 'horizontal' && Math.abs(o.y - g.y) < 1e-9 && Math.abs(o.x - g.x - .06) < 1e-9);
    if (h) pairs.push({x: (g.x + h.x) / 2, y: g.y, vertical: g.sharpness, horizontal: h.sharpness, astigmatism: g.sharpness - h.sharpness});
  }
  return {gratings, pairs, vertical: plane('vertical'), horizontal: plane('horizontal')};
}

// The star: modulation around circles at several radii, per 45-degree sector; the resolved
// radius is the smallest radius whose modulation is at least half the authored modulation there.
export function readStar(read, corners, {quietZone = false, radii = 12, sectors = 8, samples = 96} = {}) {
  const at = sampler(read, mapper(corners, quietZone)), s = REF.star, out = [];
  for (let k = 0; k < sectors; k++) {
    const a0 = -Math.PI + 2 * Math.PI * k / sectors, a1 = a0 + 2 * Math.PI / sectors, cycles = s.spokes / sectors;
    let resolved = null;
    const profile = [];
    for (let i = 0; i < radii; i++) {
      const r = s.r0 + (s.r1 - s.r0) * (i + .5) / radii;
      const arc = f => Array.from({length: samples}, (_, j) => {const a = a0 + (a1 - a0) * (j + .5) / samples; return f(s.x + r * Math.cos(a), s.y + r * Math.sin(a));});
      const ideal = modulation(arc(authoredCard), cycles), measured = modulation(arc(at), cycles), ratio = ideal > 0 ? measured / ideal : 0;
      profile.push({r, ratio});
      if (resolved === null && ratio >= .5) resolved = r;
    }
    out.push({sector: k, from: a0, to: a1, resolvedRadius: resolved ?? Infinity, profile});
  }
  return out;
}
