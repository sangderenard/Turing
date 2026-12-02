// Gradient-probe calibration (2026-12-02): small FROZEN probes read how well the tumbling-E
// chart registers in the rendered frame; the tool reads their gradient with respect to the
// scene, camera and eye parameters. The probes never learn. (Design note:
// GRADIENT_PROBE_CALIBRATION_DESIGN_2026-12-02.md; owner chose tumbling E, matched filters,
// arrows plus a Step button.)
import {studioEyeChartArtwork,EYE_CHART_ORIENTATIONS} from './marble_studio_grid.js';
import {qrCardToImage} from './marble_calibration_map.js';
import {eyeCurveStops,EYE_MIDDLE_GREY} from './viewer_eye.js';

export const PROBE_PATCH = 8;           // samples per optotype side
export const PROBE_TEMPERATURE = 8;     // softmax sharpness of the matched-filter logits
export const PROBE_TONE_WEIGHT = .5;    // objective = acuity rows - weight * tone error (stops)
const CHART = studioEyeChartArtwork().reference;
const AUTHORED_CONTRAST_STOPS = Math.log2(.90 / .025);   // white plaster over black paint

const decode = v => {const s = v / 255; return s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4;};
const DECODE = Float64Array.from({length: 256}, (_, i) => decode(i));
const encode = l => {const c = Math.max(0, Math.min(1, l)); return Math.round(255 * (c <= .0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - .055));};

// The four orientation templates: E stroke coverage on the probe grid (4 x 4 supersampled),
// zero mean and unit norm. Same strokes and quarter turns as studioEyeChartArtwork.
const STROKES = [[-2, 0, 1, 5], [.5, 2, 4, 1], [.5, 0, 4, 1], [.5, -2, 4, 1]];
function strokeCoverage(orientation, n) {
  const rects = STROKES.map(([x, y, w, h]) => {for (let q = 0; q < orientation; q++) [x, y, w, h] = [-y, x, h, w]; return [x, y, w, h];});
  const cover = new Float64Array(n * n), ss = 4;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    let hit = 0;
    for (let b = 0; b < ss; b++) for (let a = 0; a < ss; a++) {
      const x = ((i + (a + .5) / ss) / n - .5) * 5, y = (.5 - (j + (b + .5) / ss) / n) * 5;
      if (rects.some(([cx, cy, w, h]) => Math.abs(x - cx) <= w / 2 && Math.abs(y - cy) <= h / 2)) hit++;
    }
    cover[j * n + i] = hit / (ss * ss);
  }
  return cover;
}
const centred = v => {const m = v.reduce((s, x) => s + x, 0) / v.length; return v.map(x => x - m);};
// Zero-mean stroke coverage of each orientation: the ideal observer's templates.
export const PROBE_TEMPLATES = Object.freeze(EYE_CHART_ORIENTATIONS.map((_, k) => Object.freeze(centred(Array.from(strokeCoverage(k, PROBE_PATCH))))));

// A pixel reader over an RGBA image, returning linear luminance; `shade` optionally maps a
// pixel's (linear rgb) to what other display parameters would have shown (see reshader).
export function lumaReader({data, width, height}, shade = null) {
  const cache = new Map();
  return (x, y) => {
    const px = Math.max(0, Math.min(width - 1, Math.floor(x))), py = Math.max(0, Math.min(height - 1, Math.floor(y))), i = py * width + px;
    let v = cache.get(i);
    if (v === undefined) {
      let r = DECODE[data[4 * i]], g = DECODE[data[4 * i + 1]], b = DECODE[data[4 * i + 2]];
      if (shade) [r, g, b] = shade(r, g, b);
      v = .2126 * r + .7152 * g + .0722 * b; cache.set(i, v);
    }
    return v;
  };
}

// Sample one optotype's registered cell into an n x n luminance patch (row-major, top first).
// Each cell is the 4 x 4 area average of the frame over that cell, the same footprint the
// templates integrate, so a sharp E matches its template exactly and blur can only lower the
// match. (Point samples made sharp patches binary against fractional templates, so the probe
// preferred defocus: measured 0.90 sharp vs 0.95-0.98 blurred on the large rows.)
export function sampleOptotype(read, toImage, {x, y, size}, n = PROBE_PATCH) {
  const out = new Float64Array(n * n), ss = 4;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let b = 0; b < ss; b++) for (let a = 0; a < ss; a++) {
      const p = toImage(x + ((i + (a + .5) / ss) / n - .5) * size, y + (.5 - (j + (b + .5) / ss) / n) * size);
      sum += read(p.x, p.y);
    }
    out[j * n + i] = sum / (ss * ss);
  }
  return out;
}

// The frozen four-way classifier: an ideal observer. The patch is put in contrast units
// (darkness relative to its own mean, so exposure alone changes nothing) and each orientation
// scores the log-likelihood that its template plus noise made it: logit_k = Q.T_k / sigma^2
// (all templates have the same energy). The noise is a fixed perceptual floor plus the 8-bit
// display quantisation at this brightness, so blur (which shrinks the gap between templates)
// and crushed or clipped tones (which add quantisation noise or remove contrast) both lower
// legibility, and nothing else does.
export const PROBE_CONTRAST_NOISE = .35;
function quantisationContrast(mean) {
  const code = 255 * (mean <= .0031308 ? 12.92 * mean : 1.055 * mean ** (1 / 2.4) - .055);
  const lo = decode(Math.max(0, code - .5) * 1), hi = decode(Math.min(255, code + .5) * 1);
  return (hi - lo) / Math.sqrt(12) / Math.max(mean, 1e-9);
}
export function classifyOptotype(patch) {
  const mean = patch.reduce((s, v) => s + v, 0) / patch.length;
  if (!(mean > 0)) return [.25, .25, .25, .25];
  const q = Array.from(patch, v => (mean - v) / mean), qc = centred(q);
  const sigma2 = PROBE_CONTRAST_NOISE ** 2 + quantisationContrast(mean) ** 2;
  const logits = PROBE_TEMPLATES.map(t => t.reduce((s, w, i) => s + w * qc[i], 0) / sigma2);
  const top = Math.max(...logits), e = logits.map(l => Math.exp(l - top)), z = e.reduce((s, v) => s + v, 0);
  return e.map(v => v / z);
}

// Read the whole chart. corners: the chart QR's corners in image pixels, top-left, top-right,
// bottom-right, bottom-left; by default the symbol square (BarcodeDetector's cornerPoints),
// or the quiet-zone square with {quietZone:true}.
export function readEyeChart(read, corners, {quietZone = false} = {}) {
  const toImage = qrCardToImage(corners, quietZone ? CHART.qr.bounds : CHART.qr.symbolBounds), rows = [];
  let ink = 0, inkWeight = 0, paper = 0, paperWeight = 0;
  for (const o of CHART.optotypes) {
    const patch = sampleOptotype(read, toImage, o), p = classifyOptotype(patch)[EYE_CHART_ORIENTATIONS.indexOf(o.orientation)];
    (rows[o.row] ??= []).push(p);
    if (o.row === 0) {   // tone from the largest, best-resolved row (orientation-specific mask)
      const mask = strokeCoverage(EYE_CHART_ORIENTATIONS.indexOf(o.orientation), PROBE_PATCH);
      patch.forEach((v, i) => {if (mask[i] > .99) {ink += v; inkWeight++;} else if (mask[i] < .01) {paper += v; paperWeight++;}});
    }
  }
  const legibility = rows.map(r => Math.max(0, (r.reduce((s, v) => s + v, 0) / r.length - .25) / .75));
  let carried = 1, acuity = 0;
  for (const l of legibility) {carried *= l; acuity += carried;}   // smaller rows count once larger ones read
  const measured = inkWeight && paperWeight && ink > 0 ? Math.log2((paper / paperWeight) / (ink / inkWeight)) : 0;
  const toneError = Math.abs(measured - AUTHORED_CONTRAST_STOPS);
  return {legibility, acuity, readRows: legibility.filter(l => l > .5).length,
    tone: {measuredStops: measured, authoredStops: AUTHORED_CONTRAST_STOPS, errorStops: toneError},
    objective: acuity - PROBE_TONE_WEIGHT * toneError};
}

// Display-side reshading: what the frame would have shown with a different eye gain (stops)
// or curve, from the frame shown with the current ones. Inverts the current monotone curve
// per pixel (bisection); colour ratios are kept; clipped pixels stay clipped.
export function displayReshader(current, next) {
  const dStops = (next.gainStops ?? 0) - (current.gainStops ?? 0);
  return (r, g, b) => {
    const l = .2126 * r + .7152 * g + .0722 * b;
    if (!(l > 0) || Math.max(r, g, b) >= .999) return [r, g, b];
    const y = Math.log2(l / EYE_MIDDLE_GREY);
    let lo = y - 8, hi = y + 8;
    for (let k = 0; k < 40; k++) {const mid = (lo + hi) / 2; if (eyeCurveStops(mid, current.weights) < y) lo = mid; else hi = mid;}
    const x = (lo + hi) / 2, y2 = eyeCurveStops(x + dStops, next.weights), s = 2 ** (y2 - y);
    return [Math.min(1, r * s), Math.min(1, g * s), Math.min(1, b * s)];
  };
}

// Central-difference gradients of the objective for the display-side parameters, from one frame.
// Returns [{name, value, gradient (objective per stop)}]; nothing is changed.
export function displayGradients(image, corners, eye, step = .1, options = {}) {
  const base = {gainStops: eye.gainStops, weights: [...eye.weights]};
  const score = next => readEyeChart(lumaReader(image, displayReshader(base, next)), corners, options).objective;
  const out = [];
  const plus = {...base, gainStops: base.gainStops + step}, minus = {...base, gainStops: base.gainStops - step};
  out.push({name: 'eye gain', value: base.gainStops, gradient: (score(plus) - score(minus)) / (2 * step)});
  ['darks', 'mids', 'highs'].forEach((name, k) => {
    const up = [...base.weights], down = [...base.weights]; up[k] += step; down[k] -= step;
    out.push({name: `eye curve ${name}`, value: base.weights[k], gradient: (score({...base, weights: up}) - score({...base, weights: down})) / (2 * step)});
  });
  return out;
}

export {encode as encodeDisplay, CHART as EYE_CHART_REFERENCE};
