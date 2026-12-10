// The viewer's eye: a pupil and retina that adapt to the light reaching them.
//
// Lineage: the Alpha Kakarot renderer (C:\Alpha, Kakarot/Renderer/shaders iris.glsl and
// retina.glsl). There image brightness scaled with pupil area, and the retina metered a
// centre-weighted image against mid-grey, opened slowly when it was too dark and closed
// quickly, in proportion to the clipped highlights ("pain"), when it was too bright.
//
// Here the eye is one gain, in stops, applied to linear light after the camera has put its
// light on the film. It belongs to whoever is looking, not to any camera: a tripod camera,
// a person's own eyes in the world or a live ray view all hand it light, and it adapts.
//
// Standard values, each named for what it is:
// - middle grey 0.18: the reflectance an averaging light meter renders as mid-tone;
// - the 99th percentile: the highlight convention the ray display's automatic white uses;
// - closing faster than opening: the pupil light reflex constricts within about half a
//   second and re-dilates over several seconds. Both are settings of the eye.
export const EYE_MIDDLE_GREY = .18;
export const EYE_HIGHLIGHT_PERCENTILE = .99;
export const EYE_CLOSE_SECONDS = .5;
export const EYE_OPEN_SECONDS = 4;
export const EYE_PREFERENCE_STOPS = Object.freeze([-6, 6]);
// The meter reads an 8-bit display. Once its signal falls below a code value,
// it cannot justify unlimited adaptation to an unseen scene. Keep the eye's
// adjustment within the display's useful range around its initial film gain.
export const EYE_DISPLAY_ADAPTATION_STOPS = 12;
// Eye normal (2026-12-02): the eye adapts to the centre-weighted LOG-average luminance (the
// geometric mean, the photographic "key"), as vision does, not the arithmetic mean that a few
// bright pixels drag upward.
const LOG_FLOOR = 1e-6;

const decode = value => {const s = value / 255; return s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4;};
const SRGB_TO_LINEAR = Float64Array.from({length: 256}, (_, i) => decode(i));

// Meter a displayed sRGB image (RGBA bytes). Returns the centre-weighted mean linear luminance
// (the Alpha retina's weight exp(-2 r^2) about the image centre, r in image-height units), the
// 99th-percentile luminance and the fraction of pixels at display white in any channel.
export function meterImage(rgba, width, height, hotPercent = 1) {
  if (!(width > 0 && height > 0) || rgba.length < width * height * 4) throw new RangeError("Invalid image to meter.");
  if (!(hotPercent >= .1 && hotPercent <= 25)) throw new RangeError("Hot percent must be between 0.1 and 25.");
  let weighted = 0, weights = 0, clipped = 0, logWeighted = 0;
  const luminance = new Float64Array(width * height), stops = new Float64Array(width * height), centreWeight = new Float64Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4, r = SRGB_TO_LINEAR[rgba[i]], g = SRGB_TO_LINEAR[rgba[i + 1]], b = SRGB_TO_LINEAR[rgba[i + 2]];
    const l = .2126 * r + .7152 * g + .0722 * b, dx = (x + .5) / height - width / (2 * height), dy = (y + .5) / height - .5;
    const w = Math.exp(-2 * (dx * dx + dy * dy));
    weighted += w * l; weights += w; luminance[y * width + x] = l;
    logWeighted += w * Math.log2(l + LOG_FLOOR);
    stops[y * width + x] = Math.log2((l + LOG_FLOOR) / EYE_MIDDLE_GREY); centreWeight[y * width + x] = w;
    if (rgba[i] === 255 || rgba[i + 1] === 255 || rgba[i + 2] === 255) clipped++;
  }
  luminance.sort();
  return {centre: weighted / weights, logAverage: 2 ** (logWeighted / weights) - LOG_FLOOR,
    highlight: luminance[Math.min(luminance.length - 1, Math.floor((1-hotPercent/100) * luminance.length))],
    clipped: clipped / (width * height), stops, weights: centreWeight};
}

// How many stops the eye wants to move for a metered image, before its speed is applied:
// toward middle grey (shifted by the viewer's preference), never opening past the point where
// highlights reach display white, and closing in proportion to clipped highlights when more
// than the highlight percentile's share of the image is already at white.
export function eyeError(meter, preferenceStops = 0, hotPercent = 1) {
  if (!(hotPercent >= .1 && hotPercent <= 25)) throw new RangeError("Hot percent must be between 0.1 and 25.");
  const grey = EYE_MIDDLE_GREY * 2 ** preferenceStops, allowed = hotPercent/100;
  const normal = meter.logAverage ?? meter.centre;
  let stops = normal > 0 ? Math.log2(grey / normal) : Infinity;
  if (meter.highlight > 0) stops = Math.min(stops, Math.log2(1 / meter.highlight));
  if (meter.clipped > allowed) stops = Math.min(stops, -Math.log2(meter.clipped / allowed));
  return Number.isFinite(stops) ? stops : 0;
}

export function createViewerEye({adapting = true, preferenceStops = 0, hotPercent = 1, closeSeconds = EYE_CLOSE_SECONDS, openSeconds = EYE_OPEN_SECONDS} = {}) {
  let stops = null, referenceStops = null;
  const bound = () => {
    if (referenceStops !== null) stops = Math.max(referenceStops - EYE_DISPLAY_ADAPTATION_STOPS,
      Math.min(referenceStops + EYE_DISPLAY_ADAPTATION_STOPS, stops));
  };
  const eye = {
    adapting, preferenceStops, hotPercent, closeSeconds, openSeconds,
    // The eye's gain for light arriving at this level. A new eye starts adapted to it.
    gain(arrivingScale) {
      referenceStops = arrivingScale > 0 ? -Math.log2(arrivingScale) : 0;
      if (stops === null) stops = referenceStops;
      bound();
      return 2 ** stops;
    },
    get stops() { return stops; },
    set stops(value) { if (typeof value === "number" && Number.isFinite(value)) { stops = value; referenceStops = value; } },
    // Move toward the metered target at the eye's own speed; dt in seconds.
    adapt(meter, dt) {
      if (!eye.adapting || stops === null || !(dt > 0)) return 0;
      const error = eyeError(meter, eye.preferenceStops, eye.hotPercent);
      const before = stops;
      stops += error * (1 - Math.exp(-dt / (error < 0 ? eye.closeSeconds : eye.openSeconds)));
      bound();
      return stops - before;
    },
  };
  return eye;
}

// A curve the eye learns (2026-12-02). Three units, one each for darks, mids and highs, each a
// gain in stops on a smooth bump over displayed log luminance (stops from middle grey). Each
// watches its own statistic of the image it sees (centre-weighted, like the eye's meter) and
// slowly learns by a delta rule:
// - darks: the 10th percentile; lift it while it sits more than 3 stops under grey;
// - mids: the median; hold it on grey;
// - highs: the 99th percentile; pull it down while it is above just-under-white.
// A unit whose condition is already met relaxes toward zero, so nothing drifts. The curve acts
// on luminance (colour ratios are kept) and its gains are bounded so it never inverts:
// slope >= 1 - 3 * EYE_CURVE_LIMIT / (EYE_CURVE_WIDTH * sqrt(e)) > 0.
export const EYE_CURVE_CENTRES = Object.freeze([-4, 0, 2]);
export const EYE_CURVE_PERCENTILES = Object.freeze([.1, .5, .99]);
export const EYE_CURVE_DARK_FLOOR = -3;                          // stops from grey
export const EYE_CURVE_HIGH_CEILING = Math.log2(.95 / EYE_MIDDLE_GREY);
export const EYE_CURVE_TARGETS = Object.freeze([EYE_CURVE_DARK_FLOOR, 0, EYE_CURVE_HIGH_CEILING]);
export const EYE_CURVE_WIDTH = 2;
export const EYE_CURVE_LIMIT = 1;
export const EYE_CURVE_SECONDS = 20;

const bump = (x, centre) => Math.exp(-.5 * ((x - centre) / EYE_CURVE_WIDTH) ** 2);

export function eyeCurveStops(x, weights) {
  return x + weights.reduce((sum, w, k) => sum + w * bump(x, EYE_CURVE_CENTRES[k]), 0);
}

function weightedPercentiles(values, weights, fractions) {
  const order = Array.from(values.keys()).sort((a, b) => values[a] - values[b]);
  let total = 0; for (const i of order) total += weights[i];
  const out = [], goals = fractions.map(f => f * total);
  let running = 0, k = 0;
  for (const i of order) {
    running += weights[i];
    while (k < goals.length && running >= goals[k]) { out.push(values[i]); k++; }
  }
  while (out.length < fractions.length) out.push(values[order.at(-1)]);
  return out;
}

export function createEyeCurve({learning = true, seconds = EYE_CURVE_SECONDS} = {}) {
  const weights = [0, 0, 0];
  const curve = {
    learning, seconds,
    get weights() { return [...weights]; },
    reset() { weights.fill(0); },
    // An explicit move of one unit (the probe tool's Step), within the same bound.
    nudge(k, delta) { if (k >= 0 && k < 3 && Number.isFinite(delta)) weights[k] = Math.max(-EYE_CURVE_LIMIT, Math.min(EYE_CURVE_LIMIT, weights[k] + delta)); },
    // One learning step from a meterImage result (the displayed image); dt in seconds.
    learn(meter, dt) {
      if (!curve.learning || !(dt > 0) || !meter?.stops?.length) return [0, 0, 0];
      const rate = 1 - Math.exp(-dt / curve.seconds);
      const [dark, mid, high] = weightedPercentiles(meter.stops, meter.weights, EYE_CURVE_PERCENTILES);
      const error = [
        dark < EYE_CURVE_DARK_FLOOR ? EYE_CURVE_DARK_FLOOR - dark : -weights[0],
        -mid,
        high > EYE_CURVE_HIGH_CEILING ? EYE_CURVE_HIGH_CEILING - high : -weights[2],
      ];
      const step = error.map(e => rate * e);
      for (let k = 0; k < 3; k++) weights[k] = Math.max(-EYE_CURVE_LIMIT, Math.min(EYE_CURVE_LIMIT, weights[k] + step[k]));
      return step;
    },
  };
  return curve;
}
