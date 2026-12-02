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

const decode = value => {const s = value / 255; return s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4;};
const SRGB_TO_LINEAR = Float64Array.from({length: 256}, (_, i) => decode(i));

// Meter a displayed sRGB image (RGBA bytes). Returns the centre-weighted mean linear luminance
// (the Alpha retina's weight exp(-2 r^2) about the image centre, r in image-height units), the
// 99th-percentile luminance and the fraction of pixels at display white in any channel.
export function meterImage(rgba, width, height) {
  if (!(width > 0 && height > 0) || rgba.length < width * height * 4) throw new RangeError("Invalid image to meter.");
  let weighted = 0, weights = 0, clipped = 0;
  const luminance = new Float64Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4, r = SRGB_TO_LINEAR[rgba[i]], g = SRGB_TO_LINEAR[rgba[i + 1]], b = SRGB_TO_LINEAR[rgba[i + 2]];
    const l = .2126 * r + .7152 * g + .0722 * b, dx = (x + .5) / height - width / (2 * height), dy = (y + .5) / height - .5;
    const w = Math.exp(-2 * (dx * dx + dy * dy));
    weighted += w * l; weights += w; luminance[y * width + x] = l;
    if (rgba[i] === 255 || rgba[i + 1] === 255 || rgba[i + 2] === 255) clipped++;
  }
  luminance.sort();
  return {centre: weighted / weights, highlight: luminance[Math.min(luminance.length - 1, Math.floor(EYE_HIGHLIGHT_PERCENTILE * luminance.length))],
    clipped: clipped / (width * height)};
}

// How many stops the eye wants to move for a metered image, before its speed is applied:
// toward middle grey (shifted by the viewer's preference), never opening past the point where
// highlights reach display white, and closing in proportion to clipped highlights when more
// than the highlight percentile's share of the image is already at white.
export function eyeError(meter, preferenceStops = 0) {
  const grey = EYE_MIDDLE_GREY * 2 ** preferenceStops, allowed = 1 - EYE_HIGHLIGHT_PERCENTILE;
  let stops = meter.centre > 0 ? Math.log2(grey / meter.centre) : Infinity;
  if (meter.highlight > 0) stops = Math.min(stops, Math.log2(1 / meter.highlight));
  if (meter.clipped > allowed) stops = Math.min(stops, -Math.log2(meter.clipped / allowed));
  return Number.isFinite(stops) ? stops : 0;
}

export function createViewerEye({adapting = true, preferenceStops = 0, closeSeconds = EYE_CLOSE_SECONDS, openSeconds = EYE_OPEN_SECONDS} = {}) {
  let stops = null;
  const eye = {
    adapting, preferenceStops, closeSeconds, openSeconds,
    // The eye's gain for light arriving at this level. A new eye starts adapted to it.
    gain(arrivingScale) {
      if (stops === null) stops = arrivingScale > 0 ? -Math.log2(arrivingScale) : 0;
      return 2 ** stops;
    },
    get stops() { return stops; },
    set stops(value) { if (typeof value === "number" && Number.isFinite(value)) stops = value; },
    // Move toward the metered target at the eye's own speed; dt in seconds.
    adapt(meter, dt) {
      if (!eye.adapting || stops === null || !(dt > 0)) return 0;
      const error = eyeError(meter, eye.preferenceStops);
      const step = error * (1 - Math.exp(-dt / (error < 0 ? eye.closeSeconds : eye.openSeconds)));
      stops += step;
      return step;
    },
  };
  return eye;
}
