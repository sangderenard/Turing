// One rule for colour pickers: an <input type="color"> value is sRGB-encoded (what the swatch
// shows); every Studio table, light filter and shader uniform is linear. Decode once on the
// way in, encode once on the way out (IEC 61966-2-1 piecewise transfer).
//
// 2026-12-02 (colour audit step 3): both readers did parseInt/255 with no decode, so #808080
// became 0.502 linear instead of 0.216 and every picked colour was too light and too pale.
export function srgbToLinear(v) {
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
}
export function linearToSrgb(v) {
  const c = Math.max(0, Math.min(1, v));
  return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
}
export function hexToLinearRgb(value) {
  if (!/^#[0-9a-fA-F]{6}$/.test(String(value))) throw new Error(`Invalid colour "${value}"`);
  return [1, 3, 5].map(k => srgbToLinear(parseInt(value.slice(k, k + 2), 16) / 255));
}
export function linearRgbToHex(rgb) {
  return "#" + rgb.map(v => Math.round(linearToSrgb(v) * 255).toString(16).padStart(2, "0")).join("");
}
