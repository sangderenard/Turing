// Projection families of the Studio camera, kept apart from any lens prescription.
// A projection says where on the film a direction lands: image radius r for a ray at
// field angle theta from the axis, for focal length f. It says nothing about glass,
// coverage, focus or light falloff. Each family has its own domain; 180 degrees of
// full field is the limit of the rectilinear family only.
//
//   rectilinear    r = f tan(theta)        theta below 90 degrees
//   equidistant    r = f theta             theta up to 180 degrees
//   equisolid      r = 2 f sin(theta / 2)  theta up to 180 degrees
//   stereographic  r = 2 f tan(theta / 2)  theta below 180 degrees
//   orthographic   r = f sin(theta)        theta up to 90 degrees
//
// marble_projection.py states the same law for the server; one table of cases,
// tests/meowdoku_projection_cases.json, holds the two together.
const FAMILIES = Object.freeze({
  rectilinear: {forward: Math.tan, inverse: Math.atan, limit: Math.PI / 2, closed: false},
  equidistant: {forward: t => t, inverse: p => p, limit: Math.PI, closed: true},
  equisolid: {forward: t => 2 * Math.sin(t / 2), inverse: p => 2 * Math.asin(p / 2), limit: Math.PI, closed: true},
  stereographic: {forward: t => 2 * Math.tan(t / 2), inverse: p => 2 * Math.atan(p / 2), limit: Math.PI, closed: false},
  orthographic: {forward: Math.sin, inverse: Math.asin, limit: Math.PI / 2, closed: true},
});
export const PROJECTIONS = Object.freeze(Object.keys(FAMILIES));
const family = projection => {
  if (!Object.hasOwn(FAMILIES, projection)) throw new RangeError(`Unknown projection ${projection}; the families are ${PROJECTIONS.join(", ")}.`);
  return FAMILIES[projection];
};
const positive = (value, name) => {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) throw new RangeError(`${name} must be positive and finite.`);
  return value;
};
const degrees = radians => radians * 180 / Math.PI;

// Largest field angle from the axis in radians, and whether it is itself reachable.
export function halfFieldLimit(projection) {
  const {limit, closed} = family(projection);
  return {limit, closed};
}
// Radius on the film beyond which the family has no direction; Infinity where it has none.
export function imageCircleRadius(projection, focalLengthM) {
  const {forward, limit, closed} = family(projection), f = positive(focalLengthM, "Focal length (m)");
  return closed ? f * forward(limit) : Infinity;
}
// Film radius in metres of a ray at field angle theta (radians) from the axis.
export function imageRadius(projection, theta, focalLengthM) {
  const {forward, limit, closed} = family(projection), f = positive(focalLengthM, "Focal length (m)");
  if (typeof theta !== "number" || !Number.isFinite(theta) || theta < 0 || theta > limit || (theta === limit && !closed))
    throw new RangeError(`The ${projection} projection has no image point at a field angle of ${Number.isFinite(theta) ? degrees(theta) : theta} degrees; its domain ends ${closed ? "at" : "below"} ${degrees(limit)} degrees from the axis.`);
  return f * forward(theta);
}
// Field angle in radians of the ray that lands at a film radius; the inverse of imageRadius.
export function fieldAngle(projection, radiusM, focalLengthM) {
  const {inverse} = family(projection), f = positive(focalLengthM, "Focal length (m)");
  if (typeof radiusM !== "number" || !Number.isFinite(radiusM) || radiusM < 0) throw new RangeError("Film radius (m) must be finite and not negative.");
  const circle = imageCircleRadius(projection, f);
  if (radiusM > circle) throw new RangeError(`A film radius of ${radiusM * 1000} mm lies outside the ${projection} image circle of ${circle * 1000} mm at this focal length.`);
  return inverse(radiusM / f);
}
// Horizontal, vertical and diagonal full fields of a film gate, in degrees. These are three
// different numbers and none stands for another. A field is null where that extent of the
// gate lies outside the family's image circle: the film there receives no direction at all.
export function gateFields(projection, gateWidthM, gateHeightM, focalLengthM) {
  const width = positive(gateWidthM, "Gate width (m)"), height = positive(gateHeightM, "Gate height (m)");
  const circle = imageCircleRadius(projection, focalLengthM);
  const result = {projection, image_circle_radius_m: circle === Infinity ? null : circle};
  for (const [name, extent] of [["horizontal", width], ["vertical", height], ["diagonal", Math.hypot(width, height)]])
    result[`${name}_degrees`] = extent / 2 > circle ? null : degrees(2 * fieldAngle(projection, extent / 2, focalLengthM));
  return result;
}
