// Present scene, one light at a time (calibration mode "studio-per-light", calibration round-up
// 2026-12-02). The scene is left exactly as it is; only the lights change: one ordinary ray
// photo per light that is on (every other emitter at zero), plus one with every light on.
// Gates: the one-light frames add up to the all-on frame, and each light's frame carries that
// light's own colour.
//
// A light is an emissive fixture material: a named emitter record with gain > 0, or a pbr row
// with authored emission (pbr[8:11]). Soloing zeroes the others' record gain and emission.
import {STUDIO_LIGHTS} from './marble_light_strengths.js';

export const PER_LIGHT_MODE = 'studio-per-light';
const EMISSION = [8, 9, 10], PBR_STRIDE = 16;

export function sceneLights(fixtures) {
  const pbr = fixtures?.pbr, records = fixtures?.emitter_profiles?.records ?? [];
  if (!pbr || pbr.length % PBR_STRIDE) throw Error('The present scene has no fixture materials to light');
  const lights = new Map();
  for (const record of records) if (record.gain > 0) lights.set(record.material, record.profile);
  for (let m = 0; m < pbr.length / PBR_STRIDE; m++)
    if (!lights.has(m) && EMISSION.some(i => pbr[m * PBR_STRIDE + i] > 0) &&
        !records.some(record => record.material === m)) lights.set(m, null);
  return [...lights].sort((a, b) => a[0] - b[0]).map(([material, profile]) => ({
    material, profile,
    label: (material < STUDIO_LIGHTS.length ? STUDIO_LIGHTS[material].label : `Emitter ${material}`) +
      (profile ? ` (${profile})` : '')}));
}

// The fixtures with only `material` emitting (null: every light as authored).
export function soloFixtures(fixtures, material) {
  const pbr = Float64Array.from(fixtures.pbr), lights = sceneLights(fixtures);
  if (material !== null && !lights.some(light => light.material === material)) throw Error(`Material ${material} is not a light in this scene`);
  for (const light of lights) if (material !== null && light.material !== material)
    for (const i of EMISSION) pbr[light.material * PBR_STRIDE + i] = 0;
  const profiles = fixtures.emitter_profiles && {...fixtures.emitter_profiles,
    records: fixtures.emitter_profiles.records.map(record =>
      material === null || record.material === material ? {...record} : {...record, gain: 0})};
  return {...fixtures, pbr: Array.from(pbr), ...(profiles ? {emitter_profiles: profiles} : {})};
}

const bandTotals = array => {
  const totals = [0, 0, 0];
  for (let i = 0; i < array.data.length; i += 3) for (let b = 0; b < 3; b++) totals[b] += array.data[i + b];
  return totals;
};
const bandMedians = array => [0, 1, 2].map(b => {
  const values = new Float64Array(array.data.length / 3);
  for (let i = 0; i < values.length; i++) values[i] = array.data[i * 3 + b];
  values.sort(); return values[values.length >> 1];
});
const ratio = v => v.map(x => x / (v[1] || 1));

// Gates over the raw sensor arrays (650/550/450 nm, [H,W,3]). `whites` are the frames' own
// as-shot white lines (their colour profiles), i.e. each light's colour in the transport lines.
export function perLightGates(solos, all, whites, {additivity = .1, colour = .02} = {}) {
  const sum = [0, 0, 0];
  for (const solo of solos) bandTotals(solo).forEach((v, b) => { sum[b] += v; });
  const total = bandTotals(all), additivityError = Math.max(...total.map((v, b) => Math.abs(sum[b] - v) / Math.max(v, 1e-300)));
  const lights = solos.map((solo, k) => {
    const lamp = ratio(whites[k]), median = ratio(bandMedians(solo)), mean = ratio(bandTotals(solo));
    const medianError = Math.max(...median.map((v, b) => Math.abs(v / lamp[b] - 1)));
    const meanError = Math.max(...mean.map((v, b) => Math.abs(v / lamp[b] - 1)));
    return {lamp, median, mean, medianError, meanError, passed: medianError <= colour};
  });
  return {additivity: {sum, total, error: additivityError, limit: additivity, passed: additivityError <= additivity},
    lights, colourLimit: colour,
    meaning: 'median = the typical pixel; mean = all light reaching the sensor. A mean far from the lamp with a matching median is estimator bias (rare paths of another colour).'};
}
