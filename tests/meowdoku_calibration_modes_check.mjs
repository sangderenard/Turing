// Calibration round-up (2026-12-02): the modes panel contract and "present scene, one light at a
// time" (light enumeration, solo fixtures, additivity and per-light colour gates). CPU only.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {sceneLights, soloFixtures, perLightGates} from '../examples/meowdoku/web/marble_calibration_per_light.js';
import {CARD_ACTIONS, loadCalibrationModes} from '../examples/meowdoku/web/marble_calibration_modes.js';

// Three lights: material 0 named (gain 1), material 2 named (gain 2), material 4 authored emission
// only; material 1 is a named record at gain 0 (off) and material 3 is plain.
const pbr = new Array(5 * 16).fill(0);
for (const m of [0, 2, 4]) pbr.fill(30, m * 16 + 8, m * 16 + 11);
const record = (material, gain) => ({material, profile: 'led_cool_white', revision: 'r', gain, filter: null});
const fixtures = {pbr, emitter_profiles: {version: 1, records: [record(0, 1), record(1, 0), record(2, 2)]}};
const lights = sceneLights(fixtures);
assert.deepEqual(lights.map(l => l.material), [0, 2, 4], 'lights are the emitters that are on');
assert.equal(lights[0].profile, 'led_cool_white');
assert.equal(lights[2].profile, null);

const solo = soloFixtures(fixtures, 2);
assert.deepEqual(solo.emitter_profiles.records.map(r => r.gain), [0, 0, 2], 'only the solo light keeps its gain');
for (const m of [0, 4]) assert.ok(solo.pbr.slice(m * 16 + 8, m * 16 + 11).every(v => v === 0), `material ${m} is dark`);
assert.deepEqual(solo.pbr.slice(2 * 16 + 8, 2 * 16 + 11), [30, 30, 30]);
assert.deepEqual(fixtures.pbr.slice(8, 11), [30, 30, 30], 'the present scene is not modified');
assert.deepEqual(soloFixtures(fixtures, null).emitter_profiles.records.map(r => r.gain), [1, 0, 2]);
assert.throws(() => soloFixtures(fixtures, 3), /not a light/);

// Gates on synthetic sensor frames: light A is lamp-coloured everywhere; light B is lamp-coloured
// at the typical pixel but one pixel carries a red spike (estimator bias).
const frame = (pixels) => ({shape: [1, pixels.length, 3], dtype: '<f8', data: Float64Array.from(pixels.flat())});
const lampA = [0.5, 1, 0.8], lampB = [1, 1, 1];
const a = frame(Array.from({length: 9}, () => lampA));
const b = frame([...Array.from({length: 8}, () => lampB), [40, 1, 1]]);
const all = frame(a.data.length ? Array.from({length: 9}, (_, i) => [0, 1, 2].map(c => a.data[i * 3 + c] + b.data[i * 3 + c])) : []);
const gates = perLightGates([a, b], all, [lampA, lampB]);
assert.equal(gates.additivity.passed, true);
assert.ok(gates.additivity.error < 1e-12);
assert.equal(gates.lights[0].passed, true);
assert.ok(gates.lights[0].meanError < 1e-12);
assert.equal(gates.lights[1].passed, true, 'the typical pixel matches the lamp');
assert.ok(gates.lights[1].meanError > .5, 'the spike shows as all-light colour error');
const short = frame(Array.from({length: 9}, () => [0, 0, 0]));
assert.equal(perLightGates([a, b], short, [lampA, lampB]).additivity.passed, false);

// Panel contract: every card a registered mode names has a Studio control that exists.
const html = fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.html', import.meta.url), 'utf8');
const gobos = fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio_gobos.js', import.meta.url), 'utf8');
for (const [card, action] of Object.entries(CARD_ACTIONS)) {
  if (action.button) assert.ok(gobos.includes(`'${action.button}'`) || gobos.includes(`"${action.button}"`) || html.includes(`id="${action.button}"`), `${card} control ${action.button}`);
  else assert.ok(html.includes(`id="${action.select}"`) && html.includes(`value="${action.value}"`), `${card} select`);
}
assert.ok(html.includes('id="calibration-modes"'));
const served = {schema: 'studio-calibration-modes-v1', modes: [{calibration_mode: 'studio-per-light'}]};
assert.deepEqual(await loadCalibrationModes(async () => ({ok: true, json: async () => served})), served.modes);
await assert.rejects(loadCalibrationModes(async () => ({ok: false, status: 503, json: async () => ({error: 'down'})})), /down/);
// JSON null bodies (review 7b5cec72, codex): the status and the contract error survive.
await assert.rejects(loadCalibrationModes(async () => ({ok: false, status: 503, json: async () => null})), /calibration modes HTTP 503/);
await assert.rejects(loadCalibrationModes(async () => ({ok: true, json: async () => null})), /Unknown calibration modes contract/);
console.log('calibration modes: panel contract, per-light enumeration, solo fixtures and gates passed');

// Line-chart registration through the gobo pose and the ray camera law.
const lc = await import('../examples/meowdoku/web/marble_calibration_line_chart.js');
const {studioLineChartGobo} = await import('../examples/meowdoku/web/marble_studio_gobos.js');
const cam = {eye_m: [0, 0, 1], target_m: [0, 0, 0], fov_degrees: 20, resolution: 512};
for (const yaw of [0, 30, -20]) {
  const gobo = studioLineChartGobo({unitMm: 100, center: [0, 0, 0], yaw});
  assert.ok(lc.isLineChart(gobo));
  const pose = {gobo, unitM: .1, objectCenter: [0, 0, 0]};
  const [tx, ty] = lc.matchedLensTilt(pose, cam);
  assert.ok(Math.abs(tx) < 1e-9 && Math.abs(ty * 180 / Math.PI - yaw) < 1e-9, `yaw ${yaw}: matched tilt ${tx}, ${ty}`);
  const c = lc.chartCorners(pose, cam);
  assert.ok(c[0].x < c[1].x && c[3].y > c[0].y, 'corners run top-left, top-right, bottom-right, bottom-left');
  if (yaw === 0) {
    // Front-on: the QR sits in the chart's upper left, so its corners are left of and above centre.
    assert.ok(c.every(p => p.x < 256 && p.y < 256));
    assert.ok(Math.abs((c[1].x - c[0].x) - (c[2].x - c[3].x)) < 1e-9, 'no keystone front-on');
  }
}
assert.throws(() => lc.assertRegistrable({...cam, tilt_shift: [.1, 0]}), /shift/);
assert.throws(() => lc.assertRegistrable({...cam, lens_projection: 'equidistant'}), /rectilinear/);
const grey = {shape: [2, 2], data: Float64Array.from([.1, .1, .1, .2, .2, .2, .4, .4, .4, .8, .8, .8])};
const luma = lc.lumaFromLinear(grey);
assert.equal(luma.data[15], 255); assert.ok(luma.data[0] < luma.data[4] && luma.data[4] < luma.data[8]);
const g = (x, s) => ({x, sharpness: s});
const reading = list => ({focus: {gratings: list}});
const sweep = [{scale: 0, reading: reading([g(-.3, .5), g(.3, .5), g(0, 1)])},
  {scale: 1, reading: reading([g(-.3, 1), g(.3, 1.1), g(0, 1)])}, {scale: 1.5, reading: reading([g(-.3, .8), g(.3, .7), g(0, 1)])}];
assert.equal(lc.focalPlaneGate(sweep).passed, true);
sweep[2].reading.focus.gratings[1].sharpness = 2;
assert.equal(lc.focalPlaneGate(sweep).passed, false);
console.log('line chart: pose registration, matched tilt, refusals, luma encoding and focal-plane gate passed');
