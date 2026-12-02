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
console.log('calibration modes: panel contract, per-light enumeration, solo fixtures and gates passed');
