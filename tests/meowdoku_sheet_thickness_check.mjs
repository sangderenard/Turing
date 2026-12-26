// Two sides plus thickness (2026-12-02): open sheets become closed, outward-wound solids where
// they are constructed; fixture housings and shrouds are sheet metal. CPU only.
import assert from 'node:assert/strict';
import {solidifySheet, proveClosedOutward} from '../examples/meowdoku/web/marble_sheet_thickness.js';
import {boxHousing, tubeHousing, snootTube, buildStudioFixtureFaces, fixtureSheetThickness, FIXTURE_SHEET_THICKNESS_MM}
  from '../examples/meowdoku/web/studio_scene_builder.js';
import {sceneMaterialEngineContract, sceneMaterialEngineWarnings} from '../examples/meowdoku/web/marble_scene_materials.js';

const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const key = p => p.map(v => v.toFixed(9)).join(',');

// An open-front box (back wall winds outward, side walls inward: the builder's own mix).
const pos = [0, 0, 0], dir = [0, 0, 1], depth = .5, t = .02;
const box = boxHousing(pos, dir, .3, .2, depth, 7, 3);
assert.throws(() => proveClosedOutward(box), /not closed/);
const solid = solidifySheet(box, {thickness: t, inside: [0, 0, -depth / 2], backMaterial: 8, rimMaterial: 9});
assert.ok(proveClosedOutward(solid));
assert.equal(solid.length, 10 + 10 + 8, 'front, back and one rim quad per open front edge');
// The authored surface stays where it was drawn, with its material and group.
const authored = new Set(box.flatMap(f => f.slice(0, 3).map(key)));
assert.deepEqual(new Set(solid.slice(0, 10).flatMap(f => f.slice(0, 3).map(key))), authored);
assert.ok(solid.slice(0, 10).every(f => f[3] === 7 && f[5] === 3));
assert.ok(solid.slice(10, 20).every(f => f[3] === 8) && solid.slice(20).every(f => f[3] === 9), 'two sides and a rim, each with its material');
// The back side is the thickness behind every front plane, away from the cavity.
for (let i = 0; i < 10; i++) {
  const [a, b, c] = solid[i], n = cross(sub(b, a), sub(c, a)), u = n.map(v => v / Math.hypot(...n));
  assert.ok(dot(u, sub([0, 0, -depth / 2], a)) > 0, 'the authored side faces the cavity');
  const back = solid.slice(10, 20).find(f => Math.abs(dot(u, sub(f[0], a)) + t) < 1e-12 && Math.abs(dot(u, sub(f[1], a)) + t) < 1e-12 && Math.abs(dot(u, sub(f[2], a)) + t) < 1e-12);
  assert.ok(back, `front face ${i} has a back face one thickness behind it`);
}

// A round housing and a mounted, flared shroud close too.
assert.ok(proveClosedOutward(solidifySheet(tubeHousing(pos, dir, .25, .35, 1), {thickness: t, inside: [0, 0, -.175]})));
const shroud = [...snootTube(pos, dir, .2, .1, 1), ...snootTube([0, 0, .1], dir, .2, .6, 1, 0, 12, .3)];
assert.ok(proveClosedOutward(solidifySheet(shroud, {thickness: t, inside: [0, 0, .35]})));

// Refusals: no thickness, no inside point, a non-manifold edge, a fold.
assert.throws(() => solidifySheet(box, {thickness: 0, inside: [0, 0, -.25]}), /positive/);
assert.throws(() => solidifySheet(box, {thickness: t}), /point its authored surface faces/);
const fin = [[[0, 0, 0], [1, 0, 0], [0, 1, 0], 1, null], [[0, 0, 0], [1, 0, 0], [0, -1, 0], 1, null], [[0, 0, 0], [1, 0, 0], [0, 0, 1], 1, null]];
assert.throws(() => solidifySheet(fin, {thickness: t, inside: [0, 0, 1]}), /manifold/);
// A hairpin: two faces folded back onto each other across one edge.
const v = [[[0, 0, 0], [1, 0, 0], [0, 1, 0], 1, null], [[1, 0, 0], [0, 0, 0], [0, 1, .05], 1, null]];
assert.throws(() => solidifySheet(v, {thickness: t, inside: [0, 0, -1]}), /fold/);

// The fixture builder: with a sheet thickness, housing and shroud are solid; without, unchanged.
assert.equal(fixtureSheetThickness(5), FIXTURE_SHEET_THICKNESS_MM / 5);
assert.throws(() => fixtureSheetThickness(0), RangeError);
const role = {pos: [0, 0, 0], dir: [0, 0, 1], radius: .2, mat: 0, roleIndex: 3, round: true, shape: 'bare', gobo: true};
const parts = [], thin = buildStudioFixtureFaces([role], 11, p => parts.push(p));
const thickParts = [], thick = buildStudioFixtureFaces([{...role, sheetThickness: .01}], 11, p => thickParts.push(p));
assert.ok(thick.length > thin.length);
for (const group of ['housing', 'shroud']) {
  const g = thickParts[0].componentGroups.find(c => c.id === group);
  assert.ok(g.intendedShape.startsWith('solid-') && g.constructionArguments.thickness === .01);
  assert.ok(proveClosedOutward(thickParts[0].faces.slice(g.firstTriangle, g.firstTriangle + g.triangleCount)), `${group} is a closed shell`);
  assert.ok(!parts[0].componentGroups.find(c => c.id === group).intendedShape.startsWith('solid-'));
}
assert.equal(thickParts[0].faces.length, thick.length, 'the part covers every triangle');
const emitter = f => f[3] === 0;
assert.deepEqual(thick.filter(emitter), thin.filter(emitter), 'the emitter is untouched');

// Admission: an open glass sheet is named as having no thickness; the solid one is a volume.
const glass = 2, pbrRow = m => { const r = new Array(16).fill(0); r[3] = 1; r[7] = m === glass ? 0 : 1; if (m === glass) r[5] = 1; return r; };
const pbr = {data: Float32Array.from([0, 1, 2].flatMap(pbrRow)), stride: 16}, materialIndex = new Map([[0, 0], [1, 1], [2, 2]]);
const pane = [[[0, 0, 0], [1, 0, 0], [1, 1, 0], glass, null], [[0, 0, 0], [1, 1, 0], [0, 1, 0], glass, null]];
const record = {material: glass, wavelengths_nm: [450, 550, 650], transmittance: [.96, .95, .94], reference_thickness_mm: 8, concentration: 1, ior: 1.52};
const opts = sheet => ({parts: [{id: 'pane', group: 'room', ...sheet}], materialIndex, pbr, getOpticalRecord: id => id === glass ? record : undefined});
const auto = {version: 1, stage: 'auto', room: 'auto'}, strict = {version: 1, stage: 'dielectric', room: 'dielectric'};
assert.ok(sceneMaterialEngineWarnings({...opts({closed: false, faces: pane}), engines: auto}).some(w => /^open glass sheet with no thickness: surface only, no dielectric volume/.test(w.reason)));
assert.throws(() => sceneMaterialEngineContract({...opts({closed: false, faces: pane}), engines: strict}), /two sides and a thickness/);
const solidPane = solidifySheet(pane, {thickness: .006, inside: [.5, .5, 1]});
const contract = sceneMaterialEngineContract({...opts({closed: true, faces: solidPane}), engines: strict});
assert.deepEqual(contract.volumes, [{start: 0, count: solidPane.length, material: 2}]);
console.log('sheet thickness: closed outward shells, two sides and rim materials, refusals, solid fixture housings/shrouds and admission passed');
