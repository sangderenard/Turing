import assert from 'node:assert/strict';
import fs from 'node:fs';
import {THREE_LASER_LIGHT_TABLE} from '../examples/meowdoku/web/marble_three_laser_preset.js';
import {validateStudioLighting} from '../examples/meowdoku/web/marble_studio_lighting.js';
import {studioLightingFields} from '../examples/meowdoku/web/studio_lighting_fields.js';

const fixture=JSON.parse(fs.readFileSync(new URL('./fixtures/studio_scene_builder_authoring.json',import.meta.url)));
const names=Object.keys(fixture.assets.material_index);
const profile=validateStudioLighting(THREE_LASER_LIGHT_TABLE,studioLightingFields(names),names);
const parts=profile.opticsStation.parts;
assert.equal(profile.opticsStation.bench,true);
assert.deepEqual(parts.filter(p=>p.part.startsWith('laser-module/')).map(p=>p.id).sort(),['green','red','violet']);
assert.equal(parts.filter(p=>p.part==='bench-supply').length,1);
for(const kind of ['equilateral-prism','optical-housing/plano-convex-f100','gobo-screen'])
  assert.equal(parts.filter(p=>p.part===kind).length,1);
assert(profile.controls['atmosphere-extinction']>0);
assert(profile.controls['atmosphere-albedo']>0);
assert(profile.controls['laser-haze']>0);
console.log('PASS built-in three-laser profile validates with power and atmosphere');
