import assert from 'node:assert/strict';
import {studioFixtureWithEmissiveIds} from '../examples/meowdoku/web/marble_photo.js';

const fixtures={emitter_profiles:{records:[{material:11},{material:13}]},
  shop_material_ids:[15],optics_receiver_candidates:[
    {material:13,receiver:'laser:green',frame_gain:true}]};
const admitted=studioFixtureWithEmissiveIds(fixtures);
assert(admitted.emissive_material_ids.includes(13),
  'the named laser face must be admitted as a native emissive material');
assert(admitted.emissive_material_ids.includes(15),
  'the existing timed Shop material must retain admission');
assert.equal(new Set(admitted.emissive_material_ids).size,admitted.emissive_material_ids.length);
assert.equal(fixtures.emissive_material_ids,undefined,'do not mutate the captured fixture');
console.log('Native Studio beam emitter material admission passed');
