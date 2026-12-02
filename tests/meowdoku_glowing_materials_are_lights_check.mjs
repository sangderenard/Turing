import assert from 'node:assert/strict';
import {applyLightingRackOverrides} from '../examples/meowdoku/web/marble_lighting_rack_override.js';
import {defaultLightingRacks,validateLightingRacks} from '../examples/meowdoku/web/marble_lighting_racks.js';
import {scaleMaterialGlow} from '../examples/meowdoku/web/studio_scene_builder.js';
import {STUDIO_LIGHTS} from '../examples/meowdoku/web/marble_light_strengths.js';

// A material that glows on a scene surface (the table set to calibration_cyan) is a light: its
// emission follows the glowing-materials dimmer, the Studio lights master and All out.
const profile={controls:Object.fromEntries(STUDIO_LIGHTS.map(l=>[l.strengthId,0])),shopLights:{version:1,fixtures:[]}};
const glow=racks=>applyLightingRackOverrides(profile,{...defaultLightingRacks(),...racks}).materialGlow;
assert.equal(glow({}),1,'default: glowing materials keep their authored emission');
assert.equal(glow({glowDimmer:0}),0);
assert.equal(glow({glowDimmer:.5,houseDimmer:.5}),.25);
assert.equal(glow({allOut:true}),0,'All out turns glowing materials off');
assert.equal(glow({solo:'upper-wall'}),0,'a solo on another bus turns them off');
assert.equal(glow({solo:'house'}),1);
// Saved rack states from before this control load, and the control round-trips.
const old=defaultLightingRacks();delete old.glowDimmer;
assert.equal(validateLightingRacks(old).glowDimmer,null);
assert.equal(validateLightingRacks({...defaultLightingRacks(),glowDimmer:.3}).glowDimmer,.3);
assert.throws(()=>validateLightingRacks({...defaultLightingRacks(),glowDimmer:2}),/Invalid lighting rack/);

// Scaling touches every row's emission except the lights' own rows.
const stride=16,data=new Float32Array(4*stride);
for(let r=0;r<4;r++){data[r*stride]=.5;data[r*stride+8]=10;data[r*stride+9]=20;data[r*stride+10]=30;}
scaleMaterialGlow(data,stride,0,new Set([1]));
assert.deepEqual(Array.from(data.slice(8,11)),[0,0,0],'a glowing scene material goes dark');
assert.deepEqual(Array.from(data.slice(stride+8,stride+11)),[10,20,30],'a light row is written by its own control, not here');
assert.equal(data[0],.5,'reflectance is untouched');
assert.throws(()=>scaleMaterialGlow(data,stride,-1,new Set()),/not negative/);
console.log('PASS glowing materials are lights: dimmer, Studio master, All out and solo govern them; light rows untouched');
