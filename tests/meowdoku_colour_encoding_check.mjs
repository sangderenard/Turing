import assert from 'node:assert/strict';
import {hexToLinearRgb,linearRgbToHex,srgbToLinear,linearToSrgb} from '../examples/meowdoku/web/colour_encoding.js';

// Colour pickers are sRGB-encoded; Studio tables and light colours are linear (colour audit
// 2026-12-02, step 3). Before, #808080 was read as 0.502 linear.
const near=(a,b,t=1e-4)=>assert.ok(Math.abs(a-b)<t,`${a} != ${b}`);
near(hexToLinearRgb('#808080')[0],0.2158605);
assert.deepEqual(hexToLinearRgb('#ffffff'),[1,1,1]);
assert.deepEqual(hexToLinearRgb('#000000'),[0,0,0]);
assert.deepEqual(hexToLinearRgb('#ff0000'),[1,0,0],'pure primaries are unchanged by the transfer');
for(let i=0;i<256;i++){const h='#'+[i,i,i].map(v=>v.toString(16).padStart(2,'0')).join('');
  assert.equal(linearRgbToHex(hexToLinearRgb(h)),h,'every 8-bit picker value round-trips');}
near(linearToSrgb(srgbToLinear(.5)),.5,1e-12);
assert.equal(linearRgbToHex([2,-1,.5]).length,7,'out-of-range linear values clamp for display');
assert.throws(()=>hexToLinearRgb('red'),/Invalid colour/);
console.log('PASS colour encoding: sRGB picker values decode to linear once and round-trip');
