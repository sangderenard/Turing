import assert from 'node:assert/strict';
import {buildLaserRibbons} from '../examples/meowdoku/web/marble_laser_ribbons.js';

const emitter={position:[1,2,3],direction:[0,0,1],materialId:2,beamDiameterM:.0035};
const pbr=new Float32Array(3*16);pbr.set([.1,.9,.2],2*16+8);
const ribbons=buildLaserRibbons([emitter],pbr,16,{haze:.25,unitM:.01,segments:8});
assert.equal(ribbons.length,2*8*6*8);
for(let i=0;i<ribbons.length;i+=8){
  assert.ok(Number.isFinite(ribbons[i])&&Number.isFinite(ribbons[i+1])&&Number.isFinite(ribbons[i+2]));
  assert.ok(ribbons[i+2]>=3&&ribbons[i+2]<=7);
  assert.ok(ribbons[i+6]>ribbons[i+5]&&ribbons[i+6]>ribbons[i+7]);
}
assert.equal(buildLaserRibbons([emitter],pbr,16,{haze:0}).length,0);
pbr.fill(0,2*16+8,2*16+11);
assert.equal(buildLaserRibbons([emitter],pbr,16).length,0);
console.log('Phong laser ribbons follow the live emitting material');
