import assert from 'node:assert/strict';
import {validateOpticsStation} from '../examples/meowdoku/web/marble_optics_station.js';

const laser={id:'p1',part:'laser-module/laser_532nm_green',enabled:true,
  support:'bench',mount:null,x:-.7,z:0,yaw:90,level:1};
const scene={version:1,bench:true,parts:[laser]};
assert.equal(validateOpticsStation(scene).parts[0].x,-.7);
assert.throws(()=>validateOpticsStation({...scene,parts:[{...laser,x:-1}]}),/off the bench top/);
assert.throws(()=>validateOpticsStation({...scene,parts:[{...laser,z:.5}]}),/off the bench top/);
assert.equal(validateOpticsStation({...scene,parts:[{...laser,support:'table',x:-1}]}).parts[0].x,-1);
console.log('Optics bench bounds check passed');
