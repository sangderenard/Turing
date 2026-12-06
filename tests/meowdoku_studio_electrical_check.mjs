import assert from 'node:assert/strict';
import {recordStudioExposureFrames} from '../examples/meowdoku/web/marble_photo.js';
import {previewStudioElectricalGains,resolveStudioElectricalFixture} from '../examples/meowdoku/web/marble_studio_electrical.js';

const station={version:1,bench:false,parts:[
  {id:'supply',part:'bench-supply',enabled:true,support:'table',mount:null,x:-.3,z:0,yaw:0,level:1},
  {id:'laser',part:'laser-module/laser_532nm_green',enabled:true,support:'table',mount:null,x:0,z:0,yaw:0,level:.3},
  {id:'trim',part:'convenience-pot',enabled:true,support:'table',mount:null,x:.2,z:0,yaw:0,level:.5,potFor:'laser'},
]};
const catalogue=new Map([
  ['bench-supply',{emitterBody:-1}],
  ['laser-module/laser_532nm_green',{emitterBody:0}],
  ['convenience-pot',{emitterBody:-1}],
]);
const placement={station,catalogue,bounds:{leftX:-5,rightX:5,frontZ:5,floorY:0},
  table:{enabled:true,width:2,length:2},unitM:.1,rayOriginM:[0,0,.18]};
const fixture=()=>{
  const pbr=Array(48).fill(0);pbr[24]=station.parts[1].level;
  return {vertices:[0,0,0,1,0,0,0,1,0],material_ids:[0],pbr,
    material_engines:{version:1,groups:[
      {name:'stage',engine:'legacy',ranges:[{start:0,count:1}]},
      {name:'room',engine:'legacy',ranges:[]}],volumes:[],optical_media:{version:1,materials:[]}},
    emitter_profiles:{records:[{material:1,gain:station.parts[1].level}]},
    optics_receiver_candidates:[{receiver:'laser:laser',material:1}],
    cable_material_indices:{metal_copper:2},
    response_lineage:{version:'studio-response-lineage-v1',parts:[{source_id:'test',start:0,count:1}]}};
};
let calls=0;
globalThis.fetch=async(_url,options)=>{
  calls++;
  const body=JSON.parse(options.body);
  const laser=body.parts.find(part=>part.id==='laser');
  const trim=body.parts.find(part=>part.id==='trim');
  assert.equal(body.parts.find(part=>part.part==='bench-supply').id,'supply');
  assert.equal(trim.pot_for,'laser');
  return {ok:true,json:async()=>({version:1,gains:{laser:laser.level*trim.level},
    cables:{vertices_m:[0,0,0,1,0,0,0,1,0],materials:['metal_copper']}})};
};
const initial=await resolveStudioElectricalFixture(fixture(),placement);
assert.ok(Math.abs(previewStudioElectricalGains(placement).laser-.15)<1e-12);
assert.deepEqual(initial.material_ids,[0,2]);
assert.equal(initial.vertices[11],.18);
assert.deepEqual(initial.material_engines.groups[0].ranges,[{start:0,count:1},{start:1,count:1}]);
assert.deepEqual(initial.response_lineage.parts.at(-1),
  {source_id:'electrical/cables',start:1,count:1});
const frames=await recordStudioExposureFrames({initialFixture:initial,
  sample:()=>resolveStudioElectricalFixture(fixture(),placement),duration:.4,substeps:4,
  nextFrame:callback=>{
    if(station.parts[1].level===.3)station.parts[1].level=.8;
    queueMicrotask(callback);
  }});
assert.equal(calls,2);
assert.equal(frames.length,2);
assert.ok(Math.abs(frames[0].emitter_profiles.records[0].gain-.15)<1e-12);
assert.ok(Math.abs(frames[1].emitter_profiles.records[0].gain-.4)<1e-12);
assert.ok(Math.abs(frames[1].pbr[24]-.4)<1e-12);
assert.ok(Math.abs(previewStudioElectricalGains(placement).laser-.4)<1e-12);
station.parts[2].level=.25;
const trimmed=await resolveStudioElectricalFixture(fixture(),placement);
assert.equal(calls,3);
assert.ok(Math.abs(trimmed.emitter_profiles.records[0].gain-.2)<1e-12);
console.log('PASS changing MachineSim laser gains enter exposure frames');
