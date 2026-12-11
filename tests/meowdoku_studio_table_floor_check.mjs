// Turning the photography table off removes the table, not the floor.
// A version-2 table keeps its floor (and the floor lights' heights above it)
// on or off, and its gridded underlight goes with the table. A v1 record with
// its table off, and a set with no table record, stay floor-level sets: their
// floor is Y=-1.02 and their underlight is kept as authored.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {defaultStudioTable,validateStudioTable,tableFloorDrop,FLOOR_FIXTURE_INDICES,createStudioTableControls} from '../examples/meowdoku/web/marble_studio_table.js';
import {studioRoomBounds} from '../examples/meowdoku/web/marble_room.js';
import {studioSceneMaterials,computeStudioFixtureRoles} from '../examples/meowdoku/web/studio_scene_builder.js';
import {prepareObjectSnapshot} from '../examples/meowdoku/web/marble_object_snapshot.js';
import {studioScaleTransform} from '../examples/meowdoku/web/marble_studio_scale.js';

const names=['marble_milk_glass','marble_clear_glass','black_felt'];
const near=(a,b,what)=>assert(Math.abs(a-b)<1e-12,`${what}: ${a} != ${b}`);

// The floor rule.
const on=validateStudioTable(defaultStudioTable(),names);
assert.equal(on.version,2,'new tables are version 2');
const off=validateStudioTable({...on,enabled:false},names);
near(tableFloorDrop(on),3.98,'v2 table on');
near(tableFloorDrop(off),3.98,'v2 table off keeps its floor');
const legacy=validateStudioTable(undefined,names);
assert.equal(tableFloorDrop(legacy),0,'a set with no table record is floor level');
assert.equal(tableFloorDrop(validateStudioTable(JSON.parse(JSON.stringify(legacy)),names)),0,'and stays so after save and reload');
assert.equal(tableFloorDrop({enabled:false}),0,'the {enabled:false} fallback (marble_studio_lighting.js) is floor level');
const savedOff={version:1,enabled:false,material:'marble_milk_glass',width:8,length:4,height:4,skirt:{enabled:true,material:'black_felt'}};
assert.equal(validateStudioTable(savedOff,names).version,1,'a saved v1 table-off record stays v1');
assert.equal(tableFloorDrop(validateStudioTable(savedOff,names)),0,'and keeps its floor-level meaning');
const savedOn={...savedOff,enabled:true};
assert.equal(validateStudioTable(savedOn,names).version,2,'a v1 table-on record reads as v2 (same meaning)');
near(tableFloorDrop(validateStudioTable(savedOn,names)),3.98,'v1 table on');

// The page's table handler moves FLOOR_FIXTURE_INDICES by the floor's change:
// off/on/off on a v2 table moves nothing.
const poses=[0,1,2,3,4,5].map(i=>({pos:[0,-i,0]})),start=poses.map(p=>p.pos[1]);
let state=on;
for(const enabled of [false,true,false]){
  const next=validateStudioTable({...state,enabled},names),delta=tableFloorDrop(state)-tableFloorDrop(next);
  for(const index of FLOOR_FIXTURE_INDICES)poses[index].pos[1]+=delta;
  state=next;
}
assert.deepEqual(poses.map(p=>p.pos[1]),start,'toggling a v2 table moves no floor light');
near(studioRoomBounds(6,tableFloorDrop(state)).floorY,studioRoomBounds(6,tableFloorDrop(on)).floorY,'the floor stays put');

// The page's own table control (createStudioTableControls), with the page's
// floor-light handler (marble_studio_lighting.js: poses move by the floor's
// change). Load a saved v1 table-off profile, turn the table on, then off,
// then save and reload: the first toggle lowers the floor lights once, the
// second leaves them, and the reloaded v2-off table keeps them.
const element=()=>{const e={children:[],listeners:{},attributes:{},style:{},
  append(...c){e.children.push(...c);},addEventListener(type,f){(e.listeners[type]??=[]).push(f);},
  setAttribute(k,v){e.attributes[k]=v;},fire(type){(e.listeners[type]??[]).forEach(f=>f({target:e}));}};
  e.ownerDocument={createElement:()=>element()};return e;};
const container=element(),inputs=[];
container.ownerDocument={createElement:()=>{const e=element();inputs.push(e);return e;}};
const savedPoses=[0,1,2,3,4,5].map(i=>({pos:[0,-1-i*.1,0]}));
const control=createStudioTableControls(container,names,(next,before)=>{
  const delta=tableFloorDrop(before)-tableFloorDrop(next);
  for(const index of FLOOR_FIXTURE_INDICES)savedPoses[index].pos[1]+=delta;
});
control.setState(savedOff);
const checkbox=inputs.find(e=>e.id==='studio-table-enabled');
const before=savedPoses.map(p=>p.pos[1]);
checkbox.checked=true;checkbox.fire('change');
assert.equal(control.getState().version,2,'turning a v1 table on makes it v2');
FLOOR_FIXTURE_INDICES.forEach(i=>near(savedPoses[i].pos[1],before[i]-3.98,`floor light ${i} lowered once`));
const lowered=savedPoses.map(p=>p.pos[1]);
checkbox.checked=false;checkbox.fire('change');
assert.equal(control.getState().version,2,'turning it off again keeps v2');
assert.deepEqual(savedPoses.map(p=>p.pos[1]),lowered,'the second toggle moves no floor light');
const reloaded=validateStudioTable(JSON.parse(JSON.stringify(control.getState())),names);
assert.deepEqual(reloaded,control.getState(),'save and reload keeps the v2-off table');
near(tableFloorDrop(reloaded),3.98,'the reloaded v2-off table keeps its floor');

// The underlight (role 9) and the background light (role 2) go with a v2 table
// and stay with a floor-level set.
const fixture=JSON.parse(fs.readFileSync(new URL('./fixtures/studio_scene_builder_authoring.json',import.meta.url),'utf8'));
const prepared=await prepareObjectSnapshot(fixture.authoring.object);
const tableRole=(table,index)=>{
  const lighting={...structuredClone(fixture.authoring.lighting),table};
  const materials=studioSceneMaterials(fixture.assets,prepared.value,lighting);
  const subject=studioScaleTransform(lighting.scale,prepared.value.physical['radius-mm'],table.enabled);
  const {fixtureRoles,roleStrength}=computeStudioFixtureRoles({lighting,ids:materials.ids,
    fixtureMaterialBase:materials.fixtureMaterialBase,subjectPosition:subject.subjectCenter});
  const role=fixtureRoles.find(r=>r.roleIndex===index);
  return {hidden:!!role.hidden,strength:roleStrength[index]};
};
const underlight=table=>tableRole(table,9);
const authoredStrength=Number(fixture.authoring.lighting.controls['light-under-strength'])/10;
assert.deepEqual(underlight(on),{hidden:false,strength:authoredStrength},'table on: underlight as authored');
assert.deepEqual(underlight(off),{hidden:true,strength:0},'v2 table off: the underlight goes with the table');
assert.deepEqual(underlight(validateStudioTable(savedOff,names)),{hidden:false,strength:authoredStrength},'floor-level v1 set keeps its underlight');
assert.deepEqual(underlight(reloaded),{hidden:true,strength:0},'the reloaded v2-off profile hides the underlight');
const bgStrength=Number(fixture.authoring.lighting.controls['light-bg-strength'])/10;
assert.deepEqual(tableRole(on,2),{hidden:false,strength:bgStrength},'table on: background light as authored');
assert.deepEqual(tableRole(off,2),{hidden:true,strength:0},'v2 table off: the background light goes with the table');
assert.deepEqual(tableRole(validateStudioTable(savedOff,names),2),{hidden:false,strength:bgStrength},'floor-level v1 set keeps its background light');
console.log('PASS studio table floor: v2 keeps its floor on and off, floor lights do not move, underlight and background light go with the table; v1 floor-level sets unchanged');
