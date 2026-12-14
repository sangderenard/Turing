import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createPropertyNavigation} from '../examples/meowdoku/web/marble_property.js';
import {createStudioWalk} from '../examples/meowdoku/web/marble_studio_walk.js';

const path=process.argv[2];
if(!path)throw new Error('Pass studio-property.json from the enclosed Machine Sim export');
const {walk}=JSON.parse(readFileSync(path,'utf8'));
const navigation=createPropertyNavigation(walk);
const door=walk.connections.find(connection=>connection.id==='house_entry');
const leaf=navigation.colliders.find(collider=>collider.identity===door.door.part);
const before=structuredClone(leaf);
const transform=navigation.owners.get(door.door.part).matrix;
const decorativePart=door.door.members[0];
assert.equal(navigation.owners.get(decorativePart).matrix,transform);
assert(navigation.setPose(door.id,'open'));
navigation.step(.33);
assert.notDeepEqual(leaf.minimum,before.minimum);
assert.notDeepEqual(leaf.maximum,before.maximum);
assert.equal(navigation.owners.get(door.door.part).matrix,transform);
navigation.step(1);
const open=structuredClone(leaf);
assert(navigation.setPose(door.id,'closed'));
navigation.step(1);
for(let axis=0;axis<3;axis++){
  assert(Math.abs(leaf.minimum[axis]-before.minimum[axis])<1e-6);
  assert(Math.abs(leaf.maximum[axis]-before.maximum[axis])<1e-6);
}
assert.notDeepEqual(open,leaf);
const garage=walk.connections.find(connection=>connection.id==='garage_yard');
const panel=navigation.colliders.find(collider=>collider.identity===garage.door.panels[0][0]);
const y=panel.minimum[1];
assert(navigation.setPose(garage.id,'open'));
for(let i=0;i<100;i++)navigation.step(.025);
assert(panel.minimum[1]>y+1.9,'the first panel collider follows the raised garage door');

const stairs=walk.connections.find(connection=>connection.id==='basement_stair');
const tread=stairs.treads[0].polygon_m;
const height=tread[0][1];
const center=tread[0].map((_,i)=>tread.reduce((sum,p)=>sum+p[i]/tread.length,0));
assert.equal(navigation.sampleContactSurface(center[0],center[2],height-.17,height-.18,-.1)?.height,height);
console.log('Machine Sim doors and garage poses update the visible transform and collider; the stair tread supports a step.');

if(process.argv[3]){
  const {studioPlayer:player}=JSON.parse(readFileSync(process.argv[3],'utf8'));
  class Target {
    listeners=new Map();classList={toggle(){}};pointerLockElement=null;hidden=false;
    addEventListener(name,callback){if(!this.listeners.has(name))this.listeners.set(name,new Set());this.listeners.get(name).add(callback);}
    removeEventListener(name,callback){this.listeners.get(name)?.delete(callback);}
    emit(name,fields){for(const callback of this.listeners.get(name)??[])callback({type:name,preventDefault(){},...fields});}
    focus(){}requestPointerLock(){document.pointerLockElement=this;}
  }
  globalThis.document=new Target();globalThis.window=new Target();
  const canvas=new Target();
  const flight=createPropertyNavigation(walk);
  flight.spawn=stairs.path_m[0].map((v,i)=>i===1?v+1.65:v);
  flight.heading=stairs.path_m[1].map((v,i)=>i===1?0:v-stairs.path_m[0][i]);
  const walker=createStudioWalk({canvas,scene:()=>({player,navigation:flight,bounds:flight.bounds,
    table:{enabled:false},unitM:1,objects:[]})});
  await walker.ready;
  walker.enable();
  document.emit('keydown',{code:'KeyW',key:'w',repeat:false,target:canvas});
  for(let frame=0;frame<180;frame++)walker.step(.025);
  document.emit('keyup',{code:'KeyW',key:'w',target:canvas});
  assert.ok(walker.pose().eye[1]>=stairs.path_m.at(-1)[1]+1.60,
    `the existing Living Map player should reach the upper landing, got ${walker.pose().eye.join(',')}`);
  walker.dispose();
  console.log('The compiled Living Map player walks the full basement stair flight.');
}
