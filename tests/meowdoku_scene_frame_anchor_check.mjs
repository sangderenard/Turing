// A shot's frame: the states of one machine (a cabinet door closed and open)
// placed by one box come out in one placement and one picture frame, although
// each state's geometry is normalised by its own box (Spectral's load_obj:
// recentred on its box midpoint, divided by its circumscribing radius).
import assert from 'node:assert/strict';
import {importedSceneFaces,validateSceneFrame} from '../examples/meowdoku/web/marble_imported_scene.js';

const tri=(a,b,c)=>[a,b,c];
// OBJ metres: a 0.6 x 2 x 0.8 cabinet, and the same with its door swung out to the left
const cabinet=[tri([-.3,0,-.4],[.3,0,-.4],[.3,2,.4]),tri([-.3,0,-.4],[.3,2,.4],[-.3,2,.4])];
const door=[tri([-.3,0,.4],[-.9,0,.9],[-.9,2,.9])];
const boxOf=tris=>{const p=tris.flat();return {min:[0,1,2].map(a=>Math.min(...p.map(v=>v[a]))),max:[0,1,2].map(a=>Math.max(...p.map(v=>v[a])))};};
const normalised=tris=>{ // load_obj: recentre on the box midpoint, divide by the circumscribing radius
  const b=boxOf(tris),c=b.min.map((v,i)=>(v+b.max[i])/2),p=tris.flat().map(v=>v.map((x,i)=>x-c[i]));
  const r=Math.max(...p.map(v=>Math.hypot(...v)));
  return {vertices:p.flat().map(x=>x/r),material_ids:tris.map(()=>0),pbr:Array(16).fill(0)};
};
const closed=cabinet,open=[...cabinet,...door];
const shot=boxOf(open);
const place=(tris,frame)=>importedSceneFaces({geometry:normalised(tris)},{width:1.2,supportY:-5,materialRows:[0],
  frame:frame?validateSceneFrame({obj_bounds_m:boxOf(tris),bounds_m:shot}):null});
const a=place(closed,true),b=place(open,true);
// the cabinet's own corner, carried through each state's placement
const corner=(scene,tris)=>{const g=scene.geometryBounds,o=boxOf(tris),k=(g.max[0]-g.min[0])/(o.max[0]-o.min[0]);
  return scene.place([.3,2,.4].map((v,i)=>g.min[i]+(v-o.min[i])*k));};
const near=(p,q,what)=>p.forEach((v,i)=>assert(Math.abs(v-q[i])<1e-9,`${what}: ${p} != ${q}`));
near(corner(a,closed),corner(b,open),'framed: the cabinet lands in the same place closed and open');
assert.deepEqual(a.framePoints.map(p=>p.map(v=>v.toFixed(9))),b.framePoints.map(p=>p.map(v=>v.toFixed(9))),'one picture frame');
near(Object.values(a.bounds),Object.values(b.bounds),'one placed box');
// unframed, each state is placed by its own box and the cabinet moves (what the frame is for)
const c=place(closed,false),d=place(open,false);
assert(Math.hypot(...corner(c,closed).map((v,i)=>v-corner(d,open)[i]))>1e-3,'unframed states do not line up');
assert.equal(c.framePoints,null,'no frame: unchanged');
assert.throws(()=>validateSceneFrame({obj_bounds_m:boxOf(open),bounds_m:boxOf(closed)}),/contains this OBJ/);
console.log('PASS scene frame anchor: every state of a shot is placed and framed by the shot box');
