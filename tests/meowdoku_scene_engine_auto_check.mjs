import assert from 'node:assert/strict';
import {sceneMaterialEngineContract,sceneMaterialEngineWarnings,validateSceneEngines} from '../examples/meowdoku/web/marble_scene_materials.js';
import {studioTableFaces,defaultStudioTable} from '../examples/meowdoku/web/marble_studio_table.js';
import {studioGoboFaces} from '../examples/meowdoku/web/marble_studio_gobos.js';

// "Dielectric where relevant" (auto, the UI default since 2026-12-02): metals reach the
// conductor path, glass becomes a volume where it qualifies, and everything left off the
// physical paths is reported rather than silently demoted.
const ids={marble_milk_glass:23,black_felt:8,marble_clear_glass:9,metal_gold:12,brass_half:13};
const data=new Float32Array(24*16),stride=16;
for(const id of Object.values(ids)){data[id*16+6]=1.52;data[id*16+7]=1;}
data[23*16+5]=.42;data[23*16+7]=.79;data[9*16+5]=1;data[9*16+7]=.1;
data[12*16+4]=1;data[12*16]=1;data[12*16+1]=.72;data[12*16+2]=.29;data[13*16+4]=.5;
const parts=[];studioTableFaces(defaultStudioTable(),ids,undefined,p=>parts.push({...p,group:'stage'}));
const face=id=>[[[0,0,0],[1,0,0],[0,1,0],id,[[0,0,1],[0,0,1],[0,0,1]]]];
parts.push({id:'gold wall',group:'room',closed:false,faces:face(12)},{id:'brass wall',group:'room',closed:false,faces:face(13)});
const gobos=[];studioGoboFaces({version:1,gobos:[{id:1,enabled:true,shape:'rectangle',width:1,height:2,x:0,y:0,z:0,pitch:0,yaw:0,roll:0,front:'marble_clear_glass',back:'black_felt'}]},ids,p=>gobos.push({...p,group:'room'}));
const materialIndex=new Map([[23,1],[8,2],[9,3],[12,4],[13,5]]),pbr={data,stride};
const record={material:23,wavelengths_nm:[450,550,650],transmittance:[.96,.95,.94],reference_thickness_mm:8,concentration:1,ior:1.52};
const all=[...parts,...gobos],opts={parts:all,materialIndex,pbr,getOpticalRecord:id=>id===23?record:undefined};
const auto={version:1,stage:'auto',room:'auto'};
assert.deepEqual(validateSceneEngines(auto),auto);
const contract=sceneMaterialEngineContract({...opts,engines:auto});
assert.deepEqual(contract.groups.map(g=>g.engine),['auto','auto'],'auto admits metals and leaves unqualified glass on its surface law');
assert.equal(contract.volumes.length,5,'qualifying table glass still becomes volumes');
const warnings=sceneMaterialEngineWarnings({...opts,engines:auto});
assert.ok(warnings.some(w=>/^mixed-material glass: surface only, no dielectric volume/.test(w.reason)),'mixed gobo glass is reported, not thrown');
assert.ok(warnings.some(w=>w.part==='brass wall'&&/partly metallic/.test(w.reason)));
assert.ok(!warnings.some(w=>w.part==='gold wall'),'a full metal under auto is on the conductor path');
// The Legacy engine is retired (owner, 2026-12-08): saved 'legacy' and missing engines read as Auto.
const retired={version:1,stage:'legacy',room:'legacy'};
assert.deepEqual(validateSceneEngines(retired),auto,'a saved Legacy profile reads as Auto');
assert.deepEqual(sceneMaterialEngineWarnings({...opts,engines:retired}),warnings,'a saved Legacy profile gets the Auto surface law');
assert.ok(!warnings.some(w=>/Legacy/.test(w.reason)),'no warning names the retired engine');
assert.throws(()=>sceneMaterialEngineContract({...opts,engines:{version:1,stage:'dielectric',room:'dielectric'}}),/mixed-material/,'explicit Dielectric stays strict');
assert.deepEqual(validateSceneEngines(undefined),auto,'historical profiles read as Auto');
console.log('PASS scene engines: one surface law; auto keeps conductor admission and qualified volumes while unsupported glass stays a surface');
