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
assert.deepEqual(contract.groups.map(g=>g.engine),['dielectric','dielectric'],'auto is sent as Dielectric so metals take the conductor path');
assert.equal(contract.volumes.length,5,'qualifying table glass still becomes volumes');
const warnings=sceneMaterialEngineWarnings({...opts,engines:auto});
assert.ok(warnings.some(w=>/open or mixed-material glass: stays Legacy/.test(w.reason)),'mixed gobo glass is reported, not thrown');
assert.ok(warnings.some(w=>w.part==='brass wall'&&/partly metallic/.test(w.reason)));
assert.ok(!warnings.some(w=>w.part==='gold wall'),'a full metal under auto is on the conductor path');
const legacy=sceneMaterialEngineWarnings({...opts,parts:parts,engines:{version:1,stage:'legacy',room:'legacy'}});
assert.ok(legacy.some(w=>w.part==='gold wall'&&/Legacy engine: no conductor/.test(w.reason)));
assert.ok(legacy.some(w=>/glass on the Legacy engine/.test(w.reason)));
assert.throws(()=>sceneMaterialEngineContract({...opts,engines:{version:1,stage:'dielectric',room:'dielectric'}}),/mixed-material/,'explicit Dielectric stays strict');
assert.deepEqual(validateSceneEngines(undefined),{version:1,stage:'legacy',room:'legacy'},'historical profiles stay Legacy');
console.log('PASS scene engines: auto sends Dielectric for metals, volumes only where glass qualifies, warnings for everything left off; strict Dielectric and historical Legacy unchanged');
