// An imported OBJ scene on the product table through the detached Studio agent:
// catalogue-named materials take their Studio rows, the scene rests on the table
// top, and any other material mode or name is refused rather than approximated.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
globalThis.fetch=()=>{throw Error('No network allowed for detached scene generation');};
const {buildStudioAgentProduct}=await import('../examples/meowdoku/web/marble_studio_agent.js');
const {OPTICS_PARTS_SCHEMA}=await import('../examples/meowdoku/web/marble_optics_station.js');
const {importedSceneFaces,importedSceneSupportY,catalogueMaterialRows}=await import('../examples/meowdoku/web/marble_imported_scene.js');
const {TABLE_TOP_Y}=await import('../examples/meowdoku/web/marble_studio_table.js');
const root=new URL('../',import.meta.url);
const {assets,authoring}=JSON.parse(await readFile(new URL('tests/fixtures/studio_scene_builder_authoring.json',root),'utf8'));
assets.lightTableParts??={schema:OPTICS_PARTS_SCHEMA,unit:'m',parts:[]};
const camera={eye_m:[0,.08,.07],target_m:[0,.08,.18],fov_degrees:18,aperture_radius_m:.002,focus_distance_m:.11};
// Two faces of a box corner, one per catalogue material, as the obj_assets loader shapes them.
const digest='a'.repeat(64),pbr=new Array(32).fill(0);
const asset={digest,geometry:{vertices:[0,0,0, 1,0,0, 0,1,0,  0,0,0, 0,1,0, 0,0,1],
  material_ids:[0,1],material_names:['black_matte_paint','metal_aluminum'],pbr}};
const rows=catalogueMaterialRows(asset,assets.material_index);
assert.deepEqual(rows,[assets.material_index.black_matte_paint,assets.material_index.metal_aluminum]);
const supportY=importedSceneSupportY({placement:'place',table:authoring.lighting.table,roomScale:3});
assert.equal(supportY,TABLE_TOP_Y,'A placed scene rests on the product table');
const faces=importedSceneFaces(asset,{width:.5,supportY,materialRows:rows}).faces;
assert.deepEqual(faces.map(face=>face[3]),rows,'Each face takes its catalogue row');
assert.equal(Math.min(...faces.flatMap(face=>face.slice(0,3).map(point=>point[1]))),TABLE_TOP_Y);
assert.throws(()=>importedSceneFaces(asset,{width:.5,supportY,materialBase:4,materialRows:rows}),/material layout/);
assert.throws(()=>catalogueMaterialRows({geometry:{material_names:['not_a_studio_material']}},assets.material_index),/not a Studio catalogue material/);
const settings={object:authoring.object,lighting:authoring.lighting,camera};
const request=scene=>({schema:'turing.studio-agent-request.v1',operation:'scene',settings:{...settings,...(scene?{scene}:{})},objAssets:[asset]});
const decode=built=>JSON.parse(new TextDecoder().decode(built.bytes));
const bare=decode(await buildStudioAgentProduct(request(null),{assets}));
const staged=decode(await buildStudioAgentProduct(request({source_asset:digest,width:.5,placement:'place',material_mode:'studio-catalogue'}),{assets}));
assert.equal(staged.fixtures.material_ids.length,bare.fixtures.material_ids.length+2,'The scene adds exactly its own triangles');
await assert.rejects(()=>buildStudioAgentProduct(request({source_asset:digest,width:.5,placement:'place',material_mode:'mtl'}),{assets}),/studio-catalogue/);
await assert.rejects(()=>buildStudioAgentProduct(request({source_asset:'b'.repeat(64),width:.5,placement:'place',material_mode:'studio-catalogue'}),{assets}),/objAssets/);
await assert.rejects(()=>buildStudioAgentProduct(request({source_asset:digest,width:.5,placement:'place',material_mode:'studio-catalogue',extra:1}),{assets}),/Unknown Studio scene field/);
// "default" names one baked key; the explicit keys stay as given.
const named=decode(await buildStudioAgentProduct({schema:'turing.studio-agent-request.v1',operation:'scene',
  settings:{object:'default',lighting:'default',camera,scene:{source_asset:digest,width:.5,placement:'place',material_mode:'studio-catalogue'}},
  objAssets:[asset]},{assets,defaults:{...settings,camera:{...camera,fov_degrees:30}}}));
assert.deepEqual(named.fixtures,staged.fixtures,'Baked object and lighting by name build the same scene');
assert.deepEqual(named.camera,camera,'An explicit camera is not replaced by the baked one');
await assert.rejects(()=>buildStudioAgentProduct({schema:'turing.studio-agent-request.v1',operation:'scene',
  settings:{object:'default',lighting:'default',camera}},{assets}),/no baked object/);
console.log('studio agent product-stage scene: ok');
