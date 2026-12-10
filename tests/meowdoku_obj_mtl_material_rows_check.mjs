import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const source=fs.readFileSync('examples/meowdoku/web/marble_studio.js','utf8');
const start=source.indexOf('function updateSceneMaterialRows(){');
const end=source.indexOf('function refreshSceneMesh(){',start);
assert(start>=0&&end>start);
const makeTable=(stride)=>{
  const data=new Float32Array(stride*16);
  let updates=0;
  return {table:{floats_per_record:stride},data,
    ensureRows(rows){assert(rows<=16);},update(){updates++;},
    get updates(){return updates;}};
};
const tables={pbr:makeTable(16),phong:makeTable(16),texstack:makeTable(16)};
tables.phong.data.set([0.15,0.025,4,0,0.7,0.7,0.7,0],0);
const pbr=[
  0.63,0.065,0.05,0.9,0,0,1.5,1,0,0,0,0,0,0,0,0,
  0.14,0.45,0.091,0.9,0,0,1.5,1,0,0,0,0,0,0,0,0,
];
const context={tables,ids:{white_plaster:0},FIXTURE_MAT_BASE:10,STUDIO_SCENE_MATERIAL_BASE:0,
  importedSceneAsset:{geometry:{pbr,material_terms:[
    {ka:[0.63,0.065,0.05],ks:[0,0,0],ns:10},
    {ka:[0.14,0.45,0.091],ks:[0.2,0.7,0.9],ns:200},
  ]}}};
vm.createContext(context);
vm.runInContext(source.slice(start,end),context);
vm.runInContext('updateSceneMaterialRows()',context);
const red=tables.phong.data.slice(10*16,11*16);
const green=tables.phong.data.slice(11*16,12*16);
assert.equal(red[2],10);
assert.deepEqual([...red.slice(8,12)],[0,0,0,1]);
assert.deepEqual([...red.slice(12,16)].map(v=>Math.round(v*1000)/1000),[0.63,0.065,0.05,1]);
assert.equal(green[2],200);
assert.deepEqual([...green.slice(8,12)].map(v=>Math.round(v*1000)/1000),[0.2,0.7,0.9,1]);
assert.deepEqual([...green.slice(4,7)].map(v=>Math.round(v*1000)/1000),[0.14,0.45,0.091]);
assert.equal(tables.pbr.data[10*16],Math.fround(0.63));
context.importedSceneAsset=null;
vm.runInContext('updateSceneMaterialRows()',context);
assert.equal(tables.phong.data[10*16+11],0);
assert.equal(tables.phong.data[11*16+15],0);
