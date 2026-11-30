import assert from 'node:assert/strict';import fs from 'node:fs';import vm from 'node:vm';
const source=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.js',import.meta.url),'utf8');
const code=source.slice(source.indexOf('async function refreshObjSubjects('),source.indexOf('function repartitionExterior('));
function fixture() {
 const elements=new Map();const $=id=>{if(!elements.has(id))elements.set(id,{value:'',checked:false,disabled:true,textContent:'',listeners:{},addEventListener(k,f){this.listeners[k]=f;},append(){},files:[]});return elements.get(id);};
 $('obj-asset').value='a'.repeat(64);$('preview-engine').value='visual';$('base-shape').value='marble';
 const state={revision:0,built:0,rebuilds:0};
 $('frame-marble').click=()=>{state.framed=(state.framed||0)+1;};
 const ctx={$,suppliedSubjectAsset:null,objectAutosave:{dirty:false},objectSnapshotKey:JSON.stringify,
 captureObjectSnapshot:()=>({revision:state.revision}),ensureObjAsset:async digest=>({digest,name:'Test bunny',geometry:{omitted_degenerate_triangles:0}}),
 readSubjectDesign:()=>({shell:'glass'}),ids:{glass:0},coatedId:0,paintAId:0,paintBId:0,
 materialIdsForDesign:()=>({shell:0}),buildMarbleObjectGeometry:()=>{state.built++;},
 opticalControls:{restore(){}},rebuild(){state.rebuilds++;},syncMaterial(){},objectEdited(){},objectStatus(){},
 fetch:async()=>({ok:true,json:async()=>({entries:[]})}),document:{createElement:()=>({})},Blob,confirm:()=>false};
 vm.createContext(ctx);vm.runInContext(code,ctx);ctx.setupObjSubjects(fn=>fn());
 return {ctx,$,state,use:()=> $('obj-use').listeners.click()};
}
let f=fixture();f.$('photo-cancel').disabled=false;await assert.rejects(f.use(),/Finish the exposure/);assert.equal(f.state.built,0);
f=fixture();f.$('live-rays').checked=true;await assert.rejects(f.use(),/Finish the exposure/);
f=fixture();f.$('preview-engine').value='particle';await assert.rejects(f.use(),/Finish the exposure/);
f=fixture();f.ctx.ensureObjAsset=async()=>{f.state.revision++;return {name:'Later'};};await assert.rejects(f.use(),/changed while loading/);assert.equal(f.ctx.suppliedSubjectAsset,null);
f=fixture();f.ctx.buildMarbleObjectGeometry=()=>{throw Error('degenerate');};await assert.rejects(f.use(),/degenerate/);assert.equal(f.$('base-shape').value,'marble');assert.equal(f.ctx.suppliedSubjectAsset,null);
f=fixture();await f.use();assert.equal(f.$('base-shape').value,'obj');assert.equal(f.state.rebuilds,1);assert.equal(f.state.framed,1);assert.equal(f.$('object-name').value,'Test bunny');
assert.equal(f.$('obj-import-status').textContent,'Loaded Test bunny as the Studio subject.');
f=fixture();f.$('obj-file').files=[{name:'large.obj',text:async()=> 'v 0 0 0'}];
f.ctx.fetch=async url=>url==='/api/whoami'?{ok:true,json:async()=>({capabilities:['studio_write']})}:
 {ok:false,status:502,headers:{get:()=> 'text/html'}};
await assert.rejects(f.$('obj-upload').listeners.click(),/non-JSON response/);
assert.match(f.$('obj-import-status').textContent,/OBJ upload HTTP 502/);
f=fixture();const pieces=[];
const file=new Blob(['v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n']);Object.defineProperty(file,'name',{value:'triangle.obj'});
f.$('obj-file').files=[file];
f.ctx.fetch=async (url,options={})=>{
 if(url==='/api/whoami')return {ok:true,json:async()=>({capabilities:['studio_write']})};
 if(url==='/api/obj_assets'&&!options.method)return {ok:true,json:async()=>({entries:[]})};
 const action=options.headers['X-OBJ-Upload-Action'];
 const value=action==='begin'?{token:'upload-token',chunkBytes:7}:
   action==='status'?{status:'complete',result:{digest:'a'.repeat(64)}}:{};
 if(action==='append')pieces.push([options.headers['X-OBJ-Upload-Kind'],Number(options.headers['X-OBJ-Upload-Offset']),options.body.size]);
 return {ok:true,status:200,headers:{get:()=> 'application/json'},json:async()=>value};
};
await f.$('obj-upload').listeners.click();
assert.equal(pieces.length,Math.ceil(file.size/7));
assert.deepEqual(pieces.map(([,offset])=>offset),pieces.map((_,i)=>i*7));
assert.equal(f.$('base-shape').value,'obj');
assert.equal(f.$('obj-import-status').textContent,'OBJ uploaded. Loaded Test bunny as the Studio subject.');
console.log('OBJ subject UI applies uploaded files through bounded chunks, frames the subject and displays upload errors');
