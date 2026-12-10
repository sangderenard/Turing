// The shared Studio Phong draw runs outside the page: every input is named, no
// page global is reached, and one view draws the static scene, the fixtures
// and the subject in the page's order. GL is a recording stand-in.
import assert from 'node:assert/strict';
const {studioPhongScenePass}=await import('../examples/meowdoku/web/studio_phong_draw.js');
const calls=[];
const gl=new Proxy({},{get(target,name){
  if(name in target)return target[name];
  if(typeof name==='string'&&/^[A-Z_0-9]+$/.test(name))return name;
  return (...args)=>{calls.push([name,...args]);return name==='getParameter'?(args[0]==='COLOR_WRITEMASK'?[true,true,true,true]:0):{name};};
}});
const res=name=>({name,vao:{vao:name},count:3,categoryRuns:[{first:0,count:3,category:null}]});
const I=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const shadowCalls=[];
const inputs={gl,P:{program:'P'},view:I,mv:I,simOn:false,replacingScene:false,subject:{unitM:.3048},
  lightField:null,tableView:null,sim:null,dofActive:false,secondaryActive:false,linearRecording:false,preview:I,object:I,
  caseM:I,particleObjects:[],haveParticle:true,interior:res('interior'),glassOpaque:res('glassOpaque'),glass:res('glass'),
  tableOpaque:res('table'),cableOpaque:null,standOpaque:res('stand'),shopOpaque:res('shop'),checkerMesh:res('checker'),
  backdropMesh:res('backdrop'),importedSceneMesh:res('imported'),cameraTripodMesh:null,cameraEyeView:true,
  fixtureMeshes:res('fixtures'),standGlass:null,shopGlass:null,
  studioShadow:{size:2048,render:(lights,casters)=>{shadowCalls.push([lights.length,casters.length]);return [];}},
  registeredFixtures:[{pos:[0,1,0],area:1,mat:3,shape:'bare',strength:1,color:[1,1,1]}],
  secondaryField:null,laserRibbons:null,displayedOpticsEmitters:[],tables:{pbr:{data:[],table:{floats_per_record:16}}},sceneNow:0,
  cameraProjection:I,faceProjection:I,drawTransparent:(r)=>calls.push(['drawTransparent',r.name]),transparentSet:()=>res('sceneGlass'),
  checker:true,marbleInWorld:true,roomBounds:{leftX:-1,rightX:1,floorY:-1,ceilingY:1,backZ:-1,frontZ:1},exposureStops:0,
  tableGridMesh:null,sceneGlass:false,liveRays:false,atmosphere:{sigma:0,albedo:0,g:0,previewGain:.25},ribbonEye:[0,0,0],nativeBeamSegments:[]};
const pass=studioPhongScenePass(inputs);
pass.drawScene();
const drawn=calls.filter(c=>c[0]==='bindVertexArray'&&c[1]).map(c=>c[1].vao);
assert.deepEqual(drawn,['table','stand','checker','backdrop','imported','fixtures','shop','interior','glassOpaque','glass'].filter(n=>n!=='glass'),
  'static scene, fixtures, then the subject, as the page draws them');
assert.deepEqual(calls.filter(c=>c[0]==='drawTransparent').map(c=>c[1]),['glass']);
assert.deepEqual(shadowCalls,[[1,8]],'one shadow pass over the casters');
assert.ok(calls.some(c=>c[0]==='uniform1i'&&c[2]===1),'lights set');
// Every other branch of the moved code: scene glass with the subject off the
// stage, laser ribbons, the lens depth pass and the secondary field.
const base=pass;
for(const variant of [
  {sceneGlass:true,marbleInWorld:false},
  {laserRibbons:{draw:args=>calls.push(['ribbons',args.haze!==undefined,args.exposure])}},
  {dofActive:true,sceneGlass:true},
  {secondaryActive:true,lightField:{bindResponseLineage(){},bindSecondary(){}},
   secondaryField:{finish:({drawOpaque,drawTransparent})=>{drawOpaque({program:'S'});drawTransparent({program:'S'});calls.push(['secondary']);}}},
]){
  calls.length=0;
  const input={...inputs,...variant};
  studioPhongScenePass(input).drawScene();
  if(variant.laserRibbons)assert.ok(calls.some(c=>c[0]==='ribbons'&&c[1]&&c[2]===1),'ribbons get haze and exposure');
  if(variant.secondaryActive)assert.ok(calls.some(c=>c[0]==='secondary'));
  if(variant.sceneGlass&&!variant.dofActive)assert.ok(calls.some(c=>c[0]==='drawTransparent'&&c[1]==='sceneGlass'));
}
console.log('studio phong draw: ok');
