import assert from 'node:assert/strict';
import {buildNativeLaserRibbons,createLaserRibbonRenderer,particulatePreviewHaze} from '../examples/meowdoku/web/marble_laser_ribbons.js';

const emitter={position:[1,2,3],direction:[0,0,1],materialId:2,beamDiameterM:.0035};
const pbr=new Float32Array(3*16);pbr.set([.1,.9,.2],2*16+8);
const native=buildNativeLaserRibbons([
  {laser_id:'test',start_m:[0,0,0],end_m:[0,0,.01],strength:1,source_beta:1},
  {laser_id:'test',start_m:[0,0,.01],end_m:[0,0,.02],strength:.25,source_beta:1}],
  [{...emitter,id:'test'}],pbr,16,{unitM:.01,rayOriginM:[0,0,0]});
assert.equal(native.length,2*2*8*6*8);
assert.ok(native[6]>native[native.length/2+6],'Native bounce amplitude dims the next ribbon');
assert.ok(native[2]>=0&&native[2]<=1);
assert.ok(native[native.length/2+2]>=1&&native[native.length/2+2]<=2);
assert.equal(buildNativeLaserRibbons([
  {laser_id:'test',start_m:[0,0,0],end_m:[0,0,.01],strength:1,source_beta:1}],
  [{...emitter,id:'test'}],pbr,16,{haze:0,unitM:.01,rayOriginM:[0,0,0]}).length,0);
assert.equal(particulatePreviewHaze(0,.8,3,1),0);
assert.equal(particulatePreviewHaze(.5,0,3,1),0);
assert.ok(Math.abs(particulatePreviewHaze(.5,.2,3,1)-.2*(1-Math.exp(-1.5)))<1e-12);
const nativePath=[{laser_id:'test',start_m:[0,0,0],end_m:[0,0,.01],strength:1,source_beta:1}];
const forward=buildNativeLaserRibbons(nativePath,[{...emitter,id:'test'}],pbr,16,
  {haze:.25,unitM:.01,rayOriginM:[0,0,0],asymmetryG:.5,cameraEye:[0,0,10]});
const backward=buildNativeLaserRibbons(nativePath,[{...emitter,id:'test'}],pbr,16,
  {haze:.25,unitM:.01,rayOriginM:[0,0,0],asymmetryG:.5,cameraEye:[0,0,-10]});
assert.ok(forward[6]>backward[6],'Native path forward scattering brightens the view down the beam');
// A light bake's segment is drawn in its own wavelength's colour and needs no placed emitter.
const baked=(color_rgb,placed=[])=>buildNativeLaserRibbons([{...nativePath[0],laser_id:'lamp',color_rgb}],placed,pbr,16,
  {unitM:.01,rayOriginM:[0,0,0]});
assert.deepEqual(baked([0,.25,1],[{...emitter,id:'lamp',beamDiameterM:.01}]),baked([0,.25,1]),
  'A placed emitter of the same name does not change a baked ribbon');
assert.deepEqual(Array.from(baked([0,.25,1]).slice(5,8)),[0,.25,1]);
assert.throws(()=>baked([0,NaN,1]),/no placed source/);
pbr.fill(0,2*16+8,2*16+11);
assert.equal(buildNativeLaserRibbons(nativePath,[{...emitter,id:'test'}],pbr,16,
  {unitM:.01,rayOriginM:[0,0,0]}).length,0);
// Both an orbit pass and a DOF cube face may inherit culling from another pass.
// Crossed ribbon strips must remain two-sided and leave the caller's state intact.
for(const initiallyCulled of [false,true]){
  let culling=initiallyCulled,drawn=0,hazeUniform=null;
  const gl={VERTEX_SHADER:1,FRAGMENT_SHADER:2,COMPILE_STATUS:3,LINK_STATUS:4,
    ARRAY_BUFFER:5,FLOAT:6,DYNAMIC_DRAW:7,DEPTH_TEST:8,BLEND:9,CULL_FACE:10,
    ONE:11,TRIANGLES:12,
    createShader:()=>({}),shaderSource(){},compileShader(){},getShaderParameter:()=>true,
    createProgram:()=>({}),attachShader(){},linkProgram(){},getProgramParameter:()=>true,
    deleteShader(){},createVertexArray:()=>({}),createBuffer:()=>({}),bindVertexArray(){},
    bindBuffer(){},enableVertexAttribArray(){},vertexAttribPointer(){},useProgram(){},
    bufferData(){},getUniformLocation:(_,name)=>({name}),uniformMatrix4fv(){},
    uniform1f:(location,value)=>{if(location.name==='uHaze')hazeUniform=value;},uniform1i(){},
    isEnabled:cap=>cap===10?culling:false,
    disable:cap=>{if(cap===10)culling=false;},enable:cap=>{if(cap===10)culling=true;},
    depthMask(){},blendFunc(){},drawArrays(){assert.equal(culling,false);drawn++;},
    deleteBuffer(){},deleteVertexArray(){},deleteProgram(){}};
  const renderer=createLaserRibbonRenderer(gl);
  pbr.set([.1,.9,.2],2*16+8);
  assert.throws(()=>renderer.draw({emitters:[emitter],pbr,stride:16,haze:.25,
    unitM:.01,mvp:new Float32Array(16),time:0}),/completed native T5 segments/);
  assert.equal(drawn,0);
  const nativeSegments=[{laser_id:'test',start_m:[0,0,0],end_m:[0,0,.01],strength:1,source_beta:1}];
  const nativeOptions={emitters:[{...emitter,id:'test'}],pbr,stride:16,unitM:.01,
    rayOriginM:[0,0,0],nativeSegments,mvp:new Float32Array(16),time:0};
  renderer.draw({...nativeOptions,haze:0});
  assert.equal(drawn,0,'zero haze omits completed native ribbon geometry');
  renderer.draw({...nativeOptions,haze:.35});
  assert.equal(drawn,1);
  assert.equal(hazeUniform,.35,'native ribbon intensity uses the shared shader haze');
  assert.equal(culling,initiallyCulled);
  renderer.dispose();
}
console.log('Phong laser ribbons require native T5 paths and remain two-sided');
