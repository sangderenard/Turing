import assert from 'node:assert/strict';
import {createStudioPhongGl,applyNativeGeometry,nativeStudioPlacements,packNativeStudioInstances} from '../examples/meowdoku/web/studio_phong_gl.js';

import {createStudioPhongLiveRenderer,createCasterSplit,liveSceneLights,moveLiveLamps} from '../examples/meowdoku/web/studio_phong_preview_worker.js';

const uploads=[],draws=[];
let boundBuffer;
const gl={ARRAY_BUFFER:1,DYNAMIC_DRAW:2,FLOAT:3,INT:4,TRIANGLES:5,MAX_TEXTURE_SIZE:6,
  TEXTURE_2D:7,TEXTURE0:20,RGBA32F:8,RGBA:9,TEXTURE_MIN_FILTER:10,TEXTURE_MAG_FILTER:11,NEAREST:12,
  createVertexArray:()=>({}),createBuffer:()=>({}),createTexture:()=>({}),
  bindVertexArray(){},bindBuffer(_target,buffer){boundBuffer=buffer;},enableVertexAttribArray(){},
  vertexAttribPointer(){},vertexAttribIPointer(){},vertexAttribDivisor(){},vertexAttribI4i(){},vertexAttribI4ui(){},
  bufferData(_target,data){uploads.push(['allocate',boundBuffer,data.length]);},
  bufferSubData(_target,offset,data){uploads.push(['vertices',boundBuffer,offset,Array.from(data)]);},
  getParameter:()=>1024,activeTexture(){},bindTexture(){},texParameteri(){},
  texStorage2D(_target,_levels,_format,width,height){uploads.push(['texture',width,height]);},
  texSubImage2D(_target,_level,x,y,width,height,_format,_type,data){uploads.push(['pose',x,y,width,height,Array.from(data)]);},
  drawArraysInstanced(...args){draws.push(args);},deleteVertexArray(){},deleteBuffer(){},deleteTexture(){}};

const studio=createStudioPhongGl(gl);
const [placement]=nativeStudioPlacements('instance 10 3 66 0 1 0 0 0 4 5 6 1 0 0 0 1 0 0 0 1 -1 0\nmesh_detail 8 6\n');
assert.deepEqual(Array.from(placement.transform),[1,0,0,0,0,1,0,0,0,0,1,0,4,5,6,1]);
assert.equal(placement.detailFirst,8);
const packed=packNativeStudioInstances([placement]);
assert.equal(new DataView(packed.buffer).getInt32(64,true),66);
assert.equal(new DataView(packed.buffer).getFloat32(80,true),1);
const resident=studio.nativePackedRange(10,new Float32Array(18),packed);
const poses=studio.nativePoseRows(1);
const allocations=uploads.length;
const packet=new ArrayBuffer(48+72+16+72);
const header=new DataView(packet);
header.setUint32(0,0x31444753,true);header.setUint32(4,1,true);header.setUint32(8,1,true);
header.setUint32(12,1,true);header.setBigUint64(16,1n,true);header.setBigUint64(32,20n,true);
header.setUint32(40,1,true);header.setUint32(44,1,true);
const matrix=new Float32Array(packet,56,16);
matrix.set([1,0,0,0,0,1,0,0,0,0,1,0,5,6,7,1]);
header.setUint32(120,9,true);header.setUint32(124,3,true);
const slice=new Float32Array(packet,136,18);
slice.set(Array.from({length:18},(_,i)=>i));
assert.equal(applyNativeGeometry(packet,[resident],poses),1n);
assert.deepEqual(uploads.slice(allocations),[
  ['pose',0,0,4,1,Array.from(matrix)],
  ['vertices',resident.buffers[0],0,Array.from(slice.subarray(6))],
]);
resident.draw();
assert.deepEqual(draws,[[gl.TRIANGLES,0,3,1]]);
// A truncated packet must leave both the vertex and pose allocations untouched.
const before=uploads.length;
assert.throws(()=>applyNativeGeometry(packet.slice(0,-1),[resident],poses));
assert.equal(uploads.length,before);
studio.dispose(resident);poses.dispose();
console.log('Native Studio geometry: resident slice and pose updates passed');

// The direct renderer must need only static authored assets and native SGD1
// state. It draws the same resident range and never reads a rendered frame
// back or asks the server for a volunteer work item.
Object.assign(gl,{ACTIVE_UNIFORMS:100,MAX_RENDERBUFFER_SIZE:101,NO_ERROR:0,
  createShader:()=>({}),shaderSource(){},compileShader(){},getShaderParameter:()=>true,
  createProgram:()=>({}),attachShader(){},linkProgram(){},getProgramParameter:(_program,kind)=>kind===100?0:true,
  useProgram(){},getUniformLocation:()=>({}),uniform1i(){},uniformMatrix4fv(){},
  texImage2D(){},texImage3D(){},texStorage3D(){},enable(){},disable(){},viewport(){},clearColor(){},clear(){},
  blendFunc(){},depthMask(){},getError:()=>0,deleteProgram(){},FRAMEBUFFER_COMPLETE:102,
  createFramebuffer:()=>({}),bindFramebuffer(){},framebufferTextureLayer(){},drawBuffers(){},readBuffer(){},
  checkFramebufferStatus:()=>102,uniform1f(){},uniform2f(){},uniform3fv(){},uniform2fv(){},uniformMatrix3fv(){},polygonOffset(){},deleteFramebuffer(){},
  createRenderbuffer:()=>({}),bindRenderbuffer(){},renderbufferStorage(){},framebufferRenderbuffer(){},deleteRenderbuffer(){},blitFramebuffer(){}});
// The Marble Studio page's own Phong fragment, served beside the page.
const pageFetches=[];
// It sits beside the module that asks for it, so the house's own address and the public one both have it.
globalThis.fetch=async url=>{const path=String(url).split('/web/')[1];pageFetches.push(path);if(path!=='shaders/base_material.webgl.shadow.frag.glsl')throw Error(`Unexpected page fetch ${url}`);
  return new Response('#version 300 es\nvoid main() {\n        // Spot cone: a light with a direction\n}\n');};
globalThis.window={devicePixelRatio:1};
globalThis.requestAnimationFrame=callback=>setTimeout(callback,0);
globalThis.cancelAnimationFrame=clearTimeout;
const paths=[];
const canvas={width:640,height:360,getBoundingClientRect:()=>({width:640,height:360}),getContext:()=>gl};
let frameDone;const rendered=new Promise(resolve=>{frameDone=resolve;});
const direct=await createStudioPhongLiveRenderer({canvas,status:()=>{},onFrame:frameDone,request:async path=>{
  paths.push(path);
  if(path.endsWith('render-scene.sdl.txt'))return new Response('sun -0.32 -0.88 -0.35 1.55 1.42 1.22\nminimum -1 -1 -1\nmaximum 20 20 20\n'+
    'emissive_light 1 2 3 0.25 1.6 10 0.5 "led-lens-blue" "rack"\ninstance 10 3 0 0 1 0 0 0 4 5 6 1 0 0 0 1 0 0 0 1 -1 0\n');
  if(path.endsWith('geometry.f32'))return new Response(new Float32Array(20*6).buffer);
  if(path.endsWith('studio.vert.glsl'))return new Response('#version 300 es\n');
  if(path.endsWith('studio.frag.glsl'))return new Response('uniform bool uStudioAlbedoOnly;');
  if(path.endsWith('.f32'))return new Response(new Float32Array(path.endsWith('enamel.f32')?8:16).buffer);
  if(path.endsWith('/geometry/0'))return new Response(packet);
  if(path.endsWith('/geometry/1'))return new Response(null,{status:204});
  if(path==='/api/render/panel'||path==='/api/render/sky/0')throw Error('An older house has neither');
  throw Error(`Unexpected renderer request ${path}`);
}});
const drawnBefore=draws.length;
direct.setView({eye:[9,11,8],direction:[0,0,1],actor_slot:2});
assert.equal((await rendered).frames,1);
// The sun's shadow casters, then the lit colour draw, of the same resident range.
assert.deepEqual(draws.slice(drawnBefore),[[gl.TRIANGLES,0,3,1],[gl.TRIANGLES,0,3,1]]);
assert.deepEqual(pageFetches,['shaders/base_material.webgl.shadow.frag.glsl']);
assert.deepEqual(paths.filter(path=>path==='/api/render/panel'||path.startsWith('/api/render/sky/')),['/api/render/panel','/api/render/sky/0']);
assert(paths.every(path=>path==='/api/render/panel'||path==='/api/render/sky/0'||path.startsWith('/api/render/assets/')||path.startsWith('/api/render/shaders/')||path.startsWith('/api/render/geometry/')));
direct.close();delete globalThis.fetch;delete globalThis.window;delete globalThis.requestAnimationFrame;delete globalThis.cancelAnimationFrame;
console.log('Direct Studio browser: native assets, SGD1, local canvas draw passed without a render loan');

// The sun shadow's casters: what stands still is drawn once; a pose that moves becomes a mover, and movers join together
// once none has joined for the settle time.
{
  const log=[],range=(name,poses,opaque=poses.length)=>({name,opaque,dynamic:false,placements:poses.map(pose=>({pose})),
    draw(at,count){log.push([name,at,count]);}});
  const drawn=call=>{log.length=0;call();return log.map(entry=>entry.join(' '));};
  let clock=0;
  const walls=range('walls',[0,0,1,0,2],4),body=range('body',[3]),split=createCasterSplit([walls,body],4,{settle:150,now:()=>clock});
  assert.equal(split.settle(),true);
  assert.deepEqual(drawn(split.drawStill),['walls 0 4','body 0 1']);
  assert.deepEqual(drawn(split.drawMoving),[]);
  assert.equal(split.settle(),false);
  split.pose(1);clock=100;assert.equal(split.settle(),false);assert.equal(split.waiting,true);
  body.dynamic=true;split.mesh();clock=200;assert.equal(split.settle(),false);
  clock=260;assert.equal(split.settle(),true);assert.equal(split.waiting,false);
  assert.deepEqual(drawn(split.drawStill),['walls 0 2','walls 3 1']);
  assert.deepEqual(drawn(split.drawMoving),['walls 2 1','body 0 1']);
  // A mover that moves again changes no list: the standing depth is kept.
  split.pose(1);clock=900;assert.equal(split.waiting,false);assert.equal(split.settle(),false);
  console.log('Sun shadow casters: standing depth kept, movers drawn over it');
}

{
  const scene=liveSceneLights('sun 0 -1 0 1 1 1\nemissive_light 1 2 3 1 1 1 5 "key" "photo_studio/key"\nemissive_light 4 5 6 1 1 1 5 "lamp" "hall"\nlight_pose "photo_studio/key" 1\nminimum 0 0 0\nmaximum 9 9 9\n',100);
  const [,key,hall]=scene.lights,poses=new Float32Array(32);
  poses.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);poses.set([0,0,-1,0,0,1,0,0,1,0,0,0,10,0,0,1],16);
  assert.equal(moveLiveLamps(scene.lights,poses),true);assert.deepEqual(key.pos,[13,2,-1]);assert.deepEqual(hall.pos,[4,5,6]);
  // The same pose again moves nothing: it is always taken from where the lamp was built.
  assert.equal(moveLiveLamps(scene.lights,poses),false);assert.deepEqual(key.pos,[13,2,-1]);
  poses.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],16);assert.equal(moveLiveLamps(scene.lights,poses),true);assert.deepEqual(key.pos,[1,2,3]);
  console.log('Lamps on stands follow their stands');
}
