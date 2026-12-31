// Browser worker for the existing compiled Studio albedo diagnostic. This
// is a qualified preview program, separate from full-exposure panorama work.
// The WorkItem contains the native packed range, instance and pose rows and
// the native owner's two draw matrices. No map/scene simulation is performed.
import {createStudioPhongGl,applyNativeGeometry,nativeStudioPlacements,packNativeStudioInstances} from './studio_phong_gl.js';

const F32=1,U8=7,U64=14;
// Existing tensor ABI values are checked against the supplied program below.
function tensor(t,dtype,shape,bytes) {
  if(!t||t.dtype!==dtype||t.shape.length!==shape.length||t.shape.some((n,i)=>shape[i]!==null&&n!==BigInt(shape[i]))||
     t.bytes.byteLength!==bytes)throw Error('Invalid Studio preview tensor contract');
  return t.bytes;
}
function floats(t,shape) {
  const count=t?.shape.reduce((a,b)=>a*b,1n)??0n;
  if(count>BigInt(Math.floor(Number.MAX_SAFE_INTEGER/4)))throw Error('Studio preview extent exceeds the adapter');
  const bytes=tensor(t,F32,shape,Number(count)*4);
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
}

const materialStride=[16,16,8,16];
function createAlbedoPass(gl,vertexSource,fragmentSource,{lit=false}={}) {
  // Specialize the canonical shader's existing albedo exposure at link time.
  // Otherwise an adapter must allocate every full-HDR sampler even though
  // the preview always returned before any of those samples were used.
  // A lit pass receives the Marble Studio page's own Phong fragment, which
  // already fits a 16-unit adapter, unchanged.
  const albedo=lit?fragmentSource:fragmentSource.replace(/\buniform\s+bool\s+uStudioAlbedoOnly\s*;/,'const bool uStudioAlbedoOnly = true;');
  if(!lit&&albedo===fragmentSource)throw Error('The compiled Studio shader has no albedo exposure');
  const studio=createStudioPhongGl(gl),program=studio.program(vertexSource,albedo);
  gl.useProgram(program);studio.bindStudioPhongSamplers(program);
  const resources=[];
  // The canonical albedo path does not sample these layers. Bind the same
  // inert textures required by the linked Studio sampler declarations.
  resources.push(studio.floatTexture({data:new Float32Array(0),floats_per_record:1},10,0).dispose);
  for(const [unit,color] of [[4,[0,255,128,255]],[5,[255,255,255,255]],[6,[128,255,255,255]],[7,[0,0,0,0]],...(lit?[]:[[9,[255,255,255,255]]])]){const texture=studio.flatArray(unit,color);resources.push(()=>gl.deleteTexture(texture));}
  const field=gl.createTexture();gl.activeTexture(gl.TEXTURE0+8);gl.bindTexture(gl.TEXTURE_3D,field);
  gl.texStorage3D(gl.TEXTURE_3D,1,gl.RGBA8,1,1,1);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  const integer=gl.createTexture();gl.activeTexture(gl.TEXTURE0+12);gl.bindTexture(gl.TEXTURE_2D,integer);
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA32UI,1,1);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  resources.push(()=>gl.deleteTexture(field),()=>gl.deleteTexture(integer));
  const assigned=new Set(['turing_ssbo_pbr','turing_ssbo_phong','turing_ssbo_enamel','turing_ssbo_texstack','turing_ssbo_thermal_k','uEmitUv','uColorUv','uDepthUv','uRemitUv','uFieldVolume','uShadowMaps','uPoseRows']);
  for(let i=0;i<gl.getProgramParameter(program,gl.ACTIVE_UNIFORMS);i++) {
    const u=gl.getActiveUniform(program,i);if(assigned.has(u.name))continue;
    const unit=u.type===gl.SAMPLER_2D?0:u.type===gl.SAMPLER_2D_ARRAY?9:u.type===gl.UNSIGNED_INT_SAMPLER_2D?12:u.type===gl.SAMPLER_3D?8:null;
    if(unit!==null)gl.uniform1i(gl.getUniformLocation(program,u.name),unit);
  }
  return {studio,program,close(){for(const dispose of resources)dispose();gl.deleteProgram(program);}};
}
function drawAlbedoPass(gl,canvas,program,poses,{modelView,mvp,width,height},opaque,glass) {
  if(width<1||height<1||width>gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)||height>gl.getParameter(gl.MAX_RENDERBUFFER_SIZE))throw Error('Studio render extent exceeds the adapter');
  if(canvas.width!==width)canvas.width=width;if(canvas.height!==height)canvas.height=height;
  gl.useProgram(program);poses.bind();
  gl.uniformMatrix4fv(gl.getUniformLocation(program,'uMV'),false,modelView);
  gl.uniformMatrix4fv(gl.getUniformLocation(program,'uMVP'),false,mvp);
  gl.enable(gl.DEPTH_TEST);gl.viewport(0,0,width,height);gl.clearColor(.035,.075,.12,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  opaque();
  gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
  glass();gl.depthMask(true);gl.disable(gl.BLEND);
}
export async function createStudioPhongPreviewWorker({canvas,vertexSource,fragmentSource,programId}) {
  const gl=canvas.getContext('webgl2',{preserveDrawingBuffer:true,alpha:false});
  if(!gl)throw Error('This browser has no qualified WebGL2 context');
  const pass=createAlbedoPass(gl,vertexSource,fragmentSource),{studio,program}=pass;
  const material=new Map(),stride=materialStride;
  let ranges=new Map(),glassDraws=[],poses=null,base=null,first=null,rangeCount=0;
  const draw=({modelView,mvp,width,height})=>{
    if(!ranges.size||!poses||material.size!==4)throw Error('Studio preview resident data incomplete');
    drawAlbedoPass(gl,canvas,program,poses,{modelView,mvp,width,height},
      ()=>{for(const range of ranges.values())range.draw(0,range.opaque);},
      ()=>{for(const {range,index} of glassDraws)range.draw(index,1);});
    const bytes=new Uint8Array(width*height*4);gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
    const error=gl.getError();if(error!==gl.NO_ERROR)throw Error('Studio preview GL error '+error);
    // Native RGBA frames use top-to-bottom rows; GL returns bottom-to-top.
    const row=width*4,temporary=new Uint8Array(row);
    for(let y=0;y<Math.floor(height/2);y++) {const a=y*row,b=(height-1-y)*row;temporary.set(bytes.subarray(a,a+row));bytes.copyWithin(a,b,b+row);bytes.set(temporary,b);}
    return {dtype:U8,shape:[BigInt(height),BigInt(width),4n],bytes};
  };
  const execute=async work=>{
    if(work.definition!==BigInt(programId)||work.inputs.length!==2||work.outputs.length)throw Error('Unqualified Studio preview program');
    const control=tensor(work.inputs[0],U64,[7],56),d=new DataView(control.buffer,control.byteOffset,control.byteLength);
    const address=d.getBigUint64(0,true),start=Number(d.getBigUint64(8,true)),width=Number(d.getBigUint64(16,true)),height=Number(d.getBigUint64(24,true));
    const count=Number(d.getBigUint64(32,true)),node={take:d.getBigUint64(40,true),ordinal:d.getBigUint64(48,true)};
    if(!Number.isSafeInteger(start)||!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||!Number.isSafeInteger(count)||count<1)throw Error('Invalid Studio preview draw extent');
    const matrices=floats(work.inputs[1],[2,16]),writes=new Map(work.puts);
    if(writes.size!==work.puts.length||[...writes.keys()].some(key=>key<address||key>address+7n))throw Error('Unsupported Studio preview resident write');
    if(base!==null&&base!==address) {for(const range of ranges.values())studio.dispose(range);ranges.clear();poses?.dispose();poses=null;material.clear();}
    base=address;
    const geometry=writes.get(base),instances=writes.get(base+1n),poseTensor=writes.get(base+2n),descriptors=writes.get(base+7n);
    if(geometry||instances||descriptors) {
      if(!geometry||!instances||!descriptors)throw Error('Native mesh, instance and draw ranges must be paired');
      const positions=floats(geometry,[null,6]),instanceBytes=tensor(instances,U8,[null,84],Number(instances.shape[0])*84);
      const plan=tensor(descriptors,U64,[count,7],count*56),planView=new DataView(plan.buffer,plan.byteOffset,plan.byteLength);
      const next=new Map(),transparent=[];let expectedVertex=0,expectedInstance=0;
      for(let i=0;i<count;i++) {
        const at=i*56,[globalFirst,vertexOffset,vertexCount,instanceOffset,instanceCount,opaque,glass]=Array.from({length:7},(_,j)=>Number(planView.getBigUint64(at+j*8,true)));
        if(![globalFirst,vertexOffset,vertexCount,instanceOffset,instanceCount,opaque,glass].every(Number.isSafeInteger)||!vertexCount||!instanceCount||opaque>instanceCount||glass>1)throw Error('Invalid native selected draw range');
        if(glass) {
          const range=next.get(globalFirst),index=range?instanceOffset-range.instanceOffset:-1;
          if(!range||instanceCount!==1||opaque!==0||vertexOffset!==range.vertexOffset||vertexCount!==range.count||index<range.opaque||index>=range.instanceCount)throw Error('Invalid native glass draw');
          transparent.push({range,index});continue;
        }
        if(transparent.length||vertexOffset!==expectedVertex||instanceOffset!==expectedInstance||vertexOffset+vertexCount>positions.length/6||instanceOffset+instanceCount>instanceBytes.length/84||next.has(globalFirst))throw Error('Invalid native selected draw range');
        expectedVertex+=vertexCount;expectedInstance+=instanceCount;
        const vertices=positions.subarray(vertexOffset*6,(vertexOffset+vertexCount)*6),packed=instanceBytes.subarray(instanceOffset*84,(instanceOffset+instanceCount)*84);
        let range=ranges.get(globalFirst);
        if(range&&range.count===vertexCount&&range.instanceCount===instanceCount){range.writeSlice(globalFirst,vertices);range.writeInstances(packed);}
        else {if(range)studio.dispose(range);range=studio.nativePackedRange(globalFirst,vertices,packed);}
        range.opaque=opaque;range.vertexOffset=vertexOffset;range.instanceOffset=instanceOffset;
        next.set(globalFirst,range);
      }
      if(expectedVertex!==positions.length/6||expectedInstance!==instanceBytes.length/84)throw Error('Unused native preview ranges');
      for(const [key,range] of ranges)if(!next.has(key))studio.dispose(range);
      ranges=next;glassDraws=transparent;first=start;rangeCount=count;
    }
    if(first!==start||rangeCount!==count)throw Error('Draw refers to another native mesh range');
    if(poseTensor) {
      const values=floats(poseTensor,[null,16]),count=values.length/16;
      if(!poses||poses.count!==count){poses?.dispose();poses=studio.nativePoseRows(count);}
      for(let i=0;i<count;i++)poses.write(i,values.subarray(i*16,(i+1)*16));
    }
    for(let unit=0;unit<4;unit++) {
      const table=writes.get(base+3n+BigInt(unit));if(!table)continue;
      const values=floats(table,[null,stride[unit]]);
      const resident=material.get(unit);
      if(resident&&resident.data.length>=values.length){resident.data.set(values);resident.update();}
      else {resident?.dispose();material.set(unit,studio.floatTexture({data:values,floats_per_record:stride[unit]},unit));}
    }
    const rowOutput=draw({modelView:matrices.subarray(0,16),mvp:matrices.subarray(16),width,height});
    return {rowOutput,node};
  };
  // A participant can display its own qualified result using this very same
  // rendered canvas, then return those pixels through the native result loan.
  return {execute,draw,canvas,close(){for(const range of ranges.values())studio.dispose(range);ranges.clear();poses?.dispose();for(const table of material.values())table.dispose();pass.close();}};
}

// Direct playback consumes the same authored native ranges as the loan
// worker, but all draw calls terminate in this browser's canvas.
const length3=v=>Math.hypot(v[0],v[1],v[2]);
const dot3=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross3=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit3=v=>{const length=length3(v);return v.map(value=>value/length);};
// Same native Studio view convention: column-major, forward along -Z in
// camera space, perspective clip [-1,1]. Only an admitted camera supplies eye/direction.
function liveCamera(view,width,height) {
  const forward=unit3(view.direction),side=Math.hypot(forward[0],forward[2]);
  const right=Math.abs(forward[1])>.9999?[1,0,0]:[-forward[2]/side,0,forward[0]/side],ty=Math.tan(view.fov*Math.PI/360);
  return {...eyeCamera(view.eye,forward,right,cross3(right,forward),ty*width/height,ty,.05,200),width,height};
}
export function eyeCamera(eye,forward,right,up,tx,ty,near,far) {
  const back=forward.map(value=>-value);
  const modelView=new Float32Array([right[0],up[0],back[0],0,right[1],up[1],back[1],0,right[2],up[2],back[2],0,-dot3(right,eye),-dot3(up,eye),-dot3(back,eye),1]);
  const projection=new Float32Array([1/tx,0,0,0,0,1/ty,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0]);
  const mvp=new Float32Array(16);
  for(let col=0;col<4;col++)for(let row=0;row<4;row++)for(let k=0;k<4;k++)mvp[col*4+row]+=projection[k*4+row]*modelView[col*4+k];
  return {modelView,mvp,forward,right,up,eye,tx,ty,near,far};
}
function affinePoint(matrix,at,point) {
  return [0,1,2].map(axis=>matrix[at+axis]*point[0]+matrix[at+4+axis]*point[1]+matrix[at+8+axis]*point[2]+matrix[at+12+axis]);
}
function sphereRadiusScale(matrix,at=0) {
  // The induced 1/∞ matrix norms bound every affine direction, and give
  // radius scale one for the overwhelmingly common identity pose.
  const a=Math.abs(matrix[at]),b=Math.abs(matrix[at+1]),c=Math.abs(matrix[at+2]);
  const d=Math.abs(matrix[at+4]),e=Math.abs(matrix[at+5]),f=Math.abs(matrix[at+6]);
  const g=Math.abs(matrix[at+8]),h=Math.abs(matrix[at+9]),i=Math.abs(matrix[at+10]);
  return Math.sqrt(Math.max(a+b+c,d+e+f,g+h+i)*Math.max(a+d+g,b+e+h,c+f+i));
}
function meshBounds(vertices) {
  const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
  for(let at=0;at<vertices.length;at+=6)for(let axis=0;axis<3;axis++) {
    low[axis]=Math.min(low[axis],vertices[at+axis]);high[axis]=Math.max(high[axis],vertices[at+axis]);
  }
  const center=low.map((value,axis)=>(value+high[axis])/2);
  return {center,radius:Math.hypot(...high.map((value,axis)=>value-center[axis]))};
}
async function streamedAsset(request,path,signal,report) {
  const response=await request(path,{background:true,signal});
  const size=Number(response.headers.get('Content-Length'));
  if(!response.body||!Number.isSafeInteger(size)||size<=0)return response.arrayBuffer();
  const bytes=new Uint8Array(size),reader=response.body.getReader();let received=0;
  try {
    for(;;) {
      const {done,value}=await reader.read();if(done)break;
      if(received+value.byteLength>size)throw Error('Native asset length changed during transfer');
      bytes.set(value,received);received+=value.byteLength;
      report?.(received,size);
    }
  } finally {reader.releaseLock();}
  if(received!==size)throw Error('Incomplete native render asset');return bytes.buffer;
}

// The Marble Studio page's property mode lights a Studio property with its
// own Phong fragment (studioPhongDirectionalSource), its light registration
// (setStudioPhongLights) and a sun shadow over the property's bounds
// (studioSunShadowMatrix). The live view lights the native house the same
// way, from the house's authored render scene (phong_raster.cpp parse_scene):
// the sun first, then the emissive lamps, the grouped list when the lamps do
// not fit `limit` lights. The caller compiles its shader for as many as come back. Without the lighting board's record each
// lamp takes the native default mix. The sun's depth is drawn with the house
// vertex program and an empty fragment program, as the native raster does,
// because the page's own depth pass has no instance or pose inputs.
// Nearly all of the house stands still, so its depth is drawn once and kept.
// A geometry packet copies that and draws only what has ever moved over it.
const SUN_SHADOW_SIZE=2048;
export function liveSceneLights(source,limit) {
  let sun=null,low=null,high=null;
  const lamps=[],grouped=[],stands=new Map(),numbers=(line,first,count)=>line.trim().split(/\s+/).slice(first,first+count).map(Number);
  for(const line of source.split(/\r?\n/)) {
    const key=line.slice(0,line.indexOf(' '));
    if(key==='sun') {
      const f=numbers(line,1,6);if(f.length!==6||!f.every(Number.isFinite))throw Error('Invalid authored sun');
      const length=Math.hypot(f[0],f[1],f[2]),direction=f.slice(0,3).map(v=>v/length);
      sun={direction,lamp:{pos:[0,0,0],toward:direction.map(v=>-v),color:f.slice(3,6),area:1,strength:1,mat:-1,shape:'bare'}};
    } else if(key==='emissive_light'||key==='grouped_emissive_light') {
      const f=numbers(line,1,7);if(f.length!==7||!f.every(Number.isFinite))throw Error('Invalid authored emissive light');
      (key==='emissive_light'?lamps:grouped).push({pos:f.slice(0,3),color:f.slice(3,6),area:1,strength:f[6],mat:-1,shape:'bare',group:line.match(/"([^"]*)"\s*$/)?.[1]??''});
    } else if(key==='light_pose') {
      const [,group,pose]=line.match(/^light_pose "([^"]*)" (\d+)\s*$/)??[];if(group===undefined)throw Error('Invalid authored light pose');
      stands.set(group,Number(pose));
    } else if(key==='minimum')low=numbers(line,1,3);
    else if(key==='maximum')high=numbers(line,1,3);
  }
  if(!sun||!low||!high)throw Error('The Studio property has no sun or walking bounds');
  const chosen=lamps.length+1>limit&&grouped.length?grouped:lamps;
  for(const lamp of chosen){lamp.pose=stands.get(lamp.group)??0;lamp.built=lamp.pos;}
  return {sun,lights:[sun.lamp,...chosen],low,high};
}
// Carries each lamp on a stand with it: its place is its stand's pose of where it was built. True when one moved.
export function moveLiveLamps(lights,poses) {
  let moved=false;
  for(const lamp of lights) {
    if(!lamp.pose||(lamp.pose+1)*16>poses.length)continue;
    const at=lamp.pose*16,pos=[0,1,2].map(i=>poses[at+i]*lamp.built[0]+poses[at+4+i]*lamp.built[1]+poses[at+8+i]*lamp.built[2]+poses[at+12+i]);
    if(pos.every((v,i)=>v===lamp.pos[i]))continue;
    lamp.pos=pos;moved=true;
  }
  return moved;
}
// `compare`: the card compares and filters (the live shaders' sampler); without it the shader reads the depths.
function createSunShadow(gl,studio,vertexSource,sunMatrix,{matrixName='uMVP',unit=9,poseUnit=11,compare=false,texels=SUN_SHADOW_SIZE,layers=1,beside=null}={}) {
  const size=Math.min(texels,gl.getParameter(gl.MAX_TEXTURE_SIZE)),filter=compare?gl.LINEAR:gl.NEAREST;
  const depthProgram=studio.program(vertexSource,'#version 300 es\nprecision highp float;\nvoid main(){}');
  // `beside`: another light's pictures, whose second layer this light's goes in.
  const texture=beside?.texture??gl.createTexture(),fbo=gl.createFramebuffer();
  gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);
  if(!beside)gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl.DEPTH_COMPONENT24,size,size,layers);
  for(const [name,value] of [[gl.TEXTURE_MIN_FILTER,filter],[gl.TEXTURE_MAG_FILTER,filter],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],
    [gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE],[gl.TEXTURE_COMPARE_MODE,compare?gl.COMPARE_REF_TO_TEXTURE:gl.NONE]])gl.texParameteri(gl.TEXTURE_2D_ARRAY,name,value);
  if(compare)gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_COMPARE_FUNC,gl.LEQUAL);
  gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,texture,0,beside?1:0);
  gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
  const complete=gl.checkFramebufferStatus(gl.FRAMEBUFFER)===gl.FRAMEBUFFER_COMPLETE;gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  const stillDepth=gl.createRenderbuffer(),stillFbo=gl.createFramebuffer();
  gl.bindRenderbuffer(gl.RENDERBUFFER,stillDepth);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,size,size);
  gl.bindFramebuffer(gl.FRAMEBUFFER,stillFbo);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,stillDepth);
  gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
  const stillComplete=gl.checkFramebufferStatus(gl.FRAMEBUFFER)===gl.FRAMEBUFFER_COMPLETE;gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  if(!complete||!stillComplete)throw Error('Studio sun shadow framebuffer is incomplete');
  gl.useProgram(depthProgram);
  gl.uniform1i(gl.getUniformLocation(depthProgram,'uPoseRows'),poseUnit);
  gl.uniformMatrix4fv(gl.getUniformLocation(depthProgram,matrixName),false,sunMatrix);
  let stillStale=true,movingStale=true;
  return {size,texture,
    // Something that casts has moved; `still`: the standing casters are other ones now.
    invalidate(still=false){movingStale=true;if(still)stillStale=true;},
    // The light stands somewhere else.
    aim(matrix){gl.useProgram(depthProgram);gl.uniformMatrix4fv(gl.getUniformLocation(depthProgram,matrixName),false,matrix);stillStale=true;},
    // The sun's depth: the standing opaque casters when they changed, then the moving ones over a copy of them.
    shadow(drawStill,drawMoving) {
      if(!stillStale&&!movingStale)return;
      gl.viewport(0,0,size,size);gl.useProgram(depthProgram);
      gl.enable(gl.DEPTH_TEST);gl.depthMask(true);gl.disable(gl.BLEND);
      gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(2,4);
      if(stillStale){gl.bindFramebuffer(gl.FRAMEBUFFER,stillFbo);gl.clear(gl.DEPTH_BUFFER_BIT);drawStill();}
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER,stillFbo);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,fbo);
      gl.blitFramebuffer(0,0,size,size,0,0,size,size,gl.DEPTH_BUFFER_BIT,gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);drawMoving();gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);
      stillStale=movingStale=false;
    },
    dispose(){gl.deleteFramebuffer(fbo);gl.deleteFramebuffer(stillFbo);gl.deleteRenderbuffer(stillDepth);gl.deleteTexture(texture);gl.deleteProgram(depthProgram);}};
}
function createLiveLighting(gl,pass,vertexSource,scene,{setStudioPhongLights,studioSunShadowMatrix}) {
  const {program}=pass,uniform=name=>gl.getUniformLocation(program,name);
  const sunMatrix=studioSunShadowMatrix(scene.sun.direction,scene.low,scene.high);
  const sun=createSunShadow(gl,pass.studio,vertexSource,sunMatrix);
  gl.useProgram(program);
  gl.uniform1i(uniform('uEnableSpecular'),1);gl.uniform1i(uniform('uShadowEnabled'),1);gl.uniform1i(uniform('uShadowLightCount'),1);
  gl.uniformMatrix4fv(uniform('uShadowMatrices[0]'),false,sunMatrix);
  gl.uniform2f(uniform('uShadowTexelSize'),1/sun.size,1/sun.size);gl.uniform1f(uniform('uShadowBias'),.0015);
  gl.uniform1f(uniform('uLightCalibration'),1);gl.uniform1f(uniform('uAmbientFloorGain'),0);
  gl.uniform1i(uniform('uLinearOutput'),0);gl.uniform1f(uniform('uExposure'),1);
  gl.uniformMatrix3fv(uniform('uCatCcmMatrix'),false,new Float32Array([1,0,0,0,1,0,0,0,1]));
  const emission=uniform('uEnableEmissionDirect');
  return {label:'Studio Phong',lights:scene.lights.length,moveLamps(poses){moveLiveLamps(scene.lights,poses);},invalidate:sun.invalidate,shadow:sun.shadow,
    frame(modelView){setStudioPhongLights(gl,program,scene.lights,modelView);},
    emission(on){gl.uniform1i(emission,on?1:0);},
    dispose:sun.dispose};
}
// Which opaque instances have moved since the keyframe, and the draws of the
// standing and the moving ones. An instance that moves once is a mover from
// then on. New movers join together once none has joined for `settle` ms (the
// native raster's caster rule), so a crowd starting to walk costs one redraw of
// the standing depth, not one each; until then their old place still casts.
export function createCasterSplit(ranges,poseCount,{settle=150,now=()=>performance.now()}={}) {
  const moved=new Uint8Array(poseCount);
  let draws={still:[],moving:[]},joined=-Infinity,waiting=true,first=true;
  const rebuild=()=>{
    draws={still:[],moving:[]};
    for(const range of ranges) {
      let from=0;
      const kind=i=>range.dynamic||moved[range.placements[i].pose]===1;
      for(let i=1;i<=range.opaque;i++)
        if(i===range.opaque||kind(i)!==kind(from)){draws[kind(from)?'moving':'still'].push([range,from,i-from]);from=i;}
    }
    waiting=first=false;
  };
  const run=list=>{for(const [range,at,count] of list)range.draw(at,count);};
  const runSeen=(list,seen)=>{
    for(const [range,at,count] of list) {
      let from=-1;
      for(let i=at;i<=at+count;i++) {
        const show=i<at+count&&seen(range.placements[i]);
        if(show&&from<0)from=i;
        if(!show&&from>=0){range.draw(from,i-from);from=-1;}
      }
    }
  };
  return {
    pose(id){if(!moved[id]){moved[id]=1;joined=now();waiting=true;}},
    mesh(){joined=now();waiting=true;},
    // True when the standing casters are other ones than before.
    settle(){if(!waiting||(!first&&now()-joined<settle))return false;rebuild();return true;},
    get waiting(){return waiting;},
    drawStill:()=>run(draws.still),drawMoving:()=>run(draws.moving),drawStillSeen:seen=>runSeen(draws.still,seen)};
}

// What each unit holds, so that two shaders of one page can each keep their own textures bound.
function textureUnits(gl) {
  const kinds=[[gl.TEXTURE_2D,gl.TEXTURE_BINDING_2D],[gl.TEXTURE_2D_ARRAY,gl.TEXTURE_BINDING_2D_ARRAY],[gl.TEXTURE_3D,gl.TEXTURE_BINDING_3D]];
  return {
    save:()=>Array.from({length:16},(_,unit)=>{gl.activeTexture(gl.TEXTURE0+unit);return kinds.map(([,held])=>gl.getParameter(held));}),
    restore(units){units.forEach((held,unit)=>{gl.activeTexture(gl.TEXTURE0+unit);kinds.forEach(([target],i)=>gl.bindTexture(target,held[i]));});}};
}

// The Player Camera's lens table as the package carries it (camera-optics.txt): one row for each stop of the lens, focus,
// iris and back dials, in that order. `at` reads the row the dials stand on, `field` the view's height in degrees.
export function studioLensTable(text) {
  const [header,shape,...lines]=text.trim().split(/\r?\n/),counts=shape?.trim().split(/\s+/).map(Number)??[];
  if(header!=='studio-camera-optics-v1'||counts.length!==4||!counts.every(n=>Number.isSafeInteger(n)&&n>0)||
     lines.length!==counts.reduce((all,n)=>all*n,1))throw Error('Invalid Studio camera optics package');
  const names=['focal_mm','focus_m','f_number','gate_width','gate_height','image_distance','pupil_radius'];
  const rows=lines.map(line=>{
    const values=line.trim().split(/\s+/).map(Number);
    if(values.length!==8||!values.every(v=>v>0&&Number.isFinite(v)))throw Error('Invalid Studio lens and back profile');
    return Object.fromEntries(names.map((name,i)=>[name,values[i]]));
  });
  return {counts,at:dials=>rows[dials.reduce((row,dial,axis)=>row*counts[axis]+dial,0)]};
}
const lensField=(lens,aspect)=>2*Math.atan(Math.min(lens.gate_height,lens.gate_width/aspect)/(2*lens.image_distance))*180/Math.PI;

// The SHADER switch's positions as the house sends them (phong_board.h PhongShader; AUTO never comes, only its choice).
const HOUSE_SHADERS=['studio','base','cartoon'];

// `shader`: the visitor's own choice, or '' to draw with the shader the house's Phong machine is set to.
export async function createStudioPhongLiveRenderer({canvas,request,status,signal,shader='',onFrame=()=>{},onError=()=>{}}) {
  const report=message=>{if(typeof status==='function')status(message);else if(status)status.textContent=message;};
  const abort=new AbortController();if(signal?.aborted)abort.abort();
  const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const opts={background:true,signal:abort.signal};
  const asset=name=>`/api/render/assets/${name}`;
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:true});
  if(!gl)throw Error('This browser has no WebGL2 context');
  const studioKit=createStudioPhongGl(gl),units=textureUnits(gl),looks=new Map();
  let look=null,lookName='',choice=shader,panel=null,sky=null,poseRows=null,poseData=null,poseScale=null,vertexCount=0n,sequence=0n,closed=false,view=null,scheduled=0,frames=0;
  let casters=null,casterMoved=false,settling=0,finder=null,lensPass=null;
  const resources=[],avatars=new Map();
  const close=()=>{
    if(closed)return;closed=true;abort.abort();if(scheduled)cancelAnimationFrame(scheduled);clearTimeout(settling);
    for(const range of resources)studioKit.dispose(range);
    for(const made of looks.values())made.close();looks.clear();
    lensPass?.dispose();
    poseRows?.dispose();resources.length=0;signal?.removeEventListener('abort',close);
  };
  signal?.addEventListener('abort',close,{once:true});
  const getPacket=async(after)=>{
    const response=await request(`/api/render/geometry/${after}`,opts);if(response.status===204)return null;
    const packet=await response.arrayBuffer(),header=new DataView(packet);
    if(header.byteLength<48||header.getUint32(0,true)!==0x31444753||header.getUint32(4,true)!==1)throw Error('Invalid native geometry packet');
    return {packet,key:header.getUint32(8,true)===1,count:header.getUint32(12,true),sequence:header.getBigUint64(16,true),base:header.getBigUint64(24,true),vertices:header.getBigUint64(32,true)};
  };
  const text=path=>request(path,opts).then(r=>r.text()),shaderText=name=>text(`/api/render/shaders/${name}`);
  const tables=new Map(),table=name=>{if(!tables.has(name))tables.set(name,streamedAsset(request,asset(`${name}.f32`),abort.signal));return tables.get(name);};
  let source='';
  // Everything a shader needs, then the call that makes its look on the card: what it draws with and how.
  const loadLook=async name=>{
    if(name!=='studio') {
      const [{createLiveShaderPass,liveShaderFiles},{studioSunShadowMatrix}]=await Promise.all([import('./studio_live_shaders.js'),import('./marble_studio_shadow.js')]);
      const [pbr,...texts]=await Promise.all([table('pbr'),...liveShaderFiles(name).map(shaderText)]);
      return ()=>createLiveShaderPass(gl,{name,texts,studio:studioKit,scene:liveSceneLights(source,Infinity),source,pbr:new Float32Array(pbr),
        createSunShadow,sunMatrix:studioSunShadowMatrix,eyeCamera,moveLamps:moveLiveLamps,
        picture:file=>request(asset(file),opts).then(r=>r.ok===false?null:r.blob()).then(blob=>blob&&createImageBitmap(blob)).catch(()=>null),redraw:()=>schedule()});
    }
    {
      const [vertex,fragment,...rows]=await Promise.all([shaderText('studio.vert.glsl'),shaderText('studio.frag.glsl'),
        ...['pbr','phong','enamel','texstack'].map(table)]);
      // The page's Studio Phong modules and its own shader text, both beside
      // this module: the house's own address has no site root to ask. A gateway
      // started before it served them keeps the albedo view, and the status
      // line says so.
      const page=await Promise.all([import('./studio_phong_lights.js'),import('./marble_studio_shadow.js'),
        fetch(new URL('./shaders/base_material.webgl.shadow.frag.glsl',import.meta.url),{signal:abort.signal}).then(r=>r.ok?r.text():null)])
        .then(([lights,shadow,phong])=>phong?{...lights,...shadow,phong}:null,()=>null);
      return ()=>{
      let pass=null,lighting=null;const materials=[];
      if(page) {
        const scene=liveSceneLights(source,page.STUDIO_PHONG_MAX_LIGHTS);
        const sized=page.studioPhongShaderForLightLimit(page.phong,Math.max(page.STUDIO_PHONG_MAX_LIGHTS,scene.lights.length),gl);
        const phong=page.studioPhongDirectionalSource(sized).replace(/^(#version[^\n]*\n)/,"$1#define PLUCK_TRANSMISSION 1\n#define PLUCK_PREMULTIPLIED_GLASS 1\n");
        pass=createAlbedoPass(gl,vertex,phong,{lit:true});lighting=createLiveLighting(gl,pass,vertex,scene,page);
      } else pass=createAlbedoPass(gl,vertex,fragment);
      for(let unit=0;unit<rows.length;unit++) {
        const data=new Float32Array(rows[unit]);if(!data.length||data.length%materialStride[unit])throw Error('Invalid native material table');
        materials.push(studioKit.floatTexture({data,floats_per_record:materialStride[unit]},unit));
      }
      return {label:lighting?.label??'Albedo (restart the gateway for Studio Phong)',lights:lighting?.lights??0,moveLamps(poses){lighting?.moveLamps(poses);},
        invalidate:still=>lighting?.invalidate(still),prepare(drawing){lighting?.shadow(drawing.casters.drawStill,drawing.casters.drawMoving);return false;},
        draw(poses,camera,solids,clear){drawAlbedoPass(gl,canvas,pass.program,poses,camera,()=>{lighting?.frame(camera.modelView);lighting?.emission(true);solids();},
          ()=>{lighting?.emission(false);clear();});},
        close(){for(const material of materials)material.dispose();lighting?.dispose();pass.close();}};
      };
    }
  };
  const wanted=()=>choice||HOUSE_SHADERS[panel?.shader]||'studio';
  // One shader's textures stay on the units while it draws; the others' are put back when they draw again.
  const switchLook=async()=>{
    const name=wanted();if(name===lookName||closed)return;
    const make=looks.has(name)?null:await loadLook(name);
    if(closed||name!==wanted()||name===lookName)return;
    if(look)look.units=units.save();
    if(looks.has(name)){look=looks.get(name);units.restore(look.units);}
    else {look=make();looks.set(name,look);if(sky)look.setSky?.(sky);if(panel)look.setPanel?.(panel);}
    lookName=name;if(poseData)look.moveLamps?.(poseData);schedule();
  };
  const changeLook=()=>{if(look)void switchLook().catch(error=>{if(!closed){close();report(error.message);onError(error);}});};
  try {
    report('Loading authored scene and canonical shader');
    source=await text(asset('render-scene.sdl.txt'));
    // A house laid before its switches had a lane has none to follow.
    panel=await request('/api/render/panel',opts).then(r=>r.ok===false?null:r.json(),()=>null).then(body=>body?.panel??null);
    await switchLook();
    if(closed)throw Error('Live renderer canceled');
    for(const line of source.split(/\r?\n/)) {
      if(/^(map_avatar_pose|map_avatar_guest_pose|resident) /.test(line)){
        const [kind,...fields]=line.split(/\s+/);
        const slot=kind==='resident'?1:Number(fields[0]);
        const pose=Number(fields[kind==='map_avatar_guest_pose'?2:kind==='resident'?0:1]);
        if(!avatars.has(slot))avatars.set(slot,new Set());
        avatars.get(slot).add(pose);
      }
    }
    const placements=nativeStudioPlacements(source),groups=new Map();
    if(!placements.length)throw Error('Native scene contains no drawn instances');
    for(const placed of placements) {
      if(!Number.isSafeInteger(placed.first)||!Number.isSafeInteger(placed.count)||placed.first<0||placed.count<1||!Number.isSafeInteger(placed.pose)||placed.pose<0)throw Error('Invalid native instance extent');
      let group=groups.get(placed.first);if(!group){group={count:placed.count,placements:[]};groups.set(placed.first,group);}
      if(group.count!==placed.count)throw Error('Native instance ranges disagree');group.placements.push(placed);
    }
    const vertices=new Float32Array(await streamedAsset(request,asset('geometry.f32'),abort.signal,(received,total)=>report(`Receiving native geometry ${(received/1048576).toFixed(1)} / ${(total/1048576).toFixed(1)} MiB`)));
    if(vertices.length%6)throw Error('Incomplete native vertex records');
    let uploaded=0,maxPose=0;
    for(const [first,group] of groups) {
      if(closed)throw Error('Live renderer canceled');
      const {count}=group;if(first+count>vertices.length/6)throw Error('Native instance exceeds its authored mesh');
      group.placements.sort((a,b)=>Number(b.opaque)-Number(a.opaque));
      const values=vertices.subarray(first*6,(first+count)*6),bounds=meshBounds(values);
      const range=studioKit.nativePackedRange(first,values,packNativeStudioInstances(group.placements));
      range.placements=group.placements;range.opaque=group.placements.filter(item=>item.opaque).length;range.dynamic=false;
      const writeSlice=range.writeSlice;range.writeSlice=(sliceFirst,data,revision)=>{
        if(Math.min(first+count,sliceFirst+data.length/6)>Math.max(first,sliceFirst)) {
          if(!range.dynamic){range.dynamic=true;casters?.mesh();}
          casterMoved=true;
        }
        writeSlice(sliceFirst,data,revision);
      };
      for(const item of range.placements) {
        maxPose=Math.max(maxPose,item.pose);item.boundCenter=affinePoint(item.transform,0,bounds.center);item.boundRadius=bounds.radius*sphereRadiusScale(item.transform);
        item.glassCenter=affinePoint(item.transform,0,item.center);
      }
      resources.push(range);uploaded++;
      if(uploaded%128===0){report(`Uploading native mesh ranges ${uploaded} / ${groups.size}`);await delay(0);if(gl.getError()!==gl.NO_ERROR)throw Error('Browser GPU could not hold the authored geometry');}
    }
    report('Waiting for native geometry keyframe');let first;
    while(!closed) {first=await getPacket(0n);if(first?.key)break;await delay(100);}
    if(closed||!first)throw Error('Live renderer canceled');
    if(first.vertices!==BigInt(vertices.length/6)||first.count<=maxPose)throw Error('Native geometry keyframe belongs to another authored scene');
    const gpu=studioKit.nativePoseRows(first.count),known=new Uint8Array(first.count);poseData=new Float32Array(first.count*16);poseScale=new Float64Array(first.count);vertexCount=first.vertices;
    poseRows={count:first.count,bind:gpu.bind,dispose:gpu.dispose,write(id,matrix) {
      const at=id*16;let changed=!known[id];for(let i=0;i<16&&!changed;i++)changed=poseData[at+i]!==matrix[i];
      if(changed){known[id]=1;poseData.set(matrix,at);poseScale[id]=sphereRadiusScale(matrix);gpu.write(id,matrix);casterMoved=true;casters?.pose(id);}
    }};
    sequence=applyNativeGeometry(first.packet,resources,poseRows);
    casters=createCasterSplit(resources,first.count);look.moveLamps?.(poseData);
  } catch(error){close();throw error;}

  const render=()=>{
    scheduled=0;if(closed||!view)return;
    try {
      const {width:cssWidth,height:cssHeight}=canvas.getBoundingClientRect(),scale=window.devicePixelRatio||1,limit=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
      const width=Math.min(limit,Math.max(1,Math.round(cssWidth*scale)||canvas.width||640)),height=Math.min(limit,Math.max(1,Math.round(cssHeight*scale)||canvas.height||360));
      const lens=lensPass&&finder;
      const camera=liveCamera(lens?{...view,fov:lensField(lens,width/height)}:view,width,height),own=view.through_camera?undefined:avatars.get(view.actor_slot),glass=[];
      const visible=item=>{
        if(own?.has(item.pose))return null;
        const at=item.pose*16;
        if(!poseScale[item.pose])return null;
        const center=affinePoint(poseData,at,item.boundCenter),delta=center.map((value,i)=>value-camera.eye[i]);
        const radius=item.boundRadius*poseScale[item.pose],depth=dot3(delta,camera.forward);
        return {center,depth,radius,delta};
      };
      const intersects=({depth,radius,delta})=>depth+radius>=camera.near&&depth-radius<=camera.far&&
        Math.abs(dot3(delta,camera.right))<=depth*camera.tx+radius*Math.hypot(1,camera.tx)&&
        Math.abs(dot3(delta,camera.up))<=depth*camera.ty+radius*Math.hypot(1,camera.ty);
      let drawn=0;
      if(casters.settle())for(const made of looks.values())made.invalidate(true);
      else if(casters.waiting&&!settling)settling=setTimeout(()=>{settling=0;schedule();},150);
      poseRows.bind();
      // What a light sees of the house, and whether some of its pictures are left for the next frame.
      const seenBy=light=>item=>{
        const at=item.pose*16;if(!poseScale[item.pose])return false;
        const delta=affinePoint(poseData,at,item.boundCenter).map((value,i)=>value-light.eye[i]);
        const radius=item.boundRadius*poseScale[item.pose],depth=dot3(delta,light.forward);
        return depth+radius>=light.near&&Math.abs(dot3(delta,light.right))<=depth*light.tx+radius*Math.hypot(1,light.tx)&&
          Math.abs(dot3(delta,light.up))<=depth*light.ty+radius*Math.hypot(1,light.ty);
      };
      const more=look.prepare({casters,seenBy});
      const solids=()=>{
        for(const range of resources) {
          let run=-1;
          for(let i=0;i<range.placements.length;i++) {
            const item=range.placements[i],bounds=visible(item),show=!!bounds&&(range.dynamic||intersects(bounds));
            if(i<range.opaque) {
              if(show&&run<0)run=i;
              if((!show||i+1===range.opaque)&&run>=0){range.draw(run,i-run+Number(show));drawn+=i-run+Number(show);run=-1;}
            } else if(show) {
              const center=affinePoint(poseData,item.pose*16,item.glassCenter),delta=center.map((value,j)=>value-camera.eye[j]);
              glass.push({range,index:i,depth:dot3(delta,camera.forward)});
            }
          }
        }
      },clear=()=>{glass.sort((a,b)=>b.depth-a.depth);for(const item of glass){item.range.draw(item.index,1);drawn++;}};
      if(lens) {
        // Marble Studio's own lens pass. The finder's meter gives back the light the iris takes, as in the house.
        lensPass.begin(width,height,{singleSample:!!look.ownSamples});camera.output=gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING);
      }
      look.draw(poseRows,camera,solids,clear);
      if(lens) {
        lensPass.finish({focus_distance_m:lens.focus_m,aperture_radius_m:lens.pupil_radius,fov_degrees:lensField(lens,width/height)},
          {unitM:1,near:camera.near,far:camera.far});
        look.finish?.();
      }
      if(gl.getError()!==gl.NO_ERROR)throw Error('Local Studio draw failed on this GPU');
      frames++;report(`Live frames ${frames} · ${look.label}${choice||!panel?'':' (the house’s choice)'}${look.lights?` · ${look.lights} lights · sun shadow`:''} · ${drawn.toLocaleString()} visible instances`);onFrame({frames,look:look.label,more});
      if(more)schedule();
    } catch(error){close();report(error.message);onError(error);}
  };
  function schedule(){if(!closed&&!scheduled&&view)scheduled=requestAnimationFrame(render);}
  const setView=next=>{
    if(closed)return;
    // Through a camera that stands in the house one's own body is in the picture; from its own eyes it is not.
    const {eye,direction,actor_slot}=next, fov=next.fov??62, through_camera=!!next.through_camera;
    if(!Array.isArray(eye)||eye.length!==3||!eye.every(Number.isFinite)||!Array.isArray(direction)||direction.length!==3||!direction.every(Number.isFinite)||Math.abs(length3(direction)-1)>1e-5||!Number.isSafeInteger(actor_slot)||actor_slot<0||!(fov>0&&fov<179))throw Error('Invalid native live camera');
    if(view&&actor_slot===view.actor_slot&&through_camera===view.through_camera&&fov===view.fov&&eye.every((value,i)=>value===view.eye[i])&&direction.every((value,i)=>value===view.direction[i]))return;
    view={eye:[...eye],direction:[...direction],actor_slot,through_camera,fov};schedule();
  };
  const geometry=async()=>{
    try {
      let after=sequence;
      while(!closed) {
        const next=await getPacket(after);if(!next){await delay(75);continue;}
        if(next.vertices!==vertexCount)throw Error("Native geometry extent changed; reconnect the live renderer");
        if(next.sequence<=sequence&&next.key)throw Error('Native geometry source restarted; reconnect the live renderer');
        if(!next.key&&next.base!==sequence){after=0n;await delay(75);continue;}
        casterMoved=false;
        sequence=applyNativeGeometry(next.packet,resources,poseRows);after=sequence;if(casterMoved)for(const made of looks.values()){made.invalidate(false);made.moveLamps?.(poseData);}schedule();
      }
    } catch(error){if(!closed){close();report(error.message);onError(error);}}
  };
  // The sky as the house last worked it out. It turns slowly and its clouds pass at walking pace a kilometre up, so ten
  // seconds between readings shows no step; a house with no sky lanes answers once that it has none.
  const heavens=async()=>{
    let serial=0n;
    while(!closed) {
      const body=await request(`/api/render/sky/${serial}`,opts).then(r=>r.status===200?r.arrayBuffer():r.status===204?new ArrayBuffer(0):null,()=>null);
      if(closed||(!body&&!serial))return;
      if(!body){await delay(10000);continue;}
      if(body.byteLength) {
        serial=new DataView(body).getBigUint64(0,true);
        const {liveSky}=await import('./studio_live_shaders.js');if(closed)return;
        sky=liveSky(body);for(const made of looks.values())made.setSky?.(sky);schedule();
      }
      await delay(body.byteLength?10000:500);
    }
  };
  void geometry();void heavens().catch(error=>console.error('The sky from the house could not be read',error));report('Native geometry resident; waiting for the accepted player camera');
  return {setView,close,
    // The camera's finder: a row of the lens table to look through, or null for the view one walks with.
    async setFinder(lens) {
      finder=lens;
      if(lens&&!lensPass) {
        const {createStudioDof}=await import('./marble_studio_dof.js');
        if(!closed)lensPass??=createStudioDof(gl);
      }
      schedule();
    },
    // The visitor's own shader, or '' for the house's.
    setShader(name){choice=name;changeLook();},
    // The house's Phong machine: the switches its player's picture is drawn with.
    setPanel(next){panel=next;for(const made of looks.values())made.setPanel?.(panel);changeLook();schedule();}};
}