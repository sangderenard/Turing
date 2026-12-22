// Browser worker for the existing compiled Studio albedo diagnostic. This
// is a qualified preview program, separate from full-exposure panorama work.
// The WorkItem contains the native packed range, instance and pose rows and
// the native owner's two draw matrices. No map/scene simulation is performed.
import {createStudioPhongGl} from './studio_phong_gl.js';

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

export async function createStudioPhongPreviewWorker({canvas,vertexSource,fragmentSource,programId}) {
  const gl=canvas.getContext('webgl2',{preserveDrawingBuffer:true,alpha:false});
  if(!gl)throw Error('This browser has no qualified WebGL2 context');
  // Specialize the canonical shader's existing albedo exposure at link time.
  // Otherwise an adapter must allocate every full-HDR sampler even though
  // the preview always returned before any of those samples were used.
  const albedo=fragmentSource.replace(/\buniform\s+bool\s+uStudioAlbedoOnly\s*;/,'const bool uStudioAlbedoOnly = true;');
  if(albedo===fragmentSource)throw Error('The compiled Studio shader has no albedo exposure');
  const studio=createStudioPhongGl(gl),program=studio.program(vertexSource,albedo);
  gl.useProgram(program);studio.bindStudioPhongSamplers(program);
  const material=new Map(),stride=[16,16,8,16];
  // The canonical albedo path does not sample these layers. Bind the same
  // inert textures required by the linked Studio sampler declarations.
  studio.floatTexture({data:new Float32Array(0),floats_per_record:1},10,0);
  for(const [unit,color] of [[4,[0,255,128,255]],[5,[255,255,255,255]],[6,[128,255,255,255]],[7,[0,0,0,0]],[9,[255,255,255,255]]])studio.flatArray(unit,color);
  const field=gl.createTexture();gl.activeTexture(gl.TEXTURE0+8);gl.bindTexture(gl.TEXTURE_3D,field);
  gl.texStorage3D(gl.TEXTURE_3D,1,gl.RGBA8,1,1,1);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  const integer=gl.createTexture();gl.activeTexture(gl.TEXTURE0+12);gl.bindTexture(gl.TEXTURE_2D,integer);
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA32UI,1,1);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  const assigned=new Set(['turing_ssbo_pbr','turing_ssbo_phong','turing_ssbo_enamel','turing_ssbo_texstack','turing_ssbo_thermal_k','uEmitUv','uColorUv','uDepthUv','uRemitUv','uFieldVolume','uShadowMaps','uPoseRows']);
  for(let i=0;i<gl.getProgramParameter(program,gl.ACTIVE_UNIFORMS);i++) {
    const u=gl.getActiveUniform(program,i);if(assigned.has(u.name))continue;
    const unit=u.type===gl.SAMPLER_2D?0:u.type===gl.SAMPLER_2D_ARRAY?9:u.type===gl.UNSIGNED_INT_SAMPLER_2D?12:u.type===gl.SAMPLER_3D?8:null;
    if(unit!==null)gl.uniform1i(gl.getUniformLocation(program,u.name),unit);
  }
  let ranges=new Map(),glassDraws=[],poses=null,base=null,first=null,rangeCount=0;
  const draw=({modelView,mvp,width,height})=>{
    if(!ranges.size||!poses||material.size!==4)throw Error('Studio preview resident data incomplete');
    if(width<1||height<1||width>gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)||height>gl.getParameter(gl.MAX_RENDERBUFFER_SIZE))throw Error('Preview exceeds the qualified adapter extent');
    if(canvas.width!==width)canvas.width=width;if(canvas.height!==height)canvas.height=height;
    gl.useProgram(program);poses.bind();
    gl.uniformMatrix4fv(gl.getUniformLocation(program,'uMV'),false,modelView);
    gl.uniformMatrix4fv(gl.getUniformLocation(program,'uMVP'),false,mvp);
    gl.enable(gl.DEPTH_TEST);gl.viewport(0,0,width,height);gl.clearColor(.035,.075,.12,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    for(const range of ranges.values())range.draw(0,range.opaque);
    gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
    for(const {range,index} of glassDraws)range.draw(index,1);
    gl.depthMask(true);gl.disable(gl.BLEND);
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
      else material.set(unit,studio.floatTexture({data:values,floats_per_record:stride[unit]},unit));
    }
    const rowOutput=draw({modelView:matrices.subarray(0,16),mvp:matrices.subarray(16),width,height});
    return {rowOutput,node};
  };
  // A participant can display its own qualified result using this very same
  // rendered canvas, then return those pixels through the native result loan.
  return {execute,draw,canvas,close(){for(const range of ranges.values())studio.dispose(range);ranges.clear();poses?.dispose();gl.deleteProgram(program);}};
}
