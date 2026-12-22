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
function createAlbedoPass(gl,vertexSource,fragmentSource) {
  // Specialize the canonical shader's existing albedo exposure at link time.
  // Otherwise an adapter must allocate every full-HDR sampler even though
  // the preview always returned before any of those samples were used.
  const albedo=fragmentSource.replace(/\buniform\s+bool\s+uStudioAlbedoOnly\s*;/,'const bool uStudioAlbedoOnly = true;');
  if(albedo===fragmentSource)throw Error('The compiled Studio shader has no albedo exposure');
  const studio=createStudioPhongGl(gl),program=studio.program(vertexSource,albedo);
  gl.useProgram(program);studio.bindStudioPhongSamplers(program);
  const resources=[];
  // The canonical albedo path does not sample these layers. Bind the same
  // inert textures required by the linked Studio sampler declarations.
  resources.push(studio.floatTexture({data:new Float32Array(0),floats_per_record:1},10,0).dispose);
  for(const [unit,color] of [[4,[0,255,128,255]],[5,[255,255,255,255]],[6,[128,255,255,255]],[7,[0,0,0,0]],[9,[255,255,255,255]]]){const texture=studio.flatArray(unit,color);resources.push(()=>gl.deleteTexture(texture));}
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
  const right=Math.abs(forward[1])>.9999?[1,0,0]:[-forward[2]/side,0,forward[0]/side];
  const up=cross3(right,forward),back=forward.map(value=>-value),eye=view.eye;
  const modelView=new Float32Array([right[0],up[0],back[0],0,right[1],up[1],back[1],0,right[2],up[2],back[2],0,-dot3(right,eye),-dot3(up,eye),-dot3(back,eye),1]);
  const ty=Math.tan(view.fov*Math.PI/360),tx=ty*width/height,near=.05,far=200;
  const projection=new Float32Array([1/tx,0,0,0,0,1/ty,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0]);
  const mvp=new Float32Array(16);
  for(let col=0;col<4;col++)for(let row=0;row<4;row++)for(let k=0;k<4;k++)mvp[col*4+row]+=projection[k*4+row]*modelView[col*4+k];
  return {modelView,mvp,width,height,forward,right,up,eye,tx,ty,near,far};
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

export async function createStudioPhongLiveRenderer({canvas,request,status,signal,onFrame=()=>{},onError=()=>{}}) {
  const report=message=>{if(typeof status==='function')status(message);else if(status)status.textContent=message;};
  const abort=new AbortController();if(signal?.aborted)abort.abort();
  const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const opts={background:true,signal:abort.signal};
  const asset=name=>`/api/render/assets/${name}`;
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:true});
  if(!gl)throw Error('This browser has no WebGL2 context');
  let pass=null,poseRows=null,poseData=null,poseScale=null,vertexCount=0n,sequence=0n,closed=false,view=null,scheduled=0,frames=0;
  const resources=[],materials=[],avatars=new Map();
  const close=()=>{
    if(closed)return;closed=true;abort.abort();if(scheduled)cancelAnimationFrame(scheduled);
    if(pass){for(const range of resources)pass.studio.dispose(range);for(const material of materials)material.dispose();pass.close();}
    poseRows?.dispose();resources.length=materials.length=0;signal?.removeEventListener('abort',close);
  };
  signal?.addEventListener('abort',close,{once:true});
  const getPacket=async(after)=>{
    const response=await request(`/api/render/geometry/${after}`,opts);if(response.status===204)return null;
    const packet=await response.arrayBuffer(),header=new DataView(packet);
    if(header.byteLength<48||header.getUint32(0,true)!==0x31444753||header.getUint32(4,true)!==1)throw Error('Invalid native geometry packet');
    return {packet,key:header.getUint32(8,true)===1,count:header.getUint32(12,true),sequence:header.getBigUint64(16,true),base:header.getBigUint64(24,true),vertices:header.getBigUint64(32,true)};
  };
  try {
    report('Loading authored scene and canonical shader');
    const [source,vertex,fragment,...tables]=await Promise.all([
      request(asset('render-scene.sdl.txt'),opts).then(r=>r.text()),
      request('/api/render/shaders/studio.vert.glsl',opts).then(r=>r.text()),
      request('/api/render/shaders/studio.frag.glsl',opts).then(r=>r.text()),
      ...['pbr','phong','enamel','texstack'].map(name=>streamedAsset(request,asset(`${name}.f32`),abort.signal))]);
    if(closed)throw Error('Live renderer canceled');
    pass=createAlbedoPass(gl,vertex,fragment);
    for(let unit=0;unit<tables.length;unit++) {
      const data=new Float32Array(tables[unit]);if(!data.length||data.length%materialStride[unit])throw Error('Invalid native material table');
      materials.push(pass.studio.floatTexture({data,floats_per_record:materialStride[unit]},unit));
    }
    for(const line of source.split(/\r?\n/)) {
      if(line.startsWith('map_avatar_pose ')){const [,slot,pose]=line.split(/\s+/).map(Number);avatars.set(slot,pose);}
      else if(line.startsWith('resident '))avatars.set(1,Number(line.split(/\s+/)[1]));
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
      const range=pass.studio.nativePackedRange(first,values,packNativeStudioInstances(group.placements));
      range.placements=group.placements;range.opaque=group.placements.filter(item=>item.opaque).length;range.dynamic=false;
      const writeSlice=range.writeSlice;range.writeSlice=(sliceFirst,data,revision)=>{
        if(Math.min(first+count,sliceFirst+data.length/6)>Math.max(first,sliceFirst))range.dynamic=true;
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
    const gpu=pass.studio.nativePoseRows(first.count),known=new Uint8Array(first.count);poseData=new Float32Array(first.count*16);poseScale=new Float64Array(first.count);vertexCount=first.vertices;
    poseRows={count:first.count,bind:gpu.bind,dispose:gpu.dispose,write(id,matrix) {
      const at=id*16;let changed=!known[id];for(let i=0;i<16&&!changed;i++)changed=poseData[at+i]!==matrix[i];
      if(changed){known[id]=1;poseData.set(matrix,at);poseScale[id]=sphereRadiusScale(matrix);gpu.write(id,matrix);}
    }};
    sequence=applyNativeGeometry(first.packet,resources,poseRows);
  } catch(error){close();throw error;}

  const render=()=>{
    scheduled=0;if(closed||!view)return;
    try {
      const {width:cssWidth,height:cssHeight}=canvas.getBoundingClientRect(),scale=window.devicePixelRatio||1,limit=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
      const width=Math.min(limit,Math.max(1,Math.round(cssWidth*scale)||canvas.width||640)),height=Math.min(limit,Math.max(1,Math.round(cssHeight*scale)||canvas.height||360));
      const camera=liveCamera(view,width,height),own=avatars.get(view.actor_slot),glass=[];
      const visible=item=>{
        if(item.pose===own)return null;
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
      drawAlbedoPass(gl,canvas,pass.program,poseRows,camera,()=>{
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
      },()=>{glass.sort((a,b)=>b.depth-a.depth);for(const item of glass){item.range.draw(item.index,1);drawn++;}});
      if(gl.getError()!==gl.NO_ERROR)throw Error('Local Studio draw failed on this GPU');
      frames++;report(`Live frames ${frames} · Local shader · ${drawn.toLocaleString()} visible instances`);onFrame({frames});
    } catch(error){close();report(error.message);onError(error);}
  };
  const schedule=()=>{if(!closed&&!scheduled&&view)scheduled=requestAnimationFrame(render);};
  const setView=next=>{
    if(closed)return;
    const {eye,direction,actor_slot}=next, fov=next.fov??62;
    if(!Array.isArray(eye)||eye.length!==3||!eye.every(Number.isFinite)||!Array.isArray(direction)||direction.length!==3||!direction.every(Number.isFinite)||Math.abs(length3(direction)-1)>1e-5||!Number.isSafeInteger(actor_slot)||actor_slot<0||!(fov>0&&fov<179))throw Error('Invalid native live camera');
    if(view&&actor_slot===view.actor_slot&&fov===view.fov&&eye.every((value,i)=>value===view.eye[i])&&direction.every((value,i)=>value===view.direction[i]))return;
    view={eye:[...eye],direction:[...direction],actor_slot,fov};schedule();
  };
  const geometry=async()=>{
    try {
      let after=sequence;
      while(!closed) {
        const next=await getPacket(after);if(!next){await delay(75);continue;}
        if(next.vertices!==vertexCount)throw Error("Native geometry extent changed; reconnect the live renderer");
        if(next.sequence<=sequence&&next.key)throw Error('Native geometry source restarted; reconnect the live renderer');
        if(!next.key&&next.base!==sequence){after=0n;await delay(75);continue;}
        sequence=applyNativeGeometry(next.packet,resources,poseRows);after=sequence;schedule();
      }
    } catch(error){if(!closed){close();report(error.message);onError(error);}}
  };
  void geometry();report('Native geometry resident; waiting for the accepted player camera');
  return {setView,close};
}