// GPU resources of the Studio Phong view, used unchanged by the page
// (marble_studio.js) and by the headless Studio host: material tables as float
// textures, flat sampler arrays, face meshes and depth-sorted glass. Moved
// verbatim from marble_studio.js; the WebGL2 context is the only parameter.
import {STUDIO_RUNTIME_MATERIAL_ROWS} from "./marble_materials.js";
import {STUDIO_LIGHTS} from "./marble_light_strengths.js";
import {STUDIO_RELIEF_MATERIAL_BASE,STUDIO_OPTICS_MATERIAL_BASE,STUDIO_OPTICS_MATERIAL_ROWS} from "./marble_materials.js";
import {fieldCategoryRuns} from "./marble_field_categories.js";
import {copiedResponseSources,bindResponseIdentity,copyResponseIdentity} from "./marble_response_lineage.js";
import {withSceneCategory} from "./marble_field_categories.js";
import {triangleCentres,transparentTriangleOrder,transparentDepthCategories} from "./marble_glass_preview.js";
import {TABLE_TOP_Y} from "./marble_studio_table.js";

export function createStudioPhongGl(gl) {
  function compile(type, source) {
    const shader = gl.createShader(type); gl.shaderSource(shader, source); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  }
  function program(vertex, fragment) {
    const p = gl.createProgram(); gl.attachShader(p, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fragment)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
  // The material tables, UV pages, field volume, shadow maps and thermal
  // table each sit on a fixed texture unit.
  function bindStudioPhongSamplers(shader) {
    gl.useProgram(shader);
    for (const [name,unit] of Object.entries({turing_ssbo_pbr:0,turing_ssbo_phong:1,turing_ssbo_enamel:2,turing_ssbo_texstack:3,
      uEmitUv:4,uColorUv:5,uDepthUv:6,uRemitUv:7,uFieldVolume:8,uShadowMaps:9,turing_ssbo_thermal_k:10,uPoseRows:11})) gl.uniform1i(gl.getUniformLocation(shader,name),unit);
  }
  function floatTexture(table, unit, authoredRows = table.data.length / table.floats_per_record) {
    // 20 spare records reserved for runtime-authored materials (the Studio
    // light fixtures: 10 distinct emissive rows + 1 shared black housing row +
    // 1 bright debug-label row, then 8 shop emitters), beyond authored rows.
    let data = new Float32Array((authoredRows + STUDIO_RUNTIME_MATERIAL_ROWS)*table.floats_per_record);
    const width = 256;
    data.set(table.data);
    const tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    const result={data,table,update:null,original:data.slice(),dispose:()=>gl.deleteTexture(tex),ensureRows(rows){
      const needed=rows*table.floats_per_record;
      if(needed<=data.length)return;
      const maxHeight=gl.getParameter(gl.MAX_TEXTURE_SIZE);
      if(Math.ceil(needed/width)>maxHeight)throw new Error(`Imported material table exceeds this GPU's ${maxHeight}-row texture capacity`);
      const grown=new Float32Array(needed);grown.set(data);data=grown;result.data=data;
    }};
    let allocatedHeight=0;
    const update = () => { const height=Math.max(1,Math.ceil(data.length/width));
      const padded = new Float32Array(width * height); padded.set(data);
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex);
      if(allocatedHeight===height)gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,width,height,gl.RED,gl.FLOAT,padded);
      else {gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, padded);allocatedHeight=height;} };
    result.update=update;update();return result;
  }
  function flatArray(unit, pixel, size=1) {
    const tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, size>1?gl.LINEAR:gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, size>1?gl.LINEAR:gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const pixels=new Uint8Array(size*size*2*4);
    for(let i=0;i<pixels.length;i+=4)pixels.set(pixel,i);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, size, size, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    return tex;
  }
  function mesh(faces) {
    const count=faces.length*3;
    const pos=new Float32Array(count*3),normal=new Float32Array(count*3);
    const material=new Int32Array(count),group=new Int32Array(count),uv=new Float32Array(count*2);
    for(let faceIndex=0;faceIndex<faces.length;faceIndex++){
      const [a,b,c,id,n,gid=0,faceUv]=faces[faceIndex];
      if(faceUv&&(!Array.isArray(faceUv)||faceUv.length!==3||faceUv.some(pair=>
        !Array.isArray(pair)||pair.length!==2||!pair.every(Number.isFinite))))
        throw new Error('Studio face UVs need three finite pairs');
      for(let k=0;k<3;k++){
        const vertex=faceIndex*3+k,point=[a,b,c][k],offset=vertex*3;
        pos.set(point,offset);normal.set(n[k],offset);material[vertex]=id;group[vertex]=gid;
        if(faceUv)uv.set(faceUv[k],vertex*2);
      }
    }
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const buffers = [];
    for (const [index, data, integerAttribute, components] of [[0,pos,false,3],[1,normal,false,3],[2,material,true,1],[3,uv,false,2],[4,group,true,1]]) {
      const buffer = gl.createBuffer(); buffers.push(buffer); gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); gl.enableVertexAttribArray(index);
      if (integerAttribute) gl.vertexAttribIPointer(index, components, gl.INT, 0, 0);
      else gl.vertexAttribPointer(index, components, gl.FLOAT, false, 0, 0);
    }
    gl.bindVertexArray(null);
    const categories=faces.map(face=>face.sceneCategory??null);
    const resource={ vao, buffers, count, categories, categoryRuns:fieldCategoryRuns(categories) };
    const responseSources=copiedResponseSources(faces);
    if(responseSources) {
      resource.responseSources=responseSources;
      // Receiver calls this only after checking the exact scene/camera revision.
      resource.bindResponseLineage=lineage=>bindResponseIdentity(gl,resource,lineage);
    }
    return resource;
  }
  function packedMesh(positions,normals,materials) {
    const count=materials.length;
    const vao=gl.createVertexArray(),buffers=[];
    gl.bindVertexArray(vao);
    for(const [index,data,integer,components] of [[0,positions,false,3],[1,normals,false,3],[2,materials,true,1]]){
      const buffer=gl.createBuffer();buffers.push(buffer);gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
      gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);gl.enableVertexAttribArray(index);
      if(integer)gl.vertexAttribIPointer(index,components,gl.INT,0,0);
      else gl.vertexAttribPointer(index,components,gl.FLOAT,false,0,0);
    }
    gl.bindVertexArray(null);
    return {vao,buffers,count,categoryRuns:[{first:0,count,category:null}]};
  }
  // Same interleaved vertex and instance records as the native Studio raster.
  // A range is allocated once; data-dish slices update its resident overlap.
  function nativePackedRange(first,vertices,instances) {
    const stride=84;
    if(!Number.isSafeInteger(first)||first<0||!(vertices instanceof Float32Array)||vertices.length%6||
       !vertices.length||!(instances instanceof Uint8Array)||instances.length%stride||!instances.length)
      throw new Error('Invalid native Studio range');
    const count=vertices.length/6,instanceCount=instances.length/stride;let drawCount=count;
    const vao=gl.createVertexArray(),meshBuffer=gl.createBuffer(),instanceBuffer=gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,meshBuffer);
    gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.DYNAMIC_DRAW);
    for(const slot of [0,1]) {
      gl.enableVertexAttribArray(slot);
      gl.vertexAttribPointer(slot,3,gl.FLOAT,false,24,slot*12);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER,instanceBuffer);
    gl.bufferData(gl.ARRAY_BUFFER,instances,gl.DYNAMIC_DRAW);
    for(let col=0;col<4;col++) {
      gl.enableVertexAttribArray(8+col);
      gl.vertexAttribPointer(8+col,4,gl.FLOAT,false,stride,16*col);
      gl.vertexAttribDivisor(8+col,1);
    }
    for(const [slot,offset] of [[2,64],[12,68],[13,72],[14,76]]) {
      gl.enableVertexAttribArray(slot);
      gl.vertexAttribIPointer(slot,1,gl.INT,stride,offset);
      gl.vertexAttribDivisor(slot,1);
    }
    gl.enableVertexAttribArray(15);
    gl.vertexAttribPointer(15,1,gl.FLOAT,false,stride,80);
    gl.vertexAttribDivisor(15,1);
    gl.bindVertexArray(null);
    return {vao,buffers:[meshBuffer,instanceBuffer],first,count,instanceCount,get drawCount(){return drawCount;},
      setDrawCount(vertices){if(!Number.isSafeInteger(vertices)||vertices<0||vertices>count)throw Error("Native mesh draw exceeds its authored range");drawCount=vertices;},
      writeSlice(sliceFirst,values) {
        const begin=Math.max(first,sliceFirst),end=Math.min(first+count,sliceFirst+values.length/6);
        if(end<=begin)return;
        gl.bindBuffer(gl.ARRAY_BUFFER,meshBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER,(begin-first)*24,values.subarray((begin-sliceFirst)*6,(end-sliceFirst)*6));
      },
      writeInstances(values) {
        if(!(values instanceof Uint8Array)||values.length!==instanceCount*stride)throw Error('Native instance extent changed');
        gl.bindBuffer(gl.ARRAY_BUFFER,instanceBuffer);gl.bufferSubData(gl.ARRAY_BUFFER,0,values);
      },
      draw(firstInstance=0,drawInstances=instanceCount) {
        if(!drawInstances)return;
        if(firstInstance<0||drawInstances<0||firstInstance+drawInstances>instanceCount)throw Error('Invalid native instance draw range');
        gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,instanceBuffer);
        const at=firstInstance*stride;
        for(let col=0;col<4;col++)gl.vertexAttribPointer(8+col,4,gl.FLOAT,false,stride,at+16*col);
        for(const [slot,offset] of [[2,64],[12,68],[13,72],[14,76]])gl.vertexAttribIPointer(slot,1,gl.INT,stride,at+offset);
        gl.vertexAttribPointer(15,1,gl.FLOAT,false,stride,at+80);
        gl.vertexAttribI4i(4,0,0,0,0);
        gl.vertexAttribI4i(5,1,0,0,0);
        gl.vertexAttribI4ui(7,0,0,0,0);
        gl.drawArraysInstanced(gl.TRIANGLES,0,drawCount,drawInstances);
      }};
  }
  function nativePoseRows(count) {
    const max=gl.getParameter(gl.MAX_TEXTURE_SIZE),width=Math.min(256,max-max%4);
    const height=Math.ceil(count*4/width);
    if(!Number.isSafeInteger(count)||count<1||width<4||height>max)
      throw new Error('Native Studio poses exceed the adapter texture capacity');
    const texture=gl.createTexture();
    const bind=()=>{gl.activeTexture(gl.TEXTURE0+11);gl.bindTexture(gl.TEXTURE_2D,texture);};
    bind();
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA32F,width,height);
    return {count,texture,bind,dispose:()=>gl.deleteTexture(texture),write(pose,matrix) {
      if(pose<0||pose>=count||matrix.length!==16)throw new Error('Invalid native pose row');
      const row=pose*4;
      bind();
      gl.texSubImage2D(gl.TEXTURE_2D,0,row%width,Math.floor(row/width),4,1,gl.RGBA,gl.FLOAT,matrix);
    }};
  }
  function dispose(mesh) {
    if (!mesh) return;
    gl.deleteVertexArray(mesh.vao); for (const buffer of mesh.buffers) gl.deleteBuffer(buffer);
  }
  function transparentMesh(faces) {
    const result=mesh(faces),buffer=gl.createBuffer();
    result.buffers.push(buffer);result.indexBuffer=buffer;
    result.centres=triangleCentres(faces);result.sortAxis=null;
    result.depthCategories=transparentDepthCategories(faces);
    result.slabFaces=new Map();
    faces.forEach((face,i)=>{if(face.tabletop)result.slabFaces.set(i,face[4][0]);});
    gl.bindVertexArray(result.vao);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffer);
    gl.bindVertexArray(null);
    return result;
  }
  function drawTransparent(result,modelView,setCategory=null) {
    gl.bindVertexArray(result.vao);
    // Centroid depths depend on view direction. Slab facing also depends on eye position.
    const sortView=result.slabFaces?.size?modelView:[modelView[2],modelView[6],modelView[10]];
    if(!result.sortAxis||sortView.some((v,k)=>v!==result.sortAxis[k])) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,result.indexBuffer);
      const order=transparentTriangleOrder(result.centres,modelView,result.slabFaces,result.depthCategories,TABLE_TOP_Y);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,order,gl.DYNAMIC_DRAW);
      result.sortedCategoryRuns=fieldCategoryRuns(result.categories,order);
      result.sortAxis=Array.from(sortView);
    }
    if(setCategory)for(const run of result.sortedCategoryRuns) {
      setCategory(run.category);gl.drawElements(gl.TRIANGLES,run.count,gl.UNSIGNED_INT,run.first*4);
    } else gl.drawElements(gl.TRIANGLES,result.count,gl.UNSIGNED_INT,0);
  }
  return {program,bindStudioPhongSamplers,floatTexture,flatArray,mesh,packedMesh,nativePackedRange,nativePoseRows,dispose,transparentMesh,drawTransparent};
}

// The little-endian native geometry packet is carried unchanged by the data
// dish. Validate the complete packet before touching any resident resources.
export function applyNativeGeometry(packet,ranges,poseRows) {
  const view=new DataView(packet),size=view.byteLength;
  if(size<48||view.getUint32(0,true)!==0x31444753||view.getUint32(4,true)!==1)
    throw new Error('Invalid data-dish geometry header');
  const flags=view.getUint32(8,true),count=view.getUint32(12,true),sequence=view.getBigUint64(16,true);
  const base=view.getBigUint64(24,true),vertices=view.getBigUint64(32,true);
  const poseCount=view.getUint32(40,true),sliceCount=view.getUint32(44,true);
  if(flags>1||!sequence||count!==poseRows.count||poseCount>count||
     (flags===1&&(base!==0n||poseCount!==count))||
     (flags===0&&sequence!==base+1n)||ranges.some(range=>BigInt(range.first+range.count)>vertices))
    throw new Error('Invalid data-dish geometry contract');
  let at=48;
  const poses=[],slices=[],seen=new Set();
  for(let i=0;i<poseCount;i++) {
    if(at+72>size)throw new Error('Incomplete data-dish pose');
    const pose=view.getUint32(at,true),mode=view.getUint32(at+4,true);
    if(pose>=count||mode!==0||seen.has(pose))throw new Error('Invalid data-dish pose');
    seen.add(pose);
    poses.push([pose,new Float32Array(packet,at+8,16)]);
    at+=72;
  }
  for(let i=0;i<sliceCount;i++) {
    if(at+16>size)throw new Error('Incomplete data-dish slice');
    const first=view.getUint32(at,true),length=view.getUint32(at+4,true),revision=view.getBigUint64(at+8,true);
    at+=16;
    if(BigInt(first)+BigInt(length)>vertices||at+length*24>size)
      throw new Error('Invalid data-dish mesh range');
    slices.push([first,new Float32Array(packet,at,length*6),revision]);
    at+=length*24;
  }
  if(at!==size)throw new Error('Unexpected data-dish bytes');
  for(const [first,values] of slices)for(const range of ranges)if(first===range.first&&range.setDrawCount&&values.length/6>range.count)throw Error("Native mesh draw exceeds its authored range");
  for(const [pose,matrix] of poses)poseRows.write(pose,matrix);
  for(const [first,values,revision] of slices)for(const range of ranges){range.writeSlice(first,values,revision);if(first===range.first&&range.setDrawCount)range.setDrawCount(values.length/6);}
  return sequence;
}

// Parse the raster's authored instance records. Geometry is fetched separately
// by vertex range and the native data dish supplies subsequent pose changes.
export function nativeStudioPlacements(source) {
  const placements=[];
  for(const line of source.split(/\r?\n/)) {
    if(line.startsWith('instance ')) {
      const fields=line.trim().split(/\s+/).slice(1).map(Number);
      if(fields.length<20||fields.length>22||fields.some(value=>!Number.isFinite(value)))
        throw new Error('Invalid authored Studio instance');
      const [first,count,material,pose,opaque]=fields;
      const transform=new Float32Array(16);
      for(let col=0;col<3;col++) transform.set(fields.slice(11+col*3,14+col*3),col*4);
      transform.set(fields.slice(8,11),12);transform[15]=1;
      placements.push({first,count,material,pose,opaque:opaque!==0,transform,center:fields.slice(5,8),
        phongSegment:fields[20]??-1,lightSurface:fields[21]??0,emitterGain:1});
    } else if(line.startsWith('mesh_detail ')&&placements.length) {
      const [first,count]=line.trim().split(/\s+/).slice(1).map(Number);
      const placement=placements[placements.length-1];
      placement.detailFirst=first;placement.detailCount=count;
    }
  }
  return placements;
}

export function packNativeStudioInstances(placements) {
  const stride=84,bytes=new Uint8Array(placements.length*stride),view=new DataView(bytes.buffer);
  placements.forEach((placement,index)=>{
    const at=index*stride;
    for(let col=0;col<16;col++)view.setFloat32(at+4*col,placement.transform[col],true);
    view.setInt32(at+64,placement.material,true);view.setInt32(at+68,placement.pose,true);
    view.setInt32(at+72,placement.phongSegment,true);view.setInt32(at+76,placement.lightSurface,true);
    view.setFloat32(at+80,placement.emitterGain,true);
  });
  return bytes;
}

// The Studio's runtime material rows (fixture, shop, optics emitters and the
// relief rows) take their texstack and Phong terms here, before any frame.
export function initializeStudioPhongRuntimeRows(tables,ids,FIXTURE_MAT_BASE) {
{
      const texStride=tables.texstack.table.floats_per_record;
      const texBase=(slot)=>(FIXTURE_MAT_BASE+slot)*texStride;
      // Fixed, Shop and optics emitter rows; the relief rows between them keep their own init.
      const emitterSlots=[...Array(STUDIO_RELIEF_MATERIAL_BASE).keys(),
        ...Array.from({length:STUDIO_OPTICS_MATERIAL_ROWS},(_,i)=>STUDIO_OPTICS_MATERIAL_BASE+i)];
      for (const slot of emitterSlots) {
        const b=texBase(slot);
        for (let i=0;i<texStride;i++) tables.texstack.data[b+i]=0;
        tables.texstack.data[b+0]=-1; tables.texstack.data[b+1]=-1; tables.texstack.data[b+3]=-1; // emit/color/remit layer: no UV texture
        tables.texstack.data[b+8]=1; // emit_gain
        // The 10 light-role rows (0-9; housing/label stay plain diffuse)
        // use the shader's real emissive-lobe model (profile 1): emission
        // shaped by NdotV^direct_lobe_power, so each fixture actually reads
        // as a real light bulb/panel -- brightest face-on, falling off
        // toward its edges -- instead of a flat, uniformly-lit card.
        if (slot<STUDIO_LIGHTS.length) { tables.texstack.data[b+10]=2.2; tables.texstack.data[b+11]=1; }
      }
      tables.texstack.update();
    }
    const ph=tables.phong,phStride=ph.table.floats_per_record;
    for(let i=0;i<16;i++)ph.data.copyWithin((FIXTURE_MAT_BASE+STUDIO_RELIEF_MATERIAL_BASE+i)*phStride,ids.white_plaster*phStride,(ids.white_plaster+1)*phStride);
    ph.update();
}

// Furniture and subject glass share one world-space triangle sort: the
// subject's transparent faces move into the world by its model matrix.
export function studioSceneGlassFaces({model,subjectFaces,worldFaces,importedFaces}) {
    const transformPoint=(m,[x,y,z])=>[m[0]*x+m[4]*y+m[8]*z+m[12],m[1]*x+m[5]*y+m[9]*z+m[13],m[2]*x+m[6]*y+m[10]*z+m[14]];
  const normal=n=>{
    const p=[model[0]*n[0]+model[4]*n[1]+model[8]*n[2],model[1]*n[0]+model[5]*n[1]+model[9]*n[2],
      model[2]*n[0]+model[6]*n[1]+model[10]*n[2]];
    return p.map(v=>v/Math.hypot(...p));
  };
  const faces=subjectFaces.map(face=>{
    const [a,b,c,id,ns,gid=0]=face;
    return copyResponseIdentity(face,[transformPoint(model,a),transformPoint(model,b),transformPoint(model,c),id,ns.map(normal),gid]);
  });
    return [...worldFaces,...withSceneCategory(importedFaces,'room'),...withSceneCategory(faces,'subject')];
}
