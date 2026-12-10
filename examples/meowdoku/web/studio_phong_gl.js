// GPU resources of the Studio Phong view, used unchanged by the page
// (marble_studio.js) and by the headless Studio host: material tables as float
// textures, flat sampler arrays, face meshes and depth-sorted glass. Moved
// verbatim from marble_studio.js; the WebGL2 context is the only parameter.
import {STUDIO_RUNTIME_MATERIAL_ROWS} from "./marble_materials.js";
import {fieldCategoryRuns} from "./marble_field_categories.js";
import {copiedResponseSources,bindResponseIdentity} from "./marble_response_lineage.js";
import {triangleCentres,transparentTriangleOrder,transparentDepthCategories} from "./marble_glass_preview.js";
import {TABLE_TOP_Y} from "./marble_studio_table.js";

export function createStudioPhongGl(gl) {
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
    const result={data,table,update:null,original:data.slice(),ensureRows(rows){
      const needed=rows*table.floats_per_record;
      if(needed<=data.length)return;
      const maxHeight=gl.getParameter(gl.MAX_TEXTURE_SIZE);
      if(Math.ceil(needed/width)>maxHeight)throw new Error(`Imported material table exceeds this GPU's ${maxHeight}-row texture capacity`);
      const grown=new Float32Array(needed);grown.set(data);data=grown;result.data=data;
    }};
    const update = () => { const height=Math.max(1,Math.ceil(data.length/width));
      const padded = new Float32Array(width * height); padded.set(data);
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, padded); };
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
  return {floatTexture,flatArray,mesh,dispose,transparentMesh,drawTransparent};
}
