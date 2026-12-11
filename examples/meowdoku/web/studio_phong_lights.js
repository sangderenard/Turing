// Studio Phong light registration, shared by the page's frame and the headless
// Studio host. Moved verbatim from marble_studio.js frame(): each emitter's
// position, area, colour, self-skip group and spot cone, in shader order.
// Spot cone angles come from the authored shape vocabulary shared with the
// ray-traced photo path (ray_order.py's scrim/grid/snoot/bare).
const transformPoint=(m,[x,y,z])=>[m[0]*x+m[4]*y+m[8]*z+m[12],m[1]*x+m[5]*y+m[9]*z+m[13],m[2]*x+m[6]*y+m[10]*z+m[14]];
const coneAngles={bare:null, scrim:[70,40], grid:[45,25], snoot:[18,8]};

export function studioPhongLights({fixtureRoles,roleColor,roleStrength,shopEmitters,opticsEmitters,pbr:{data,stride},emissionProfiles}) {
    // Shop fixtures enter the same registration loop as the original disk/panel
    // fixtures. Their position and area come from the actual emissive mesh;
    // no separate triangle sample lights or invented directional cones.
    // Preserve every laser when the shader's 100-light array cannot hold every
    // forward-face triangle. The single centroid keeps the same total area.
    const useOpticsFaceSamples=fixtureRoles.length+shopEmitters.length+
      opticsEmitters.reduce((n,emitter)=>n+emitter.samples.length,0)<=100;
    // Pluck's shadow array is indexed by light number. Put the two table
    // fixtures first so their depth layers cover the assembled Machine parts.
    const fixtureOrder=[7,8,...fixtureRoles.map((_,i)=>i).filter(i=>i!==7&&i!==8)];
    return [...fixtureOrder.map(i=>({...fixtureRoles[i],color:roleColor[i],strength:roleStrength[i]})),
      ...shopEmitters.map(emitter=>({pos:emitter.position,area:emitter.surfaceAreaStudio,
        mat:emitter.groupId,shape:"bare",strength:1,
        color:Array.from(data.slice(emitter.materialId*stride+8,
          emitter.materialId*stride+11))})),
      ...opticsEmitters.flatMap(emitter=>(useOpticsFaceSamples?emitter.samples:
        [{position:emitter.position,areaStudio:emitter.surfaceAreaStudio}]).map(sample=>{
        const angular=emissionProfiles.records.find(record=>record.key===emitter.profile)?.preview_phong_angular;
        return {pos:sample.position,area:sample.areaStudio,mat:emitter.groupId,
          dir:emitter.direction,coneCos:angular?[angular.cos_inner,angular.cos_outer]:null,
          angularGain:angular?.radiance_gain??1,strength:1,shape:'bare',
          color:Array.from(data.slice(emitter.materialId*stride+8,
            emitter.materialId*stride+11))};
      }))];
}

// An imported mesh's emissive material is a light source in the Phong preview.
// OBJ files supply only triangles and material names here: no OBJ light
// declaration is consumed. Each connected piece of an emissive material
// (triangles that share a vertex) is one light at its emitting area's
// area-weighted centroid. Keep disconnected bulbs and LCDs separate.
export function studioPhongEmissiveMeshLights(faces,pbr){
  const {data,stride}=pbr, emitters=[], firstAtVertex=new Map(), parent=[];
  const root=i=>{while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i];}return i;};
  const unite=(a,b)=>{a=root(a);b=root(b);if(a!==b)parent[b]=a;};
  for(const face of faces){
    const id=face[3],color=Array.from(data.slice(id*stride+8,id*stride+11));
    if(!color.some(v=>v>0))continue;
    const [a,b,c]=face,u=b.map((v,i)=>v-a[i]),v=c.map((q,i)=>q-a[i]);
    const cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const area=Math.hypot(...cross)/2;
    if(!(area>0))continue;
    const index=emitters.length;
    parent.push(index);
    emitters.push({id,color,area,center:a.map((q,i)=>(q+b[i]+c[i])/3)});
    for(const point of [a,b,c]){
      const key=id+':'+point.join(',');
      if(firstAtVertex.has(key))unite(index,firstAtVertex.get(key));
      else firstAtVertex.set(key,index);
    }
  }
  const groups=new Map();
  for(let i=0;i<emitters.length;i++){
    const face=emitters[i],key=root(i);
    const record=groups.get(key)??{area:0,weighted:[0,0,0],color:face.color};
    record.area+=face.area;
    for(let axis=0;axis<3;axis++)record.weighted[axis]+=face.area*face.center[axis];
    groups.set(key,record);
  }
  return [...groups.values()].map(record=>({pos:record.weighted.map(v=>v/record.area),
    area:record.area,mat:-1,shape:'bare',strength:1,color:record.color}));
}

// The light uniforms of one view (camera or cube face): positions and spot
// directions in that view's space.
export function setStudioPhongLights(gl,program,registeredFixtures,lightView) {
    const loc=name=>gl.getUniformLocation(program,name);
    const lightPos=[], lightColor=[], lightIntensity=[], lightGroup=[], lightSpotDir=[], lightSpotCone=[];
    for (const role of registeredFixtures) {
      const area=role.area??(role.round?Math.PI*role.radius*role.radius:4*role.halfW*role.halfH);
      lightPos.push(transformPoint(lightView, role.pos));
      lightColor.push(role.angularGain?role.color.map(channel=>channel*role.angularGain):role.color);
      lightIntensity.push(area*role.strength);
      lightGroup.push(role.mat);
      const cone=role.coneCos??coneAngles[role.shape];
      if (cone) {
        const d=role.dir, viewDir=[lightView[0]*d[0]+lightView[4]*d[1]+lightView[8]*d[2],
          lightView[1]*d[0]+lightView[5]*d[1]+lightView[9]*d[2], lightView[2]*d[0]+lightView[6]*d[1]+lightView[10]*d[2]];
        lightSpotDir.push(viewDir);
        lightSpotCone.push(role.coneCos??[Math.cos(cone[1]*Math.PI/180), Math.cos(cone[0]*Math.PI/180)]);
      } else { lightSpotDir.push([0,0,0]); lightSpotCone.push([0,0]); }
    }
    gl.uniform1i(loc("uNumLights"),lightPos.length);
    for (let i=0;i<lightPos.length;i++) {
      gl.uniform3fv(loc(`uLightPos[${i}]`),lightPos[i]);
      gl.uniform3fv(loc(`uLightColor[${i}]`),lightColor[i]);
      gl.uniform1f(loc(`uLightIntensity[${i}]`),lightIntensity[i]);
      gl.uniform1i(loc(`uLightGroupId[${i}]`),lightGroup[i]);
      gl.uniform3fv(loc(`uLightSpotDir[${i}]`),lightSpotDir[i]);
      gl.uniform2fv(loc(`uLightSpotCone[${i}]`),lightSpotCone[i]);
    }
}
