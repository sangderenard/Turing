// The enclosed Machine Sim scene supplies surfaces, colliders and authored part tracks
// to the same Living Map controller that drives Marble Studio's product room.
const propertySchema='machine-sim.studio-property.v1';
const zero=[0,0,0];
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
const plus=(a,b)=>a.map((v,i)=>v+b[i]);
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const ramp=(a,b,t)=>a.map((v,i)=>v+t*(b[i]-v));
const worldUnit=(matrix,p)=>p.map((_,i)=>matrix[i]*p[0]+matrix[4+i]*p[1]+matrix[8+i]*p[2]);
const pointAt=(matrix,p)=>plus(worldUnit(matrix,p),[matrix[12],matrix[13],matrix[14]]);
const clamp=(n,a,b)=>Math.max(a,Math.min(b,n));

function rigid(axis, angle, source, destination=source) {
  const [x,y,z]=axis,c=Math.cos(angle),s=Math.sin(angle),k=1-c;
  const m=new Float32Array([c+x*x*k,y*x*k+z*s,z*x*k-y*s,0,
    x*y*k-z*s,c+y*y*k,z*y*k+x*s,0,x*z*k+y*s,y*z*k-x*s,c+z*z*k,0,0,0,0,1]);
  m.set(sub(destination,worldUnit(m,source)),12);
  return m;
}

function onPolygon(x,z,poly) {
  const a=poly[0],u=sub(poly[1],a),v=sub(poly.at(-1),a),offset=[x-a[0],0,z-a[2]];
  return [u,v].every(axis=>{
    const t=dot(offset,axis)/dot(axis,axis);
    return t>=-1e-6&&t<=1+1e-6;
  });
}

function boxBounds(box,transform) {
  const center=pointAt(transform,box.center_m);
  const radius=[0,1,2].map(i=>box.axes.reduce((sum,axis,j)=>
    sum+Math.abs(worldUnit(transform,axis)[i])*box.half_extent_m[j],0));
  return {minimum:sub(center,radius),maximum:plus(center,radius)};
}

function trackFrame(track, phase, k) {
  const sample=phase*(track.length-1),i=Math.floor(sample),f=sample-i;
  const a=ramp(track[i][k],track[Math.min(i+1,track.length-1)][k],f);
  const b=ramp(track[i][k+1],track[Math.min(i+1,track.length-1)][k+1],f);
  return {center:[(a[0]+b[0])/2,(a[1]+b[1])/2,0],angle:Math.atan2(b[1]-a[1],b[0]-a[0])};
}

export function createPropertyNavigation(walk, garden, services) {
  if(walk?.schema!=='engine-toy.house-walk-v1')throw new Error('Invalid Machine Sim walk map');
  const surfaces=[...Object.values(walk.floor_surfaces).flat(),...structuredClone(walk.terrain_surfaces??[]),
    ...walk.connections.filter(c=>c.kind==='stair').flatMap(c=>c.treads)];
  const surfaceNames=new Set(surfaces.map(s=>s.part));
  for(const flight of walk.connections.filter(c=>c.kind==='stair'))for(const part of flight.risers)
    surfaceNames.add(part);
  const motions=[],owners=new Map();
  const group=(members)=> {
    const state={matrix:identity()};
    for(const name of members)owners.set(name,state);
    return state;
  };
  for(const link of walk.connections){
    const door=link.door;
    if(!door)continue;
    if(door.track){
      const panels=door.panels.map((ids,k)=>({group:group(ids),reference:trackFrame(door.track,door.openness,k)}));
      motions.push({link,value:door.openness,target:door.openness,open:1,closed:0,speed:.52,
        write(phase){panels.forEach(({group,reference},k)=>{
          const moved=trackFrame(door.track,phase,k);
          group.matrix.set(rigid([0,0,1],moved.angle-reference.angle,reference.center,moved.center));
        });}});
    }else{
      const moving=group([door.part,...door.members]);
      const radians=Math.PI/180;
      motions.push({link,value:door.current_deg,target:door.current_deg,open:door.limits_deg[1],closed:0,speed:118,
        write(degrees){moving.matrix.set(rigid(door.axis,(degrees-door.current_deg)*radians,door.hinge_m));}});
    }
  }
  const terrain=new Map();
  for(const surface of surfaces)if(garden?.terrain[surface.part]){
    terrain.set(surface.part,{surface,base:surface.polygon_m[0][1],mover:group([surface.part])});
  }
  if(garden){
    group(garden.shovel.members);
    for(const slot of garden.slots)group([slot.part]).visible=slot.installed;
    if(garden.wheelbarrow)group([garden.wheelbarrow.load]);
  }
  if(services?.generator?.flywheel)group([services.generator.flywheel]);
  const rest=identity();
  const entries=walk.collision_boxes.map(box=>{
    const mover=owners.get(box.part);
    return {box,mover,collider:{identity:box.part,...boxBounds(box,mover?.matrix??rest),
      surface:surfaceNames.has(box.part),role:box.role,walkRadiusScale:box.walk_radius_scale,
      walkSupport:box.walk_support,terrainStep:terrain.has(box.part)}};
  });
  const floorY=Math.min(...surfaces.map(s=>s.polygon_m[0][1]))-.30;
  const ceilingY=Math.max(...entries.map(({collider})=>collider.maximum[1]))+3;
  const lot=walk.site?.lot_m;
  if(!lot?.length)throw new Error('The enclosed property needs lot bounds');
  const bounds={leftX:Math.min(...lot.map(p=>p[0])),rightX:Math.max(...lot.map(p=>p[0])),
    backZ:Math.min(...lot.map(p=>p[1])),frontZ:Math.max(...lot.map(p=>p[1])),floorY,ceilingY};
  const camera=walk.camera.first_person;
  const heading=sub(camera.target_m,camera.eye_m);
  const setback=camera.eye_m.map((value,i)=>i===1?value:value-.34*heading[i]);
  const startSupported=surfaces.some(s=>Math.abs(s.polygon_m[0][1]-(setback[1]-camera.eye_height_m))<.046&&
    onPolygon(setback[0],setback[2],s.polygon_m));
  const terrainEntries=new Map(entries.filter(e=>terrain.has(e.box.part)).map(e=>[e.box.part,e]));
  return {
    bounds,spawn:startSupported?setback:camera.eye_m,heading,owners,rest,terrain,revision:0,
    colliders:entries.map(e=>e.collider),
    setServiceRotation(part,axis,angle,origin){
      const mover=owners.get(part);
      if(mover)mover.matrix.set(rigid(axis,angle,origin));
    },
    setTerrainHeight(part,offset){
      const tile=terrain.get(part), entry=terrainEntries.get(part);
      if(!tile || !Number.isFinite(offset) || Math.abs(offset)>.45)return false;
      for(const point of tile.surface.polygon_m)point[1]=tile.base+offset;
      tile.mover.matrix[13]=offset;
      if(entry)Object.assign(entry.collider,boxBounds(entry.box,tile.mover.matrix));
      this.revision++;
      return true;
    },
    sampleContactSurface(x,z,previousFoot,nextFoot,verticalVelocity){
      if(verticalVelocity>.18)return null;
      let support=null;
      for(const surface of surfaces){
        const polygon=surface.polygon_m,height=polygon[0][1];
        if(height>previousFoot+.202||height<nextFoot-.058||height<=(support?.height??-Infinity)||
           !onPolygon(x,z,polygon))continue;
        support={supported:true,height,gradient:[0,0],normal:[0,1,0],identity:surface.part,runtimePartId:0};
      }
      return support;
    },
    setPose(id,name){
      const motion=motions.find(item=>item.link.id===id);
      if(!motion||!(name==='open'||name==='closed')||motion.link.door.lock?.locked)return false;
      motion.target=motion[name];
      return true;
    },
    use(pose){
      const heading=sub(pose.target,pose.eye);
      const height=pose.body.eyeHeight;
      const targets=motions.map(m=>{
        const aim=plus(m.link.threshold_m,[0,height*.67,0]);
        const toward=sub(aim,pose.eye),along=dot(toward,heading);
        return {m,along,offset:Math.hypot(...sub(toward,heading.map(v=>v*along)))};
      }).filter(t=>t.along>0&&t.along<=2.8&&t.offset<=t.m.link.clear_width_m*.67)
        .sort((a,b)=>a.along-b.along);
      const next=targets[0]?.m;
      return next?this.setPose(next.link.id,next.target===next.open?'closed':'open'):false;
    },
    step(seconds){
      let dirty=false;
      for(const motion of motions){
        if(motion.value===motion.target)continue;
        motion.value+=clamp(motion.target-motion.value,-seconds*motion.speed,seconds*motion.speed);
        motion.write(motion.value);dirty=true;
      }
      if(dirty){
        this.revision++;
        for(const {box,mover,collider} of entries)if(mover)Object.assign(collider,boxBounds(box,mover.matrix));
      }
      return dirty;
    },
  };
}

export async function loadStudioProperty(url) {
  const manifestURL=new URL(url,document.baseURI);
  if(manifestURL.origin!==location.origin)throw new Error('Load a property served by this Studio');
  const answer=await fetch(manifestURL);
  if(!answer.ok)throw new Error('Property manifest '+answer.status);
  const data=await answer.json();
  if(data.schema!==propertySchema||!Array.isArray(data.placements)||
     !Number.isSafeInteger(data.float_count)||data.float_count<1)throw new Error('Invalid Studio property');
  const source=await fetch(new URL('studio-property.f32',manifestURL));
  if(!source.ok)throw new Error('Property geometry '+source.status);
  const bytes=await source.arrayBuffer();
  if(bytes.byteLength!==data.float_count*4)throw new Error('Incomplete property geometry');
  return {data,coordinates:new Float32Array(bytes),
    navigation:createPropertyNavigation(data.walk,data.garden_play,data.property_services)};
}

export function buildPropertyMeshes(property,G,ids,pbr,isOpaque) {
  const {data,coordinates,navigation}=property;
  const groups=new Map(),excluded=new Set(data.geometry_excluded_labels??[]);
  for(const row of [...data.placements,...(data.garden_play?.unseated_meshes??[])]){
    const [offset,count,name,part,axes,translation]=row,material=ids[name];
    if(part===data.resident?.placement||row[12]?.some(label=>excluded.has(label)))continue;
    if(!Number.isInteger(material)||count%9||offset<0||offset+2*count>coordinates.length)
      throw new Error('Invalid geometry or unregistered Studio material '+name);
    const moving=navigation.owners.get(part)??null;
    const key=moving??(row[9]?.split('/')[0]??'');
    if(!groups.has(key))groups.set(key,{moving,solid:[],glass:[],count:0});
    const group=groups.get(key);
    const base=material*pbr.stride;
    const item={offset,count,material,axes,translation};
    if(isOpaque(pbr.data[base+5],pbr.data[base+7])){group.solid.push(item);group.count+=count;}
    else group.glass.push(item);
  }
  function write(buff,index,at,axes){
    const x=coordinates[at],y=coordinates[at+1],z=coordinates[at+2];
    for(let i=0;i<3;i++)buff[index+i]=x*axes[0][i]+y*axes[1][i]+z*axes[2][i];
  }
  function append(target,item,cursor,pos,norm){
    const {count,offset,translation,axes,material}=item;
    for(let j=0;j<count;j+=3){
      const at=cursor+j;write(pos,at,offset+j,axes);write(norm,at,offset+count+j,axes);
      for(let k=0;k<3;k++)pos[at+k]+=translation[k];
      if(target)target[at/3]=material;
    }
  }
  return [...groups.values()].map(group=>{
    const {moving}=group;
    const positions=new Float32Array(group.count),normals=new Float32Array(group.count);
    const materials=new Int32Array(group.count/3);
    const minimum=[Infinity,Infinity,Infinity],maximum=[-Infinity,-Infinity,-Infinity];
    function extend(points){
      for(let i=0;i<points.length;i+=3)for(let axis=0;axis<3;axis++){
        const value=points[i+axis];
        minimum[axis]=Math.min(minimum[axis],value);
        maximum[axis]=Math.max(maximum[axis],value);
      }
    }
    let cursor=0;
    for(const row of group.solid){append(materials,row,cursor,positions,normals);cursor+=row.count;}
    if(!moving)extend(positions);
    const glass=[];
    for(const row of group.glass){
      const p=new Float32Array(row.count),n=new Float32Array(row.count);
      append(null,row,0,p,n);
      if(!moving)extend(p);
      for(let i=0;i<p.length;i+=9){
        const vectors=values=>[0,3,6].map(j=>Array.from(values.subarray(i+j,i+j+3)));
        glass.push([...vectors(p),row.material,vectors(n)]);
      }
    }
    return {matrix:moving?.matrix??navigation.rest,get visible(){return moving?.visible!==false;},
      bounds:moving?null:{minimum,maximum},
      solid:positions.length?G.packedMesh(positions,normals,materials):null,glass:glass.length?G.transparentMesh(glass):null};
  });
}

export function visiblePropertyMeshes(meshes,clip){
  const planes=[];
  for(let axis=0;axis<3;axis++)for(const sign of [-1,1])
    planes.push([0,4,8,12].map(offset=>clip[offset+3]+sign*clip[offset+axis]));
  return meshes.filter(({bounds})=>!bounds||planes.every(plane=>{
    const p=[0,1,2].map(i=>plane[i]>=0?bounds.maximum[i]:bounds.minimum[i]);
    return dot(p,plane)+plane[3]>=0;
  }));
}
