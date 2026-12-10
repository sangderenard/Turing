// The optics station: engine_toy's light-table machines, placed in the Studio.
// assets.lightTableParts is engine_toy/studio_parts.py's export of
// light_table_parts.LIGHT_TABLE_PARTS (schema below): each part's own
// engine_mesh triangles in metres (Y up, optical axis +Z, origin on the face
// it stands on), the Studio material the machine bridge declares for each
// body, its ports, and its declarations (emitter, optic, apertures, context
// spheres, screen). This module sizes, shapes and names nothing: it places
// parts on the bench, on the product-stage table, or on another part's mount
// port, and reads their declarations back out for Phong and the ray photo.
import {shopLightBoxFaces} from './marble_shop_lights.js';
import {writeStudioFixtureRows} from './marble_studio_scene.js';
import {TABLE_TOP_Y} from './marble_studio_table.js';
import {snapToGrid,gridPitchUnits} from './marble_table_setup_view.js';

export const OPTICS_PARTS_SCHEMA='engine_toy.light-table-studio-parts.v1';
// One emitter row per placed part (marble_materials.js STUDIO_OPTICS_MATERIAL_ROWS).
export const MAX_OPTICS_PARTS=32;
export const OPTICS_SUPPORTS=Object.freeze(['bench','table','part']);
// Ports a part may stand on: the posts' and stands' fixture mount, the block's deck.
export const OPTICS_MOUNT_ROLES=Object.freeze(['fixture-mount','deck','payload-seat']);
const ID=/^[a-z0-9-]{1,40}$/;
const finite=v=>typeof v==='number'&&Number.isFinite(v);
const clone=v=>JSON.parse(JSON.stringify(v));
// Saved optical models arrive newest first with their save time; show it so the newest fit is plain.
const savedAt=model=>finite(model.saved_at)?`${new Date(model.saved_at*1000).toISOString().slice(0,16).replace('T',' ')} UTC · `:'';
const sourceRuns=record=>Array.isArray(record?.source_runs)?record.source_runs:[];
const scanCount=record=>Array.isArray(record?.source_runs)?` · ${record.source_runs.length} scan(s)`:'';

export function defaultPoseMixer(){return {enabled:false,gimbal:null,post:null,
  knobs:{'gimbal-yaw':.5,'gimbal-pitch':.5,'post-height':.5}};}
export function defaultOpticsStation(){return {version:1,bench:false,parts:[],poseMixer:defaultPoseMixer()};}
export function freshOpticsStation(){return {version:1,bench:false,poseMixer:{...defaultPoseMixer(),gimbal:'subject-gimbal',post:'subject-post'},parts:[
  {id:'subject-post',part:'post-mount',enabled:true,support:'table',mount:null,x:0,z:0,yaw:0,level:1},
  {id:'subject-gimbal',part:'gimbal-mount',enabled:true,support:'part',mount:'subject-post',x:0,z:0,yaw:0,level:1},
]};}

/** The authored subject rides the Machine's named payload seat when present. */
export function opticsSubjectSeat(value,catalogue,placement){
  const mount=validateOpticsStation(value).parts.find(p=>p.id==='subject-gimbal'&&p.enabled&&p.part==='gimbal-mount');
  if(!mount||!placement.table.enabled)return null;
  const placed=opticsPlacements(value,catalogue,placement).find(p=>p.part.id===mount.id);
  const seat=placed?.entry.ports.find(p=>p.port_role==='payload-seat');
  if(!seat)throw Error('The subject gimbal has no payload seat in the Machine catalogue');
  const frame=bodyFrame(placed,seat.part);
  const degrees=[mount.objectYaw??0,mount.objectPitch??0,mount.objectRoll??0];
  const local=[yawMatrix(degrees[0]),axisRotation([1,0,0],degrees[1]),axisRotation([0,0,1],degrees[2])]
    .reduce((a,b)=>a.map(row=>[0,1,2].map(column=>row.reduce((sum,value,k)=>sum+value*b[k][column],0))));
  const rotation=frame.rotation.map(row=>[0,1,2].map(column=>row.reduce((sum,value,k)=>sum+value*local[k][column],0)));
  return {center:opticsWorldPoint(placed,seat.position,seat.part),radiusM:seat.radius_m,
    direction:opticsWorldDirection(placed,seat.direction,seat.part),rotation,
    gimbalPose:{...placed.gimbalPose,heldObjectOffsetDegrees:degrees}};
}

/** A scan poses the declared Machine joints without changing the authored station. */
export function opticsGimbalScanPose(value,jointYaw,jointPitch){
  const state=validateOpticsStation(value);
  if(![jointYaw,jointPitch].every(angle=>finite(angle)&&angle>=-180&&angle<=180))
    throw Error('Gimbal scan angles must be finite degrees from -180 to 180');
  const index=state.parts.findIndex(part=>part.id==='subject-gimbal'&&part.part==='gimbal-mount'&&part.enabled);
  if(index<0)throw Error('Seat the object in its enabled Machine gimbal before scanning');
  const parts=state.parts.map(part=>({...part}));
  parts[index]={...parts[index],jointYaw,jointPitch};
  return {...state,parts};
}

/** Structure only; catalogue membership is checked where the catalogue is. */
export function validateOpticsStation(value){
  if(value===undefined)return defaultOpticsStation();
  if(!value||value.version!==1||typeof value.bench!=='boolean'||!Array.isArray(value.parts)||value.parts.length>MAX_OPTICS_PARTS)
    throw Error(`The optics station holds a bench switch and at most ${MAX_OPTICS_PARTS} parts`);
  const seen=new Set();
  const parts=value.parts.map(p=>{
    if(!p||typeof p.id!=='string'||!ID.test(p.id)||seen.has(p.id))throw Error('Optics parts need unique IDs (a-z, 0-9, -)');
    seen.add(p.id);
    if(typeof p.part!=='string'||!p.part||p.part.length>120)throw Error(`${p.id}: no catalogue part`);
    if(typeof p.enabled!=='boolean'||!OPTICS_SUPPORTS.includes(p.support))throw Error(`${p.id}: invalid visibility or support`);
    if(p.support==='part'?typeof p.mount!=='string'||!ID.test(p.mount):p.mount!==null)
      throw Error(`${p.id}: a part on a mount names that part; on the bench or table it names none`);
    for(const [key,low,high] of [['x',-64,64],['z',-64,64],['yaw',-180,180],['level',0,400]])
      if(!finite(p[key])||p[key]<low||p[key]>high)throw Error(`${p.id}: ${key} must be between ${low} and ${high}`);
    for(const [key,low,high] of [['jointYaw',-180,180],['jointPitch',-180,180],['jointHeightM',-.5,.5],['objectYaw',-180,180],['objectPitch',-180,180],['objectRoll',-180,180]])
      if(p[key]!==undefined&&(!finite(p[key])||p[key]<low||p[key]>high))
        throw Error(`${p.id}: ${key} must be between ${low} and ${high}`);
    if(p.screwDepthsM!==undefined&&(!Array.isArray(p.screwDepthsM)||p.screwDepthsM.length!==4||
       p.screwDepthsM.some(depth=>!finite(depth)||depth<0||depth>.5)))
      throw Error(`${p.id}: the four Machine set-screw depths must be finite and nonnegative`);
    if(p.support==='bench'&&(Math.abs(p.x)>.85||Math.abs(p.z)>.43))
      throw Error(`${p.id}: off the bench top (X -0.85 to 0.85, Z -0.43 to 0.43)`);
    if(p.support==='part'&&(p.x!==0||p.z!==0))throw Error(`${p.id}: a part on a mount stands on its port; X and Z are zero`);
    const potFor=p.part==='convenience-pot'?(p.potFor??null):null;
    if(potFor!==null&&(typeof potFor!=='string'||!ID.test(potFor)))
      throw Error(`${p.id}: remote pot needs a laser part ID`);
    return {id:p.id,part:p.part,enabled:p.enabled,support:p.support,mount:p.mount,x:p.x,z:p.z,yaw:p.yaw,level:p.level,
      ...Object.fromEntries(['jointYaw','jointPitch','jointHeightM','screwDepthsM','objectYaw','objectPitch','objectRoll'].filter(key=>p[key]!==undefined).map(key=>[key,p[key]])),
      ...(p.part==='convenience-pot'?{potFor}:{})};
  });
  const byId=new Map(parts.map(p=>[p.id,p]));
  const mixer=value.poseMixer??defaultPoseMixer();
  if(!mixer||typeof mixer.enabled!=='boolean'||
      !Object.keys(mixer.knobs??{}).every(key=>['gimbal-yaw','gimbal-pitch','post-height'].includes(key))||
      ['gimbal-yaw','gimbal-pitch','post-height'].some(key=>!finite(mixer.knobs?.[key])||mixer.knobs[key]<0||mixer.knobs[key]>1))
    throw Error('Pose mixer needs three knob fractions from zero to one');
  for(const [kind,id] of [['gimbal',mixer.gimbal],['post',mixer.post]]){
    if(id!==null&&(typeof id!=='string'||!ID.test(id)||!byId.has(id)||
        (kind==='gimbal'?byId.get(id).part!=='gimbal-mount':!byId.get(id).part.startsWith('post-mount'))))
      throw Error(`Pose mixer ${kind} needs a placed Machine ${kind}`);
  }
  for(const p of parts){
    const chain=new Set([p.id]);let q=p;
    while(q.support==='part'){
      q=byId.get(q.mount);
      if(!q)throw Error(`${p.id}: its mount is not in the station`);
      if(chain.has(q.id))throw Error(`${p.id}: mounts form a loop`);
      chain.add(q.id);
    }
  }
  const connected=new Set();
  for(const p of parts.filter(part=>part.part==='convenience-pot'&&part.potFor!==null)){
    const laser=byId.get(p.potFor);
    if(!laser||!(laser.part==='laser-module'||laser.part.startsWith('laser-module/')))
      throw Error(`${p.id}: remote pot must name a placed laser`);
    if(connected.has(p.potFor))throw Error(`${p.potFor}: only one remote pot can control a laser`);
    connected.add(p.potFor);
  }
  return {version:1,bench:value.bench,parts,poseMixer:{enabled:mixer.enabled,
    gimbal:mixer.gimbal,post:mixer.post,knobs:{...mixer.knobs}}};
}

/** The exported catalogue, checked once: keyed parts with flat typed triangles. */
export function opticsCatalogue(value){
  if(!value||value.schema!==OPTICS_PARTS_SCHEMA||value.unit!=='m'||!Array.isArray(value.parts))
    throw Error('Light-table parts are missing from the Studio assets; re-export them from engine_toy (web_export.py).');
  const parts=new Map();
  for(const p of value.parts){
    const t=p?.triangles,n=t?.body?.length;
    if(typeof p?.key!=='string'||parts.has(p.key)||!Array.isArray(p.bodies)||!Array.isArray(p.ports)||
       !Array.isArray(t?.vertices_m)||t.vertices_m.length!==9*n||t.normals?.length!==9*n||
       !t.body.every(i=>Number.isInteger(i)&&i>=0&&i<p.bodies.length))
      throw Error('Light-table part catalogue entry is malformed');
    parts.set(p.key,{...p,vertices:Float64Array.from(t.vertices_m),normals:Float64Array.from(t.normals),body:Int32Array.from(t.body),
      emitterBody:p.bodies.findIndex(b=>b.emitter)});
  }
  return parts;
}

// The bench is the stage programmer desk's twin across the room (front-left),
// the same desk build in Studio units, where the parts wait off the stage.
export function opticsBenchLayout(bounds,table){
  const x=Math.max(bounds.leftX+1.05,Math.min(-3,table.enabled?-(table.width/2+1.05):-3));
  const z=Math.min(bounds.frontZ-.72,Math.max(2.8,table.enabled?table.length/2+1.05:2.8));
  return {x,z,top:bounds.floorY+.88,halfX:.85,halfZ:.43};
}
export function opticsBenchFaces(bounds,table,ids,onPart){
  const {x,z,top}=opticsBenchLayout(bounds,table),faces=[],frame=ids.metal_steel,deck=ids.black_felt;
  if(![frame,deck].every(id=>Number.isSafeInteger(id)&&id>=0))throw Error('The optics bench needs metal_steel and black_felt in the catalogue');
  const add=(id,low,high,material)=>{const part=shopLightBoxFaces(low,high,material,material,0);
    faces.push(...part);onPart?.({id,bodyId:'optics-bench',construction:'cuboid',closed:true,convex:true,faces:part});};
  add('desktop',[x-.85,top-.09,z-.43],[x+.85,top-.01,z+.43],frame);
  add('felt',[x-.84,top-.01,z-.42],[x+.84,top,z+.42],deck);
  for(const dx of [-.72,.72])for(const dz of [-.31,.31])
    add(`leg-${dx}-${dz}`,[x+dx-.055,bounds.floorY,z+dz-.055],[x+dx+.055,top-.09,z+dz+.055],frame);
  return faces;
}

const yawMatrix=deg=>{const a=deg*Math.PI/180,c=Math.cos(a),s=Math.sin(a);return [[c,0,s],[0,1,0],[-s,0,c]];};
const apply=(r,v)=>r.map(row=>row[0]*v[0]+row[1]*v[1]+row[2]*v[2]);
const add3=(a,b)=>a.map((v,i)=>v+b[i]);
const sub3=(a,b)=>a.map((v,i)=>v-b[i]);
const unit3=v=>{const n=Math.hypot(...v);if(!(n>0))throw Error('Machine joint has no axis');return v.map(x=>x/n);};
const axisRotation=(axis,degrees)=>{
  const [x,y,z]=unit3(axis),a=degrees*Math.PI/180,c=Math.cos(a),s=Math.sin(a),v=1-c;
  return [[c+x*x*v,x*y*v-z*s,x*z*v+y*s],
    [y*x*v+z*s,c+y*y*v,y*z*v-x*s],
    [z*x*v-y*s,z*y*v+x*s,c+z*z*v]];
};
const pivotPoint=(point,pivot,rotation)=>add3(pivot,apply(rotation,sub3(point,pivot)));

// MachineSim's graph declares the moving bodies, axes and travel. The Studio
// applies that graph pose to its exported triangles, ports and optical records.
function machineMotion(entry,part){
  const nodes=entry.graph?.nodes??[],groups=new Map(nodes.map(node=>[node.identity,node.motion_group??'frame']));
  const axis=role=>{
    const ports=nodes.flatMap(node=>node.ports??[]).filter(port=>port.port_role===role);
    if(!ports.length)return null;
    const direction=unit3(ports[0].joint_axis??[]);
    if(ports.some(port=>port.joint_axis?.some((v,i)=>Math.abs(v-direction[i])>1e-7)))
      throw Error(`${entry.label}: ${role} axes disagree`);
    return {pivot:ports[0].position.map((_,i)=>ports.reduce((sum,port)=>sum+port.position[i],0)/ports.length),
      direction,ports};
  };
  const yaw=axis('yaw-axis'),pitch=axis('pitch-axis'),height=axis('height-axis');
  if((part.jointYaw??0)!==0&&!yaw||(part.jointPitch??0)!==0&&!pitch||
     (part.jointHeightM??0)!==0&&!height)
    throw Error(`${part.id}: its Machine graph does not declare that joint`);
  // Travel belongs to the height axis: no axis, no slide control (the Post
  // slide input is gated on motion.travel). An axis without valid travel is a
  // catalogue error, not a user error.
  const travel=height?nodes.find(node=>node.motion_group==='height')?.travel_m:null;
  if(height&&(!Array.isArray(travel)||travel.length!==2||!travel.every(Number.isFinite)||travel[0]>travel[1]))
    throw Error(`${entry.label}: declares a height axis without slider travel`);
  if(height&&((part.jointHeightM??0)<travel[0]-1e-9||(part.jointHeightM??0)>travel[1]+1e-9))
    throw Error(`${part.id}: post height is outside the Machine slider travel`);
  const screws=(part.screwDepthsM??[0,0,0,0]).map((depth,index)=>{
    const group=`screw-${index}`,body=nodes.find(node=>node.motion_group===group);
    if(!body){if(depth)throw Error(`${part.id}: its Machine graph has no ${group}`);return null;}
    const joint=axis(`set-screw-${index}-axis`),limit=body.travel_m;
    if(!joint||!Array.isArray(limit)||limit.length!==2||depth<limit[0]-1e-9||depth>limit[1]+1e-9)
      throw Error(`${part.id}: ${group} depth is outside the Machine slider travel`);
    return {depth,direction:joint.direction,travel:limit};
  });
  return {groups,yaw:yaw&&{...yaw,rotation:axisRotation(yaw.direction,part.jointYaw??0)},
    pitch:pitch&&{...pitch,rotation:axisRotation(pitch.direction,part.jointPitch??0)},
    height:part.jointHeightM??0,travel,screws};
}
function localPoint(placed,p,body){
  const motion=placed.motion;if(!motion)return p;
  const group=motion.groups.get(body)??'frame';
  let point=p;
  if(group==='height')point=add3(point,[0,motion.height,0]);
  const screw=/^screw-([0-3])$/.exec(group);
  if(screw){const joint=motion.screws[Number(screw[1])];
    point=add3(point,joint.direction.map(v=>v*joint.depth));}
  if((group==='pitch'||screw)&&motion.pitch)point=pivotPoint(point,motion.pitch.pivot,motion.pitch.rotation);
  if((group==='pitch'||group==='yaw'||screw)&&motion.yaw)point=pivotPoint(point,motion.yaw.pivot,motion.yaw.rotation);
  return point;
}
function localDirection(placed,v,body){
  const motion=placed.motion;if(!motion)return v;
  const group=motion.groups.get(body)??'frame';
  let direction=v;
  const screw=/^screw-[0-3]$/.test(group);
  if((group==='pitch'||screw)&&motion.pitch)direction=apply(motion.pitch.rotation,direction);
  if((group==='pitch'||group==='yaw'||screw)&&motion.yaw)direction=apply(motion.yaw.rotation,direction);
  return direction;
}

/** Each enabled part's placement: origin in Studio units, rotation (part frame
 * to world), and the catalogue entry. A part on a mount lands its ground
 * anchor on the mount's single fixture-mount or deck port. */
export function opticsPlacements(value,catalogue,{bounds,table,unitM}){
  const state=validateOpticsStation(value);
  if(!finite(unitM)||unitM<=0)throw RangeError('Optics placement needs the Studio metre conversion');
  const byId=new Map(state.parts.map(p=>[p.id,p])),out=new Map();
  const place=p=>{
    if(out.has(p.id))return out.get(p.id);
    const entry=catalogue.get(p.part);
    if(!entry)throw Error(`${p.id}: ${p.part} is not in the light-table catalogue`);
    let rotation=yawMatrix(p.yaw);const motion=machineMotion(entry,p);let origin;
    if(p.support==='table'){
      if(!table.enabled)throw Error(`${p.id}: the product table is off`);
      origin=[p.x,TABLE_TOP_Y,p.z];
    }else if(p.support==='bench'){
      if(!state.bench)throw Error(`${p.id}: waits on the bench, which is off`);
      const b=opticsBenchLayout(bounds,table);
      if(Math.abs(p.x)>b.halfX||Math.abs(p.z)>b.halfZ)throw Error(`${p.id}: off the bench top`);
      origin=[b.x+p.x,b.top,b.z+p.z];
    }else{
      const support=place(byId.get(p.mount));
      const ports=support.entry.ports.filter(q=>OPTICS_MOUNT_ROLES.includes(q.port_role));
      if(ports.length!==1)throw Error(`${p.id}: ${support.entry.label} has ${ports.length} mount ports`);
      origin=opticsWorldPoint(support,ports[0].position,ports[0].part);
      const holderFrame=bodyFrame(support,ports[0].part).rotation;
      rotation=holderFrame.map(row=>[0,1,2].map(column=>
        row.reduce((sum,value,k)=>sum+value*rotation[k][column],0)));
    }
    const placed={part:p,entry,origin,rotation,motion,unitM};
    if(entry.key==='gimbal-mount')placed.gimbalPose=opticsGimbalPose(placed);
    out.set(p.id,placed);return placed;
  };
  for(const p of state.parts)place(p);
  return state.parts.filter(p=>p.enabled&&(p.support!=='part'||chainEnabled(p,byId))).map(p=>out.get(p.id));
}
function chainEnabled(p,byId){let q=p;while(q.support==='part'){q=byId.get(q.mount);if(!q.enabled)return false;}return true;}

export function opticsEmitterAllocations(value,firstRow){
  if(!Number.isSafeInteger(firstRow)||firstRow<0)throw Error('Optics emitters need a valid first shared material row');
  return validateOpticsStation(value).parts.map((p,i)=>({partId:p.id,materialId:firstRow+i,groupId:firstRow+i}));
}

export function opticsFootprintRadius(entry){
  let radius=0;const vertices=entry.vertices;
  for(let i=0;i<vertices.length;i+=3)radius=Math.max(radius,Math.hypot(vertices[i],vertices[i+2]));
  for(const body of entry.bodies)for(const point of body.optic?.vertices_m??[])radius=Math.max(radius,Math.hypot(point[0],point[2]));
  return radius;
}

/** Snap a Machine's declared mesh footprint to the Plan grid. Center mode
 * aligns its origin; edge mode aligns the nearest actual rotated mesh edge. */
export function snapOpticsFootprint(x,z,entry,yaw,{table,unitMm,pitchMm,mode='center'}){
  if(!entry?.vertices?.length||!Number.isFinite(yaw)||!['center','edge'].includes(mode))
    throw Error('Machine grid placement needs a mesh, yaw and snap mode');
  const unitM=unitMm/1000,a=yaw*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
  const low=[Infinity,Infinity],high=[-Infinity,-Infinity];
  for(let i=0;i<entry.vertices.length;i+=3){
    const px=entry.vertices[i]/unitM,pz=entry.vertices[i+2]/unitM;
    const v=[c*px+s*pz,-s*px+c*pz];
    for(let axis=0;axis<2;axis++){low[axis]=Math.min(low[axis],v[axis]);high[axis]=Math.max(high[axis],v[axis]);}
  }
  const extents=[table.width/2,table.length/2];
  if(low.some((v,i)=>high[i]-v>2*extents[i]))throw Error('Machine footprint exceeds the table');
  const pitch=gridPitchUnits(unitMm,pitchMm);
  const axis=(raw,i)=>{
    const min=-extents[i]-low[i],max=extents[i]-high[i];
    if(mode==='center'){
      const first=Math.ceil((min-1e-9)/pitch),last=Math.floor((max+1e-9)/pitch);
      if(first>last)throw Error('No grid centre admits the Machine footprint');
      return Math.min(last,Math.max(first,Math.round(raw/pitch)))*pitch;
    }
    const candidates=[];
    for(const edge of [low[i],high[i]]){
      const base=Math.round((raw+edge)/pitch);
      for(const line of [base-1,base,base+1]){
        const position=line*pitch-edge;
        if(position>=min-1e-9&&position<=max+1e-9)candidates.push(position);
      }
    }
    if(!candidates.length)throw Error('No grid line admits the Machine footprint');
    return candidates.reduce((best,value)=>Math.abs(value-raw)<Math.abs(best-raw)?value:best);
  };
  if(mode==='center'){
    const [sx,sz]=snapToGrid(x,z,{table,unitMm,pitchMm});
    return [axis(sx,0),axis(sz,1)];
  }
  return [axis(x,0),axis(z,1)];
}

/** The part standing on the product table under a table-plane point (Studio
 * units), for arranging in the table setup view: the point lies within the
 * part's own footprint radius (its mesh, or its optic, about its origin). */
export function opticsTablePartAt(value,catalogue,[x,z],unitM){
  let best=null;
  for(const p of validateOpticsStation(value).parts){
    if(!p.enabled||p.support!=='table')continue;
    const entry=catalogue.get(p.part);if(!entry)continue;
    const r=opticsFootprintRadius(entry);
    const d=Math.hypot(x-p.x,z-p.z);
    if(d<=r/unitM&&(!best||d<best.d))best={id:p.id,d};
  }
  return best?.id??null;
}

/** The world point (Studio units) of a part-frame point in metres. */
export function opticsWorldPoint(placed,p,body=null){
  return add3(placed.origin,apply(placed.rotation,localPoint(placed,p,body).map(v=>v/placed.unitM)));
}
export function opticsWorldDirection(placed,direction,body=null){
  return apply(placed.rotation,localDirection(placed,direction,body));
}
/** Current and resting world poses, with all dimensions read from the Machine graph. */
export function opticsGimbalPose(placed){
  if(placed.entry.key!=='gimbal-mount')throw Error('A gimbal pose needs the Machine gimbal');
  const nodes=placed.entry.graph.nodes;
  const ring=nodes.find(node=>node.identity==='light_table.gimbal.ring');
  const seat=ring?.ports.find(port=>port.port_role==='payload-seat');
  if(!ring||!seat)throw Error('The Machine gimbal has no declared ring seat');
  const setScrews=Array.from({length:4},(_,index)=>{
    const screw=nodes.find(node=>node.motion_group===`screw-${index}`);
    const port=screw?.ports.find(p=>p.port_role===`set-screw-${index}-axis`);
    const motion=placed.motion.screws[index];
    if(!screw||!port||!motion)throw Error(`The Machine gimbal lacks set screw ${index+1}`);
    const axisStudio=opticsWorldDirection(placed,port.joint_axis,screw.identity);
    const centerStudio=opticsWorldPoint(placed,screw.reference_position,screw.identity);
    const restCenterStudio=centerStudio.map((v,i)=>v-axisStudio[i]*motion.depth/placed.unitM);
    const tip=center=>center.map((v,i)=>v+axisStudio[i]*screw.drum_length_m/(2*placed.unitM));
    return {identity:screw.identity,axisStudio,centerStudio,restCenterStudio,
      tipStudio:tip(centerStudio),restTipStudio:tip(restCenterStudio),
      lengthM:screw.drum_length_m,radiusM:screw.drum_radius_m,
      depthM:motion.depth,travelM:[...motion.travel]};
  });
  return {mountId:placed.part.support==='part'?placed.part.mount:null,
    baseStudio:[...placed.origin],
    seatCenterStudio:opticsWorldPoint(placed,seat.position,seat.part),
    seatAxisStudio:opticsWorldDirection(placed,seat.direction,seat.part),
    seatRadiusM:seat.radius_m,ringOuterRadiusM:ring.outer_radius_m,ringThicknessM:ring.thickness_m,
    yawDegrees:placed.part.jointYaw??0,pitchDegrees:placed.part.jointPitch??0,
    yawPivotStudio:placed.motion.yaw&&opticsWorldPoint(placed,placed.motion.yaw.pivot),
    pitchPivotStudio:placed.motion.pitch&&opticsWorldPoint(placed,placed.motion.pitch.pivot,ring.identity),
    setScrews};
}
function bodyFrame(placed,body){
  const origin=opticsWorldPoint(placed,[0,0,0],body);
  const columns=[[1,0,0],[0,1,0],[0,0,1]].map(axis=>opticsWorldDirection(placed,axis,body));
  return {origin,rotation:[0,1,2].map(row=>columns.map(column=>column[row]))};
}

export function opticsPlacementBounds(placed){
  const vertices=placed.entry.vertices,low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
  for(let i=0;i<vertices.length;i+=3){
    const body=placed.entry.bodies?.[placed.entry.body?.[Math.floor(i/9)]]?.identity;
    const point=opticsWorldPoint(placed,[vertices[i],vertices[i+1],vertices[i+2]],body);
    for(let axis=0;axis<3;axis++){low[axis]=Math.min(low[axis],point[axis]);high[axis]=Math.max(high[axis],point[axis]);}
  }
  return low.every(Number.isFinite)?{low,high}:{low:[...placed.origin],high:[...placed.origin]};
}
export function opticsPlacementCenter(placed){
  const {low,high}=opticsPlacementBounds(placed);
  return low.map((value,i)=>(value+high[i])/2);
}

export function opticsPlacementRadius(placed,center=opticsPlacementCenter(placed)){
  const vertices=placed.entry.vertices;
  let radius=0;
  for(let i=0;i<vertices.length;i+=3){
    const body=placed.entry.bodies?.[placed.entry.body?.[Math.floor(i/9)]]?.identity;
    const point=opticsWorldPoint(placed,[vertices[i],vertices[i+1],vertices[i+2]],body);
    radius=Math.max(radius,Math.hypot(...point.map((value,axis)=>value-center[axis])));
  }
  return radius;
}

// A prism has exactly two triangular end planes and three rectangular side
// planes. These Phong faces come from the same declared vertices and height as
// native T2, and never enter the ray fixture's triangle transport.
function planarPrismPreviewFaces(placed,optic,material){
  const base=optic.vertices_m,height=optic.height_m,side=optic.side_m;
  if(!Array.isArray(base)||base.length!==3||!base.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)&&Math.abs(p[1])<1e-9)||
      !(Number.isFinite(height)&&height>0&&Number.isFinite(side)&&side>0))
    throw Error('The declared prism needs three ground vertices and a positive height');
  for(let i=0;i<3;i++)if(Math.abs(Math.hypot(base[i][0]-base[(i+1)%3][0],base[i][2]-base[(i+1)%3][2])-side)>1e-8)
    throw Error('The declared prism vertices do not match its side');
  const bottom=base.map(p=>opticsWorldPoint(placed,p));
  const top=base.map(p=>opticsWorldPoint(placed,[p[0],p[1]+height,p[2]]));
  const faces=[];
  const triangle=(a,b,c)=>{
    const u=b.map((v,i)=>v-a[i]),v=c.map((x,i)=>x-a[i]);
    const n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const length=Math.hypot(...n);if(!(length>0))throw Error('The declared prism has a flat face');
    const normal=n.map(x=>x/length);faces.push([a,b,c,material,[normal,normal,normal],0]);
  };
  triangle(bottom[0],bottom[2],bottom[1]);
  triangle(top[0],top[1],top[2]);
  for(let i=0;i<3;i++){const j=(i+1)%3;
    triangle(bottom[i],bottom[j],top[j]);triangle(bottom[i],top[j],top[i]);}
  return faces;
}

/** Faces, draw parts, emitters and the placed declarations. */
export function opticsStationGeometry(value,catalogue,ids,firstRow,{bounds,table,unitM}){
  const placements=opticsPlacements(value,catalogue,{bounds,table,unitM});
  const rows=new Map(opticsEmitterAllocations(value,firstRow).map(r=>[r.partId,r]));
  const faces=[],presentationFaces=[],parts=[],emitters=[],elements=[];
  for(const placed of placements){
    const {part:p,entry}=placed,row=rows.get(p.id);
    const materials=entry.bodies.map(b=>{
      if(b.studio_material===null)return null;
      const id=ids[b.studio_material];
      if(!Number.isSafeInteger(id)||id<0)throw Error(`${entry.label}: Studio material ${b.studio_material} is not in this catalogue; re-export the assets`);
      return id;
    });
    const group=entry.emitterBody>=0?row.groupId:0,partFaces=[];
    // Use the machine's actual front-face triangles as the screen UV domain.
    // The declared normal and tangent choose its orientation; no card size or
    // substitute screen mesh is authored in Studio.
    const screenFrames=new Map(),dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
    for(const [bodyIndex,body] of entry.bodies.entries())if(body.screen){
      const normal=body.screen.face_normal,tangent=body.screen.tangent;
      const up=[tangent[1]*normal[2]-tangent[2]*normal[1],
        tangent[2]*normal[0]-tangent[0]*normal[2],tangent[0]*normal[1]-tangent[1]*normal[0]];
      const front=[];
      for(let t=0;t<entry.body.length;t++)if(entry.body[t]===bodyIndex&&
          dot(Array.from(entry.normals.subarray(9*t,9*t+3)),normal)>.999)
        for(let k=0;k<3;k++){
          const v=Array.from(entry.vertices.subarray(9*t+3*k,9*t+3*k+3));
          front.push([dot(v,tangent),dot(v,up)]);
        }
      if(!front.length)throw Error(`${entry.label}: declared screen has no front mesh face`);
      const low=[Math.min(...front.map(v=>v[0])),Math.min(...front.map(v=>v[1]))];
      const high=[Math.max(...front.map(v=>v[0])),Math.max(...front.map(v=>v[1]))];
      if(high.some((v,i)=>v<=low[i]))throw Error(`${entry.label}: screen UV domain is flat`);
      screenFrames.set(bodyIndex,{normal,tangent,up,low,high});
    }
    const emitter=entry.emitterBody>=0?entry.bodies[entry.emitterBody].emitter:null;
    const emitterBody=entry.bodies[entry.emitterBody]?.identity;
    const emitDirection=emitter?opticsWorldDirection(placed,emitter.direction,emitterBody):null;
    let area=0;const centroid=[0,0,0],emitterTriangles=[],emitterSamples=[];
    for(let t=0;t<entry.body.length;t++){
      const body=entry.bodies[entry.body[t]]?.identity;
      const local=[0,1,2].map(k=>Array.from(entry.vertices.subarray(9*t+3*k,9*t+3*k+3)));
      const v=local.map(p=>opticsWorldPoint(placed,p,body));
      const n=[0,1,2].map(k=>opticsWorldDirection(placed,Array.from(entry.normals.subarray(9*t+3*k,9*t+3*k+3)),body));
      const frontEmitter=entry.body[t]===entry.emitterBody&&n.every(normal=>
        normal.reduce((sum,component,i)=>sum+component*emitDirection[i],0)>.999);
      const screen=screenFrames.get(entry.body[t]);
      const screenFront=!!screen&&dot(Array.from(entry.normals.subarray(9*t,9*t+3)),screen.normal)>.999;
      const material=frontEmitter||screenFront?row.materialId:materials[entry.body[t]];
      if(material===null)throw Error(`${entry.label}: a meshed body has no Studio material`);
      if(frontEmitter){
        emitterTriangles.push(faces.length+partFaces.length);
        const e1=v[1].map((x,i)=>x-v[0][i]),e2=v[2].map((x,i)=>x-v[0][i]);
        const a=Math.hypot(e1[1]*e2[2]-e1[2]*e2[1],e1[2]*e2[0]-e1[0]*e2[2],e1[0]*e2[1]-e1[1]*e2[0])/2;
        area+=a;for(let i=0;i<3;i++)centroid[i]+=a*(v[0][i]+v[1][i]+v[2][i])/3;
        emitterSamples.push({position:[0,1,2].map(i=>(v[0][i]+v[1][i]+v[2][i])/3),areaStudio:a});
      }
      const face=[v[0],v[1],v[2],material,n,group];
      if(screenFront)
        face[6]=local.map(p=>{
          const u=dot(p,screen.tangent),v=dot(p,screen.up);
          return [(u-screen.low[0])/(screen.high[0]-screen.low[0]),
            (v-screen.low[1])/(screen.high[1]-screen.low[1])];
        });
      partFaces.push(face);
    }
    if(emitter){
      if(!area)throw Error(`${entry.label}: the declared emitting face has no forward mesh triangles`);
      emitters.push({id:p.id,materialId:row.materialId,groupId:row.groupId,triangles:emitterTriangles,samples:emitterSamples,
        position:centroid.map(v=>v/area),surfaceAreaStudio:area,surfaceAreaM2:area*placed.unitM**2,
        direction:emitDirection,profile:emitter.profile,gain:emitter.gain,coherent:!!emitter.coherent,
        beamDiameterM:emitter.beam_diameter_m,level:p.level});
    }
    for(const b of entry.bodies)for(const key of ['optic','apertures','context_spheres','emitter','screen','sensor'])
      if(b[key]!==undefined)elements.push({part:p.id,catalogue:entry.key,body:b.identity,kind:key,
        frame:bodyFrame(placed,b.identity),declaration:clone(b[key])});
    for(const [bodyIndex,b] of entry.bodies.entries())if(b.optic?.form==='equilateral-prism'){
      const material=materials[bodyIndex];
      if(material===null)throw Error(`${entry.label}: the SF5 preview material is missing`);
      presentationFaces.push(...planarPrismPreviewFaces(placed,b.optic,material));
    }
    faces.push(...partFaces);
    parts.push({id:p.id,bodyId:`optics-${p.id}`,construction:'engine_toy-machine',sourcePart:entry.key,
      closed:false,convex:false,contactOwnership:'shared-body-union-required',faces:partFaces});
  }
  return {faces,presentationFaces,parts,emitters,elements};
}

/** A named emitter profile record from assets.emitterProfiles (as Shop lights read it). */
function profileRecord(key,profiles){
  const record=(profiles?.records??[]).find(r=>r.key===key);
  if(!record||!Array.isArray(record.preview_chromaticity)||!/^[a-f0-9]{64}$/i.test(record.revision??''))
    throw Error(`Missing canonical emission profile: ${key}`);
  return record;
}
/** Emitting rows for every placed emitter: the profile's colour at the part's
 * level times its declared gain. gains: {partId: multiplier} (manual flash). */
export function writeOpticsEmitterRows(data,stride,firstRow,value,catalogue,profiles,ids,gains=null){
  const state=validateOpticsStation(value),rows=opticsEmitterAllocations(state,firstRow);
  if(data.length<(firstRow+MAX_OPTICS_PARTS)*stride)throw Error('Allocate the optics emitter rows before writing emission');
  const written=[];
  for(const [i,p] of state.parts.entries()){
    const entry=catalogue.get(p.part);
    const d=entry?.emitterBody>=0?entry.bodies[entry.emitterBody].emitter:null;
    const color=d?[...profileRecord(d.profile,profiles).preview_chromaticity]:[0,0,0];
    const strength=d&&p.enabled?p.level*d.gain*(gains?.[p.id]??1):0;
    writeStudioFixtureRows(data,stride,rows[i].materialId,[color],[strength]);
    const screen=entry?.bodies.find(body=>body.screen);
    if(screen){
      const source=ids?.[screen.studio_material];
      if(!Number.isSafeInteger(source)||source<0||data.length<(source+1)*stride)
        throw Error(`${entry.label}: its declared screen material is missing`);
      data.set(data.slice(source*stride,(source+1)*stride),rows[i].materialId*stride);
    }
    if(d)written.push({...rows[i],profile:d.profile,strength});
  }
  return written;
}
/** emitter_profiles records for the ray photo, keyed by compact material index. */
export function opticsEmissionRecords(value,catalogue,firstRow,materialIndex,profiles){
  const state=validateOpticsStation(value),rows=opticsEmitterAllocations(state,firstRow),records=[];
  for(const [i,p] of state.parts.entries()){
    const entry=catalogue.get(p.part),d=entry?.emitterBody>=0?entry.bodies[entry.emitterBody].emitter:null;
    const material=materialIndex.get(rows[i].materialId);
    if(!d||material===undefined)continue;
    const record=profileRecord(d.profile,profiles);
    records.push({material,profile:record.key,revision:record.revision,gain:p.enabled?p.level*d.gain:0,filter:null});
  }
  return records;
}
/** Trigger-grid receivers: one per placed emitter, as Shop lights have. */
export function opticsReceivers(value,catalogue){
  return validateOpticsStation(value).parts.filter(p=>catalogue.get(p.part)?.emitterBody>=0).map(p=>`laser:${p.id}`);
}

export function createOpticsStationControls(container,catalogue,onChange=()=>{},{getUnitM=()=>.3048,getSubjectInSeat=()=>false,sendPoseMixer=null,setPoseMixerCables=()=>{},loadOpticalTransform=null,scanOpticalTransform=null,previewOpticalScanPose=null,finishOpticalScanPreview=null,fitOpticalTransform=null,buildPointKernel=null,validatePointKernel=null}={}){
  const doc=container.ownerDocument;
  let state=catalogue.has('gimbal-mount')?freshOpticsStation():defaultOpticsStation(),serial=0;
  const owned=new Set(),placementModes=new Map(),mechanicsOpen=new Set();
  let archiveOpen=false,archiveData=null,archiveSelected='',modelSelected='',pointModelSelected='',archiveMessage='Load the held object’s saved transport runs.';
  let fitKnots='450, 550, 650',fitRuns=new Set(),pointRuns=new Set();
  let mixerGeneration=0,mixerMessage='Bench supply → programmer → Machine control ports.';
  let mixerTimer=null,applyingMixer=false;
  const pointGraph=run=>['studio-boundary-points-graph-v2','studio-boundary-point-edges-v3'].includes(run.transform?.schema);
  const sphereFitRun=run=>pointGraph(run)&&Boolean(run.receipt?.boundary?.exact_sphere_radius_m);
  const pointSettings={point_width_m:0.0015,direction_width_rad:0.08,
    relative_frequency_width:0.02,neighbors:16,support_radius:2};
  const el=(tag,id,text)=>{const n=doc.createElement(tag);if(id){n.id=id;owned.add(id);}if(text)n.textContent=text;return n;};
  const benchLabel=el('label');const bench=el('input','optics-bench-enabled');bench.type='checkbox';
  benchLabel.append(bench,' Optics bench in the front-left corner (parts wait here)');
  const pick=el('select','optics-add-part');
  for(const [key,entry] of catalogue){
    if(/^post-mount\/(?:[3-9]|1[0-9]|2[0-4])in$/.test(key))continue;
    const o=el('option',null,entry.label+(key.includes('/')?` · ${key.split('/')[1]}`:''));o.value=key;pick.append(o);
  }
  const add=el('button','optics-add','Take from the parts pile');add.type='button';
  const status=el('p','optics-status');status.setAttribute('role','status');
  const rows=el('div','optics-rows');
  const help=el('p',null,'Parts are engine_toy light-table machines (engine_toy/studio_parts.py), drawn from their own meshes. A fresh Studio table holds the subject in a gimbal mounted on a post; change the post rod length and slide height independently. New parts wait on the bench until placed on the product table or another part\'s Machine mount port. Table placement offers free X/Z, polar position around the subject, and side-by-side footprint placement; placement yaw turns the whole part. Machine yaw, pitch, post slide, and gimbal screws move only the bodies and ports declared by that part\'s graph. A placed bench supply feeds the stage programmer and its routed Machine cables; the laser drive request runs from off (0) to nominal (1), with the solved output shown beside it. Older saved requests above 1 saturate at nominal. Patch laser:<id> in the camera trigger grid to fire it on the flash, otherwise it stays on for the whole exposure.');
  const mixerBox=el('fieldset','optics-pose-mixer');mixerBox.className='grid studio-gobo-row';
  container.append(benchLabel,pick,add,status,mixerBox,rows,help);
  const checkedState=value=>{
    const valid=validateOpticsStation(value);
    if(getSubjectInSeat()&&valid.parts.some(part=>part.enabled&&part.support==='part'&&part.mount==='subject-gimbal'))
      throw Error('Pick up the marble before mounting another Machine part in its gimbal');
    for(const support of valid.parts){
      const mounted=valid.parts.filter(part=>part.enabled&&part.support==='part'&&part.mount===support.id);
      if(mounted.length>1)throw Error(`${support.id}: its single Machine mount port is occupied`);
    }
    for(const part of valid.parts){
      const entry=catalogue.get(part.part);
      if(!entry)throw Error(`${part.id}: ${part.part} is not in the Machine catalogue`);
      machineMotion(entry,part);
    }
    return valid;
  };
  const commit=(next,focus)=>{
    try{const valid=checkedState(next);state=valid;render();onChange();
      if(!applyingMixer)scheduleMixer();
      if(focus)doc.getElementById(focus)?.focus?.();return true;}
    catch(error){status.textContent=`${error.message}. The scene keeps the last valid arrangement.`;return false;}
  };
  const freeBenchX=()=>{const used=state.parts.filter(p=>p.support==='bench').map(p=>p.x);let x=-.7;while(used.some(u=>Math.abs(u-x)<.1)&&x<.7)x+=.2;return Math.min(x,.7);};
  const scheduleMixer=()=>{mixerGeneration++;setPoseMixerCables(null);
    clearTimeout(mixerTimer);mixerTimer=setTimeout(sendMixer,120);};
  const sendMixer=async()=>{
    if(!sendPoseMixer)return;
    if(!state.poseMixer.enabled){mixerGeneration++;setPoseMixerCables(null);return;}
    const generation=++mixerGeneration,source=clone(state);
    mixerMessage='Sending knob state through Machine control cables…';
    const output=doc.getElementById('optics-pose-mixer-status');if(output)output.textContent=mixerMessage;
    try{
      const result=await sendPoseMixer(source);
      if(generation!==mixerGeneration)return;
      setPoseMixerCables(result.cables);
      const next=clone(state);
      let changed=false;
      for(const signal of result.signals){
        const target=next.parts.find(part=>part.id===signal.target);
        if(!target||!['jointYaw','jointPitch','jointHeightM'].includes(signal.field)||!finite(signal.value))
          throw Error('Machine pose mixer returned an invalid joint command');
        if(target[signal.field]!==signal.value){target[signal.field]=signal.value;changed=true;}
      }
      if(changed){applyingMixer=true;
        try{if(!commit(next))throw Error('The Machine joint rejected a pose mixer command');}
        finally{applyingMixer=false;}
        // Re-route cables at the moved joint origins. The second solve stops
        // once the returned commands match the placed Machine joints.
        scheduleMixer();
      }
      mixerMessage=`${result.signals.length} joint commands delivered over ${Object.keys(result.cables.lengths_m).length} Machine cables.`;
    }catch(error){if(generation===mixerGeneration)mixerMessage=error.message||String(error);}
    const current=doc.getElementById('optics-pose-mixer-status');if(current)current.textContent=mixerMessage;
  };
  function render(){
    owned.clear();['optics-bench-enabled','optics-add-part','optics-add'].forEach(id=>owned.add(id));
    bench.checked=state.bench;rows.replaceChildren();
    mixerBox.replaceChildren(el('legend',null,'Stage programmer · pose mixer'));
    const mixer=state.poseMixer;
    const enabledLabel=el('label',null,'Remote Machine pose '),enabled=el('input','optics-pose-mixer-enabled');
    enabled.type='checkbox';enabled.checked=mixer.enabled;enabledLabel.append(enabled);mixerBox.append(enabledLabel);
    enabled.addEventListener('change',()=>{const next=clone(state);next.poseMixer.enabled=enabled.checked;commit(next);});
    for(const [kind,label] of [['gimbal','Gimbal target'],['post','Post target']]){
      const field=el('label',null,label),select=el('select',`optics-pose-mixer-${kind}`);
      const empty=el('option',null,'Unconnected');empty.value='';select.append(empty);
      for(const part of state.parts.filter(part=>part.enabled&&
          (kind==='gimbal'?part.part==='gimbal-mount':part.part.startsWith('post-mount')))){
        const option=el('option',null,part.id);option.value=part.id;select.append(option);
      }
      select.value=mixer[kind]??'';
      select.addEventListener('change',()=>{const next=clone(state);next.poseMixer[kind]=select.value||null;commit(next);});
      field.append(select);mixerBox.append(field);
    }
    for(const [key,label] of [['gimbal-yaw','Gimbal yaw'],['gimbal-pitch','Gimbal pitch'],['post-height','Post slide']]){
      const field=el('label',null,label),input=el('input',`optics-pose-mixer-${key}`),value=el('output');
      input.type='range';input.min='0';input.max='1';input.step='.001';input.value=String(mixer.knobs[key]);
      value.textContent=` ${Math.round(mixer.knobs[key]*100)}%`;
      input.addEventListener('input',()=>{value.textContent=` ${Math.round(Number(input.value)*100)}%`;});
      input.addEventListener('change',()=>{const next=clone(state);next.poseMixer.knobs[key]=Number(input.value);commit(next);});
      field.append(input,value);mixerBox.append(field);
    }
    const mixerStatus=el('p','optics-pose-mixer-status',mixerMessage);mixerStatus.setAttribute('role','status');
    mixerBox.append(mixerStatus);
    add.disabled=state.parts.length>=MAX_OPTICS_PARTS||!catalogue.size||!state.bench;
    status.textContent=state.bench?`${state.parts.length} / ${MAX_OPTICS_PARTS} parts.`:'Turn the bench on to take parts from the pile.';
    for(const [index,p] of state.parts.entries()){
      const prefix=`optics-${p.id}`,entry=catalogue.get(p.part),row=el('fieldset');row.className='grid studio-gobo-row';
      row.append(el('legend',null,`${p.id} · ${entry?.label??p.part}`));
      const edit=(key,value)=>{const next=clone(state);next.parts[index][key]=value;commit(next);};
      const enabledLabel=el('label');enabledLabel.className='lighting-pose-lock';
      const enabled=el('input',`${prefix}-enabled`);enabled.type='checkbox';enabled.checked=p.enabled;
      enabled.addEventListener('change',()=>edit('enabled',enabled.checked));enabledLabel.append(enabled,'Shown');row.append(enabledLabel);
      const supportLabel=el('label',null,'Stands on'),support=el('select',`${prefix}-support`);
      for(const [value,text] of [['bench','Bench'],['table','Product table'],...state.parts.filter(q=>q.id!==p.id&&catalogue.get(q.part)?.ports.some(port=>OPTICS_MOUNT_ROLES.includes(port.port_role))).map(q=>[`part:${q.id}`,`${q.id} mount`])]){
        const o=el('option',null,text);o.value=value;support.append(o);
      }
      support.value=p.support==='part'?`part:${p.mount}`:p.support;
      support.addEventListener('change',()=>{
        const next=clone(state),q=next.parts[index],[kind,mount]=support.value.split(':');
        Object.assign(q,kind==='part'?{support:'part',mount,x:0,z:0}:{support:kind,mount:null,x:kind==='bench'?freeBenchX():0,z:0});
        commit(next,`${prefix}-support`);
      });
      supportLabel.append(support);row.append(supportLabel);
      if(p.part==='bench-supply'){
        const label=el('label',null,'Bench DC output '),switchInput=el('input',`${prefix}-output-enabled`);
        switchInput.type='checkbox';switchInput.checked=p.level>0;
        switchInput.addEventListener('change',()=>edit('level',switchInput.checked?1:0));
        label.append(switchInput);row.append(label);
        const caseNode=entry.graph.nodes.find(node=>node.supply_volts!==undefined);
        row.append(el('output',null,`${caseNode?.supply_volts??5} V nominal · positive and negative Machine jacks`));
      }
      if(p.part==='laser-module'||p.part.startsWith('laser-module/')){
        const label=el('label',null,'Laser identity for wavelength scan'),select=el('select',`${prefix}-laser-identity`);
        for(const [key,variant] of catalogue){
          if(!key.startsWith('laser-module/'))continue;
          const emitter=variant.bodies[variant.emitterBody]?.emitter;
          const option=el('option',null,emitter?.profile??key.split('/')[1]);option.value=key;select.append(option);
        }
        select.value=p.part==='laser-module'?'laser-module/laser_532nm_green':p.part;
        select.addEventListener('change',()=>{
          const next=clone(state);next.parts[index].part=select.value;
          commit(next,`${prefix}-laser-identity`);
        });
        label.append(select);row.append(label);
      }
      if(p.part==='post-mount'||/^post-mount\/(?:[3-9]|1[0-9]|2[0-4])in$/.test(p.part)){
        const label=el('label',null,'Post rod length'),select=el('select',`${prefix}-post-length`);
        for(const [key,variant] of catalogue){
          if(key!=='post-mount'&&!/^post-mount\/(?:[3-9]|1[0-9]|2[0-4])in$/.test(key))continue;
          const rod=variant.graph?.nodes?.find(node=>node.motion_group==='height');
          const top=variant.ports?.find(port=>port.port_role==='fixture-mount');
          if(!rod||!top)continue;
          const option=el('option',null,`${(rod.drum_length_m*1000).toFixed(1)} mm rod · ${(top.position[1]*1000).toFixed(1)} mm nominal top`);
          option.value=key;select.append(option);
        }
        select.value=p.part;
        select.addEventListener('change',()=>{
          const next=clone(state);next.parts[index].part=select.value;next.parts[index].jointHeightM=0;
          commit(next,`${prefix}-post-length`);
        });
        label.append(select);row.append(label);
      }
      const mode=p.support==='table'?(placementModes.get(p.id)??'free'):'free';
      if(p.support==='table'){
        const modeLabel=el('label',null,'Placement mode'),modeSelect=el('select',`${prefix}-placement-mode`);
        for(const [value,label] of [['free','Free X/Z'],['polar','Polar around subject'],['adjacent','Stick beside a part']]){
          const option=el('option',null,label);option.value=value;modeSelect.append(option);
        }
        modeSelect.value=mode;modeSelect.addEventListener('change',()=>{placementModes.set(p.id,modeSelect.value);render();doc.getElementById(`${prefix}-placement-mode`)?.focus?.();});
        modeLabel.append(modeSelect);row.append(modeLabel);
        if(mode==='polar'){
          let subject=state.parts.find(q=>q.id==='subject-gimbal'&&q.enabled);
          while(subject?.support==='part')subject=state.parts.find(q=>q.id===subject.mount);
          const center=[subject?.support==='table'?subject.x:0,subject?.support==='table'?subject.z:0];
          const dx=p.x-center[0],dz=p.z-center[1];
          for(const [axis,label,value] of [['arc','Arc from +Z (deg)',Math.atan2(dx,dz)*180/Math.PI],['radius','Radius (Studio units)',Math.hypot(dx,dz)]]){
            const polarLabel=el('label',null,label),input=el('input',`${prefix}-polar-${axis}`);input.type='number';input.step='any';input.value=String(Number(value.toFixed(3)));
            input.addEventListener('change',()=>{
              const nextValue=Number(input.value);if(!Number.isFinite(nextValue)||axis==='radius'&&nextValue<0){status.textContent='Enter a finite arc and a nonnegative radius.';return;}
              const arc=axis==='arc'?nextValue:Math.atan2(dx,dz)*180/Math.PI,radius=axis==='radius'?nextValue:Math.hypot(dx,dz);
              const next=clone(state);Object.assign(next.parts[index],{x:center[0]+Math.sin(arc*Math.PI/180)*radius,z:center[1]+Math.cos(arc*Math.PI/180)*radius});commit(next,`${prefix}-polar-${axis}`);
            });polarLabel.append(input);row.append(polarLabel);
          }
        }
        if(mode==='adjacent'){
          const peers=state.parts.filter(q=>q.id!==p.id&&q.enabled&&q.support==='table');
          const targetLabel=el('label',null,'Beside'),target=el('select',`${prefix}-adjacent-target`);
          for(const q of peers){const option=el('option',null,q.id);option.value=q.id;target.append(option);}targetLabel.append(target);row.append(targetLabel);
          const sideLabel=el('label',null,'Side'),side=el('select',`${prefix}-adjacent-side`);
          for(const [value,label] of [['right','Right (+X)'],['left','Left (-X)'],['front','Front (+Z)'],['back','Back (-Z)']]){const option=el('option',null,label);option.value=value;side.append(option);}sideLabel.append(side);row.append(sideLabel);
          const stick=el('button',`${prefix}-adjacent-stick`,'Stick beside');stick.type='button';stick.disabled=!peers.length;
          stick.addEventListener('click',()=>{
            const q=state.parts.find(part=>part.id===target.value),a=catalogue.get(p.part),b=catalogue.get(q?.part);
            const unitM=getUnitM();if(!a||!b||!Number.isFinite(unitM)||unitM<=0){status.textContent='Cannot resolve the adjacent Machine footprints.';return;}
            const spacing=(opticsFootprintRadius(a)+opticsFootprintRadius(b)) / unitM+.02;
            const direction={right:[1,0],left:[-1,0],front:[0,1],back:[0,-1]}[side.value];
            const next=clone(state);Object.assign(next.parts[index],{x:q.x+direction[0]*spacing,z:q.z+direction[1]*spacing});commit(next,`${prefix}-placement-mode`);
          });row.append(stick);
        }
      }
      for(const [key,label] of [['x','X'],['z','Z'],['yaw','Yaw (deg)']]){
        if((p.support==='part'||p.support==='table'&&mode!=='free')&&(key==='x'||key==='z'))continue;
        const l=el('label',null,label),input=el('input',`${prefix}-${key}`);input.type='number';input.step='any';input.value=String(p[key]);
        input.addEventListener('input',()=>{const v=input.value.trim()===''?NaN:Number(input.value);edit(key,v);});
        l.append(input);row.append(l);
      }
      const motion=entry&&machineMotion(entry,p);
      const mechanics=el('details');mechanics.className='wide';mechanics.open=mechanicsOpen.has(p.id);
      mechanics.append(el('summary',null,'Machine joints and dimensions'));
      mechanics.addEventListener('toggle',()=>{if(mechanics.open)mechanicsOpen.add(p.id);else mechanicsOpen.delete(p.id);});
      for(const [key,label,axis] of [['jointYaw','Machine yaw (deg)','yaw'],
        ['jointPitch','Machine pitch (deg)','pitch'],['jointHeightM','Post slide (mm)','height']]){
        if(axis==='height'?!motion?.travel:!motion?.[axis])continue;
        const l=el('label',null,label),input=el('input',`${prefix}-${key}`);
        input.type='number';input.step=axis==='height'?'0.1':'1';
        if(axis==='height'){
          input.min=String(motion.travel[0]*1000);input.max=String(motion.travel[1]*1000);
          input.value=String((p[key]??0)*1000);
        }else{input.min='-180';input.max='180';input.value=String(p[key]??0);}
        input.addEventListener('change',()=>{
          const value=input.value.trim()===''?NaN:Number(input.value);
          edit(key,axis==='height'?value/1000:value);
        });
        l.append(input);mechanics.append(l);
      }
      for(const [screwIndex,screw] of (motion?.screws??[]).entries()){
        if(!screw)continue;
        const label=el('label',null,`Set screw ${screwIndex+1} depth (mm)`);
        const input=el('input',`${prefix}-screw-${screwIndex}`);input.type='number';input.step='0.1';
        input.min=String(screw.travel[0]*1000);input.max=String(screw.travel[1]*1000);
        input.value=String((p.screwDepthsM?.[screwIndex]??0)*1000);
        input.addEventListener('change',()=>{
          const depth=input.value.trim()===''?NaN:Number(input.value)/1000;
          const next=clone(state);next.parts[index].screwDepthsM=[...(p.screwDepthsM??[0,0,0,0])];
          next.parts[index].screwDepthsM[screwIndex]=depth;commit(next,`${prefix}-screw-${screwIndex}`);
        });
        label.append(input);mechanics.append(label);
      }
      if(p.part==='gimbal-mount'){
        for(const [key,label] of [['objectYaw','Held object yaw offset (deg)'],['objectPitch','Held object pitch offset (deg)'],['objectRoll','Held object roll offset (deg)']]){
          const field=el('label',null,label),input=el('input',`${prefix}-${key}`);
          input.type='number';input.step='1';input.min='-180';input.max='180';input.value=String(p[key]??0);
          input.addEventListener('change',()=>edit(key,input.value.trim()===''?NaN:Number(input.value)));
          field.append(input);mechanics.append(field);
        }
        const ring=entry.graph.nodes.find(node=>node.identity==='light_table.gimbal.ring');
        const screw=entry.graph.nodes.find(node=>node.motion_group==='screw-0');
        mechanics.append(el('p',null,`Seat Ø ${(2*ring.inner_radius_m*1000).toFixed(1)} mm · ring Ø ${(2*ring.outer_radius_m*1000).toFixed(1)} mm · ring thickness ${(ring.thickness_m*1000).toFixed(1)} mm · screw resting length ${(screw.drum_length_m*1000).toFixed(1)} mm. Four screw axes and their resting and adjusted tips are in the Machine pose.`));
      }
      if(motion?.yaw||motion?.pitch||motion?.travel||motion?.screws?.some(Boolean))row.append(mechanics);
      if(p.id==='subject-gimbal'&&p.part==='gimbal-mount'){
        const archive=el('details');archive.className='wide';archive.open=archiveOpen;
        archive.append(el('summary',null,'Optical transform · entrances to exit points'));
        archive.addEventListener('toggle',()=>{archiveOpen=archive.open;});
        const info=el('p',`${prefix}-transform-status`,archiveMessage);info.setAttribute('role','status');archive.append(info);
        const load=el('button',`${prefix}-transform-load`,'Load saved runs');load.type='button';
        load.disabled=!loadOpticalTransform;
        load.addEventListener('click',async()=>{
          info.textContent='Loading saved transport runs…';
          try{archiveData=await loadOpticalTransform();archiveSelected=archiveData.runs?.[0]?.run??'';
            if(modelSelected&&!archiveData.models?.some(model=>model.id===modelSelected))modelSelected='';
            fitRuns=new Set(archiveData.runs?.filter(sphereFitRun).map(run=>run.run));
            pointRuns=new Set(archiveData.runs?.filter(pointGraph).map(run=>run.run));
            archiveMessage=`${archiveData.runs.length} saved native run(s) for ${archiveData.object_digest.slice(0,12)} · coverage ${archiveData.coverage}.`;render();onChange();}
          catch(error){archiveMessage=`Load failed: ${error.message}`;info.textContent=archiveMessage;}
        });archive.append(load);
        const scan=el('button',`${prefix}-transform-scan`,'Save scan from placed lights');scan.type='button';
        scan.disabled=!scanOpticalTransform||!getSubjectInSeat();
        scan.addEventListener('click',async()=>{
          scan.disabled=true;batch.disabled=true;info.textContent='Tracing the powered table lights through the held object…';
          try{const result=await scanOpticalTransform();archiveData=await loadOpticalTransform();
            archiveSelected=archiveData.runs.some(run=>run.run===result.archive_run)?result.archive_run:(archiveData.runs[0]?.run??'');
            const saved=archiveData.runs.find(run=>run.run===archiveSelected);
            if(saved&&sphereFitRun(saved))fitRuns.add(saved.run);
            if(saved&&pointGraph(saved))pointRuns.add(saved.run);
            archiveMessage=`Saved ${saved?.transform?.entrance_points??saved?.transform?.rows??0} entrance points, ${saved?.transform?.exit_points??0} exit points, and ${saved?.transform?.edges??saved?.transform?.exit_points??0} links. ${saved?.transform?.preentry_occluded_roots??0} source roots hit fixtures before reaching the boundary; reseat the held object to scan past them. Full coverage is not yet assessed.`;render();}
          catch(error){archiveMessage=`Scan failed: ${error.message}`;info.textContent=archiveMessage;scan.disabled=false;batch.disabled=false;}
        });archive.append(scan);
        const scanGrid=el('div');scanGrid.className='wide';
        const yawLabel=el('label',null,'Machine yaw scan angles (deg)'),yawAngles=el('input',`${prefix}-scan-yaw`);
        const pitchLabel=el('label',null,'Machine pitch scan angles (deg)'),pitchAngles=el('input',`${prefix}-scan-pitch`);
        const leftLabel=el('label',null,'Left table light aims (yaw,pitch; …)'),leftAims=el('input',`${prefix}-scan-left-aim`);
        const rightLabel=el('label',null,'Right table light aims (yaw,pitch; …)'),rightAims=el('input',`${prefix}-scan-right-aim`);
        yawAngles.type=pitchAngles.type='text';
        leftAims.type=rightAims.type='text';
        leftAims.placeholder=rightAims.placeholder='Blank keeps the placed aim';
        yawAngles.value=String(p.jointYaw??0);pitchAngles.value=String(p.jointPitch??0);
        yawLabel.append(yawAngles);pitchLabel.append(pitchAngles);
        leftLabel.append(leftAims);rightLabel.append(rightAims);
        const batch=el('button',`${prefix}-transform-batch`,'Scan selected gimbal poses');batch.type='button';
        batch.disabled=!scanOpticalTransform||!getSubjectInSeat();
        batch.addEventListener('click',async()=>{
          const parse=(field)=>{
            const values=field.value.split(',').map(value=>value.trim());
            if(!values.length||values.some(value=>value===''||!Number.isFinite(Number(value))||Math.abs(Number(value))>180))
              throw Error('Enter comma-separated Machine angles from -180 to 180 degrees');
            return [...new Set(values.map(Number))];
          };
          const parseAims=(field,id)=>{
            if(!field.value.trim())return [null];
            return field.value.split(';').map(item=>{
              const pair=item.split(',').map(value=>value.trim());
              if(pair.length!==2||pair.some(value=>value===''||!Number.isFinite(Number(value))))
                throw Error(`${id}: enter yaw,pitch pairs separated by semicolons`);
              const [yaw,pitch]=pair.map(Number);
              if(Math.abs(yaw)>180||Math.abs(pitch)>90)
                throw Error(`${id}: yaw must be -180..180 and pitch -90..90 degrees`);
              return {id,yaw,pitch};
            });
          };
          const savedRuns=[];
          try{
            const yaws=parse(yawAngles),pitches=parse(pitchAngles);
            const left=parseAims(leftAims,'table-left'),right=parseAims(rightAims,'table-right');
            const total=yaws.length*pitches.length*left.length*right.length;
            if(total>24)throw Error('A native scan batch may contain at most 24 combined poses');
            batch.disabled=true;scan.disabled=true;
            for(const yaw of yaws)for(const pitch of pitches)for(const a of left)for(const b of right){
              info.textContent=`Native scan ${savedRuns.length+1}/${total}: Machine yaw ${yaw}°, pitch ${pitch}°${a||b?' · table light aim sweep':''}…`;
              const tableAims=[a,b].filter(Boolean);
              const pose={jointYaw:yaw,jointPitch:pitch,...(tableAims.length?{tableAims}:{})};
              await previewOpticalScanPose?.(pose);
              const result=await scanOpticalTransform(pose);
              savedRuns.push(result.archive_run);
            }
            archiveData=await loadOpticalTransform();
            const scanned=archiveData.runs.filter(run=>savedRuns.includes(run.run));
            for(const run of scanned.filter(pointGraph))pointRuns.add(run.run);
            const links=scanned.reduce((sum,run)=>sum+(run.transform?.edges??0),0);
            archiveMessage=`Saved ${savedRuns.length} native scans with ${links} entrance-to-exit point links across the selected Machine gimbal and table-light aims. The authored poses were left in place; reseat the held object for regions blocked by the ring or screws.`;
            render();
          }catch(error){
            archiveMessage=`Gimbal batch stopped after ${savedRuns.length} saved scan(s): ${error.message}`;
            info.textContent=archiveMessage;batch.disabled=false;scan.disabled=false;
          }finally{finishOpticalScanPreview?.();}
        });
        scanGrid.append(yawLabel,pitchLabel,leftLabel,rightLabel,batch);archive.append(scanGrid);
        if(archiveData?.runs?.length){
          if(buildPointKernel){
            const pointBox=el('details');pointBox.className='wide';
            pointBox.append(el('summary',null,'Measured entrance → exit point model'));
            let build;
            for(const run of archiveData.runs.filter(pointGraph)){
              const label=el('label');const check=el('input');check.type='checkbox';check.checked=pointRuns.has(run.run);
              check.addEventListener('change',()=>{if(check.checked)pointRuns.add(run.run);else pointRuns.delete(run.run);if(build)build.disabled=!pointRuns.size;});
              label.append(check,doc.createTextNode(` ${run.run} · ${run.transform?.edges??0} linked points`));pointBox.append(label);
            }
            for(const [key,title,step] of [
              ['point_width_m','Entrance point width (m)','0.0001'],
              ['direction_width_rad','Direction width (rad)','0.01'],
              ['relative_frequency_width','Relative frequency width','0.01'],
              ['neighbors','Neighbor count','1'],
              ['support_radius','Support radius','0.1']]){
              const label=el('label',null,title),input=el('input');input.type='number';
              input.min=key==='neighbors'?'1':'0.000001';input.step=step;input.value=String(pointSettings[key]);
              input.addEventListener('change',()=>{pointSettings[key]=Number(input.value);});
              label.append(input);pointBox.append(label);
            }
            build=el('button',null,'Build measured point model');build.type='button';build.disabled=!pointRuns.size;
            build.addEventListener('click',async()=>{
              build.disabled=true;info.textContent='Building from saved entrance and exit points…';
              try{
                const model=await buildPointKernel([...pointRuns],pointSettings);
                archiveData=await loadOpticalTransform();
                pointModelSelected=model.id;modelSelected='';
                const probe=model.record.differential_probe;
                const phase=probe.phase_fit_rms_cycles_max;
                archiveMessage=`Saved point model ${model.id.slice(-12)} · ${model.record.measured_edges} measured links, ${model.record.entrance_states} entrance states · ${probe.supported_edges}/${probe.sampled_edges} sampled branches have four-axis differential support${phase===null||phase===undefined?'':` · sampled optical-path fit RMS reaches ${phase.toFixed(2)} wavelength cycles`}. Selected for native T5 photos; unmeasured camera rays use exact glass.`;
                render();onChange();
              }catch(error){archiveMessage=`Point model failed: ${error.message}`;info.textContent=archiveMessage;build.disabled=false;}
            });pointBox.append(build);archive.append(pointBox);
          }
          if(fitOpticalTransform){
            const fitBox=el('div');fitBox.className='wide';
            fitBox.append(el('p',null,'Clear glass sphere calibration · select exact-sphere scans and measured spectral knots. The point graphs remain saved separately.'));
            let fitButton;
            for(const run of archiveData.runs.filter(sphereFitRun)){
              const label=el('label');const check=el('input');check.type='checkbox';check.checked=fitRuns.has(run.run);
              check.addEventListener('change',()=>{if(check.checked)fitRuns.add(run.run);else fitRuns.delete(run.run);if(fitButton)fitButton.disabled=!fitRuns.size;});
              label.append(check,doc.createTextNode(` ${run.run} · ${run.transform?.entrance_points??0} in / ${run.transform?.exit_points??0} out`));
              fitBox.append(label);
            }
            const knotsLabel=el('label',null,'Wavelength knots (nm)');
            const knotsInput=el('input');knotsInput.type='text';knotsInput.value=fitKnots;
            knotsInput.addEventListener('change',()=>{fitKnots=knotsInput.value;});knotsLabel.append(knotsInput);fitBox.append(knotsLabel);
            fitButton=el('button',null,'Fit clear sphere from point graphs');fitButton.type='button';
            fitButton.disabled=!fitRuns.size;
            fitButton.addEventListener('click',async()=>{
              fitButton.disabled=true;info.textContent='Fitting native entrance and exit points…';
              try{
                fitKnots=knotsInput.value;
                const knots=fitKnots.split(',').map(value=>Number(value.trim()));
                const model=await fitOpticalTransform([...fitRuns],knots);
                archiveData=await loadOpticalTransform();
                modelSelected=model.id;
                archiveMessage=`Saved clear sphere fit ${model.id.slice(-12)} · ${model.record.measurements} linked primary paths · held-out exit error ${(model.record.holdout.exit_point_rms_m*1000).toFixed(3)} mm. Other graph branches remain measured but unfitted.`;
                render();onChange();
              }catch(error){archiveMessage=`Fit failed: ${error.message}`;info.textContent=archiveMessage;fitButton.disabled=false;}
            });fitBox.append(fitButton);archive.append(fitBox);
          }
          const select=el('select',`${prefix}-transform-run`);
          for(const run of archiveData.runs){const option=el('option',null,`${run.run} · ${run.transform?.entrance_points??run.transform?.rows??0} entrance points · ${run.transform?.exit_points??0} exit points`);
            option.value=run.run;select.append(option);}
          select.value=archiveSelected||archiveData.runs[0].run;
          const detail=el('p');
          const save=el('a',`${prefix}-transform-save`,'Save entrance → exit point rows');
          const receipt=el('a',`${prefix}-transform-receipt`,'Save scan receipt');
          const show=()=>{const run=archiveData.runs.find(item=>item.run===select.value);archiveSelected=select.value;
            const groups=Object.values(run.receipt.source?.groups??{});
            const profiles=Object.entries(run.receipt.source?.profiles??{}).filter(([,value])=>value?.profile)
              .map(([id,value])=>`${id}: ${value.profile}`);
            const machine=run.receipt.gimbal_pose;
            const tableAims=(run.receipt.source?.pose?.lighting_poses?.poses??[])
              .filter(pose=>pose.id==='table-left'||pose.id==='table-right')
              .map(pose=>`${pose.id}: ${pose.aimAtSubject?'subject aim':`${pose.yaw}°/${pose.pitch}°`}`);
            detail.textContent=`${run.receipt.spectrum.wavelengths_um.map(value=>(value*1000).toFixed(1)).join(', ')} nm · ${run.transform?.entrance_points??run.transform?.rows??0} entrance points → ${run.transform?.exit_points??0} exit points · ${run.transform?.edges??run.transform?.exit_points??0} links · ${run.transform?.preentry_occluded_roots??0} roots blocked before boundary · ${profiles.join(', ')||[...new Set(groups)].join(', ')} · Machine yaw ${machine?.yawDegrees??'—'}°, pitch ${machine?.pitchDegrees??'—'}°${tableAims.length?` · ${tableAims.join(', ')}`:''}.`;
            save.href=`/api/studio/optical_transform/${archiveData.object_digest}/${run.run}/rows`;
            save.setAttribute('download',`optical-transform-${run.run}.jsonl`);
            receipt.href=`/api/studio/optical_transform/${archiveData.object_digest}/${run.run}/manifest`;
            receipt.setAttribute('download',`optical-transform-${run.run}-receipt.json`);};
          select.addEventListener('change',show);show();archive.append(select,detail,save,receipt);
        }
        if(archiveData?.models?.length){
          const label=el('label',null,'Measured clear sphere used by native rays');
          const choice=el('select',`${prefix}-transform-model`);
          const authored=el('option',null,'Authored glass material');authored.value='';choice.append(authored);
          for(const model of archiveData.models){
            const option=el('option',null,`${savedAt(model)}${model.record.measurements} paths${scanCount(model.record)} · ${model.id.slice(-12)}`);
            option.value=model.id;choice.append(option);
          }
          choice.value=modelSelected;
          choice.addEventListener('change',()=>{modelSelected=choice.value;if(modelSelected)pointModelSelected='';render();onChange();});
          label.append(choice);archive.append(label);
        }
        if(archiveData?.point_models?.length){
          const label=el('label',null,'Measured entrance → exit transport in native photo');
          const choice=el('select',`${prefix}-point-model`);
          const authored=el('option',null,'Trace exact glass');authored.value='';choice.append(authored);
          for(const model of archiveData.point_models){
            const option=el('option',null,`${savedAt(model)}${model.record.measured_edges} linked points${scanCount(model.record)} · ${model.id.slice(-12)}`);
            option.value=model.id;choice.append(option);
          }
          choice.value=pointModelSelected;
          choice.addEventListener('change',()=>{pointModelSelected=choice.value;if(pointModelSelected)modelSelected='';render();onChange();});
          label.append(choice);archive.append(label);
        }
        for(const model of archiveData?.models??[]){
          const link=el('a',null,`Save clear sphere fit · ${model.record.measurements} measured paths${scanCount(model.record)}`);
          link.href=`/api/studio/optical_transform/${archiveData.object_digest}/model/${model.id}`;
          link.setAttribute('download',`${model.id}.json`);archive.append(link);
        }
        for(const model of archiveData?.point_models??[]){
          const link=el('a',null,`Save point model · ${model.record.measured_edges} linked points${scanCount(model.record)}`);
          link.href=`/api/studio/optical_transform/${archiveData.object_digest}/point_model/${model.id}`;
          link.setAttribute('download',`${model.id}.json`);archive.append(link);
          const probe=model.record.differential_probe;
          if(probe)archive.append(el('p',null,`${probe.supported_edges}/${probe.sampled_edges} sampled branches have four-axis differential support${probe.phase_fit_rms_cycles_max===null||probe.phase_fit_rms_cycles_max===undefined?'':`; sampled optical-path fit RMS reaches ${probe.phase_fit_rms_cycles_max.toFixed(2)} wavelength cycles`}.`));
          const heldout=(archiveData.runs??[]).filter(run=>pointGraph(run)&&
            !sourceRuns(model.record).some(source=>source?.run===run.run));
          if(validatePointKernel&&heldout.length){
            const row=el('div');row.className='wide';
            const label=el('label',null,'Held-out native scan '),choice=el('select');
            for(const run of heldout){const option=el('option',null,run.run);option.value=run.run;choice.append(option);}
            label.append(choice);row.append(label);
            const check=el('button',null,'Measure approximation error');check.type='button';
            const report=el('p');report.setAttribute('role','status');
            check.addEventListener('click',async()=>{
              check.disabled=true;report.textContent='Comparing this model with a scan excluded from training…';
              try{
                const score=await validatePointKernel(model.id,choice.value);
                const fmt=(value,scale,digits)=>value===null?'no supported branches':(value*scale).toFixed(digits);
                report.textContent=`Held-out ${score.supported_edges}/${score.sampled_edges} measured links supported (${(100*score.support_fraction).toFixed(1)}%). Nearest matching branch: exit point RMS ${fmt(score.exit_point_rms_m,1000,3)} mm, direction RMS ${fmt(score.exit_direction_rms_rad,180/Math.PI,2)}°, optical path RMS ${fmt(score.optical_path_rms_m,1e9,1)} nm (${fmt(score.phase_rms_cycles,1,3)} wavelength cycles). These errors use the closest predicted exit of the same bounce; other branches and unseen views are not certified.`;
              }catch(error){report.textContent=`Held-out comparison failed: ${error.message}`;}
              finally{check.disabled=false;}
            });
            row.append(check,report);archive.append(row);
          }
        }
        row.append(archive);
      }
      if(entry?.emitterBody>=0){
        const l=el('label',null,'Laser drive request · solved output ');
        const pot=el('input',`${prefix}-level-pot`);pot.type='range';pot.min='0';pot.max='1';pot.step='0.01';pot.value=String(Math.min(p.level,1));
        const number=el('input',`${prefix}-level`);number.type='number';number.min='0';number.max='1';number.step='0.01';number.value=String(p.level);
        const solved=el('output',`${prefix}-solved`,'0.00');
        pot.addEventListener('input',()=>{
          const next=clone(state);next.parts[index].level=Number(pot.value);
          state=validateOpticsStation(next);number.value=pot.value;onChange();
        });
        number.addEventListener('change',()=>{const v=number.value.trim()===''?NaN:Number(number.value);edit('level',Math.min(1,v));});
        l.append(pot,number,solved);row.append(l);
      }
      if(p.part==='convenience-pot'){
        const targetLabel=el('label',null,'Controls laser'),target=el('select',`${prefix}-pot-for`);
        for(const [id,label] of [['','Unpatched'],...state.parts.filter(q=>q.part==='laser-module'||q.part.startsWith('laser-module/'))
          .map(q=>[q.id,q.id])]){
          const option=el('option',null,label);option.value=id;target.append(option);
        }
        target.value=p.potFor??'';
        target.addEventListener('change',()=>edit('potFor',target.value||null));
        targetLabel.append(target);row.append(targetLabel);
        const levelLabel=el('label',null,'On-table trim (0–1)'),level=el('input',`${prefix}-level`);
        level.type='range';level.min='0';level.max='1';level.step='0.01';level.value=String(p.level);
        level.addEventListener('input',()=>edit('level',Number(level.value)));
        levelLabel.append(level);row.append(levelLabel);
      }
      const remove=el('button',`${prefix}-remove`,'Return to the pile');remove.type='button';
      remove.addEventListener('click',()=>commit({...state,parts:state.parts.filter(q=>q.id!==p.id&&q.mount!==p.id)
        .map(q=>q.potFor===p.id?{...q,potFor:null}:q),
        poseMixer:{...state.poseMixer,gimbal:state.poseMixer.gimbal===p.id?null:state.poseMixer.gimbal,
          post:state.poseMixer.post===p.id?null:state.poseMixer.post}},'optics-add'));
      row.append(remove);rows.append(row);
    }
  }
  bench.addEventListener('change',()=>commit({...state,bench:bench.checked}));
  add.addEventListener('click',()=>{
    if(add.disabled)return;
    let id;do{serial++;id=`p${serial}`;}while(state.parts.some(p=>p.id===id));
    commit({...state,parts:[...state.parts,{id,part:pick.value,enabled:true,support:'bench',mount:null,x:freeBenchX(),z:0,yaw:0,level:1}]},`optics-${id}-support`);
  });
  render();
  return {getState:()=>clone(state),getSelectedModelId:()=>archiveData?.models?.some(model=>model.id===modelSelected)?modelSelected:'',
    getSelectedPointModelId:()=>archiveData?.point_models?.some(model=>model.id===pointModelSelected)?pointModelSelected:'',
    ownsControl:id=>owned.has(id),refresh:render,
    clearArchive(){archiveData=null;archiveSelected='';modelSelected='';pointModelSelected='';archiveMessage='Load the held object’s saved transport runs.';render();},
    updatePart(id,patch){
      const allowed=['enabled','support','mount','x','z','yaw','level','jointYaw','jointPitch','jointHeightM','screwDepthsM','objectYaw','objectPitch','objectRoll'];
      if(!patch||Object.keys(patch).some(key=>!allowed.includes(key)))throw Error(`${id}: unsupported Machine placement edit`);
      const next=clone(state),part=next.parts.find(candidate=>candidate.id===id);
      if(!part)throw Error(`${id}: no Machine part in the optics station`);
      Object.assign(part,patch);
      return commit(next);
    },
    // The table setup view moves a part on the table through the same commit as these controls.
    placeOnTable(id,x,z){
      const next=clone(state),q=next.parts.find(p=>p.id===id);
      if(!q||q.support!=='table')throw Error(`${id}: not standing on the product table`);
      if(q.x===x&&q.z===z)return;
      Object.assign(q,{x,z});commit(next);
    },
    setState(value){state=checkedState(value);serial=Math.max(serial,...state.parts.map(p=>Number(p.id.slice(1))||0));render();scheduleMixer();}};
}
