// The native photo samples this MachineSim programmer state on each Studio
// exposure tick. The request changes when a part or its pot moves; held ticks
// reuse the same solved circuit without freezing a later adjustment.
import {opticsPlacements} from './marble_optics_station.js';
import {stageProgrammerLayout} from './marble_stage_programmer.js';

let previousKey='', previousResult=null, pendingKey='', pendingPromise=null, failedKey='';
let poseCables=null,combinedLaser=null,combinedPose=null,combinedCables=null;

export function setStudioPoseCables(cables){poseCables=cables;combinedLaser=null;}

function electricalScene({station,catalogue,bounds,table,unitM}){
  const placed=opticsPlacements(station,catalogue,{bounds,table,unitM});
  const electrical=placed.filter(p=>p.part.part==='bench-supply'||p.part.part==='convenience-pot'||p.part.part==='laser-module'||
    p.part.part.startsWith('laser-module/'));
  const lasers=electrical.filter(p=>p.part.part==='laser-module'||p.part.part.startsWith('laser-module/'));
  if(!lasers.length)return {lasers,key:null};
  const laserIds=new Set(lasers.map(p=>p.part.id));
  const connected=electrical.filter(p=>p.part.part!=='convenience-pot'||
    (p.part.potFor!==null&&laserIds.has(p.part.potFor)));
  const programmer=stageProgrammerLayout(bounds,table);
  const payload={version:1,pose_active:Boolean(poseCables),programmer_at_m:[programmer.x,programmer.top,programmer.z].map(v=>v*unitM),
    parts:connected.map(p=>({id:p.part.id,part:p.part.part,at_m:p.origin.map(v=>v*unitM),
      rotation:p.rotation,...(p.entry.emitterBody>=0||p.part.part==='convenience-pot'?{level:Math.min(1,p.part.level)}:{}),
      ...(p.part.part==='bench-supply'?{output_enabled:p.part.level>0}:{}),
      ...(p.part.part==='convenience-pot'?{pot_for:p.part.potFor}: {})}))};
  return {lasers,key:JSON.stringify(payload)};
}

async function solve(key){
  if(key===previousKey)return previousResult;
  if(key===pendingKey&&pendingPromise)return pendingPromise;
  pendingKey=key;
  pendingPromise=(async()=>{
    const response=await fetch('/api/studio/electrical',{method:'POST',credentials:'same-origin',
      headers:{'Content-Type':'application/json'},body:key});
    const result=await response.json();
    if(!response.ok||result.version!==1||!result.gains)throw Error(result.error||'Studio electrical solve failed');
    previousKey=key;previousResult=result;failedKey='';return result;
  })();
  try{return await pendingPromise;}
  finally{if(pendingKey===key){pendingKey='';pendingPromise=null;}}
}

/** Phong reads the same solved gain that the photo applies to its emissive
 * material row. A changed scene waits for its current solve and shows zero
 * laser output meanwhile; it never displays an older circuit as this one. */
export function previewStudioElectricalGains(options){
  const {lasers,key}=electricalScene(options);
  if(!key)return {};
  if(key===previousKey)return previousResult.gains;
  if(key!==failedKey)solve(key).catch(error=>{failedKey=key;console.error(error);});
  return Object.fromEntries(lasers.map(laser=>[laser.part.id,0]));
}

export function previewStudioElectricalCables(options){
  const {key}=electricalScene(options);
  const laser=key&&key===previousKey?previousResult.cables??null:null;
  if(laser===combinedLaser&&poseCables===combinedPose)return combinedCables;
  combinedLaser=laser;combinedPose=poseCables;
  combinedCables=laser&&poseCables?{
    vertices_m:[...laser.vertices_m,...poseCables.vertices_m],
    materials:[...laser.materials,...poseCables.materials],
    lengths_m:{...laser.lengths_m,...poseCables.lengths_m}}:laser??poseCables;
  return combinedCables;
}

export async function resolveStudioElectricalFixture(fixture,options){
  const {lasers,key}=electricalScene(options);
  if(!key&&!poseCables)return fixture;
  const result=key?await solve(key):{gains:{}};
  const pbr=fixture.pbr.slice();
  const profiles={...fixture.emitter_profiles,records:fixture.emitter_profiles.records.map(record=>({...record}))};
  for(const laser of lasers){
    const material=fixture.optics_receiver_candidates?.find(row=>row.receiver===`laser:${laser.part.id}`)?.material;
    if(material===undefined)throw Error(`${laser.part.id}: missing native laser emitter row`);
    const gain=result.gains[laser.part.id];
    if(typeof gain!=='number'||!Number.isFinite(gain)||gain<0)throw Error(`${laser.part.id}: invalid solved gain`);
    const old=laser.part.level;
    const multiplier=old>0?gain/old:0;
    for(let i=8;i<=10;i++)pbr[material*16+i]*=multiplier;
    const profile=profiles.records.find(row=>row.material===material);
    if(!profile)throw Error(`${laser.part.id}: missing emission profile`);
    profile.gain*=multiplier;
  }
  const cable=previewStudioElectricalCables(options);
  if(!cable)return {...fixture,pbr,emitter_profiles:profiles};
  const {vertices_m:machineVertices,materials}=cable;
  if(!Array.isArray(machineVertices)||!Array.isArray(materials)||machineVertices.length!==9*materials.length||
      !machineVertices.every(Number.isFinite)||!Array.isArray(options.rayOriginM)||
      options.rayOriginM.length!==3||!options.rayOriginM.every(Number.isFinite))
    throw Error('Machine cable mesh or Studio ray origin is invalid');
  if(!materials.length)return {...fixture,pbr,emitter_profiles:profiles};
  const vertices=fixture.vertices.slice(),material_ids=fixture.material_ids.slice();
  for(let triangle=0;triangle<materials.length;triangle++){
    const material=fixture.cable_material_indices?.[materials[triangle]];
    if(!Number.isSafeInteger(material))throw Error('Machine cable material is not in the Studio scene');
    material_ids.push(material);
    for(let i=0;i<9;i++)vertices.push(machineVertices[triangle*9+i]+options.rayOriginM[i%3]);
  }
  const response_lineage=fixture.response_lineage?{...fixture.response_lineage,
    parts:[...fixture.response_lineage.parts,{source_id:'electrical/cables',
      start:fixture.material_ids.length,count:materials.length}]}:undefined;
  const material_engines=fixture.material_engines?{...fixture.material_engines,
    groups:fixture.material_engines.groups.map(group=>group.name==='stage'?{...group,
      ranges:[...group.ranges,{start:fixture.material_ids.length,count:materials.length}]}:group)}:undefined;
  return {...fixture,vertices,material_ids,pbr,emitter_profiles:profiles,
    ...(material_engines?{material_engines}:{}),
    ...(response_lineage?{response_lineage}:{})};
}
