// The native photo samples this MachineSim programmer state on each Studio
// exposure tick. The request changes when a part or its pot moves; held ticks
// reuse the same solved circuit without freezing a later adjustment.
import {opticsPlacements} from './marble_optics_station.js';
import {stageProgrammerLayout} from './marble_stage_programmer.js';

let previousKey='', previousResult=null, pendingKey='', pendingPromise=null, failedKey='';

function electricalScene({station,catalogue,bounds,table,unitM}){
  const placed=opticsPlacements(station,catalogue,{bounds,table,unitM});
  const electrical=placed.filter(p=>p.part.part==='bench-supply'||p.part.part==='laser-module'||
    p.part.part.startsWith('laser-module/'));
  const lasers=electrical.filter(p=>p.part.part==='laser-module'||p.part.part.startsWith('laser-module/'));
  if(!lasers.length)return {lasers,key:null};
  const programmer=stageProgrammerLayout(bounds,table);
  const payload={version:1,programmer_at_m:[programmer.x,programmer.top,programmer.z].map(v=>v*unitM),
    parts:electrical.map(p=>({id:p.part.id,part:p.part.part,at_m:p.origin.map(v=>v*unitM),
      rotation:p.rotation,...(p.entry.emitterBody>=0?{level:Math.min(1,p.part.level)}:{})}))};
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

export async function resolveStudioElectricalFixture(fixture,options){
  const {lasers,key}=electricalScene(options);
  if(!key)return fixture;
  const result=await solve(key);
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
  return {...fixture,pbr,emitter_profiles:profiles};
}
