import {authoredOpticalMedia} from './marble_optical_authoring.js';

// These are selections and snapshots of the existing material buffers, not a
// second material database. Material IDs and PBR offsets stay authoritative.
// 'auto' (Dielectric where relevant, the UI default): the group is sent as Dielectric, so
// full metals take the conductor path, and each glass part becomes a dielectric volume only
// when it qualifies; a glass part that does not stays Legacy and is reported by
// sceneMaterialEngineWarnings instead of failing. 'dielectric' keeps the strict rule.
// Historical profiles without engines stay Legacy.
export const SCENE_ENGINES=['auto','legacy','dielectric'];
export function validateSceneEngines(value) {
  if(value===undefined)return {version:1,stage:'legacy',room:'legacy'};
  if(value?.version!==1||!SCENE_ENGINES.includes(value.stage)||!SCENE_ENGINES.includes(value.room))
    throw new Error('Select Dielectric where relevant, Legacy or Dielectric for each scene material group.');
  return {version:1,stage:value.stage,room:value.room};
}

export function validateSceneMaterialEdits(value,names) {
  if(value===undefined)return undefined;
  if(value?.version!==1||!Array.isArray(value.materials)||value.materials.length>names.length)
    throw new Error('Invalid shared scene material edits.');
  const seen=new Set();
  for(const material of value.materials) {
    if(!names.includes(material.name)||seen.has(material.name)||!material.tables||typeof material.tables!=='object')
      throw new Error('Unknown or duplicate shared scene material.');
    seen.add(material.name);
    for(const [name,row] of Object.entries(material.tables))
      if(!['pbr','phong','enamel','texstack'].includes(name)||!Number.isInteger(row?.stride)||row.stride<1||row.stride>64||
        !Array.isArray(row.data)||row.data.length!==row.stride||!row.data.every(Number.isFinite))
        throw new Error('Invalid shared material buffer row.');
    if(!material.tables.pbr||material.tables.pbr.stride<16)throw new Error('Missing shared PBR row.');
    if(material.optical) {
      const r=material.optical;
      if(JSON.stringify(r.wavelengths_nm)!=='[450,550,650]'||!Array.isArray(r.transmittance)||r.transmittance.length!==3||
        !r.transmittance.every(x=>x===null||Number.isFinite(x)&&x>0&&x<=1)||
        !(r.reference_thickness_mm===null||Number.isFinite(r.reference_thickness_mm)&&r.reference_thickness_mm>0)||
        !Number.isFinite(r.concentration)||r.concentration<0)
        throw new Error('Invalid scene spectrum. Use transmittance in (0, 1] and positive reference thickness.');
    }
  }
  return structuredClone(value);
}

export function sceneMaterialEngineContract(options) {return sceneMaterialEngines(options).contract;}
export function sceneMaterialEngineWarnings(options) {return sceneMaterialEngines(options).warnings;}

function sceneMaterialEngines({engines,parts,materialIndex,pbr,getOpticalRecord}) {
  engines=validateSceneEngines(engines);
  const groups=['stage','room'].map(name=>({name,engine:engines[name]==='auto'?'dielectric':engines[name],ranges:[]})),volumes=[],required=new Map();
  const warnings=[],row=id=>pbr.data.subarray(id*pbr.stride,id*pbr.stride+16);
  const label=part=>part.label??part.id;
  let start=0;
  for(const part of parts) {
    const group=groups.find(g=>g.name===part.group);
    if(!group)throw new Error('Every scene part needs its actual stage or room owner.');
    const count=part.faces.length;
    if(!count)continue;
    const ranges=group.ranges,last=ranges.at(-1);
    if(last&&last.start+last.count===start)last.count+=count;else ranges.push({start,count});
    const materials=[...new Set(part.faces.map(f=>f[3]))];
    const transmissive=materials.filter(id=>pbr.data[id*pbr.stride+5]>0||pbr.data[id*pbr.stride+7]<.999);
    const engine=engines[part.group];
    // The conductor path takes opaque, fully metallic, non-emitting surfaces only.
    for(const id of materials){const r=row(id),emits=r[8]>0||r[9]>0||r[10]>0;
      if(r[4]>0&&r[4]<1&&!emits)warnings.push({part:label(part),material:id,reason:'partly metallic: only metallic 1 uses the conductor path'});
      else if(r[4]===1&&(r[5]>0||r[7]<.999)&&!emits)warnings.push({part:label(part),material:id,reason:'metal that is not opaque stays on the Legacy surface law'});
      else if(r[4]===1&&!emits&&engine==='legacy')warnings.push({part:label(part),material:id,reason:'metal on the Legacy engine: no conductor reflection'});}
    if(transmissive.length&&engine==='legacy')
      for(const id of transmissive)warnings.push({part:label(part),material:id,reason:'glass on the Legacy engine: no dielectric volume'});
    if(engine==='auto'&&transmissive.length) {
      const id=materials[0],r=getOpticalRecord?.(id);
      const why=!part.closed?'open glass sheet with no thickness':materials.length!==1?'mixed-material glass':!r?'no internal transmittance entered':null;
      let failed=why;
      if(!failed){const {ior,...record}=r;
        try{authoredOpticalMedia([{...record,material:materialIndex.get(id)}],{regions:[{material:materialIndex.get(id)}]});}
        catch(error){failed='incomplete internal transmittance or reference thickness';}}
      if(failed){warnings.push({part:label(part),material:id,reason:`${failed}: stays Legacy`});start+=count;continue;}
    }
    if(group.engine==='dielectric'&&transmissive.length) {
      if(!part.closed||materials.length!==1)
        throw new Error(`${part.label??part.id}: Dielectric needs a closed, single-material volume; `+(part.closed?'mixed-material solids':'an open sheet has no inside, so give it two sides and a thickness (marble_sheet_thickness.js). Open sheets')+' cannot silently use Legacy.');
      const id=materials[0],local=materialIndex.get(id),r=getOpticalRecord?.(id);
      if(!r)throw new Error(`${part.label??part.id}: enter internal transmittance and reference thickness in the shared material editor before Dielectric capture.`);
      const {ior,...record}=r;
      try{authoredOpticalMedia([{...record,material:local}],{regions:[{material:local}]});}
      catch(error){throw new Error(`${part.label??part.id}: complete internal transmittance and reference thickness in the shared material editor. ${error.message}`);}
      required.set(local,{...record,material:local});volumes.push({start,count,material:local});
    }
    start+=count;
  }
  return {contract:{version:1,groups,volumes,optical_media:{version:1,materials:[...required.values()]}},warnings};
}
