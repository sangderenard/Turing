// Black felt room: a Studio control override (lighting racks) for scientific light-table work.
// Opaque, non-glowing surfaces outside the stage and the fixtures' own bodies read as black felt;
// emitters, glass, the stage, backdrop layers and gobos keep their authored materials; clearing
// the override restores everything; nothing authored or shared is mutated.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {applyLightingRackOverrides} from '../examples/meowdoku/web/marble_lighting_rack_override.js';
import {defaultLightingRacks,validateLightingRacks} from '../examples/meowdoku/web/marble_lighting_racks.js';
import {buildStudioPhotoFixtures,studioSceneMaterials,computeStudioFixtureRoles,createStudioSceneGeometry,studioBlackFeltMapper} from '../examples/meowdoku/web/studio_scene_builder.js';
import {prepareObjectSnapshot} from '../examples/meowdoku/web/marble_object_snapshot.js';
import {OBJECT_CENTER} from '../examples/meowdoku/web/marble_photo.js';
import {studioScaleTransform} from '../examples/meowdoku/web/marble_studio_scale.js';
import {STUDIO_LIGHTS} from '../examples/meowdoku/web/marble_light_strengths.js';
import {tagPartResponseFaces} from '../examples/meowdoku/web/marble_response_lineage.js';

// Rack state: off by default, old saved states load, the override carries it, Clear all clears it.
assert.equal(defaultLightingRacks().blackFelt,false);
const old=defaultLightingRacks();delete old.blackFelt;
assert.equal(validateLightingRacks(old).blackFelt,false,'saved rack states from before this control load as off');
assert.equal(validateLightingRacks({...defaultLightingRacks(),blackFelt:true}).blackFelt,true);
assert.throws(()=>validateLightingRacks({...defaultLightingRacks(),blackFelt:'yes'}),/Invalid lighting rack/);
const bare={controls:Object.fromEntries(STUDIO_LIGHTS.map(l=>[l.strengthId,1])),shopLights:{version:1,fixtures:[]}};
assert.equal(applyLightingRackOverrides(bare,{...defaultLightingRacks(),blackFelt:true}).blackFelt,true);
assert.equal(applyLightingRackOverrides(bare,defaultLightingRacks()).blackFelt,false);
assert.equal(bare.blackFelt,undefined,'the authored profile is not changed');

const fixture=JSON.parse(fs.readFileSync(new URL('./fixtures/studio_scene_builder_authoring.json',import.meta.url),'utf8'));
const {assets,authoring}=fixture,prepared=await prepareObjectSnapshot(authoring.object);
const base=structuredClone(authoring.lighting);
base.controls['backdrop-layers']=2;base.controls['window-glass']=true;
base.gobos={version:1,gobos:[{id:1,enabled:true,shape:'ellipse',width:2,height:3,x:2,y:1,z:0,
  pitch:23,yaw:-67,roll:121,front:'white_plaster',back:'white_plaster'}]};
base.shopLights.fixtures.forEach(f=>{f.exposureMode='continuous';f.dimmer=.7;});
base.lightingRacks=defaultLightingRacks();base.lightingRacks.buses[0].enabled=true;
const felted={...structuredClone(base),blackFelt:true};

const setup=lighting=>{
  const materials=studioSceneMaterials(assets,prepared.value,lighting);
  const subject=studioScaleTransform(lighting.scale,prepared.value.physical['radius-mm'],lighting.table.enabled);
  const options={lighting,materials,subject,rayOriginM:OBJECT_CENTER,shopEmissionProfiles:assets.emitterProfiles};
  const roles=computeStudioFixtureRoles({...options,ids:materials.ids,fixtureMaterialBase:materials.fixtureMaterialBase,subjectPosition:subject.subjectCenter}).fixtureRoles;
  return {materials,options,roles,geometry:createStudioSceneGeometry(options)};
};
const off=setup(base),on=setup(felted),{ids,pbr:{data,stride},fixtureMaterialBase}=on.materials,felt=ids.black_felt;
assert(Number.isInteger(felt));
assert.equal(studioBlackFeltMapper(base,off.materials),null,'off: no mapper, the builders run unchanged');
const pbrBefore=Array.from(data);
const row=id=>Array.from(data.slice(id*stride,id*stride+16));
const glows=id=>row(id).slice(8,11).some(v=>v>0)||(id>=fixtureMaterialBase&&id<fixtureMaterialBase+STUDIO_LIGHTS.length);
const see=id=>row(id)[7]<.999||row(id)[5]>0;

const builders=g=>({
  room:cb=>g.roomFaces(cb),stands:cb=>g.lightStandFaces(on.roles,cb),holders:cb=>g.backdropHolderFaces(cb),
  shop:cb=>g.shopLightFaces(cb),fixtures:cb=>g.fixtureFaces(on.roles,cb),
  table:cb=>g.tableFaces(cb),programmer:cb=>g.programmerFaces(cb),gobo:cb=>g.goboFaces(cb),backdrop:cb=>g.backdropRollFaces(cb),
});
const offStage=new Set(['room','stands','holders','shop','fixtures']);
const run=(g,label)=>{const parts=[],faces=builders(g)[label](p=>{parts.push(p);tagPartResponseFaces(p,`${label}/${p.id}`,true);});return {faces,parts};};
let changed=0;
for(const label of Object.keys(builders(on.geometry))){
  const a=run(off.geometry,label),b=run(on.geometry,label);
  assert.equal(b.faces.length,a.faces.length,`${label}: same triangles`);
  assert.equal(b.parts.reduce((n,p)=>n+p.faces.length,0),b.faces.length,`${label}: parts cover the returned faces`);
  assert(b.faces.every(f=>f.responseSource),`${label}: response identities survive on the returned faces`);
  b.faces.forEach((f,i)=>{
    const was=a.faces[i][3];
    assert.deepEqual(f.slice(0,3),a.faces[i].slice(0,3),`${label}: positions unchanged`);
    if(!offStage.has(label)){assert.equal(f[3],was,`${label}: the stage, backdrop and gobos keep their materials`);return;}
    if(glows(was)||see(was)){assert.equal(f[3],was,`${label}: emitters and glass keep their materials`);return;}
    assert.equal(f[3],felt,`${label}: an opaque non-glowing surface reads as black felt`);
    if(was!==felt)changed++;
  });
}
assert(changed>0,'the override actually replaced surfaces');
assert(run(on.geometry,'room').faces.some(f=>f[3]===felt)&&run(on.geometry,'fixtures').faces.some(f=>f[3]===felt),
  'room and fixture bodies are covered');

// The photo upload: same triangles and emitters, felt rows only where the builders put them,
// shared material rows untouched, and clearing the override gives back the authored scene exactly.
const blobOff=buildStudioPhotoFixtures(off.options),blobOn=buildStudioPhotoFixtures(on.options);
assert.deepEqual(blobOn.vertices,blobOff.vertices);
// Compact material indices shift with the set of used rows; the emitters and their rows do not.
const emitters=blob=>blob.emitter_profiles.records.map(({material,...r})=>({...r,row:blob.pbr.slice(material*16,material*16+16)}));
assert.deepEqual(emitters(blobOn),emitters(blobOff),'lights stay lights');
const feltRow=row(felt),rowOf=(blob,i)=>blob.pbr.slice(blob.material_ids[i]*16,blob.material_ids[i]*16+16);
let feltTriangles=0;
for(let i=0;i<blobOn.material_ids.length;i++){
  const a=rowOf(blobOff,i),b=rowOf(blobOn,i);
  if(a.some((v,k)=>v!==b[k])){assert.deepEqual(b,feltRow,'a changed triangle carries the black felt row');feltTriangles++;}
}
assert(feltTriangles>0);
assert.deepEqual(Array.from(data),pbrBefore,'shared material rows are not edited');
assert.deepEqual(buildStudioPhotoFixtures(setup(structuredClone(base)).options),blobOff,'clearing the override restores the authored scene');
console.log(`PASS black felt room: ${feltTriangles}/${blobOn.material_ids.length} photo triangles felted; stage, emitters, glass, backdrop and gobos unchanged`);
