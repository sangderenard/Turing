// Agent short circuit: settings -> the existing Studio builders -> a scene
// blob or the existing ray upload blob. No page, renderer, shader, DOM or job
// admission lives here. Only the authorized host can turn a payload into a job.
import {buildStudioScene,studioSceneMaterials} from './studio_scene_builder.js';
import {prepareObjectSnapshot} from './marble_object_snapshot.js';
import {registerObjAsset} from './marble_imported_object.js';
import {packMarblePhoto,OBJECT_CENTER,validatePhotoFocus} from './marble_photo.js';
import {validateStudioLighting} from './marble_studio_lighting.js';
import {studioLightingFields} from './studio_lighting_fields.js';
import {STUDIO_LIGHTS} from './marble_light_strengths.js';
import {opticsCatalogue} from './marble_optics_station.js';
import {importedSceneFaces,importedSceneSupportY,catalogueMaterialRows,validateSceneFrame} from './marble_imported_scene.js';
import {cameraWithLens} from './marble_lens_controls.js';
import {cameraMovements} from './marble_camera_movements.js';
import {cameraBack} from './marble_camera_back.js';

export const STUDIO_AGENT_SCHEMA='turing.studio-agent-request.v1';
const object=(value,label)=>{
  if(!value||typeof value!=='object'||Array.isArray(value))throw Error(label+' must be an object');
  return value;
};
function fields(value,names,label){
  object(value,label);
  if(Object.keys(value).some(key=>!names.includes(key)))throw Error('Unknown '+label+' field');
}
const finiteJSON=(value)=>JSON.stringify(value,(_key,item)=>{
  if(typeof item==='number'&&!Number.isFinite(item))throw Error('Studio scene contains a nonfinite value');
  return item;
});

// A request's settings, resolved: "default" keys, validated lighting and
// camera, the registered OBJ assets and the product-stage scene. Shared by the
// ray payload and the headless Studio Phong host.
// The page's photographic controls, as a settings record: the lens panel's
// custom analytical lens (focal length, f-number, focus), film back, extension
// and projection, then the camera movements (shift, tilt). Resolved by the
// page's own cameraWithLens and cameraMovements. Lens profiles from the lens
// collection are not part of this contract yet.
export function resolveStudioPhotographicCamera(camera,aspect){
  if(camera.photographic===undefined)return camera;
  const {photographic,...tripod}=camera;
  fields(photographic,['lens','focal_mm','f_number','focus_mm','back','extension_mm','projection','shift','tilt_degrees'],'Studio photographic camera');
  if(photographic.lens!=='custom')throw Error('The photographic lens must be "custom" (focal_mm, f_number) over this contract');
  const back=photographic.back==null?null:object(photographic.back,'Studio camera back');
  if(back)fields(back,['key','width_mm','height_mm'],'Studio camera back');
  const lensed=cameraWithLens(tripod,{key:'custom',focalMm:photographic.focal_mm,fNumber:photographic.f_number,
    focusMm:photographic.focus_mm,back:back?cameraBack(back.key,back.width_mm,back.height_mm):null,
    extensionMm:photographic.extension_mm??0,projection:photographic.projection??'rectilinear'},[],aspect);
  return cameraMovements(lensed,{shift:photographic.shift??[0,0],tiltDegrees:photographic.tilt_degrees??[0,0]});
}
export async function resolveStudioAgentSettings(request,{assets,defaults,aspect=1}={}){
  // A whole settings record replaces the baked one. Inside an explicit record,
  // the string "default" for object, lighting or camera names that key's baked
  // record (a REST caller need not resend the baked subject); nothing merges.
  const settings=structuredClone(request.settings??defaults);
  fields(settings,['object','lighting','camera','scene'],'Studio settings');
  for(const key of ['object','lighting','camera'])if(settings[key]==='default'){
    if(!defaults?.[key])throw Error(`This host has no baked ${key} for "default"`);
    settings[key]=structuredClone(defaults[key]);
  }
  object(settings.object,'Studio object');object(settings.lighting,'Studio lighting');
  const camera=validatePhotoFocus(resolveStudioPhotographicCamera(object(settings.camera,'Studio camera'),aspect));
  const materialNames=Object.keys(assets.material_index);
  settings.lighting=validateStudioLighting(settings.lighting,studioLightingFields(materialNames),materialNames);
  // Supplied OBJ bytes must already be present. No arbitrary URL fetch or
  // account lookup occurs while resolving an agent's detached contract.
  if(request.objAssets!==undefined&&!Array.isArray(request.objAssets))throw Error('objAssets must be an array');
  for(const asset of request.objAssets??[])registerObjAsset(asset);
  if(settings.object.design?.['base-shape']==='obj'&&!(request.objAssets??[]).some(asset=>asset.digest===settings.object.design.source_asset))
    throw Error('Supply the referenced existing OBJ asset in objAssets');
  // An imported OBJ scene on the product stage (the page's Scene ZIP import).
  // Over this contract only catalogue-named materials are admitted: the page's
  // MTL-row writer is not part of the agent, and no MTL row is approximated.
  let importedScene=null;
  if(settings.scene!==undefined){
    const scene=settings.scene;
    fields(scene,['source_asset','width','placement','material_mode','frame'],'Studio scene');
    if(scene.material_mode!=='studio-catalogue')throw Error('Scene materials must be studio-catalogue over this contract');
    if(!Number.isFinite(scene.width)||scene.width<.05||scene.width>8)throw Error('Scene width must be 0.05–8 Studio units');
    const asset=(request.objAssets??[]).find(item=>item.digest===scene.source_asset);
    if(!asset)throw Error('Supply the referenced existing OBJ asset in objAssets');
    const supportY=importedSceneSupportY({placement:scene.placement,table:settings.lighting.table,
      roomScale:Number(settings.lighting.controls['room-scale']||3)});
    importedScene={...importedSceneFaces(asset,{width:scene.width,supportY,frame:validateSceneFrame(scene.frame),
      materialRows:catalogueMaterialRows(asset,assets.material_index)}),digest:asset.digest,mode:scene.placement};
  }
  const prepared=await prepareObjectSnapshot(settings.object);
  return {settings,camera,importedScene,prepared,materialNames};
}
export async function buildStudioAgentProduct(request,{assets,defaults}={}){
  fields(request,['schema','operation','settings','photo','objAssets'],'Studio agent request');
  if(request.schema!==STUDIO_AGENT_SCHEMA)throw Error('Unsupported Studio agent schema');
  if(!['scene','ray-payload'].includes(request.operation))throw Error('Choose scene or ray-payload');
  const photoAspect=request.photo?.width&&request.photo?.height?request.photo.width/request.photo.height:1;
  const {settings,camera,importedScene,prepared,materialNames}=await resolveStudioAgentSettings(request,{assets,defaults,aspect:photoAspect});
  // The same engine_toy light-table parts the Studio page places.
  const opticsParts=opticsCatalogue(assets.lightTableParts);
  const scene=buildStudioScene({lighting:settings.lighting,objectSnapshot:prepared.value,
    materials:studioSceneMaterials(assets,prepared.value,settings.lighting),camera,rayOriginM:OBJECT_CENTER,
    shopEmissionProfiles:assets.emitterProfiles,timedExposure:request.operation==='ray-payload',opticsParts,importedScene});
  finiteJSON(scene);
  if(request.operation==='scene'){
    if(request.photo!==undefined)throw Error('Photo options require ray-payload');
    return {contentType:'application/json',bytes:new TextEncoder().encode(finiteJSON({...scene,geometry:prepared.geometry}))};
  }
  const photo=request.photo??{};
  fields(photo,['resolution','width','height','seconds','samplesPerOutputPixel','orbitFrames','cameraPoses','transport','gamma','maxBounces','bounceMode','triangleBudget','sphereCoverage','filmResponse','tiled','oversampling','receiveLightField',
    'exposureSubsteps','exposureIso','highlightClipPercent','lightTimeline','cameraTriggerGraph','cameraTriggerGenerators','cameraTriggerTiming'],'photo');
  const seconds=photo.seconds??30,substeps=photo.exposureSubsteps??Math.ceil(seconds*60);
  if(!Number.isFinite(seconds)||seconds<=0||!Number.isInteger(substeps)||substeps<Math.ceil(seconds*10)||substeps>216000)
    throw Error('Exposure substeps must give a model tick of at most 0.1 seconds.');
  const base=scene.fixtures;
  const timedEligible=(photo.transport??'fixed:3')==='fixed:3' && (photo.orbitFrames??1)===1 &&
    !photo.tiled && !photo.samplesPerOutputPixel && !photo.width && !photo.height && !photo.cameraPoses && !photo.receiveLightField &&
    (photo.oversampling??1)===1;
  base.emissive_material_ids=[...new Set([...Array.from({length:STUDIO_LIGHTS.length},(_,i)=>i),
    ...(base.emitter_profiles?.records??[]).map(record=>record.material)])];
  const timeline=photo.lightTimeline??[];
  if(!Array.isArray(timeline)||timeline.length>4095)throw Error('lightTimeline must contain at most 4095 Studio changes');
  if(!timedEligible && (timeline.length||base.trigger_emitters?.length))
    throw Error('Timed lights require one ordinary untiled RGB Studio still');
  const states=[{tick:0,fixtures:base}];
  for(const entry of timeline){
    fields(entry,['tick','lighting'],'lightTimeline entry');
    if(!Number.isInteger(entry.tick)||entry.tick<=states[states.length-1].tick||entry.tick>=substeps)
      throw Error('lightTimeline ticks must increase within the shutter');
    const lighting=validateStudioLighting(entry.lighting,studioLightingFields(materialNames),materialNames);
    const next=buildStudioScene({lighting,objectSnapshot:prepared.value,
      materials:studioSceneMaterials(assets,prepared.value,lighting),camera,rayOriginM:OBJECT_CENTER,
      shopEmissionProfiles:assets.emitterProfiles,timedExposure:true,opticsParts,importedScene}).fixtures;
    states.push({tick:entry.tick,fixtures:next});
  }
  // Match recordStudioExposureFrames: a state slice always carries emitter
  // material state, while geometry is sent only when the actual source faces
  // changed. The first slice inherits the base fixture geometry.
  let previousGeometry=JSON.stringify([base.vertices,base.material_ids]);
  const exposureStateFrames=states.map((item,i)=>{
    const fixture=item.fixtures,geometry=JSON.stringify([fixture.vertices,fixture.material_ids]);
    const changed=geometry!==previousGeometry;previousGeometry=geometry;
    return {t0:item.tick*seconds/substeps,
      t1:states[i+1]?states[i+1].tick*seconds/substeps:seconds,pbr:fixture.pbr,
      emitter_profiles:fixture.emitter_profiles??{version:1,records:[]},
      ...(changed?{vertices:fixture.vertices,material_ids:fixture.material_ids}:{})};
  });
  const {lightTimeline:ignoredTimeline,...photoOptions}=photo;
  const bytes=new Uint8Array(packMarblePhoto(prepared.geometry,null,{...photoOptions,...scene,
    ...(timedEligible?{exposureStateFrames}:{}),objectSnapshot:prepared.value}));
  return {contentType:'application/octet-stream',bytes};
}
