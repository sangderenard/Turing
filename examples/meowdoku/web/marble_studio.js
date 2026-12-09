import {depthImagePacket,readRelief,packetFromObj,writeReliefRows} from './marble_relief.js';
import {STUDIO_RELIEF_MATERIAL_BASE} from './marble_materials.js';
import {mountStudioAutofocus} from './marble_autofocus.js';
import {shiftedProjection,studioCameraPose,studioOrbitFromEye} from './marble_camera_movements.js';
import {cameraMountGeometry,cameraHousingPreviewFaces} from './marble_camera_mount.js';
import {createStudioWalk} from './marble_studio_walk.js';
import {createStudioInventory,studioAssemblyPersistence} from './marble_studio_inventory.js';
import {tableSetupView,tableGridRects,panByPixels,clampTableSetupZoom,tableSetupPointAt} from './marble_table_setup_view.js';
import {cameraWithBack} from './marble_camera_back.js';
import {STUDIO_SCENE_PART_GROUP,computeStudioFixtureRoles,buildStudioFixtureFaces,createStudioSceneGeometry,buildStudioPhotoFixtures,initializeStudioFixtureRows,studioBlackFeltMapper} from './studio_scene_builder.js';
// Reuse the server loading panel; its boot hold covers Studio asset/GPU setup.
const publishedStudio = document.documentElement.dataset.meowdokuStatic === "studio";
if (!publishedStudio) await import("./loading_panel.js");
import {ensureObjAsset, importedMechanics} from "./marble_imported_object.js";
import {readObjSceneArchive} from './marble_scene_archive.js';
import {importedSceneFaces} from './marble_imported_scene.js';
// A close-up on the same exported Pluck Phong shader and MaterialDatabase
// tables used by the game. All edits are local to this preview.
import { marbleMass } from "./marble_mass.js";
import {cutConvexShell} from "./gem_cutter.js";
import { bubbleCount, validateBubbleHost, validateBubbleInclusions, validateBubbleRadius, phongInterior } from "./marble_bubbles.js";
import { rollingStep, rotationMatrix } from "./marble_roll.js";
import { ComputeRuntime } from "./compute.js";
import { caseModel } from "./gravity.js";
import { marblePreviewSpec, livePreviewParticle, previewLawToScene, cameraNudgeGravity } from "./marble_sim_preview.js";
import { bindMarbleDriveInput } from "./marble_drive_input.js";
import { MarbleChaseCamera, chaseViewMatrix } from "./marble_chase_camera.js";
import { previewMotionAngle } from "./marble_preview_motion.js";
import { createMarblePhoto, packMarblePhoto, photoCameraFromStudio, validatePhotoFocus, OBJECT_CENTER, studioFixtureWithEmissiveIds } from "./marble_photo.js";
import {photoGeometryPolicy} from "./marble_geometry_policy.js";
import {mountMarbleTriggerGrid} from "./marble_trigger_grid.js";
import {pickStageProgrammer,stageProgrammerLayout} from './marble_stage_programmer.js';
import { createLiveRayView } from "./marble_live.js";
import {createStudioLightField} from "./marble_light_field.js";
import {fieldCategoryEnabled,fieldCategoryRuns,withSceneCategory} from './marble_field_categories.js';
import {RESPONSE_INFORMATION,copyResponseIdentity,tagSubjectResponseFaces,tagPartResponseFaces,copiedResponseSources,bindResponseIdentity} from './marble_response_lineage.js';
import {createStudioSecondaryField,secondaryFieldFragment} from "./marble_secondary_field.js";
import { createObjectAutosave } from "./marble_autosave.js";
import { prepareObjectSnapshot, objectSnapshotKey } from "./marble_object_snapshot.js";
import { downloadMarbleObject } from "./marble_downloads.js";
import { MARBLE_OBJECT_VERSION, readDesign, applyDesign, readPhysical, applyPhysical,
  buildMarbleObjectGeometry, materialIdsForDesign, geometrySha256, analyticSpheresForDesign,
  verifySavedMarbleObject } from "./marble_object.js";
import { initCalibration } from "./marble_calibration.js";
import { backdropFaces,tallMountedFabricLayer } from "./marble_backdrop.js";
import {fabricWallMesh,fabricTableDrapePose,fabricCycloramaPose,fabricTableContact,fabricLayerRowConfiguration} from './marble_backdrop_fabric.js';
import { setupStudioLighting, LIGHTING_PROFILE_FIELDS } from "./marble_studio_lighting.js";
import {withManualLightingAims} from "./marble_lighting.js";
import { STUDIO_LIGHTS } from "./marble_light_strengths.js";
import { studioRoomBounds } from "./marble_room.js";
import { defaultStudioTable, tableFloorDrop, TABLE_TOP_Y } from "./marble_studio_table.js";
import {lightStandPlacementWarnings} from "./marble_light_stand_settings.js";
import {backdropSupportLayout} from "./marble_backdrop_supports.js";
import {shopLightEmitterAllocations,writeShopLightEmitterRows,studioShopLightGeometry} from "./marble_shop_lights.js";
import {opticsCatalogue,opticsEmitterAllocations,opticsReceivers,writeOpticsEmitterRows,opticsTablePartAt,opticsSubjectSeat,opticsGimbalScanPose,opticsPlacements,opticsPlacementBounds,opticsPlacementCenter,opticsPlacementRadius,snapOpticsFootprint,OPTICS_MOUNT_ROLES} from "./marble_optics_station.js";
import {opticsWorldPoint} from "./marble_optics_station.js";
import {previewStudioElectricalGains,previewStudioElectricalCables,resolveStudioElectricalFixture,setStudioPoseCables} from './marble_studio_electrical.js';
import {createLaserRibbonRenderer,particulatePreviewHaze} from "./marble_laser_ribbons.js";
import {createStudioShadowPass} from "./marble_studio_shadow.js";
import {fetchStudioUvFootprints,studioUvPreviewPixels} from './marble_studio_uv_footprints.js';
import {STUDIO_OPTICS_MATERIAL_BASE,STUDIO_OPTICS_MATERIAL_ROWS} from "./marble_materials.js";
import { defaultStudioScale, studioScaleTransform, studioFrameDistance, studioCameraClip, radiusFromSlider, sliderFromRadius } from "./marble_studio_scale.js";
import { isOpaquePreviewMaterial, triangleCentres, transparentTriangleOrder, transparentDepthCategories } from "./marble_glass_preview.js";
import { STUDIO_FIXED_MATERIAL_ROWS, STUDIO_RUNTIME_MATERIAL_ROWS, STUDIO_SCENE_MATERIAL_BASE, studioMaterialExtras, studioMaterialBase, savedMaterialRows } from "./marble_materials.js";
import {validateSceneMaterialEdits} from "./marble_scene_materials.js";
import {createOpticalMaterialControls} from "./marble_studio_optical.js";
import {restoreOpticalSurfaceRows,prepareOpticalSnapshot} from "./marble_optical_authoring.js";
import {packStudioScene,writeStudioFixtureRows} from "./marble_studio_scene.js";
import {sameStudioTransitionState} from "./marble_studio_transition.js";
import {stageStudioPhong} from "./marble_studio_phong.js";
import {requestStudioCompiledProduct,prepareStudioNativeCandidate} from "./marble_studio_native.js";
import {studioDisplayedRuntimePose} from "./marble_studio_dynamic.js";
import {createStudioDof,dofCameraFromView,focusLensOnPoint,filmIrradianceRatio,phongCubeLayout} from "./marble_studio_dof.js";
import {createViewerEye,createEyeCurve,meterImage} from "./viewer_eye.js";
import {mountVisionProbePanel} from "./marble_vision_probe_panel.js";
import {hexToLinearRgb,linearRgbToHex} from "./colour_encoding.js";
import {materialLabel,registerMaterialFeatures} from "./marble_material_labels.js";
import {mountPhongCapture} from "./marble_phong_capture.js";
import {mountStudioCameraToolbox} from "./marble_camera_toolbox_mount.js";
import {PhotographicCameraBinding,mountPhotographicCameraBinding,linkedPhotoOrbit,studioDisplayedSubjectCenter} from "./marble_camera_binding.js";

const $ = (id) => document.getElementById(id);
if (publishedStudio) {
  const keep = new Set([document.querySelector("aside h1")]);
  for (const id of ["base-shape", "coverage", "radius-mm", "shell"]) {
    const section = $(id).closest("aside > *");
    keep.add(section); keep.add(section.previousElementSibling);
  }
  for (const section of document.querySelector("aside").children) {
    if (!keep.has(section)) section.style.display = "none";
  }
  $("base-shape").querySelector('option[value="obj"]').remove();
  $("base-shape").value = "marble";
  document.querySelector("header a").hidden = true;
}
const canvas = $("view"), message = $("message");
const phongExposure = $("phong-exposure");
let studioLighting = null;
let fabricMotion=null,fabricPositions=[];
let triggerGrid = null;
let opticalControls = null;
let liveRay = null, lightField = null, secondaryField = null, fieldPrimary = null;
let studioShadow=null;
let studioUvPage=null,studioUvEmit=null,studioUvColor=null,studioUvToken=0,studioUvSourceId=null;
const studioUvNote=document.createElement('div');
studioUvNote.className='stage-note';studioUvNote.hidden=true;
canvas.parentElement.append(studioUvNote);
// A late-bound facade lets existing photo controls start before WebGL setup.
const fieldView={capture:context=>lightField?.capture(context),connect:(...args)=>lightField?.connect(...args),
  observe:(...args)=>lightField?.observe(...args),invalidate:()=>lightField?.invalidate(),stop:digest=>lightField?.stop(digest),
  revise:(...args)=>lightField?.revise(...args)};
const photographicCameraBinding=new PhotographicCameraBinding();
let tripodCameraSeeded=false;
document.addEventListener("studio-lens-change", () => liveRay?.cameraChanged());
let studioSceneRevision=0,lastStudioFrame=null;
// Conservative edit revision catches an edit and reversal during a hidden
// bake. Exact captured data is still compared before ownership transfers.
for(const event of ["input","change","studio-lens-change"])document.addEventListener(event,e=>{if(e.target?.id!=="preview-engine"&&!e.target?.closest?.('#camera-toolbox, #phong-capture-controls, #phong-field-categories, #camera-trigger-grid'))studioSceneRevision++;},true);
let suppliedSubjectAsset=null;
let sceneArchive=null,importedSceneAsset=null,importedSceneMesh=null,importedSceneKey='';
let importedSceneTransparentFaces=[];
const sceneGeometryCache=new Map();
let objectAutosave=null, savedObjectSnapshot=null, objectKey="", objectEditQueued=false, applyingObject=false, objectLoadIntent=0;
// Keep the ray-traced photo's "Current Studio orbit and zoom" camera option
// actually the same scene as the Phong preview, not just the same angle.
// Lighting is NOT sent as a separate hand-authored list: the server derives
// real NEE sources directly from `fixtures`' own emissive PBR geometry
// below (matching exposure_render_demo.py's canonical _build_tracer_scene
// pattern for its "orbiters" emissive-sphere demo) -- one source of truth.
function studioParticipatingMedium(saved=false,channel="exposure") {
  const sigma=Number(studioControlValue("atmosphere-extinction",channel)??0);
  if(sigma===0)return undefined;
  const albedo=Number(studioControlValue("atmosphere-albedo",channel)??0)/100;
  const g=Number(studioControlValue("atmosphere-g",channel)??0)/100;
  const room=studioRoomBounds(studioRoomScale(channel),studioFloorDrop(channel));
  const unitM=studioSubjectTransform(saved,channel).unitM;
  const point=(x,y,z)=>[x,y,z].map((v,i)=>OBJECT_CENTER[i]+v*unitM);
  return {schema:"studio.participating-medium.v1",sigma_t_m_inv:sigma,
    bounds_m:[point(room.leftX,room.floorY,room.backZ),point(room.rightX,room.ceilingY,room.frontZ)],
    single_scattering_albedo:albedo,asymmetry_g:g,kernel_radius_m:.04};
}
const currentCameraOptions = (snapshot = false, {usePhotoCamera=true,timedExposure=false,channel='exposure'}={}) => ({
  ...studioPhotoCamera(!snapshot,{usePhotoCamera,channel}),
  ...(!snapshot&&studioLighting?.optics?.getSelectedModelId?.()?{
    opticalModelId:studioLighting.optics.getSelectedModelId(),sphereCoverage:'exact'}:{}),
  ...(!snapshot&&studioLighting?.optics?.getSelectedPointModelId?.()?{
    pointModelId:studioLighting.optics.getSelectedPointModelId(),sphereCoverage:'exact'}:{}),
  object_center_m: studioPhotoSubjectCenter(!snapshot,channel),
  object_rotation: studioSubjectTransform(!snapshot,channel).subjectRotation,
  fixtures: sceneForPhoto(!snapshot,{timedExposure,channel}),
  participatingMedium: studioParticipatingMedium(!snapshot,channel),
});
const exposureClock={active:false,dt:0,modelNow:0,waiters:[],
  begin(dt){this.active=true;this.dt=dt;this.modelNow=sim.runtime?.last??performance.now()/1000;},
  end(){this.active=false;this.waiters.length=0;if(sim.runtime)sim.runtime.last=performance.now()/1000;},
  nextTick(callback){exposureClock.waiters.push(callback);},
  completeTick(){for(const callback of this.waiters.splice(0))callback();}};
const photo = createMarblePhoto(document, currentCameraOptions,
  () => prepareObjectSnapshot(captureObjectSnapshot()),fieldView,exposureClock,
  ()=>triggerGrid?.graph(),()=>triggerGrid?.generators(),fixture=>resolvePhotoElectricalFixture(fixture,'exposure'));
function resolvePhotoElectricalFixture(fixture,channel){
  const lighting=studioBuilderLighting(channel),table=lighting.table;
  return resolveStudioElectricalFixture(fixture,{station:lighting.opticsStation,catalogue:opticsParts,
    bounds:studioRoomBounds(Number(lighting.controls['room-scale']),tableFloorDrop(table)),
    table,unitM:studioSubjectTransform(false,channel).unitM,rayOriginM:OBJECT_CENTER});
}
const autofocus=mountStudioAutofocus({doc:document,canvas,photo,getScene:captureCurrentStudioScene,
  getKey:()=>JSON.stringify([lastStudioFrame?.revision,lastStudioFrame?.view,lastStudioFrame?.model,lastStudioFrame?.fovDegrees,lastStudioFrame?.aspect,lastStudioFrame?.tilt_shift,lastStudioFrame?.lighting]),
});
window.addEventListener('pagehide',e=>{if(e.persisted)autofocus.cancel();else autofocus.dispose();});
const cameraToolbox=mountStudioCameraToolbox({doc:document,photo,canvas,getScene:captureCurrentStudioScene});
const photographicCameraControls=mountPhotographicCameraBinding({doc:document,binding:photographicCameraBinding,
  captureLinked:()=>studioPhotoCamera($("photo-auto-snapshot")?.checked===false,{usePhotoCamera:false}),
  framePhoto:framePhotographicCamera,
  onChange:()=>{$("photo-camera").value="studio";photo.sceneChanged();},allowFollow:false});
// preserveDrawingBuffer: the colour-calibration feature (marble_calibration.js)
// reads this canvas's own pixels via gl.readPixels() some time after a given
// frame rendered (not synchronously inside that frame's own draw call), which
// only returns valid content -- instead of whatever the browser already
// presented and cleared -- when the drawing buffer is preserved.
const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
const studioDof=gl?createStudioDof(gl):null;
// The viewer's eye adapts to the light the camera puts on the film. It meters the finished
// Phong image a few times a second; recordings hold it so a recorded take keeps one exposure.
const viewerEye=createViewerEye(),eyeCurve=createEyeCurve();
// Calibration reads the displayed canvas, so while it runs the viewer's eye is held neutral:
// total gain 1 (the canvas as it was before the eye existed) and no learned curve, with no
// adapting or learning in between. The eye's own state is kept and resumes afterwards.
let viewerEyeHeld=false;
if($("vision-probe-panel")&&canvas)mountVisionProbePanel(document,$("vision-probe-panel"),{canvas,viewerEye,eyeCurve});
const eyeMeter={at:0,canvas:document.createElement("canvas")};
eyeMeter.context=eyeMeter.canvas.getContext?.("2d",{willReadFrequently:true})??null;
for(const [id,apply] of [["viewer-eye-adapting",el=>{viewerEye.adapting=el.checked;}],
  ["viewer-eye-curve",el=>{eyeCurve.learning=el.checked;if(!el.checked)eyeCurve.reset();}],
  ["viewer-eye-preference",el=>{const v=Number(el.value);if(Number.isFinite(v))viewerEye.preferenceStops=Math.max(-6,Math.min(6,v));}],
  ["viewer-eye-hot-percent",el=>{const v=Number(el.value);if(Number.isFinite(v)){viewerEye.hotPercent=Math.max(.1,Math.min(25,v));$("viewer-eye-hot-percent-value").textContent=viewerEye.hotPercent.toFixed(1)+"%";}}],
  ["viewer-eye-low-light",el=>{const v=Number(el.value);if(Number.isFinite(v))$("viewer-eye-low-light-value").textContent=Math.max(0,Math.min(6,v)).toFixed(2);}]]){
  const el=$(id);if(el){apply(el);el.addEventListener(el.type==="checkbox"?"change":"input",()=>apply(el));}
}
function meterViewerEye(recording){
  const now=performance.now()/1000;
  if(recording||viewerEyeHeld||!viewerEye.adapting||!eyeMeter.context||now-eyeMeter.at<.2)return;
  const scale=96/Math.max(canvas.width,canvas.height),w=Math.max(3,Math.round(canvas.width*scale)),h=Math.max(3,Math.round(canvas.height*scale));
  if(eyeMeter.canvas.width!==w)eyeMeter.canvas.width=w;
  if(eyeMeter.canvas.height!==h)eyeMeter.canvas.height=h;
  eyeMeter.context.drawImage(canvas,0,0,w,h);
  const meter=meterImage(eyeMeter.context.getImageData(0,0,w,h).data,w,h,viewerEye.hotPercent),dt=eyeMeter.at?Math.min(1,now-eyeMeter.at):0;
  viewerEye.adapt(meter,dt);eyeCurve.learn(meter,dt);
  eyeMeter.at=now;
}
const phongCapture=mountPhongCapture({doc:document,canvas,gl,
  lensForFrame:({camera,view,subjectCenterM})=>focusLensOnPoint(camera,view,subjectCenterM)});
export function startStudioPhongRecording(options){return phongCapture.start({lockstep:true,...options});}
export function studioPhongRecordingState(){return phongCapture.state;}
let phongRecordingClock=null;
let lastDofOptics=null;
function dofStatus(text){const out=$("studio-dof-status");if(out&&out.textContent!==text)out.textContent=text;}
if (!gl) message.textContent = "WebGL 2 is required for this studio";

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
const identity = () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
function multiply(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    for (let k = 0; k < 4; k++) o[c*4+r] += a[k*4+r] * b[c*4+k];
  return o;
}
const translate = (z) => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,z,1]);
const rotateY = (a) => new Float32Array([Math.cos(a),0,-Math.sin(a),0, 0,1,0,0, Math.sin(a),0,Math.cos(a),0, 0,0,0,1]);
const rotateX = (a) => new Float32Array([1,0,0,0, 0,Math.cos(a),Math.sin(a),0, 0,-Math.sin(a),Math.cos(a),0, 0,0,0,1]);
const rotateZ = (a) => new Float32Array([Math.cos(a),Math.sin(a),0,0, -Math.sin(a),Math.cos(a),0,0, 0,0,1,0, 0,0,0,1]);
function rotateQuaternion(q) {
  const r=rotationMatrix(q);
  return new Float32Array([r[0][0],r[1][0],r[2][0],0,r[0][1],r[1][1],r[2][1],0,
    r[0][2],r[1][2],r[2][2],0,0,0,0,1]);
}
const rotation3=rows=>new Float32Array([rows[0][0],rows[1][0],rows[2][0],0,
  rows[0][1],rows[1][1],rows[2][1],0,rows[0][2],rows[1][2],rows[2][2],0,0,0,0,1]);
const translate3=(x,y,z)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
const transformPoint=(m,[x,y,z])=>[m[0]*x+m[4]*y+m[8]*z+m[12],m[1]*x+m[5]*y+m[9]*z+m[13],m[2]*x+m[6]*y+m[10]*z+m[14]];
const scale3=(s)=>new Float32Array([s,0,0,0,0,s,0,0,0,0,s,0,0,0,0,1]);
function perspective(aspect, fovDegrees = 360 / 7, far = 30, near = 0.01) {
  const f = 1 / Math.tan(fovDegrees * Math.PI / 360);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1, 0,0,2*far*near/(near-far),0]);
}
const loc = (p, name) => gl.getUniformLocation(p, name);
const field = (p, name, value) => gl.uniform1f(loc(p, name), value);
const integer = (p, name, value) => gl.uniform1i(loc(p, name), value);
// Colour pickers are sRGB-encoded; tables are linear (colour_encoding.js).
const hex = linearRgbToHex;
const rgb = hexToLinearRgb;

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
function studioUvScreenMaterial(part){
  const state=opticsStationState('studio'),index=state.parts.findIndex(p=>p.id===part&&
    opticsParts.get(p.part)?.bodies.some(body=>body.screen));
  if(index<0)return null;
  return opticsEmitterAllocations(state,FIXTURE_MAT_BASE+STUDIO_OPTICS_MATERIAL_BASE)[index].materialId;
}
function studioUvMaterial(){
  const current=studioUvPage,material=current&&studioUvScreenMaterial(current.part);
  if(material===null||material===undefined)return;
  const stride=tables.pbr.table.floats_per_record,b=material*stride;
  // Diagnostic amplitude on a unique gobo row, after the canonical material
  // writer has restored its white-plaster base for this frame.
  tables.pbr.data.fill(2.5,b+8,b+11);
}
function setStudioUvPage(page){
  const old=studioUvPage&&studioUvScreenMaterial(studioUvPage.part);
  const tex=tables?.texstack;
  if(old!==null&&old!==undefined&&tex){
    const b=old*tex.table.floats_per_record;
    tex.data[b]=-1;tex.data[b+1]=-1;tex.data[b+9]=0;tex.data[b+11]=0;
    const pbr=tables.pbr,stride=pbr.table.floats_per_record;
    pbr.data.set(pbr.data.subarray(ids.white_plaster*stride+8,ids.white_plaster*stride+11),old*stride+8);
  }
  studioUvPage=page;
  const material=page&&studioUvScreenMaterial(page.part);
  if(material!==null&&material!==undefined&&tex){
    const b=material*tex.table.floats_per_record;
    tex.data[b]=1;tex.data[b+1]=1;tex.data[b+8]=1;tex.data[b+9]=1;
    tex.data[b+11]=256; // existing shader: emission through colour film
    for(const [unit,texture,pixels] of [[4,studioUvEmit,page.emit],[5,studioUvColor,page.color]]){
      gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY,0,0,0,1,256,256,1,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
    }
    studioUvMaterial();
    studioUvNote.textContent='Gobo: normalized native UV amplitude preview; not calibrated irradiance.';
    studioUvNote.hidden=false;
  }else studioUvNote.hidden=true;
  tex?.update();tables?.pbr?.update();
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
function digitFaces(char, center, dir, scale, materialId) {
  const g=glyphMeshes[char];
  if (!g) return [];
  let worldUp=[0,1,0];
  if (Math.abs(dir[1])>0.95) worldUp=[1,0,0];
  const cross3=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const norm3=(v)=>{const n=Math.max(1e-9,Math.hypot(...v));return v.map((x)=>x/n);};
  const right=norm3(cross3(dir,worldUp));
  const up=norm3(cross3(right,dir));
  const pos=g.positions;
  const faces=[];
  for (let t=0;t<g.triangles;t++) {
    const verts=[0,1,2].map((v)=>{
      const o=(t*3+v)*3, lx=pos[o], ly=pos[o+1], lz=pos[o+2];
      return center.map((c,i)=>c+right[i]*lx*scale+up[i]*ly*scale+dir[i]*lz*scale);
    });
    faces.push([verts[0],verts[1],verts[2],materialId,[dir,dir,dir]]);
  }
  return faces;
}
function stringFaces(text, basePos, dir, scale, materialId) {
  let worldUp=[0,1,0];
  if (Math.abs(dir[1])>0.95) worldUp=[1,0,0];
  const cross3=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const norm3=(v)=>{const n=Math.max(1e-9,Math.hypot(...v));return v.map((x)=>x/n);};
  const right=norm3(cross3(dir,worldUp));
  const faces=[];
  const spacing=scale*1.3;
  let offset=-(text.length-1)*spacing*0.5;
  for (const ch of text) {
    const charCenter=basePos.map((c,i)=>c+right[i]*offset);
    faces.push(...digitFaces(ch, charCenter, dir, scale, materialId));
    offset+=spacing;
  }
  return faces;
}

const dimensions = ["bubble-count","width","length","curve","strands","thickness","twist","tip","flare","phase","orientation-yaw","orientation-pitch","orientation-roll","tube-count","tube-radius","tube-turns","confetti-count","coverage","band-count","band-width","band-curve"];
const properties = { roughness:["pbr",3,100], metallic:["pbr",4,100], transmission:["pbr",5,100],
  opacity:["pbr",7,100], ior:["pbr",6,100],
  specular:["phong",1,100], shininess:["phong",2,1],
  "enamel-thickness":["enamel",0,1], "enamel-ior":["enamel",1,100] };
let tables, ids, P, laserRibbons, interior, glass, glassOpaque, checkerMesh, backdropMesh, coatedId, paintAId, paintBId, lastGeometry, rollProps, lastMass,
  rollState, exteriorClass=new Map(), lastFrame=0, seed = 1, yaw = -0.5, pitch = 0.2, distance = 3.45, dieDefaultsApplied=false;
let FIXTURE_MAT_BASE=0, FIXTURE_HOUSING_MAT=0, FIXTURE_LABEL_MAT=0, fixtureMeshes=null, glyphMeshes={};
let opaqueSaved = null;
let tableOpaque=null, cableOpaque=null, cableMeshSource=null, tableTransparentFaces=[], marbleTransparentFaces=[], sceneGlass=null, sceneGlassKey=null, savedPhotoRadius=null;
let gemPreviewCache=null;
function phongExteriorFaces() {
  const style=$("phong-gem-cut")?.value??"off";
  if(style==="off")return lastGeometry.glass;
  if($("base-shape").value!=="marble") {
    $("phong-gem-cut").value="off";
    $("phong-gem-status").value="Gem study reset: choose Marble for the convex-shell trial.";
    return lastGeometry.glass;
  }
  const strength=Number($("phong-gem-strength").value)/100;
  if(gemPreviewCache?.geometry===lastGeometry&&gemPreviewCache.style===style&&gemPreviewCache.strength===strength)
    return gemPreviewCache.faces;
  const faces=cutConvexShell(lastGeometry.glass,{style,strength,capMaterial:ids[$("shell").value]});
  gemPreviewCache={geometry:lastGeometry,style,strength,faces};
  return faces;
}
let standOpaque=null,standGlass=null,standTransparentFaces=[],standMeshKey=null;
let shopOpaque=null,shopGlass=null,shopTransparentFaces=[],shopMeshKey=null,shopGeometry=null;
let studioOrbitTarget=[0,0,0];
let freeCameraEye=null;
let studioWalker=null,studioWalkRevision=null,studioWalkLastFrame=0,studioPlayerRecord=null;
let studioInventory=null,studioAssemblyStore=null,studioAssemblySavedKey=null,studioAssemblyStationKey=null;
let studioHotbarKey='';
function renderStudioHotbar(){
  if(!studioInventory)return;
  const hotbar=studioInventory.hotbar,items=studioInventory.inventory.items;
  const key=JSON.stringify([hotbar.active_slot,hotbar.slots.map(slot=>slot.item),items.map(item=>[item.identity,item.name,item.quantity])]);
  if(key===studioHotbarKey)return;
  studioHotbarKey=key;
  const buttons=hotbar.slots.map(slot=>{
    const item=items.find(candidate=>candidate.identity===slot.item&&candidate.quantity>0);
    const button=document.createElement('button');button.type='button';
    button.textContent=`${slot.label} ${item?.name??'Empty'}`;
    button.title=`Slot ${slot.label}: ${item?.name??'empty'}`;
    button.setAttribute('aria-label',button.title);
    button.setAttribute('aria-pressed',String(hotbar.active_slot===slot.number));
    button.addEventListener('click',()=>{studioInventory.selectSlot(slot.number);studioHotbarKey='';renderStudioHotbar();});
    return button;
  });
  $('studio-hotbar').replaceChildren(...buttons);
}
const studioMarbleInWorld=()=>studioInventory?.objectFor('studio/subject').placement.custody!=='inventory';
let activeStudioObjectId='studio/subject';
let studioSelectionCleared=false;
let activeStudioRegionIndex=0;
let activeStudioCenterCache=null;
const activeBoundsOverlay=document.createElementNS('http://www.w3.org/2000/svg','svg');
activeBoundsOverlay.setAttribute('aria-hidden','true');
Object.assign(activeBoundsOverlay.style,{position:'absolute',inset:'0',width:'100%',height:'100%',pointerEvents:'none',zIndex:'5'});
canvas.closest('.stage').append(activeBoundsOverlay);
const activeBoundsEdges=[[0,1],[0,2],[0,4],[1,3],[1,5],[2,3],[2,6],[3,7],[4,5],[4,6],[5,7],[6,7]];
const activeBoundsLines=activeBoundsEdges.map(()=>{
  const line=document.createElementNS('http://www.w3.org/2000/svg','line');
  line.setAttribute('stroke','#f5da55');line.setAttribute('stroke-width','2');
  line.setAttribute('stroke-dasharray','7 4');line.setAttribute('vector-effect','non-scaling-stroke');
  activeBoundsOverlay.append(line);return line;
});
const activeRegionMark=document.createElementNS('http://www.w3.org/2000/svg','circle');
activeRegionMark.setAttribute('r','7');activeRegionMark.setAttribute('fill','#f5da55');
activeRegionMark.setAttribute('stroke','#152332');activeRegionMark.setAttribute('stroke-width','2');
activeBoundsOverlay.append(activeRegionMark);
let subjectLocalBoundsGeometry=null,subjectLocalBounds=null;
function displayedSubjectBounds(model){
  if(subjectLocalBoundsGeometry!==lastGeometry){
    const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
    for(const face of [...(lastGeometry?.interior??[]),...(lastGeometry?.glass??[])])for(const vertex of face.slice(0,3))
      for(let axis=0;axis<3;axis++){low[axis]=Math.min(low[axis],vertex[axis]);high[axis]=Math.max(high[axis],vertex[axis]);}
    subjectLocalBounds=low.every(Number.isFinite)?{low,high}:null;
    subjectLocalBoundsGeometry=lastGeometry;
  }
  if(!subjectLocalBounds)return null;
  const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
  for(let corner=0;corner<8;corner++){
    const point=transformPoint(model,subjectLocalBounds.low.map((v,i)=>corner&(1<<i)?subjectLocalBounds.high[i]:v));
    for(let axis=0;axis<3;axis++){low[axis]=Math.min(low[axis],point[axis]);high[axis]=Math.max(high[axis],point[axis]);}
  }
  return {low,high};
}
function updateActiveBounds(subject,subjectModel,viewProjection,width,height){
  const active=activeStudioObject(subject,studioDisplayedSubjectCenter(subject,rollState?.position??null));
  const bounds=active?.placed?opticsPlacementBounds(active.placed):active?.id==='studio/subject'?displayedSubjectBounds(subjectModel):null;
  if(!bounds){activeBoundsOverlay.hidden=true;return;}
  activeBoundsOverlay.hidden=false;activeBoundsOverlay.setAttribute('viewBox',`0 0 ${width} ${height}`);
  const port=active?.placed?.entry.ports?.[activeStudioRegionIndex-1];
  const region=port?opticsWorldPoint(active.placed,port.position,port.part):null;
  const m=viewProjection,w=region?m[3]*region[0]+m[7]*region[1]+m[11]*region[2]+m[15]:0;
  activeRegionMark.style.display=w>0?'':'none';
  if(w>0){activeRegionMark.setAttribute('cx',(m[0]*region[0]+m[4]*region[1]+m[8]*region[2]+m[12])/w*width/2+width/2);
    activeRegionMark.setAttribute('cy',height/2-(m[1]*region[0]+m[5]*region[1]+m[9]*region[2]+m[13])/w*height/2);}
  const corners=Array.from({length:8},(_,corner)=>{
    const [x,y,z]=bounds.low.map((v,i)=>corner&(1<<i)?bounds.high[i]:v),m=viewProjection;
    const w=m[3]*x+m[7]*y+m[11]*z+m[15];
    return w>0?[(m[0]*x+m[4]*y+m[8]*z+m[12])/w*width/2+width/2,
      height/2-(m[1]*x+m[5]*y+m[9]*z+m[13])/w*height/2]:null;
  });
  for(const [index,[a,b]] of activeBoundsEdges.entries()){
    const line=activeBoundsLines[index];line.style.display=corners[a]&&corners[b]?'':'none';
    if(corners[a]&&corners[b]){
      line.setAttribute('x1',corners[a][0]);line.setAttribute('y1',corners[a][1]);
      line.setAttribute('x2',corners[b][0]);line.setAttribute('y2',corners[b][1]);
    }
  }
}
const activeObjectSelect=document.createElement('select');
activeObjectSelect.id='studio-active-object';activeObjectSelect.setAttribute('aria-label','Active Studio object for orbit aim');
activeObjectSelect.title='Orbit and aim around this placed object';
document.querySelector('#studio-object-controls').append(activeObjectSelect);
const snapModeSelect=document.createElement('select');snapModeSelect.id='studio-snap-mode';
snapModeSelect.setAttribute('aria-label','Machine placement snap mode');
for(const [value,label] of [['center','Snap center'],['edge','Snap edge']]){
  const option=document.createElement('option');option.value=value;option.textContent=label;snapModeSelect.append(option);
}
document.querySelector('#studio-object-controls').append(snapModeSelect);
function focusableStudioObjects(subject,subjectPosition){
  const objects=[];
  if(studioMarbleInWorld())objects.push({id:'studio/subject',label:'Marble',center:subjectPosition});
  if(opticsParts.size){
    const station=opticsStationState(),table=studioTableState();
    const bounds=studioRoomBounds(studioRoomScale(),studioFloorDrop());
    for(const placed of opticsPlacements(station,opticsParts,{bounds,table,unitM:subject.unitM})){
      const {part,entry,origin}=placed;
      const id=`studio/optics/${part.id}`;
      if(studioInventory?.world.get(id)?.placement.custody==='inventory')continue;
      objects.push({id,label:`${part.id} · ${entry.label}`,center:origin,placed});
    }
  }
  return objects;
}
function activeStudioObject(subject,subjectPosition){
  const objects=focusableStudioObjects(subject,subjectPosition);
  if(!objects.some(object=>object.id===activeStudioObjectId))
    activeStudioObjectId=studioSelectionCleared?null:objects[0]?.id??null;
  const key=objects.map(object=>`${object.id}:${object.label}`).join('|');
  if(activeObjectSelect.dataset.key!==key){
    activeObjectSelect.replaceChildren(...objects.map(object=>{
      const option=document.createElement('option');option.value=object.id;option.textContent=object.label;return option;
    }));
    activeObjectSelect.dataset.key=key;
  }
  activeObjectSelect.value=activeStudioObjectId??'';
  const selected=objects.find(object=>object.id===activeStudioObjectId)??null;
  if(!selected?.placed)return selected;
  const cacheKey=`${studioSceneRevision}:${selected.id}:${subject.unitM}`;
  if(activeStudioCenterCache?.key!==cacheKey)
    activeStudioCenterCache={key:cacheKey,center:opticsPlacementCenter(selected.placed)};
  return {...selected,center:activeStudioCenterCache.center};
}
function activeStudioAimPoint(){
  const subject=studioPreviewSubjectTransform();
  const position=studioDisplayedSubjectCenter(subject,rollState?.position??null);
  return activeStudioObject(subject,position)?.center??position;
}
activeObjectSelect.addEventListener('change',()=>{
  activeStudioObjectId=activeObjectSelect.value;
  studioSelectionCleared=false;
  activeStudioRegionIndex=0;
  studioWalker?.refresh();
  if(cameraEyeView&&cameraAimMode==='orbit'){
    const orbit=studioOrbitFromEye(controlledStudioPose().eye,activeStudioAimPoint());
    ({yaw,pitch,distance}=orbit);cameraOrbitTarget=orbit.target;freeCameraEye=null;
  }
  photo.sceneChanged();
  liveRay?.cameraChanged();
});
let syncStudioCameraButtons=()=>{};
let cameraEyeView=false,cameraOrbitTarget=[0,0,0],cameraViewReturn=null;
let cameraAimMode='orbit';
let cameraTripodMesh=null,cameraTripodFaces=[],cameraTripodTransparentFaces=[],cameraTripodKey='',cameraTripodRequest='',cameraTripodRefused=false;
const cameraTripodStatus=document.createElement('output');cameraTripodStatus.id='camera-tripod-status';
cameraTripodStatus.textContent='Tripod camera geometry waits for the Studio scene.';
cameraTripodStatus.style.cssText='position:absolute;top:94px;left:50%;transform:translateX(-50%);z-index:5;background:#28170dcc;color:#fff;padding:3px 8px;border-radius:5px;font:12px system-ui;pointer-events:none';
document.querySelector('.stage-camera-modes').after(cameraTripodStatus);
// A failed Camera entry borrows the tripod output for its message. Keep what the output said before, and put it back
// on the next successful entry or mode change, unless a tripod update has written over the message since.
let cameraEntryError=null;
function showCameraEntryError(error){
  if(!cameraEntryError)cameraEntryError={text:cameraTripodStatus.textContent,hidden:cameraTripodStatus.hidden};
  cameraEntryError.message=String(error?.message??error);
  cameraTripodStatus.hidden=cameraTripodRefused;cameraTripodStatus.textContent=cameraEntryError.message;
}
function clearCameraEntryError(){
  const prior=cameraEntryError;cameraEntryError=null;
  if(!prior||cameraTripodStatus.textContent!==prior.message)return;
  cameraTripodStatus.textContent=prior.text;cameraTripodStatus.hidden=prior.hidden||cameraTripodRefused;
}
function controlledStudioPose(target=studioOrbitTarget) {
  const raw=$('studio-camera-height')?.value;
  return studioCameraPose({yaw,pitch,distance,target:cameraEyeView?cameraOrbitTarget:target,freeEye:freeCameraEye,
    height:raw&&Number.isFinite(Number(raw))?Math.max(.05,Math.min(100,Number(raw))):null,
    floor:studioRoomBounds(studioRoomScale(),studioFloorDrop()).floorY});
}
// Table setup view: a camera view only (never saved). view is the frame's table view while it is drawn.
const tableSetup={pan:[0,0],zoom:1,view:null,grid:null,gridKey:null};
// An optics part being moved on the table in the table setup view.
let opticsDrag=null;
function tableSetupGridMesh(view,heightPx,unitMm) {
  const table=studioTableState('studio'),pitchMm=Number($('studio-table-grid-pitch')?.value)||25.4,perPixel=view.unitsPerPixel(heightPx);
  // Lines closer than a few pixels merge into a solid; draw nothing rather than a black slab.
  if(pitchMm/unitMm/perPixel<4)return null;
  const lineWidth=Math.max(.25/unitMm,1.25*perPixel),bucket=Math.round(Math.log2(lineWidth)*4);
  const key=JSON.stringify([table.width,table.length,unitMm,pitchMm,bucket,ids.black_matte_paint]);
  if(key===tableSetup.gridKey)return tableSetup.grid;
  dispose(tableSetup.grid);tableSetup.grid=null;tableSetup.gridKey=key;
  const y=TABLE_TOP_Y+.003,material=ids.black_matte_paint,n=[0,1,0],faces=[];
  for(const [x0,z0,x1,z1] of tableGridRects({table,unitMm,pitchMm,lineWidth:Math.pow(2,bucket/4)})) {
    const a=[x0,y,z1],b=[x1,y,z1],c=[x1,y,z0],d=[x0,y,z0];
    faces.push([a,b,c,material,[n,n,n]],[a,c,d,material,[n,n,n]]);
  }
  return tableSetup.grid=mesh(faces);
}
let lastPreviewSubjectTransform=null;
const sim = { base:null, runtime:null, spec:null, epoch:0, map:null, cageOpaque:null, cageGlass:null,
  status:"Particle simulation loads when selected", nextFlipStep:0, flipSeconds:0, motionKey:"" };
const scenePhysics={serial:0,controller:null,active:null,status:"Full Studio scene physics is ready to compile"};
const simStatus=()=>{$("preview-sim-status").textContent=$("preview-engine").value==="scene-physics"?
  (scenePhysics.active?.runtime.error??scenePhysics.status):sim.runtime?.error?`Particle simulation error: ${sim.runtime.error}`:sim.status;};
const drive={direction:"neutral",keyboard:[0,0],active:false,input:null};
const DRIVE={neutral:[0,0],left:[-1,0],right:[1,0],up:[0,1],down:[0,-1]};
const chaseCamera=new MarbleChaseCamera();
const isMarbleChase=()=>$("preview-engine").value==="particle"&&$("preview-camera").value!=="case";
const driveViewYaw=()=>isMarbleChase()?chaseCamera.yaw:yaw;
function driveGravity() {
  const [dx,up]=drive.direction==="neutral"?drive.keyboard:DRIVE[drive.direction];
  const viewYaw=driveViewYaw();
  const gravity=cameraNudgeGravity(dx,up,viewYaw);
  if(scenePhysics.active?.runtime.ready)
    scenePhysics.active.runtime.setGravity(gravity[0],gravity[2],-gravity[1]);
  else if(sim.runtime?.ready)sim.runtime.setGravity(...gravity);
  drive.yaw=viewYaw;
  drive.active=!!(dx||up);
  const direction=[up>0?"up":up<0?"down":"",dx>0?"right":dx<0?"left":""].filter(Boolean).join("/");
  $("drive-status").textContent=drive.active?`Tilting ${direction} in camera view`:
    "Click the view, then WASD/arrows, or hold the D-pad";
}
function simCage(spec) {
  const packed=spec.chamber_mesh;
  if(!packed)throw new Error("compiled chamber has no containing mesh");
  const decode=(base64)=>{const bytes=Uint8Array.from(atob(base64),(c)=>c.charCodeAt(0));return new Uint16Array(bytes.buffer);};
  const vertices=decode(packed.v),triangles=decode(packed.t),b=packed.bounds;
  const low=spec.view[2],high=spec.view[3],dz=b[5]-b[4],tile=Math.max(0.025,(b[1]-b[0])/9);
  const opaque=[],glass=[];
  const vertex=(id)=>[b[0]+vertices[3*id]/65535*(b[1]-b[0]),
    b[2]+vertices[3*id+1]/65535*(b[3]-b[2]),b[4]+vertices[3*id+2]/65535*dz];
  for(let i=0;i<packed.nt;i++) {
    const law=[vertex(triangles[3*i]),vertex(triangles[3*i+1]),vertex(triangles[3*i+2])];
    const scene=law.map(sim.map.point),[a,c,d]=scene;
    const ab=[c[0]-a[0],c[1]-a[1],c[2]-a[2]],ad=[d[0]-a[0],d[1]-a[1],d[2]-a[2]];
    const n=[ab[1]*ad[2]-ab[2]*ad[1],ab[2]*ad[0]-ab[0]*ad[2],ab[0]*ad[1]-ab[1]*ad[0]];
    const len=Math.max(1e-9,Math.hypot(...n)),normal=n.map((v)=>v/len);
    const center=law[0].map((_,k)=>(law[0][k]+law[1][k]+law[2][k])/3);
    const checked=center[2]<b[4]+0.12*dz || center[1]>high-0.12*(high-low);
    const parity=(Math.floor(center[0]/tile)+Math.floor(center[1]/tile)+Math.floor(center[2]/tile))&1;
    // The SDF toy's real contact mesh supplies the ramps, throat and pegs.
    // Give its obstacles distinct finishes without implying per-wall friction.
    const obstacle=Math.abs(normal[1])<0.72 && !checked;
    const id=checked ? (parity?ids.stone_onyx:ids.ceramic_porcelain)
      : obstacle ? (parity?ids.metal_copper:ids.metal_gold) : ids.marble_clear_glass;
    (checked||obstacle?opaque:glass).push([a,c,d,id,[normal,normal,normal]]);
  }
  return { opaque:mesh(opaque), glass:mesh(glass) };
}
function configureSimMotion() {
  const runtime=sim.runtime;if(!runtime?.ready)return;
  const kind=$("preview-motion").value,axis=$("preview-axis").value,hz=+$("preview-hz").value;
  const phase=+$("preview-phase").value,arc=+$("preview-arc").value;
  runtime.setSpin(0);runtime.setGravity(0,0,-1);
  if(kind==="rotate"||kind==="rock") {
    const result=runtime.setCasePeriodic(kind==="rotate"?"spin":"rock",hz,arc,phase,axis);
    if(!result)throw new Error(`this compiled product cannot rotate about ${axis.toUpperCase()}`);
    sim.status=`Compiled toy course · ${result.hz.toFixed(2)} Hz ${kind} about ${axis.toUpperCase()}${result.limited?" (bounded by contacts)":""} · physical angular mesh pose`;
  } else {
    runtime.setCasePeriodic(null);runtime.setCaseTilt(0);
    sim.nextFlipStep=runtime.steps+Math.round((phase/360)/(hz*runtime.manifest.law.dt));
    sim.status=`Compiled toy course · ${kind==="flip"?`physical Flip about ${axis.toUpperCase()}`:"case at rest"} · physical angular mesh pose`;
  }
  driveGravity();
  simStatus();
}
async function startSim() {
  throw new Error("The separate sphere course has been removed from Marble Studio; full-scene native physics must use the displayed-scene handoff.");
}
async function stopScenePhysics() {
  scenePhysics.serial++;
  scenePhysics.controller?.abort();scenePhysics.controller=null;
  const active=scenePhysics.active;scenePhysics.active=null;
  if(active){active.phong.release();await active.runtime.disposeAfterIdle();}
}
async function startScenePhysics() {
  const serial=++scenePhysics.serial,controller=new AbortController();
  scenePhysics.controller=controller;
  let prepared=null,staged=null;
  try {
    const capture=captureCurrentStudioScene();
    scenePhysics.status="Compiling the exact displayed Studio scene through Nodus…";simStatus();
    const product=await requestStudioCompiledProduct(capture,{signal:controller.signal});
    scenePhysics.status="Starting the compiled Studio rigid body and checking its first frame…";simStatus();
    prepared=await prepareStudioNativeCandidate({capture,compiled:product,signal:controller.signal,maxNativeSteps:256,
      createRuntime:()=>new ComputeRuntime({onStatus:simStatus,onSamples:()=>{},onSupport:()=>{}})});
    scenePhysics.status="Checking the native frame in Studio Phong buffers…";simStatus();
    staged=await stageCurrentStudioPhong(capture,prepared.dynamic,{signal:controller.signal});
    if(serial!==scenePhysics.serial||$("preview-engine").value!=="scene-physics"||
        capture.revision!==studioSceneRevision||!staged.ready)
      throw new Error("The displayed Studio scene changed before physics handoff");
    scenePhysics.active={...prepared,capture,phong:staged,model:prepared.dynamic.subject.model,shown:prepared.checkpoint.frame};
    prepared.runtime.control("continue");driveGravity();
    scenePhysics.status=`Compiled full-scene motion · frame ${prepared.checkpoint.frame} · step ${prepared.checkpoint.step}`;
    simStatus();
  } catch(error) {
    staged?.release();if(prepared)await prepared.runtime.disposeAfterIdle();
    if(serial===scenePhysics.serial){scenePhysics.status=`Full-scene physics unavailable: ${error.message||error}`;simStatus();}
  } finally {if(scenePhysics.controller===controller)scenePhysics.controller=null;}
}
const resetRoll=()=>{rollState={position:[0,0,0],orientation:[1,0,0,0],angularVelocity:[0,0,0]};};
const objectStatus=(message)=>{$("object-status").textContent=message;};
async function refreshObjects(selected="", valid=()=>true) {
  const response=await fetch("/api/marble_objects",{cache:"no-store"});
  if(!response.ok)throw new Error(`object library HTTP ${response.status}`);
  let library;try{library=await response.json();}catch{throw new Error('object library answer was not JSON');}
  if(!library||typeof library!=='object'||Array.isArray(library))throw new Error('object library answer was empty');
  const entries=library.entries||[],box=$("saved-object");
  if(!valid())return entries.length;
  box.textContent="";
  const empty=document.createElement("option");empty.value="";empty.textContent="Choose a saved object";box.append(empty);
  for(const item of entries) {
    const option=document.createElement("option");option.value=item.digest;
    option.textContent=`${item.name} · ${item.shape.toUpperCase()} · ${item.digest.slice(0,8)}`;
    box.append(option);
  }
  if(selected)box.value=selected;
  return entries.length;
}
let ribbonMaterialNames=Array.from({length:7},(_,i)=>`ribbon_${i+1}`);
function readRibbonDesign() {
  const design=readDesign(document,seed);design["ribbon-materials"]=[...ribbonMaterialNames];return design;
}
function readSubjectDesign() {
  const design=readRibbonDesign();
  if(design['base-shape']==='obj') {
    if(!suppliedSubjectAsset)throw new Error('Choose a supplied OBJ subject');
    design.source_asset=suppliedSubjectAsset;design.material_mode='studio-shell';
    design.kind='clear';design['bubble-count']=0;design.coverage=0;design['band-count']=0;
  }
  return design;
}
function captureObjectSnapshot() {
  if(!lastGeometry||!lastMass)throw new Error("the object is not ready yet");
  const design=readSubjectDesign();design.opaqueSaved=opaqueSaved;
  const optical=opticalControls?.capture();if(optical)design.optical_authoring=optical;
  return structuredClone({v:MARBLE_OBJECT_VERSION,name:$("object-name").value.trim(),
    generator:design["base-shape"]==="obj"?"meowdoku-imported-object-v1":"meowdoku-marble-object-v1",design,
    materials:{index:{...ids},extra:{coated:coatedId,paintA:paintAId,paintB:paintBId},
      tables:Object.fromEntries(Object.entries(tables).map(([name,table])=>[name,
        {stride:table.table.floats_per_record,data:Array.from(table.data.subarray(0,(FIXTURE_MAT_BASE+STUDIO_SCENE_MATERIAL_BASE)*table.table.floats_per_record))}]))},
    physical:readPhysical(document)});
}
function objectEdited() {
  if(applyingObject||!objectAutosave||objectEditQueued)return;
  objectEditQueued=true;
  // Target listeners finish material/recipe edits before we capture them.
  queueMicrotask(()=>{
    objectEditQueued=false;if(applyingObject)return;
    try {
      const key=objectSnapshotKey(captureObjectSnapshot());
      if(key===objectKey)return;
      objectKey=key;objectAutosave.changed();studioLighting?.optics?.clearArchive?.();
    } catch(error){objectAutosave.changed();objectStatus(`Changes are not saved: ${error.message}`);liveRay?.pendingSave("Object is not saved. Phong preview shown.");}
  });
}
async function storeObjectSnapshot({value}) {
  const response=await fetch("/api/marble_objects",{method:"POST",
    headers:{"Content-Type":"application/json","X-Meowdoku-Marble":"1"},body:JSON.stringify(value),signal:AbortSignal.timeout(15000)});
  let result;try{result=await response.json();}catch{if(response.ok)throw new Error('save answer was not JSON');result={};}
  if(!response.ok){
    if(response.status===403&&/studio_write/.test(String(result?.error)))
      throw new Error('Sign in with Studio write access to save the design and start live rays.');
    throw new Error(result?.error||`save HTTP ${response.status}`);
  }
  if(!result||typeof result!=='object'||Array.isArray(result))throw new Error('save answer was empty');
  if(typeof result.digest!=='string'||!result.digest)throw new Error('save answer had no digest');
  return result;
}
function acceptSavedObject(result,prepared) {
  savedObjectSnapshot={...prepared,digest:result.digest};
  savedPhotoRadius=prepared.value.physical["radius-mm"]/1000;
  photo.saved(result.digest);liveRay?.saved(result.digest);
}
async function saveObject() {
  objectEdited();await Promise.resolve();
  const result=await objectAutosave.flush();return result.digest;
}
async function loadObject() {
  const intent=++objectLoadIntent;
  const digest=$("saved-object").value;
  if(!digest)throw new Error("select a saved design first");
  await Promise.resolve();
  if(objectAutosave.dirty){
    if(objectAutosave.enabled)await objectAutosave.flush();
    else if(!confirm("Load this object and discard the unsaved edits? Save a version or file first to keep them."))return;
  }
  if(intent!==objectLoadIntent)return;
  const loadRevision=objectAutosave.revision;
  const response=await fetch(`/api/marble_objects/${digest}`,{cache:"no-store",signal:AbortSignal.timeout(15000)});
  if(!response.ok)throw new Error(`load HTTP ${response.status}`);
  let value;try{value=await response.json();}catch{throw new Error('saved object answer was not JSON');}
  if(!value||typeof value!=='object'||Array.isArray(value))throw new Error('saved object answer was empty');
  const restoredRows=savedMaterialRows(value.materials,ids,
    {coated:coatedId,paintA:paintAId,paintB:paintBId},tables);
  let verified=true,geometry;
  try { ({geometry}=await verifySavedMarbleObject(value)); }
  catch(error) {
    if(!/^saved mesh recipe no longer matches its triangles$|^saved mass or moment of inertia no longer matches the mesh$/.test(String(error.message)))throw error;
    verified=false;
  }
  if(intent!==objectLoadIntent)return;
  if(loadRevision!==objectAutosave.revision)throw new Error("Object changed while loading. Your edits are kept; load again when ready.");
  objectAutosave.acceptExternal(verified?{digest}:undefined);
  applyingObject=true;
  try {
  // Restore editable legacy surface values, not the opt-in snapshot override.
  // Re-saving applies the optical profile to a fresh immutable copy.
  const editable=structuredClone(value);restoreOpticalSurfaceRows(editable);
  if(value.design.optical_authoring?.mode!=='legacy'&&value.design.optical_authoring)
    for(const row of restoredRows.pbr)row.data=editable.materials.tables.pbr.data.slice(row.offset,row.offset+row.data.length);
  for(const [name,rows] of Object.entries(restoredRows)) {
    for(const row of rows)tables[name].data.set(row.data,row.offset);
    tables[name].update();
  }
  suppliedSubjectAsset=value.design.source_asset||null;
  seed=applyDesign(document,value.design);applyPhysical(document,value.physical);syncSubjectSizeControls();
  ribbonMaterialNames=value.design["ribbon-materials"]?.slice() ?? Array.from({length:7},(_,i)=>i%2?value.design.accent:value.design.eye);
  opticalControls?.restore(value.design);
  opaqueSaved=value.design.opaqueSaved||null;dieDefaultsApplied=value.design["base-shape"]!=="marble";
  $("object-name").value=value.name;
  rebuild();syncMaterial();
  for(const field of ["dice-detail","dice-bevel","dice-face-relief","mark-scale","relief-depth","die-inclusion-size"])
    $(field).dispatchEvent(new Event("input"));
  } finally {applyingObject=false;}
  studioLighting?.optics?.clearArchive?.();
  objectKey=objectSnapshotKey(captureObjectSnapshot());
  if(verified) {
    acceptSavedObject({digest},{value,geometry,authoringKey:objectKey});
    objectStatus(`Loaded ${value.name} · verified ${geometry.triangleCount.toLocaleString()} triangles and mass moments`);
  } else {
    objectKey="";objectEdited();
    objectStatus(`${value.name}: the stored mesh receipt no longer matches this recipe. The recipe is open for inspection; save it as a new object to verify its current mesh. The original is preserved.`);
  }
}
function objectLibraryControls() {
  const run=(action)=>action().catch(error=>objectStatus(error.message||String(error)));
  const toggle=$("object-autosave");
  try{toggle.checked=localStorage.getItem("meowdoku.object-autosave")!=="off";}catch{}
  objectAutosave=createObjectAutosave({capture:captureObjectSnapshot,prepare:prepareObjectSnapshot,store:storeObjectSnapshot,
    enabled:toggle.checked,
    onPending(){liveRay?.pendingSave(toggle.checked?"Saving object changes. Phong preview shown.":"Unsaved object changes. Save a version to update rays; Phong preview shown.");},
    onSaved(result,prepared,{revision}){
      acceptSavedObject(result,prepared);
      objectStatus(result.duplicate?`Existing version retained (${result.digest.slice(0,12)}). Identical recipes keep their original library name; exports use the current name.`:`Saved new version: ${prepared.value.name} (${result.digest.slice(0,12)}). Earlier versions are unchanged.`);
      void refreshObjects(result.digest,()=>objectAutosave.revision===revision).catch(error=>objectStatus(`Saved, but library refresh failed: ${error.message}`));
      if(typeof BroadcastChannel!=="undefined"){
        const channel=new BroadcastChannel("meowdoku.marble_objects");channel.postMessage({digest:result.digest});channel.close();
      }
    },
    onError(error){objectStatus(`Changes not saved: ${error.message}. Retry Save version or save a file backup.`);liveRay?.pendingSave("Object save failed. Your edits and Phong preview remain; retry Save version.");},
    onStatus(state){$("object-autosave-status").textContent=state.dirty?(state.pending?"Saving changes…":"Unsaved changes"):(state.phase==="saved"?"Saved":"Ready");},
  });
  toggle.addEventListener("change",()=>{
    objectAutosave.setEnabled(toggle.checked);
    try{localStorage.setItem("meowdoku.object-autosave",toggle.checked?"on":"off");}catch{}
    if(objectAutosave.dirty)liveRay?.pendingSave(toggle.checked?"Saving object changes. Phong preview shown.":"Autosave off. Save a version to update rays; Phong preview shown.");
  });
  $("save-object").addEventListener("click",()=>run(saveObject));
  $("download-object").addEventListener("click",()=>run(async()=>{
    const prepared=await prepareObjectSnapshot(captureObjectSnapshot());
    const filename=await downloadMarbleObject(prepared.value);objectStatus(`Downloaded ${filename}`);
  }));
  $("load-object").addEventListener("click",()=>run(loadObject));
  $("refresh-objects").addEventListener("click",()=>run(async()=>{
    const count=await refreshObjects();objectStatus(`${count} saved object${count===1?"":"s"}`);
  }));
  window.addEventListener("beforeunload",event=>{if(objectAutosave.dirty){event.preventDefault();event.returnValue="";}});
  run(refreshObjects);
  setupObjSubjects(run);
  setupReliefControls(run);
}
function setupReliefControls(run){
  const place=packet=>{
    const mount=$('relief-mount').value,width=$('relief-width').valueAsNumber,height=$('relief-height').valueAsNumber;
    readRelief(packet);
    studioLighting.table.setRelief({mount,width,height,packet});
    const current=studioLighting.table.getState().relief;
    if(current?.packet!==packet||current.width!==width||current.height!==height||current.mount!==mount)
      throw Error('Studio rejected this relief placement.');
    $('relief-status').textContent='Mounted on '+mount+'.';
  };
  const action=fn=>()=>run(async()=>{try{await fn();}catch(e){$('relief-status').textContent=e.message;throw e;}});
  $('relief-obj').onclick=action(async()=>{
    const digest=$('obj-asset').value;if(!digest)throw Error('Choose a heightfield in the OBJ library.');
    place(packetFromObj((await ensureObjAsset(digest)).geometry));
  });
  $('relief-depth-file').onchange=action(async()=>{
    const file=$('relief-depth-file').files[0];if(!file)return;
    const id=ids[$('relief-material').value],stride=tables.pbr.table.floats_per_record;
    place(await depthImagePacket(file,Array.from(tables.pbr.data.slice(id*stride,id*stride+16))));
    $('relief-depth-file').value='';
  });
  $('relief-material').replaceChildren(...Object.keys(ids).filter(n=>read('pbr',ids[n],5)===0&&read('pbr',ids[n],7)===1).sort().map(n=>new Option(materialLabel(n),n)));
  $('relief-material').value='white_plaster';
  for(const id of ['relief-mount','relief-width','relief-height'])$(id).onchange=action(()=>{
    const current=studioLighting.table.getState().relief;if(current)place(current.packet);
  });
  $('relief-clear').onclick=action(()=>{studioLighting.table.setRelief(null);$('relief-status').textContent='Relief removed.';});
}
async function refreshObjSubjects(selected='') {
  const response=await fetch('/api/obj_assets',{cache:'no-store'});
  if(!response.ok)throw new Error(`OBJ library HTTP ${response.status}`);
  let library;try{library=await response.json();}catch{throw new Error('OBJ library answer was not JSON');}
  if(!library||typeof library!=='object'||Array.isArray(library))throw new Error('OBJ library answer was empty');
  const {entries=[]}=library,select=$('obj-asset');select.textContent='';
  const empty=document.createElement('option');empty.value='';empty.textContent='Choose a supplied OBJ';select.append(empty);
  for(const item of entries) {
    const option=document.createElement('option');option.value=item.digest;
    option.textContent=`${item.name} (${item.visibility})`;select.append(option);
  }
  select.value=selected;return entries;
}
function sceneGeometry(channel='studio'){
  if(!importedSceneAsset)return null;
  const table=studioTableState(channel),bounds=studioRoomBounds(studioRoomScale(channel),tableFloorDrop(table));
  const placement=$('scene-placement').value;
  const width=Number($('scene-width').value);
  if(!Number.isFinite(width)||width<.05||width>8)throw new Error('Scene width must be 0.05–8 Studio units');
  const supportY=placement==='place'&&table.enabled?TABLE_TOP_Y:bounds.floorY;
  const key=JSON.stringify([importedSceneAsset.digest,width,supportY,FIXTURE_MAT_BASE]);
  if(sceneGeometryCache.has(key))return sceneGeometryCache.get(key);
  const result=importedSceneFaces(importedSceneAsset,{width,supportY,
    materialBase:FIXTURE_MAT_BASE+STUDIO_SCENE_MATERIAL_BASE});
  sceneGeometryCache.clear();sceneGeometryCache.set(key,result);return result;
}
function frameImportedScene(){
  if(!importedSceneAsset)return;
  const {center,radius:sceneRadius}=sceneGeometry().frame;
  const subject=studioSubjectTransform(false,'studio');
  const subjectPosition=studioDisplayedSubjectCenter(subject,rollState?.position??null);
  const radius=$('scene-placement').value==='place'?
    Math.max(sceneRadius,Math.hypot(...center.map((x,i)=>x-subjectPosition[i]))+subject.subjectRadius):sceneRadius;
  const framed={...subject,subjectRadius:radius,fovDegrees:photo.lensFov(subject.fovDegrees),focalLengthM:photo.lensFocalLength(subject.fovDegrees)};
  const nextDistance=studioFrameDistance(framed,Math.min(1,canvas.clientWidth/canvas.clientHeight),photo.lensMinimumFocus());
  freeCameraEye=null;$('studio-orbit-lock').checked=true;$('studio-camera-height').value='';
  studioOrbitTarget=[...center];distance=nextDistance;
  if(photographicCameraBinding.followUser)photo.focusLensAt(distance*subject.unitM);
  liveRay?.cameraChanged();
}
function updateSceneMaterialRows(){
  if(!tables)return;
  const previous=updateSceneMaterialRows.count||0;
  if(!importedSceneAsset&&!previous)return;
  const count=importedSceneAsset?importedSceneAsset.geometry.pbr.length/16:0;
  const pbr=importedSceneAsset?.geometry.pbr||[];
  const materialTerms=importedSceneAsset?.geometry.material_terms||[];
  const rows=FIXTURE_MAT_BASE+STUDIO_SCENE_MATERIAL_BASE+count;
  for(const table of Object.values(tables))table.ensureRows(rows);
  const base=FIXTURE_MAT_BASE+STUDIO_SCENE_MATERIAL_BASE;
  for(let i=0;i<Math.max(previous,count);i++){
    const p=base+i,ps=tables.pbr.table.floats_per_record,hs=tables.phong.table.floats_per_record,
      ts=tables.texstack.table.floats_per_record;
    tables.pbr.data.fill(0,p*ps,(p+1)*ps);
    if(i<count)tables.pbr.data.set(pbr.slice(i*16,i*16+16),p*ps);
    tables.phong.data.copyWithin(p*hs,ids.white_plaster*hs,(ids.white_plaster+1)*hs);
    if(i<count){
      if(hs<16)throw new Error('Imported MTL needs the 16-float Phong material row');
      const term=materialTerms[i]||{},h=p*hs;
      tables.phong.data.set(pbr.slice(i*16,i*16+3),h+4);
      if(Number.isFinite(term.ns))tables.phong.data[h+2]=term.ns;
      tables.phong.data.fill(0,h+8,h+16);
      for(const [key,offset,flag] of [['ks',8,11],['ka',12,15]]){
        if(Array.isArray(term[key])&&term[key].length===3&&term[key].every(Number.isFinite)){
          tables.phong.data.set(term[key],h+offset);
          tables.phong.data[h+flag]=1;
        }
      }
    }
    tables.texstack.data.fill(0,p*ts,(p+1)*ts);
    tables.texstack.data[p*ts]=-1;tables.texstack.data[p*ts+1]=-1;
    tables.texstack.data[p*ts+3]=-1;tables.texstack.data[p*ts+8]=1;
  }
  for(const table of [tables.pbr,tables.phong,tables.texstack])table.update();
  updateSceneMaterialRows.count=count;
}
function refreshSceneMesh(){
  if(!importedSceneAsset){dispose(importedSceneMesh);
    importedSceneMesh=null;importedSceneTransparentFaces=[];importedSceneKey='';sceneGlassKey=null;return;}
  const table=studioTableState('studio');
  const key=JSON.stringify([importedSceneAsset.digest,$('scene-placement').value,$('scene-width').value,
    table.enabled,tableFloorDrop(table),studioRoomScale(),!!studioRenderState("studio")?.blackFelt]);
  if(key===importedSceneKey)return;
  const geometry=sceneGeometry(),opaque=[],glass=[];
  // The black felt override (lighting racks) covers an imported scene: it sits outside the stage.
  const felt=studioBlackFeltMapper(studioBuilderLighting("studio"),
    {ids,fixtureMaterialBase:FIXTURE_MAT_BASE,pbr:{data:tables.pbr.data,stride:tables.pbr.table.floats_per_record}});
  const base=FIXTURE_MAT_BASE+STUDIO_SCENE_MATERIAL_BASE;
  for(const face of felt?felt.faces(geometry.faces):geometry.faces){
    if(felt&&face[3]===ids.black_felt){opaque.push(face);continue;}
    const row=face[3]-base,pbr=importedSceneAsset.geometry.pbr.slice(row*16,row*16+16);
    (isOpaquePreviewMaterial(pbr[5],pbr[7])?opaque:glass).push(face);
  }
  const nextOpaque=mesh(opaque);
  dispose(importedSceneMesh);
  importedSceneMesh=nextOpaque;importedSceneTransparentFaces=glass;
  importedSceneKey=key;sceneGlassKey=null;
}
function setupObjSubjects(run) {
  if(!$('obj-asset'))return;
  const importRun=(status,working,action)=>run(async()=>{
    status.textContent=working;
    try { await action(); }
    catch(error){status.textContent=error.message||String(error);throw error;}
  });
  const uploadObjAsset=async (payload,status)=>{
    const identityResponse=await fetch('/api/whoami',{cache:'no-store'});
    if(!identityResponse.ok)throw new Error(`Cannot check Studio upload access (HTTP ${identityResponse.status})`);
    const identity=await identityResponse.json();
    if(!identity.capabilities?.includes('studio_write'))
      throw new Error('Sign in with Studio write access to upload an OBJ or scene ZIP. Public library subjects remain available.');
    const obj=payload.obj instanceof Blob?payload.obj:new Blob([payload.obj]);
    const mtl=payload.mtl==null?null:payload.mtl instanceof Blob?payload.mtl:new Blob([payload.mtl]);
    const request=async (action,{token='',kind='',offset=0,body=null}={})=>{
      const response=await fetch('/api/obj_assets',{method:'POST',headers:{
        'X-Meowdoku-Marble':'1','X-OBJ-Upload-Action':action,
        ...(token?{'X-OBJ-Upload-Token':token}:{}),
        ...(kind?{'X-OBJ-Upload-Kind':kind,'X-OBJ-Upload-Offset':String(offset)}:{}),
        ...(body?{'Content-Type':typeof body==='string'?'application/json':'application/octet-stream'}:{})},
        ...(body?{body}:{})});
      if(!response.headers.get('content-type')?.toLowerCase().includes('application/json'))
        throw new Error(`OBJ upload HTTP ${response.status}: the server or proxy returned a non-JSON response`);
      const result=await response.json();
      if(!response.ok)throw new Error(result?.error||`OBJ upload HTTP ${response.status}`);
      if(!result||typeof result!=='object'||Array.isArray(result))throw new Error('OBJ upload answer was empty');
      return result;
    };
    const {token,chunkBytes}=await request('begin',{body:JSON.stringify({name:payload.name,objBytes:obj.size,mtlBytes:mtl?.size||0})});
    let finished=false;
    try {
      const total=obj.size+(mtl?.size||0);let sent=0;
      for(const [kind,source] of [['obj',obj],['mtl',mtl]])if(source)
        for(let offset=0;offset<source.size;offset+=chunkBytes){
          const end=Math.min(offset+chunkBytes,source.size);
          await request('append',{token,kind,offset,body:source.slice(offset,end)});
          sent+=end-offset;
          status.textContent=`Uploading ${payload.name}: ${Math.round(sent/total*100)}%`;
        }
      await request('finish',{token});
      status.textContent=`Parsing ${payload.name} in the existing Studio OBJ loader…`;
      for(;;){
        const outcome=await request('status',{token});
        if(outcome.status==='complete'){finished=true;return outcome.result;}
        if(outcome.status==='failed')throw new Error(outcome.error||'OBJ import failed');
        if(outcome.status!=='processing')throw new Error(`Unexpected OBJ import state: ${outcome.status}`);
        await new Promise(resolve=>setTimeout(resolve,1000));
      }
    } finally {
      if(!finished)void request('abort',{token}).catch(()=>{});
    }
  };
  const assertIdle=()=>{
    if(!$('photo-cancel').disabled||$('live-rays')?.checked||$('preview-engine').value==='particle')
      throw new Error('Finish the exposure and select the visual preview with live rays off before replacing the subject.');
  };
  const useSubject=async digest=>{
    assertIdle();if(!digest)throw new Error('Select an OBJ from your library');
    if(objectAutosave.dirty) {
      if(objectAutosave.enabled)await objectAutosave.flush();
      else if(!confirm('Replace the subject and discard unsaved edits? Save a version or file first to keep them.'))return false;
    }
    const before=objectSnapshotKey(captureObjectSnapshot()),asset=await ensureObjAsset(digest);
    assertIdle();if(before!==objectSnapshotKey(captureObjectSnapshot()))throw new Error('Subject changed while loading. Current edits kept.');
    const candidate={...readSubjectDesign(),'base-shape':'obj',source_asset:digest,material_mode:'studio-shell'};
    buildMarbleObjectGeometry(candidate,materialIdsForDesign(candidate,ids,{coated:coatedId,paintA:paintAId,paintB:paintBId}));
    suppliedSubjectAsset=digest;$('base-shape').value='obj';$('kind').value='clear';$('bubble-count').value='0';
    $('coverage').value='0';$('band-count').value='0';$('object-name').value=asset.name;
    opticalControls?.restore({});
    rebuild();syncMaterial();objectEdited();
    $('frame-marble').click();
    const omitted=asset.geometry.omitted_degenerate_triangles||0;
    const omittedNote=omitted?` ${omitted.toLocaleString()} zero-area source triangles omitted from render geometry.`:'';
    $('obj-import-status').textContent=`Loaded ${asset.name} as the Studio subject.${omittedNote}`;
    objectStatus(`Loaded ${asset.name}. Supplied geometry uses the Studio shell material override. Original file is unchanged; optical closure is checked at exposure. Mechanics are unavailable.${omittedNote}${asset.attribution ? ` Source credit and terms: ${asset.attribution}` : ""}`);
    return true;
  };
  $('obj-refresh').addEventListener('click',()=>run(refreshObjSubjects));
  $('obj-use').addEventListener('click',()=>importRun($('obj-import-status'),'Opening selected subject…',async()=>{
    if(!await useSubject($('obj-asset').value))$('obj-import-status').textContent='Subject selection cancelled.';
  }));
  $('obj-upload').addEventListener('click',()=>importRun($('obj-import-status'),'Reading and uploading OBJ…',async()=>{
    assertIdle();
    const file=$('obj-file').files[0],mtl=$('obj-mtl').files[0];
    if(!file)throw new Error('Choose an OBJ file');
    const result=await uploadObjAsset({name:file.name,obj:file,mtl},$('obj-import-status'));
    await refreshObjSubjects(result.digest);
    if(await useSubject(result.digest))$('obj-import-status').textContent='OBJ uploaded. '+$('obj-import-status').textContent;
    else $('obj-import-status').textContent='OBJ uploaded; subject selection cancelled.';
  }));
  $('scene-zip').addEventListener('change',()=>importRun($('scene-status'),'Reading scene ZIP…',async()=>{
    const file=$('scene-zip').files[0];if(!file)return;
    sceneArchive=await readObjSceneArchive(await file.arrayBuffer());
    const select=$('scene-variant');select.replaceChildren(...sceneArchive.map((item,index)=>new Option(item.name,String(index))));
    select.value=String(Math.max(0,sceneArchive.findIndex(item=>item.name==='CornellBox-Original')));
    select.disabled=false;$('scene-open').disabled=false;
    $('scene-status').textContent=`${sceneArchive.length} complete OBJ scene${sceneArchive.length===1?'':'s'} found. Choose one archive edition.`;
  }));
  $('scene-open').addEventListener('click',()=>importRun($('scene-status'),'Uploading and opening selected scene…',async()=>{
    assertIdle();const selected=sceneArchive?.[Number($('scene-variant').value)];
    if(!selected)throw new Error('Choose a scene from the ZIP');
    const result=await uploadObjAsset({name:selected.name,obj:selected.obj,mtl:selected.mtl},$('scene-status'));
    const asset=await ensureObjAsset(result.digest);
    importedSceneAsset=asset;sceneGeometryCache.clear();updateSceneMaterialRows();importedSceneKey='';refreshSceneMesh();
    frameImportedScene();
    photo.sceneChanged();liveRay?.sceneChanged();studioSceneRevision++;
    $('scene-clear').disabled=false;
    $('scene-status').textContent=`Opened ${selected.name}: ${asset.geometry.material_names.length} original materials, ${asset.geometry.material_ids.length} triangles.${asset.geometry.omitted_degenerate_triangles?` ${asset.geometry.omitted_degenerate_triangles.toLocaleString()} zero-area source triangles omitted from render geometry.`:''} Source saved privately.`;
  }));
  $('scene-clear').addEventListener('click',()=>run(()=>{
    assertIdle();importedSceneAsset=null;updateSceneMaterialRows();sceneGeometryCache.clear();refreshSceneMesh();photo.sceneChanged();liveRay?.sceneChanged();studioSceneRevision++;
    $('scene-clear').disabled=true;$('scene-status').textContent='Imported scene removed from this view.';
    $('frame-marble').click();
  }));
  for(const id of ['scene-placement','scene-width'])$(id).addEventListener('change',()=>{
    if(!importedSceneAsset)return;
    try{frameImportedScene();}
    catch(error){$('scene-status').textContent=error.message||String(error);}
  });
  run(refreshObjSubjects);
}
function repartitionExterior(force=false) {
  if(!lastGeometry)return;
  const previewOutside=phongExteriorFaces(),gemCut=$("phong-gem-cut")?.value!=="off";
  tagSubjectResponseFaces(lastGeometry,lightField?.responseInformationRequested===true);
  if(tableOpaque) rebuildTable();
  const classes=new Map();
  for(const face of [...lastGeometry.interior,...lastGeometry.glass]) if(!classes.has(face[3])) {
    const id=face[3],transmission=read("pbr",id,5),opacity=read("pbr",id,7);
    classes.set(id,isOpaquePreviewMaterial(transmission,opacity));
  }
  if(!force&&classes.size===exteriorClass.size&&[...classes].every(([id,value])=>exteriorClass.get(id)===value))return;
  exteriorClass=classes;
  dispose(interior);dispose(glass);dispose(glassOpaque);
  const opaque=[],transparent=[],insideOpaque=[];
  if(!gemCut)for(const face of phongInterior(lastGeometry)) (classes.get(face[3])?insideOpaque:transparent).push(face);
  for(const face of previewOutside) (classes.get(face[3])?opaque:transparent).push(face);
  interior=mesh(insideOpaque);glassOpaque=mesh(opaque);glass=transparentMesh(transparent);
  marbleTransparentFaces=transparent; sceneGlassKey=null;
}
const idFor = (layer) => layer.startsWith("ribbon:") ? ids[ribbonMaterialNames[Number(layer.split(":")[1])]] : layer === "enamel" ? coatedId : layer === "paintA" ? paintAId : layer === "paintB" ? paintBId :
  ids[$({glass:"shell",eye:"eye",accent:"accent",confetti:"confetti-material",mark:"mark-material"}[layer]).value];
const slot = (table, id, offset) => id * tables[table].table.floats_per_record + offset;
const read = (table, id, offset) => tables[table].data[slot(table,id,offset)];
const write = (table, id, offset, value) => { tables[table].data[slot(table,id,offset)] = value; tables[table].update(); };
const selectedSceneGroup=()=>/^(stage|room):/.exec($("layer").value)?.[1];
const selected = () => selectedSceneGroup()?Number($("layer").value.split(':')[1]):idFor($("layer").value);
const sceneEditedMaterials=new Set();
function captureSceneMaterialEdits() {
  return {version:1,materials:[...sceneEditedMaterials].map(name=>({name,
    tables:Object.fromEntries(Object.entries(tables).map(([key,t])=>[key,{stride:t.table.floats_per_record,
      data:Array.from(t.data.slice(ids[name]*t.table.floats_per_record,(ids[name]+1)*t.table.floats_per_record))}])),
    ...(opticalControls?.sceneRecord(ids[name])?{optical:opticalControls.sceneRecord(ids[name])}:{})}))};
}
function restoreSceneMaterialEdits(value) {
  if(value===undefined)return; // Historical lighting profiles never owned material edits.
  const valid=validateSceneMaterialEdits(value,Object.keys(ids));
  // Validate every actual buffer stride before committing any row.
  for(const m of valid.materials)for(const [name,row] of Object.entries(m.tables))
    if(row.stride!==tables[name].table.floats_per_record)throw new Error(`Shared ${name} material stride changed.`);
  for(const name of sceneEditedMaterials)for(const t of Object.values(tables)) {
    const first=ids[name]*t.table.floats_per_record;t.data.set(t.original.slice(first,first+t.table.floats_per_record),first);
  }
  sceneEditedMaterials.clear();
  for(const m of valid.materials) {sceneEditedMaterials.add(m.name);for(const [name,row]of Object.entries(m.tables))tables[name].data.set(row.data,ids[m.name]*row.stride);}
  for(const t of Object.values(tables))t.update();
  opticalControls?.restoreSceneRecords(valid.materials.filter(m=>m.optical).map(m=>({...m.optical,material:ids[m.name]})));
  syncMaterial();rebuildTable();objectEdited();
}
function markSceneMaterialEdited() {
  if(!selectedSceneGroup())return;
  const name=Object.keys(ids).find(name=>ids[name]===selected());if(name)sceneEditedMaterials.add(name);
  studioLighting?.invalidateRenderState();photo.sceneChanged();liveRay?.sceneChanged();
}
function refreshSceneMaterialTargets() {
  const layer=$("layer"),chosen=layer.value;
  for(const group of layer.querySelectorAll('optgroup[data-scene-materials]'))group.remove();
  const roles=computeFixtureRoles(studioSubjectTransform(false,"exposure").subjectCenter,"exposure").fixtureRoles;
  const targets={stage:[...tableFaces("exposure"),...programmerFaces("exposure"),...lightStandFacesForStudio("exposure",roles)],
    room:[...checkerboardFaces("exposure"),...backdropRollFaces("exposure"),...backdropSupportFacesForStudio("exposure"),...goboFaces("exposure"),...shopLightFacesForStudio("exposure")]};
  for(const [name,faces]of Object.entries(targets)) {
    const group=document.createElement('optgroup');group.dataset.sceneMaterials=name;group.label=name==='stage'?'Product stage materials':'Remaining room materials';
    for(const id of [...new Set(faces.map(f=>f[3]))]) {
      const material=Object.keys(ids).find(name=>ids[name]===id);if(!material)continue;
      const option=document.createElement('option');option.value=`${name}:${id}`;option.textContent=materialLabel(material);group.append(option);
    }
    layer.append(group);
  }
  if(Array.from(layer.options).some(o=>o.value===chosen))layer.value=chosen;else layer.value='glass';
}
function refreshRibbonMaterialTargets() {
  const layer=$("layer"),chosen=layer.value;
  layer.querySelector('optgroup[data-ribbon-materials]')?.remove();
  if(lastGeometry?.ribbons?.length) {
    const group=document.createElement('optgroup');group.dataset.ribbonMaterials='1';group.label='Ribbons';
    lastGeometry.ribbons.forEach((_,i)=>{const option=document.createElement('option');
      option.value=`ribbon:${i}`;option.textContent=`Ribbon ${i+1}`;group.append(option);});
    layer.append(group);
  }
  layer.value=Array.from(layer.options).some(o=>o.value===chosen)?chosen:'glass';
}
function makeRibbonIndependent() {
  const layer=$("layer").value;if(!layer.startsWith('ribbon:'))return;
  const i=Number(layer.split(':')[1]),name=`ribbon_${i+1}`,source=ids[ribbonMaterialNames[i]],target=ids[name];
  if(source===target)return;
  if(!Number.isInteger(target))throw new Error('Ribbon authoring rows are missing from the exported material library.');
  for(const table of Object.values(tables)) {const f=table.table.floats_per_record;
    table.data.set(table.data.slice(source*f,(source+1)*f),target*f);table.update();}
  ribbonMaterialNames[i]=name;rebuild();objectEdited();
}
function copyCoating() {
  for (const table of Object.values(tables)) {
    const f=table.table.floats_per_record, source=idFor("glass")*f;
    table.data.set(table.data.subarray(source,source+f),coatedId*f); table.update();
  }
  if (+$("coverage").value > 0) {
    write("enamel",coatedId,0,Math.max(300,read("enamel",coatedId,0)));
  }
}
function copyPaint() {
  for (const table of Object.values(tables)) {
    const f=table.table.floats_per_record, source=ids.ceramic_porcelain*f;
    for (const id of [paintAId,paintBId]) table.data.set(table.data.subarray(source,source+f),id*f);
    table.update();
  }
  for (const [id,color] of [[paintAId,$("paint-a-color").value],[paintBId,$("paint-b-color").value]]) {
    rgb(color).forEach((v,k)=>{tables.pbr.data[slot("pbr",id,k)]=v;});
    write("pbr",id,5,0); write("pbr",id,7,1);
  }
}
function reportMass(geometry) {
  // Other material/geometry controls can reach this while a radius is being
  // retyped. Keep the prior physical result until the real radius is valid.
  if (!syncSubjectSizeControls()) return;
  if(geometry.imported) {
    lastMass=importedMechanics();rollProps=lastMass;resetRoll();
    $("mass-report").textContent='Supplied OBJ geometry. Mass and inertia are unavailable; closure and mechanical volume have not been certified.';
    $("roll-status").textContent='Roll unavailable: imported mesh mechanics have not been certified';
    return;
  }
  const densityByRole={shell:+$("shell-density").value,eye:+$("eye-density").value,
    accent:+$("accent-density").value,confetti:+$("confetti-density").value,enamel:+$("enamel-density").value,
    mark:+$("mark-density").value};
  const result=marbleMass(geometry,{radiusM:+$("radius-mm").value/1000,densityByRole,
    enamelMaterial:coatedId,enamelThicknessM:read("enamel",coatedId,0)*1e-9});
  lastMass=result;
  rollProps=result; resetRoll();
  const tensor=result.inertiaKgM2.map((row)=>row.map((x)=>x.toExponential(3)).join("  ")).join("\n");
  const moments=result.principalMoments.map((p,i)=>`I${i+1} ${p.momentKgM2.toExponential(3)} kg·m² on (${p.axis.map((x)=>x.toFixed(2)).join(", ")})`).join("\n");
  const grouped=new Map();
  for(const c of result.components) {const g=grouped.get(c.name)||{count:0,massKg:0,volumeM3:0};
    g.count++;g.massKg+=c.massKg;g.volumeM3+=c.volumeM3;grouped.set(c.name,g);}
  const components=[...grouped].map(([name,c])=>`${name} ×${c.count}: ${(c.massKg*1000).toFixed(3)} g / ${(c.volumeM3*1e9).toFixed(2)} mm³`).join("\n");
  $("mass-report").style.whiteSpace="pre-line";
  $("mass-report").textContent=`${result.massExact?"Calculated":"Estimated"} mass ${(result.massKg*1000).toFixed(3)} g · center of mass (${result.centerM.map((x)=>(x*1000).toFixed(2)).join(", ")}) mm\nPrincipal moments of inertia:\n${moments}\nFull inertia tensor (kg·m²):\n${tensor}\n${components}\n${result.mechanicsNote}`;
  $("roll-status").textContent=result.validForRoll?"Locked · release to roll on the calculated inertia tensor":`Roll unavailable: ${result.mechanicsNote}`;
}
// Pure (no WebGL calls) face builder for the room's floor+wall+ceiling,
// shared by the Phong frame() draw loop AND the ray-traced photo bridge
// below -- the real room, not a placeholder checker target standing in
// for it. Each surface has its own independently picked material(s): a
// pattern (solid/checker) plus material A/B, instead of one shared
// hardcoded pair -- so wall, ceiling, and floor can each be isolated
// (e.g. dead matte black) to judge a glass subject's own colour without
// the room's own reflections dominating the photo.
function studioRenderState(channel="studio") { return studioLighting?.renderState?.(channel) ?? null; }
let opticalScanDisplayPose=null;
function studioControlValue(id, channel="studio") {
  const state=studioRenderState(channel);
  return state ? state.controls[id] : $(id)?.type==="checkbox" ? $(id).checked : $(id)?.value;
}
// Capture actual page values; the shared builders do not read controls.
function studioBuilderLighting(channel="studio") {
  const lighting=studioRenderState(channel)??{
    controls:Object.fromEntries(LIGHTING_PROFILE_FIELDS.map(id=>[id,studioControlValue(id,channel)])),
    poses:studioLighting?.poses?.getState?.(),backdrops:studioLighting?.backdrops?.getState(),
    fixtureSizes:studioLighting?.fixtureSizes?.getState(),lightTools:studioLighting?.lightTools?.getState(),
    table:studioTableState(channel),scale:studioLighting?.scale?.getState()??defaultStudioScale(),
    gobos:studioLighting?.gobos?.getState(),lightStands:studioLighting?.lightStands?.getState(),shopLights:shopLightState(channel),
    opticsStation:studioLighting?.optics?.getState(),
  };
  if(channel!=="studio"||!opticalScanDisplayPose)return lighting;
  return {...lighting,
    opticsStation:opticsGimbalScanPose(lighting.opticsStation,
      opticalScanDisplayPose.jointYaw,opticalScanDisplayPose.jointPitch),
    poses:opticalScanDisplayPose.tableAims?.length?withManualLightingAims(
      lighting.poses,STUDIO_LIGHTS.map(light=>light.id),opticalScanDisplayPose.tableAims):lighting.poses};
}
// The light-table parts engine_toy exports (studio_parts.py), keyed by catalogue key.
let opticsParts=new Map();
let studioProgrammerMachine=null;
let displayedOpticsEmitters=[];
let nativeBeamPending='',nativeBeamReady='',nativeBeamReadyScene='',nativeBeamRetryAt=0,nativeBeamSegments=[];
const nativeBeamSceneKey=()=>JSON.stringify([studioSceneRevision,objectKey,studioMarbleInWorld(),
  studioLighting?.optics?.getSelectedModelId?.()??'',
  displayedOpticsEmitters.map(({id,position,direction,materialId})=>[
    id,position,direction,Array.from(tables.pbr.data.slice(materialId*16+8,materialId*16+11))])]);
const nativeBeamSweep=()=>Math.floor(performance.now()/5000);
async function studioNativeBeamPacket({rayBudget,seed,maxBounces,sphereCoverage='mesh',useMeasured=true,
    stationOverride,lightAims,recordSourcePose=false}){
  const poseOverride=lightAims===undefined?undefined:withManualLightingAims(
    studioBuilderLighting('studio').poses,STUDIO_LIGHTS.map(light=>light.id),lightAims);
  const builder=studioBuilderOptions('studio',false,stationOverride,poseOverride),lighting=builder.lighting,table=lighting.table;
  const fixture=buildStudioPhotoFixtures({...builder,rayOriginM:OBJECT_CENTER,
    shopEmissionProfiles,channel:'studio',includeOpticsReceiverCandidates:true,
    getOpticalRecord:id=>opticalControls?.sceneRecord(id)});
  const solved=await resolveStudioElectricalFixture(fixture,{
    station:lighting.opticsStation,catalogue:opticsParts,
    bounds:studioRoomBounds(Number(lighting.controls['room-scale']),tableFloorDrop(table)),
    table,unitM:builder.subject.unitM,rayOriginM:OBJECT_CENTER});
  const modelId=useMeasured?studioLighting?.optics?.getSelectedModelId?.():'';
  let prepared,digest=null;
  if(modelId){
    digest=await saveObject();
    prepared=savedObjectSnapshot;
    if(!prepared||prepared.digest!==digest)throw Error('Saved calibration object is unavailable');
    sphereCoverage='exact';
  }else prepared=await prepareObjectSnapshot(captureObjectSnapshot());
  const center=builder.subject.subjectCenter.map((v,i)=>OBJECT_CENTER[i]+v*builder.subject.unitM);
  return packMarblePhoto(prepared.geometry,digest,{
    ...(modelId?{opticalModelId:modelId}:{objectSnapshot:prepared.value}),
    fixtures:studioFixtureWithEmissiveIds(solved),object_center_m:center,
    object_rotation:builder.subject.subjectRotation,gimbal_pose:builder.subject.gimbalPose,
    camera:studioPhotoCamera(false,{usePhotoCamera:false}).camera,cameraVisible:false,
    surfaceTransport:'studio-pbr-mixture-v1',cameraEstimator:'native-t5',
    participatingMedium:studioParticipatingMedium(false,'studio'),
    ...(recordSourcePose?{sourcePose:{schema:'studio-source-pose-v1',
      lighting_poses:lighting.poses,optics_station:lighting.opticsStation}}:{}),
    sphereCoverage,
    emitterSampling:{version:1,ray_budget:rayBudget,seed,refresh_each_sweep:false},
    maxBounces,bounceMode:'manual',seconds:.1,exposureSubsteps:1});
}
async function updateNativeBeams(){
  if(opticalScanDisplayPose)return;
  const sceneKey=nativeBeamSceneKey(),sweep=nativeBeamSweep(),key=JSON.stringify([sceneKey,sweep]);
  if(key===nativeBeamReady||nativeBeamPending||performance.now()<nativeBeamRetryAt||
     $('live-rays')?.checked||!displayedOpticsEmitters.length||!lastStudioFrame||
     lastStudioFrame.engine!=='visual')return;
  nativeBeamPending=key;
  try{
    const packet=await studioNativeBeamPacket({rayBudget:2048,seed:(42+sweep)%2147483648,maxBounces:8});
    const response=await fetch('/api/studio/native_beams',{method:'POST',credentials:'same-origin',
      headers:{'Content-Type':'application/octet-stream',
        'X-Studio-Subject-Present':studioMarbleInWorld()?'true':'false'},body:packet});
    const result=await response.json();
    if(!response.ok||result.ok!==true||result.version!==1||!Array.isArray(result.segments))
      throw Error(result.error||'Native Studio beam transport failed');
    if(sceneKey===nativeBeamSceneKey()){
      nativeBeamSegments=result.segments;nativeBeamReady=key;nativeBeamReadyScene=sceneKey;
    }
  }catch(error){
    nativeBeamRetryAt=performance.now()+2000;
    const status=$('optics-status');if(status)status.textContent=`Native laser paths: ${error.message}`;
  }finally{nativeBeamPending='';}
}
async function loadGimbalOpticalTransform(){
  const digest=await saveObject();
  const response=await fetch(`/api/studio/optical_transform/${digest}`,{cache:'no-store',credentials:'same-origin'});
  const result=await response.json();
  if(!response.ok)throw Error(result.error||`Archive load HTTP ${response.status}`);
  return result;
}
async function scanGimbalOpticalTransform(pose){
  if(!studioMarbleInWorld()||!studioSubjectTransform(false,'studio').gimbalPose)
    throw Error('Seat the saved object in its powered Machine gimbal first');
  const stationOverride=pose===undefined?undefined:opticsGimbalScanPose(
    opticsStationState('studio'),pose.jointYaw,pose.jointPitch);
  await saveObject();
  const seed=crypto.getRandomValues(new Uint32Array(1))[0]&0x7fffffff;
  const coverage=photoGeometryPolicy(document).sphereCoverage;
  const packet=await studioNativeBeamPacket({rayBudget:8192,seed,maxBounces:16,sphereCoverage:coverage,
    useMeasured:false,stationOverride,lightAims:pose?.tableAims,recordSourcePose:true});
  const response=await fetch('/api/studio/optical_transform/scan',{method:'POST',credentials:'same-origin',
    headers:{'Content-Type':'application/octet-stream','X-Studio-Subject-Present':'true'},
    body:packet,signal:AbortSignal.timeout(100000)});
  const result=await response.json();
  if(!response.ok||result.ok!==true||!result.archive_run)
    throw Error(result.error||`Native scan HTTP ${response.status}`);
  return result;
}
async function previewGimbalOpticalScanPose(pose){
  opticalScanDisplayPose=pose;
  nativeBeamSegments=[];
  rebuildTable();
  // Let the existing Studio frame draw this exact Machine pose before its native scan starts.
  await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
}
function finishGimbalOpticalScanPreview(){
  if(!opticalScanDisplayPose)return;
  opticalScanDisplayPose=null;
  nativeBeamSegments=[];nativeBeamReady='';nativeBeamReadyScene='';
  rebuildTable();
}
async function fitGimbalOpticalTransform(runs,knotWavelengthsNm){
  const digest=await saveObject();
  const response=await fetch('/api/studio/optical_transform/fit',{
    method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({object_digest:digest,runs,knot_wavelengths_nm:knotWavelengthsNm}),
    signal:AbortSignal.timeout(125000)});
  const result=await response.json();
  if(!response.ok||result.ok!==true||!result.model)
    throw Error(result.error||`Native fit HTTP ${response.status}`);
  return result.model;
}
async function buildGimbalPointKernel(runs,settings){
  const digest=await saveObject();
  const response=await fetch('/api/studio/optical_transform/build',{
    method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({object_digest:digest,runs,...settings}),
    signal:AbortSignal.timeout(125000)});
  const result=await response.json();
  if(!response.ok||result.ok!==true||!result.model)
    throw Error(result.error||`Native point model HTTP ${response.status}`);
  return result.model;
}
async function validateGimbalPointKernel(modelId,holdoutRun){
  const digest=await saveObject();
  const response=await fetch('/api/studio/optical_transform/point_validate',{
    method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({object_digest:digest,model_id:modelId,holdout_run:holdoutRun}),
    signal:AbortSignal.timeout(125000)});
  const result=await response.json();
  if(!response.ok||result.schema!=='studio-point-model-heldout-v1')
    throw Error(result.error||`Native held-out validation HTTP ${response.status}`);
  return result;
}
function opticsStationState(channel="studio") {
  const station=studioRenderState(channel)?.opticsStation??studioLighting?.optics?.getState();
  return channel==="studio"&&opticalScanDisplayPose?opticsGimbalScanPose(station,
    opticalScanDisplayPose.jointYaw,opticalScanDisplayPose.jointPitch):station;
}
function fieldSceneKey({saved=false}={}) {
  if($("preview-engine").value!=="visual"||$("preview-motion").value!=="off"||!$("inertia-lock").checked||
      rollState?.orientation.some((v,i)=>v!==[1,0,0,0][i])||rollState?.position.some(v=>v!==0))
    throw Error("Use the static, unrolled Studio pose to receive its ray field.");
  if(!studioLighting||!lastGeometry)throw Error("Studio scene is not ready.");
  if(saved&&(!savedObjectSnapshot||savedObjectSnapshot.authoringKey!==objectKey||
      savedObjectSnapshot.authoringKey!==objectSnapshotKey(captureObjectSnapshot())))
    throw Error("Save the current object before receiving its field.");
  const a=studioBuilderLighting("exposure"),b=studioBuilderLighting("studio");
  // Ignore only authoring metadata, not resolved geometry or materials. The
  // strength records store both channels, so compare their actual rig too.
  const normalize=value=>Array.isArray(value)?value.map(normalize):value&&typeof value==="object"?
    Object.fromEntries(Object.keys(value).filter(k=>k!=="roomOverrides").sort().map(k=>[k,normalize(value[k])])):value;
  const profile=value=>JSON.stringify(normalize(value));
  if(profile(a)!==profile(b)||profile(computeFixtureRoles(undefined,"exposure"))!==profile(computeFixtureRoles(undefined,"studio")))
    throw Error("Link Room B to Exposure A; their different scenes cannot share a field.");
  const subject=studioSubjectTransform(saved,"exposure"),current=studioSubjectTransform(false,"studio");
  if(profile(subject)!==profile(current))throw Error("The displayed subject size differs from the captured ray scene.");
  return JSON.stringify([objectKey,profile(a),studioLighting.strengths.getSolo("exposure"),
    yaw,pitch,distance,subject.unitM,subject.subjectCenter,
    ...(lightField?.responseInformationRequested===true?[studioPhotoCamera(saved,{usePhotoCamera:false}).camera,photo.filmResponse()]:[])]);
}
let fieldMaterialProjection=null;
function fieldMaterialRows() {
  const data=new Float32Array(tables.pbr.data),stride=tables.pbr.table.floats_per_record;
  const {roleColor,roleStrength}=computeFixtureRoles(undefined,"studio");
  writeStudioFixtureRows(data,stride,FIXTURE_MAT_BASE,roleColor,roleStrength);
  writeShopLightEmitterRows(data,stride,FIXTURE_MAT_BASE+STUDIO_FIXED_MATERIAL_ROWS,shopLightState("studio"),{profiles:shopEmissionProfiles});
  writeOpticsEmitterRows(data,stride,FIXTURE_MAT_BASE+STUDIO_OPTICS_MATERIAL_BASE,opticsStationState("studio"),opticsParts,shopEmissionProfiles,ids);
  // Lookup identity follows the same opt-in projection used by saved/ray
  // snapshots. Never install these projected rows in the preview material
  // texture. Keep raw rows too: edits hidden by that projection still stale a
  // received field. Geometry membership is inspected only on a cache miss.
  const previous=fieldMaterialProjection;
  if(!previous||previous.key!==objectKey||previous.revision!==studioSceneRevision||previous.geometry!==lastGeometry||previous.stride!==stride||
      previous.data.length!==data.length||data.some((v,i)=>!Object.is(v,previous.data[i]))) {
    const design=readSubjectDesign(),optical=opticalControls?.capture(lastGeometry);
    const pbr={data:Array.from(data),stride};
    if(optical) {
      prepareOpticalSnapshot({design:{...design,optical_authoring:optical},materials:{tables:{pbr}},
        physical:{'radius-mm':Number($('radius-mm').value)}},lastGeometry,ids[design.shell]);
    }
    fieldMaterialProjection={key:objectKey,revision:studioSceneRevision,geometry:lastGeometry,stride,data,
      lookupData:new Float32Array(pbr.data)};
  }
  return {data,stride,lookupData:fieldMaterialProjection.lookupData};
}
function studioBuilderOptions(channel="studio",saved=false,stationOverride,poseOverride) {
  const current=studioBuilderLighting(channel);
  const lighting=stationOverride===undefined&&poseOverride===undefined?current:{...current,
    opticsStation:stationOverride??current.opticsStation,poses:poseOverride??current.poses};
  const preview=channel==='studio'||(fabricMotion&&
    JSON.stringify(lighting.backdrops?.[fabricMotion.index])===JSON.stringify(studioLighting?.backdrops?.getState()?.[fabricMotion.index])&&
    JSON.stringify(lighting.table)===JSON.stringify(studioTableState('studio'))&&
    Number(lighting.controls['backdrop-layers'])===Number(studioControlValue('backdrop-layers','studio')));
  const scene=sceneGeometry(channel);
  return {lighting,subject:studioSubjectTransform(saved,channel,stationOverride),
    geometrySubject:studioSubjectTransform(false,channel,stationOverride),
    materials:{ids,fixtureMaterialBase:FIXTURE_MAT_BASE,pbr:{data:tables.pbr.data,stride:tables.pbr.table.floats_per_record}},
    fabricPositions:preview?fabricPositions:undefined,opticsParts,programmerMachine:studioProgrammerMachine,
    importedScene:scene?{...scene,digest:importedSceneAsset.digest,mode:$('scene-placement').value}:null};
}
function studioRoomScale(channel="studio") { return Number(studioControlValue("room-scale",channel) || 3); }
function studioTableState(channel="studio") { return studioRenderState(channel)?.table ?? studioLighting?.table?.getState() ?? defaultStudioTable(); }
function studioFloorDrop(channel="studio") { return tableFloorDrop(studioTableState(channel)); }
function activateStageProgrammerKey(key) {
  if(typeof key==='object'){
    const slider=$(`lighting-rack-${key.bus}-dimmer`);slider.value=String(key.level);
    slider.dispatchEvent(new Event('input',{bubbles:true}));return;
  }
  if(key==='flash'){$('camera-trigger-fire').click();return;}
  if(key==='all-out'){$('lighting-rack-all-out').click();return;}
  if(key==='shop'){
    const slider=$('lighting-rack-shop-dimmer');slider.value='0.15';
    slider.dispatchEvent(new Event('input',{bubbles:true}));return;
  }
  $('stage-programmer-open').click();
}
async function sendStudioPoseMixer(station){
  const mixer=station.poseMixer;
  if(!mixer?.enabled)return {signals:[],cables:{lengths_m:{}}};
  if(!studioControlValue('stage-programmer-enabled','studio'))
    throw Error('Turn on the stage programmer to send Machine pose signals');
  const table=studioTableState(),bounds=studioRoomBounds(studioRoomScale(),studioFloorDrop());
  const unitM=studioSubjectTransform(false,'studio').unitM;
  const placed=opticsPlacements(station,opticsParts,{bounds,table,unitM});
  const supply=placed.find(item=>item.part.part==='bench-supply');
  if(!supply)throw Error('Place and enable one bench supply for the pose mixer');
  const targets=[mixer.gimbal,mixer.post].filter(Boolean).map(id=>placed.find(item=>item.part.id===id));
  if(!targets.length||targets.some(item=>!item))
    throw Error('Connect an enabled gimbal or post to the pose mixer');
  const programmer=stageProgrammerLayout(bounds,table);
  const request={version:1,knobs:mixer.knobs,
    programmer_at_m:[programmer.x,programmer.top,programmer.z].map(value=>value*unitM),
    parts:[supply,...targets].map(item=>({id:item.part.id,part:item.part.part,
      at_m:item.origin.map(value=>value*unitM),rotation:item.rotation,
      ...(item.part.part==='bench-supply'?{output_enabled:item.part.level>0}:{})}))};
  const response=await fetch('/api/studio/pose_mixer',{method:'POST',credentials:'same-origin',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(request),signal:AbortSignal.timeout(30000)});
  const result=await response.json();
  if(!response.ok||result.version!==1||!Array.isArray(result.signals)||!result.cables)
    throw Error(result.error||`Machine pose mixer HTTP ${response.status}`);
  return result;
}
function mountStageProgrammer() {
  const dialog=$('stage-programmer'),rack=studioLighting.rackControls.element,mixer=$('camera-trigger-grid');
  const pose=$('optics-pose-mixer'),poseSlot=document.createElement('div');
  poseSlot.id='stage-programmer-pose';dialog.querySelector('#stage-programmer-controls').append(poseSlot);
  const rackHome=document.createComment('stage programmer rack home'),mixerHome=document.createComment('stage programmer mixer home'),poseHome=document.createComment('stage programmer pose home');
  rack.after(rackHome);mixer.after(mixerHome);pose.after(poseHome);
  const close=()=>{if(dialog.open)dialog.close();};
  $('stage-programmer-open').addEventListener('click',()=>{
    $('stage-programmer-rack').append(rack);$('stage-programmer-mixer').append(mixer);poseSlot.append(pose);
    mixer.open=true;dialog.showModal();
  });
  $('stage-programmer-close').addEventListener('click',close);
  dialog.addEventListener('close',()=>{rackHome.before(rack);mixerHome.before(mixer);poseHome.before(pose);});
}
function studioSubjectTransform(saved = false, channel = saved ? "exposure" : "studio", stationOverride) {
  const radiusMm = saved && savedPhotoRadius !== null ? savedPhotoRadius * 1000 : Number($("radius-mm").value);
  const table=studioTableState(channel);
  const transform=studioScaleTransform(studioRenderState(channel)?.scale ?? studioLighting?.scale?.getState() ?? defaultStudioScale(),radiusMm,table.enabled,table.relief);
  transform.subjectRotation=[[1,0,0],[0,1,0],[0,0,1]];
  const station=stationOverride===undefined?opticsStationState(channel):stationOverride;
  if(station&&opticsParts.size){
    const seat=opticsSubjectSeat(station,opticsParts,{bounds:studioRoomBounds(studioRoomScale(channel),studioFloorDrop(channel)),table,unitM:transform.unitM});
    if(seat){transform.subjectCenter=seat.center;transform.subjectRotation=seat.rotation;
      transform.gimbalPose=seat.gimbalPose;}
  }
  return transform;
}
function studioPreviewSubjectTransform() {
  try {lastPreviewSubjectTransform = studioSubjectTransform();}
  catch { /* A partially typed number must not stop the animation loop. */ }
  return lastPreviewSubjectTransform;
}
function syncSubjectSizeControls() {
  let valid = true;
  try {
    const radiusMm = Number($("radius-mm").value);
    studioSubjectTransform();
    $("radius-mm").setCustomValidity?.("");
    $("marble-scale-slider").value = String(sliderFromRadius(radiusMm));
    $("marble-scale-out").textContent = `${(radiusMm * 2).toFixed(2)} mm diameter`;
    studioPreviewSubjectTransform();
  } catch (error) {
    valid = false;
    $("radius-mm").setCustomValidity?.(error.message);
    $("marble-scale-out").textContent = `${error.message}. Preview holds the last valid size.`;
    $("mass-report").textContent = "Mass and inertia are waiting for a valid marble radius.";
  }
  studioLighting?.scale?.sync();
  return valid;
}
function studioPhotoScale(saved = true) {
  return studioSubjectTransform(saved, "exposure").unitM;
}
function studioPhotoSubjectCenter(saved = true,channel='exposure') {
  const transform = studioSubjectTransform(saved, channel);
  return OBJECT_CENTER.map((v,i) => v + transform.subjectCenter[i] * transform.unitM);
}
function studioActivePhotoTarget(transform,channel='exposure') {
  const marble=OBJECT_CENTER.map((v,i)=>v+transform.subjectCenter[i]*transform.unitM);
  if(!activeStudioObjectId?.startsWith('studio/optics/')||!opticsParts.size)return marble;
  const id=activeStudioObjectId.slice('studio/optics/'.length);
  const lighting=studioBuilderLighting(channel),station=lighting.opticsStation;
  if(!station?.parts?.some(part=>part.id===id&&part.enabled))return marble;
  const table=lighting.table,bounds=studioRoomBounds(Number(lighting.controls['room-scale']),tableFloorDrop(table));
  const placed=opticsPlacements(station,opticsParts,{bounds,table,unitM:transform.unitM})
    .find(item=>item.part.id===id);
  return placed?opticsPlacementCenter(placed).map((v,i)=>OBJECT_CENTER[i]+v*transform.unitM):marble;
}
function studioPhotoCamera(saved = true,{usePhotoCamera=true,channel='exposure'}={}) {
  // A saved Exposure stays independent of unfinished Studio radius/profile edits.
  const photoTransform=studioSubjectTransform(saved,channel);
  const linked=linkedPhotoOrbit({yaw,pitch,distance,photoTransform});
  const target=studioActivePhotoTarget(photoTransform,channel);
  const offset=target.map((v,i)=>v-linked.camera.target_m[i]);
  linked.camera.eye_m=linked.camera.eye_m.map((v,i)=>v+offset[i]);
  linked.camera.target_m=target;
  if(cameraEyeView||studioWalker?.active||freeCameraEye || $('studio-camera-height')?.value){
    const pose=studioWalker?.active?studioWalker.pose():controlledStudioPose(photoTransform.subjectCenter);
    const poseUnit=cameraEyeView?studioSubjectTransform(false,'studio').unitM:photoTransform.unitM;
    for(const [name,point] of [['eye_m',pose.eye],['target_m',pose.target]])
      linked.camera[name]=point.map((v,i)=>OBJECT_CENTER[i]+v*poseUnit);
  }
  const scene=usePhotoCamera?photographicCameraBinding.resolve(linked):linked;
  scene.camera = photo.applyLensCamera(scene.camera);
  // White balance is a camera field (colour audit step 9): as shot is the default and not written.
  if($('photo-white-balance')?.value==='reference')scene.camera={...scene.camera,white_balance:'reference'};
  return scene;
}
function updateCameraTripod(){
  // A visitor below edit tier is refused the housing endpoint (authz require_tier edit); that holds for the
  // session, so stop asking and take the overlay off the canvas instead of leaving a refusal over the stage.
  if(!tripodCameraSeeded||cameraEyeView||cameraTripodRefused)return;
  const camera=studioPhotoCamera(false).camera;
  const unitM=studioSubjectTransform(false,'studio').unitM;
  const bounds=studioRoomBounds(studioRoomScale(),studioFloorDrop());
  const requestCamera={eye_m:camera.eye_m,target_m:camera.target_m,
    aperture_radius_m:camera.aperture_radius_m??.005,
    aperture_blades:camera.aperture_blades??0,
    aperture_rotation_radians:camera.aperture_rotation_radians??0,
    optical_mode:camera.optical_mode??'analytical',
    focus_distance_m:camera.focus_distance_m,
    lens_selection:camera.lens_selection??null,
    compound_zoom:camera.compound_zoom,
    compound_glass:camera.compound_glass};
  const key=JSON.stringify([requestCamera,unitM,bounds]);
  if(key===cameraTripodKey||key===cameraTripodRequest)return;
  dispose(cameraTripodMesh);cameraTripodMesh=null;cameraTripodFaces=[];cameraTripodTransparentFaces=[];
  cameraTripodKey='';sceneGlassKey=null;
  cameraTripodRequest=key;cameraTripodStatus.textContent='Building native camera housing and tripod.';cameraTripodStatus.hidden=cameraTripodRefused;
  void (async()=>{
    const response=await fetch('/api/marble_camera/housing',{method:'POST',credentials:'same-origin',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({camera:requestCamera})});
    if(response.status===401||response.status===403){
      cameraTripodRefused=true;cameraTripodRequest='';cameraTripodStatus.hidden=true;return;}
    if(!response.ok){let detail=null;try{detail=(await response.json()).error;}catch{}
      throw Error(detail||`Camera geometry HTTP ${response.status}`);}
    const source=await response.json();
    if(cameraTripodRequest!==key)return;
    const mount=cameraMountGeometry({camera:source.camera,unitM,originM:OBJECT_CENTER,
      floorY:bounds.floorY,bounds,material:ids.metal_silver,housingSource:source});
    if(!mount.attached)throw Error(mount.reason);
    const housing=cameraHousingPreviewFaces({housingSource:source,unitM,originM:OBJECT_CENTER,
      material:ids.black_matte_paint,glassMaterial:ids.marble_clear_glass});
    cameraTripodTransparentFaces=housing.filter(face=>face[3]===ids.marble_clear_glass);
    const opaqueHousing=housing.filter(face=>face[3]!==ids.marble_clear_glass);
    cameraTripodFaces=[...housing,...mount.faces];cameraTripodMesh=mesh([...opaqueHousing,...mount.faces]);
    sceneGlassKey=null;
    // Success needs no banner over the view: the housing and tripod are drawn. The output stays in the DOM, and the
    // next rebuild or failure shows it again.
    cameraTripodKey=key;cameraTripodStatus.textContent='Tripod camera ready.';cameraTripodStatus.hidden=true;
    studioSceneRevision++;
  })().catch(error=>{if(cameraTripodRequest===key){cameraTripodStatus.textContent='Tripod geometry unavailable: '+error.message;cameraTripodStatus.hidden=cameraTripodRefused;}});
}
function framePhotographicCamera() {
  const saved=$("photo-auto-snapshot")?.checked===false,subject=studioSubjectTransform(saved,"exposure");
  const current=studioPhotoCamera(saved).camera,delta=current.eye_m.map((v,i)=>v-current.target_m[i]);
  const radius=Math.hypot(...delta),photoYaw=Math.atan2(-delta[0],delta[2]),photoPitch=Math.asin(delta[1]/radius);
  const nextDistance=studioFrameDistance({...subject,fovDegrees:photo.lensFov(subject.fovDegrees),focalLengthM:photo.lensFocalLength(subject.fovDegrees)},1,photo.lensMinimumFocus());
  photo.focusLensAt(nextDistance*subject.unitM);
  const scene=photoCameraFromStudio(photoYaw,photoPitch,nextDistance,subject.unitM,subject.fovDegrees,subject.subjectCenter);
  scene.camera=photo.applyLensCamera(scene.camera);
  if(cameraEyeView){
    const unitM=studioSubjectTransform(false,'studio').unitM;
    const stagePoint=point=>point.map((v,i)=>(v-OBJECT_CENTER[i])/unitM);
    const eye=stagePoint(scene.camera.eye_m),target=stagePoint(scene.camera.target_m);
    const delta=eye.map((v,i)=>v-target[i]);
    cameraOrbitTarget=target;distance=Math.hypot(...delta);
    yaw=Math.atan2(-delta[0],delta[2]);pitch=Math.asin(delta[1]/distance);
    freeCameraEye=cameraAimMode==='free'?eye:null;
  }
  return scene;
}
function responsePartCallback(prefix,onPart) {
  if(lightField?.responseInformationRequested!==true)return onPart;
  return part=>{tagPartResponseFaces(part,`${prefix}/${part.id}`,true);onPart?.(part);};
}
function tableFaces(channel="studio",onPart) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).tableFaces(responsePartCallback('table',onPart));
}
function programmerFaces(channel="studio",onPart) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).programmerFaces(responsePartCallback('programmer',onPart));
}
function goboFaces(channel="studio",onPart) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).goboFaces(responsePartCallback('gobo',onPart));
}
function opticsFaces(channel="studio",onPart) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).opticsFaces(responsePartCallback('optics',onPart));
}
function studioWalkScene(){
  const parts=[],collect=prefix=>part=>parts.push({...part,id:`${prefix}/${part.id}`});
  tableFaces('studio',collect('table'));
  programmerFaces('studio',collect('programmer'));
  goboFaces('studio',collect('gobo'));
  opticsFaces('studio',collect('optics'));
  shopLightFacesForStudio('studio',collect('shop'));
  if(cameraTripodFaces.length)parts.push({id:'camera/tripod',faces:cameraTripodFaces});
  const subject=studioSubjectTransform(false,'studio');
  const bounds=studioRoomBounds(studioRoomScale(),studioFloorDrop()),table=studioTableState();
  const station=opticsStationState(),placed=opticsParts.size?opticsPlacements(station,opticsParts,{bounds,table,unitM:subject.unitM}):[];
  const lightTargets=computeFixtureRoles(subject.subjectCenter,'studio').fixtureRoles.map((role,index)=>({
    kind:'studio',id:STUDIO_LIGHTS[index].id,label:STUDIO_LIGHTS[index].label,
    center:role.pos,radius:Math.max(role.radius??0,role.halfW??0,role.halfH??0,.14/subject.unitM)}));
  for(const part of parts.filter(item=>item.id.startsWith('shop/')&&item.construction==='ceiling-shop-fixture')){
    const points=part.faces.flatMap(face=>face.slice(0,3));
    if(points.length){
      const low=[0,1,2].map(i=>Math.min(...points.map(point=>point[i])));
      const high=[0,1,2].map(i=>Math.max(...points.map(point=>point[i])));
      lightTargets.push({kind:'shop',id:part.id.slice(5),label:`Ceiling light ${part.id.slice(5)}`,
        center:low.map((value,i)=>(value+high[i])/2),
        radius:Math.max(...high.map((value,i)=>(value-low[i])/2))});
    }
  }
  for(const placedPart of placed)if(placedPart.entry.emitterBody>=0)
    lightTargets.push({kind:'laser',id:placedPart.part.id,label:placedPart.entry.label,
      center:opticsPlacementCenter(placedPart),radius:opticsPlacementRadius(placedPart)});
  return {bounds,
    table,unitM:subject.unitM,parts,subject,lightTargets,
    objectIds:['studio/subject',...station.parts.map(part=>`studio/optics/${part.id}`)],
    target:activeStudioObject(subject,studioDisplayedSubjectCenter(subject,rollState?.position??null))?.center??subject.subjectCenter,
    player:studioPlayerRecord,objects:[
      {identity:'studio/subject',label:'Marble',center:subject.subjectCenter,
        semantic_owner:'studio',source_container:'studio/optics/subject-gimbal',placement:{custody:'placed'}},
      ...placed.map(({part,entry,origin})=>({identity:`studio/optics/${part.id}`,label:entry.label,center:origin,
        semantic_owner:'studio',source_container:part.support==='part'?`studio/optics/${part.mount}`:`studio/${part.support}`,
        placement:{custody:'placed'}})),
    ]};
}
function rememberStudioAssembly(){
  if(!studioInventory)return;
  for(const part of studioLighting.optics.getState().parts)if(part.enabled&&
      studioInventory.world.get(`studio/optics/${part.id}`)?.placement.custody==='inventory')
    studioLighting.optics.updatePart(part.id,{enabled:false});
  if(!studioAssemblyStore)return;
  const station=studioLighting.optics.getState(),stationKey=JSON.stringify(station);
  if(stationKey!==studioAssemblyStationKey){
    const scene=studioWalkScene();studioInventory.syncObjects(scene.objects,scene.objectIds);
    studioAssemblyStationKey=stationKey;
  }
  const key=JSON.stringify({station,player:studioInventory.snapshot()});
  if(key===studioAssemblySavedKey)return;
  studioAssemblyStore.save(station,studioInventory);
  studioAssemblySavedKey=key;
}
let studioLightContext=null;
const studioLightHotLevels=new Map();
function closeStudioLightContext(){studioLightContext?.remove();studioLightContext=null;}
function studioWalkObjects(scene){
  return focusableStudioObjects(scene.subject,studioDisplayedSubjectCenter(scene.subject,rollState?.position??null))
    .map(object=>object.placed?{...object,center:opticsPlacementCenter(object.placed)}:object);
}
function selectStudioWalkObject({pose,scene}){
  const direction=pose.target.map((v,i)=>v-pose.eye[i]);
  const objects=studioWalkObjects(scene).map(object=>{
    const delta=object.center.map((v,i)=>v-pose.eye[i]);
    const along=delta.reduce((sum,v,i)=>sum+v*direction[i],0);
    const miss=Math.hypot(...delta.map((v,i)=>v-along*direction[i]));
    return {...object,along,miss};
  }).filter(object=>object.along>0&&object.along<1.5/scene.unitM&&
    object.miss<Math.max(object.placed?opticsPlacementRadius(object.placed):scene.subject.subjectRadius,.12/scene.unitM))
    .sort((a,b)=>a.miss-b.miss||a.along-b.along);
  if(!objects.length)return false;
  activeStudioObjectId=objects[0].id;studioSelectionCleared=false;activeStudioRegionIndex=0;
  activeObjectSelect.value=activeStudioObjectId;
  $('studio-inventory-status').textContent=`Selected ${objects[0].label} · Tab cycles its action regions`;
  studioWalker?.refresh();return true;
}
function cycleStudioWalkRegion(pose,scene){
  const objects=studioWalkObjects(scene).map(object=>({object,
    distance:Math.hypot(...object.center.map((v,i)=>v-pose.eye[i]))}))
    .filter(item=>item.distance<2/scene.unitM).sort((a,b)=>a.distance-b.distance);
  if(!objects.length)return false;
  const object=objects[0].object;
  if(activeStudioObjectId!==object.id){activeStudioObjectId=object.id;activeStudioRegionIndex=0;}
  else activeStudioRegionIndex++;
  studioSelectionCleared=false;activeObjectSelect.value=object.id;
  const ports=object.placed?.entry.ports??[];
  const regions=[{label:'Body',center:object.center},...ports.map(port=>({
    label:port.port_role??port.identity??'Machine port',
    center:opticsWorldPoint(object.placed,port.position,port.part)}))];
  activeStudioRegionIndex%=regions.length;
  const region=regions[activeStudioRegionIndex];
  $('studio-inventory-status').textContent=`${object.label} · ${region.label} (${activeStudioRegionIndex+1}/${regions.length})`;
  studioWalker?.refresh();return true;
}
function openStudioLightContext(target){
  closeStudioLightContext();
  const stage=canvas.closest('.stage'),menu=document.createElement('section');
  menu.className='studio-light-context';menu.setAttribute('role','dialog');
  menu.setAttribute('aria-label',`${target.label} controls`);
  Object.assign(menu.style,{position:'absolute',top:'4.5rem',right:'.75rem',zIndex:'12',
    width:'min(18rem,calc(100% - 1.5rem))',maxHeight:'calc(100% - 5rem)',overflow:'auto',
    padding:'.8rem',background:'#101b29',color:'#f5f7fb',border:'1px solid #78a7ba',
    borderRadius:'.6rem',boxShadow:'0 .5rem 1.5rem #000a'});
  const add=(tag,text)=>{const node=document.createElement(tag);node.textContent=text;menu.append(node);return node;};
  const title=add('strong',target.label);title.style.display='block';
  const close=add('button','Close');close.type='button';close.addEventListener('click',closeStudioLightContext);
  const stageLight=target.kind==='studio'?STUDIO_LIGHTS.find(light=>light.id===target.id):null;
  let source=stageLight?$(stageLight.strengthId):target.kind==='shop'?
    $(`shop-light-input-${target.id}-dimmer`):$(`optics-${target.id}-level-pot`);
  if(!source){add('p','This fixture has no available light control.');stage.append(menu);studioLightContext=menu;return;}
  const high=stageLight?(studioLightHotLevels.get(target.id)??(Number(source.value)>0?
    Number(source.value):Number(source.defaultValue)>0?Number(source.defaultValue):1)):1;
  if(stageLight)studioLightHotLevels.set(target.id,high);
  const value=()=>Number(source.value),write=next=>{
    source=$(source.id)??source;
    source.value=String(Math.min(Number(source.max),Math.max(Number(source.min),next)));
    source.dispatchEvent(new Event(stageLight||target.kind==='laser'?'input':'change',{bubbles:true}));
  };
  const cycle=add('button','Cycle: Off → low hot → high hot');cycle.type='button';
  cycle.addEventListener('click',()=>{
    const current=value(),hot=stageLight?high:1;
    const enabled=target.kind==='shop'?$(`shop-light-input-${target.id}-enabled`):null;
    if(enabled&&!enabled.checked){enabled.checked=true;enabled.dispatchEvent(new Event('change',{bubbles:true}));}
    write(current<=0?hot*.35:current<hot*.7?hot:0);
    dimmer.value=source.value;readout.textContent=source.value;
  });
  const dimmerLabel=add('label',target.kind==='studio'?'Fixture intensity':'Fixture dimmer');
  dimmerLabel.style.display='block';
  const dimmer=document.createElement('input');dimmer.type='range';
  dimmer.min=source.min;dimmer.max=source.max;dimmer.step=source.step||'any';dimmer.value=source.value;
  dimmer.style.width='100%';dimmerLabel.append(dimmer);
  const readout=document.createElement('output');readout.textContent=source.value;dimmerLabel.append(readout);
  dimmer.addEventListener('input',()=>{write(Number(dimmer.value));readout.textContent=source.value;});
  if(stageLight){
    for(const tool of studioLighting.lightTools.getState().attachments.filter(item=>item.lightId===target.id)){
      const remove=add('button',`Remove ${tool.kind}`);remove.type='button';
      remove.addEventListener('click',()=>{const control=$(`light-tool-remove-${tool.id}`);
        if(control){control.click();openStudioLightContext(target);}});
    }
    const attach=$(`light-tool-attach-${target.id}`);
    for(const option of [...(attach?.options??[])].filter(item=>item.value)){
      const button=add('button',`Attach ${option.textContent.toLowerCase()}`);button.type='button';
      button.addEventListener('click',()=>{attach.value=option.value;
        attach.dispatchEvent(new Event('change',{bubbles:true}));openStudioLightContext(target);});
    }
  }
  if(target.kind==='laser'){
    const pickup=add('button','Pick up laser');pickup.type='button';
    pickup.addEventListener('click',()=>{closeStudioLightContext();studioWalker?.use({skipLightMenu:true});});
  }
  const detailed=add('button','Open full fixture controls');detailed.type='button';
  detailed.addEventListener('click',()=>{
    const control=stageLight?$(`fixture-head-${target.id}`):target.kind==='shop'?
      $(`shop-light-fixture-${target.id}`):$(`optics-${target.id}-level`);
    if(control){for(let parent=control.parentElement;parent;parent=parent.parentElement)
      if(parent.tagName==='DETAILS')parent.open=true;
      control.scrollIntoView({block:'center'});control.focus?.();}
    closeStudioLightContext();
  });
  menu.addEventListener('keydown',event=>{if(event.key==='Escape'){
    event.preventDefault();event.stopPropagation();closeStudioLightContext();}},true);
  stage.append(menu);studioLightContext=menu;studioWalker?.releaseForContextMenu();close.focus();
}
function useStudioSceneObject({pose,inventory,scene,skipLightMenu=false}){
  const status=$('studio-inventory-status'),say=text=>{status.textContent=text;return true;};
  const reach=1.15/scene.unitM,forward=pose.target.map((v,i)=>v-pose.eye[i]);
  const length=Math.hypot(...forward)||1,direction=forward.map(v=>v/length);
  const aimed=(center,radius)=>{
    const delta=center.map((v,i)=>v-pose.eye[i]),along=delta.reduce((sum,v,i)=>sum+v*direction[i],0);
    const miss=Math.hypot(...delta.map((v,i)=>v-along*direction[i]));
    return along>0&&along<reach&&miss<Math.max(radius,.14/scene.unitM);
  };
  const marble=inventory.objectFor('studio/subject');
  const selected=inventory.selected();
  const station=opticsStationState();
  if(!selected&&!skipLightMenu){
    const target=scene.lightTargets?.filter(light=>aimed(light.center,light.radius))
      .sort((a,b)=>Math.hypot(...a.center.map((value,i)=>value-pose.eye[i]))-
                   Math.hypot(...b.center.map((value,i)=>value-pose.eye[i])))[0];
    if(target){openStudioLightContext(target);return say(`Adjusting ${target.label}`);}
  }
  if(selected?.entity?.startsWith('studio/optics/')){
    const mounted=opticsPlacements(station,opticsParts,{bounds:scene.bounds,table:scene.table,unitM:scene.unitM});
    const partId=selected.entity.slice('studio/optics/'.length);
    const heldPart=station.parts.find(part=>part.id===partId);
    const mountTargets=mounted.flatMap(holder=>holder.entry.ports
      .filter(port=>OPTICS_MOUNT_ROLES.includes(port.port_role))
      .filter(port=>heldPart?.part!=='gimbal-mount'||port.port_role!=='payload-seat')
      .map(port=>{
        const center=opticsWorldPoint(holder,port.position,port.part);
        const delta=center.map((v,i)=>v-pose.eye[i]);
        const along=delta.reduce((sum,v,i)=>sum+v*direction[i],0);
        const miss=Math.hypot(...delta.map((v,i)=>v-along*direction[i]));
        return {holder,port,center,miss,along};
      }))
      .filter(({port,center})=>aimed(center,port.radius_m/scene.unitM))
      .sort((a,b)=>a.miss-b.miss||a.along-b.along);
    for(const {holder,center} of mountTargets){
      if(holder.part.id===partId)return say('A Machine part cannot mount itself');
      if(holder.part.id==='subject-gimbal'&&marble.placement.custody==='placed')
        return say('Pick up the marble before mounting a Machine part in its gimbal');
      if(station.parts.some(part=>part.enabled&&part.support==='part'&&part.mount===holder.part.id))
        return say('That Machine mount is occupied; remove its mounted part first');
      if(!studioLighting.optics.updatePart(partId,{enabled:true,support:'part',mount:holder.part.id,x:0,z:0}))
        return say('The Machine graph rejected that mounting');
      inventory.place(selected.entity,center,`studio/optics/${holder.part.id}`);
      activeStudioObjectId=selected.entity;
      return say(`Mounted ${selected.name} on ${holder.part.id} · aim at it and press E to remove it`);
    }
    if(!scene.table.enabled)return say('Turn on the product table before placing the Machine part');
    const travel=(TABLE_TOP_Y-pose.eye[1])/direction[1];
    if(!(travel>0&&travel<reach))return say('Aim at the product table within reach to place the Machine part');
    const point=pose.eye.map((v,i)=>v+direction[i]*travel);
    const pitchMm=Number($('studio-table-grid-pitch')?.value)||25.4;
    const part=station.parts.find(p=>p.id===partId);
    const entry=opticsParts.get(part?.part);
    if(!entry)return say('The selected Machine part is missing from the current catalogue');
    let x,z;try{[x,z]=snapOpticsFootprint(point[0],point[2],entry,part.yaw,
      {table:scene.table,unitMm:scene.unitM*1000,pitchMm,mode:snapModeSelect.value});}
    catch(error){return say(error.message);}
    if(!studioLighting.optics.updatePart(partId,{enabled:true,support:'table',mount:null,x,z}))
      return say('The optics station rejected that placement');
    inventory.place(selected.entity,[x,TABLE_TOP_Y,z],'studio/table');
    activeStudioObjectId=selected.entity;
    return say(`Placed ${selected.name} on the Plan grid at X ${x.toFixed(2)}, Z ${z.toFixed(2)}`);
  }
  if(selected?.entity===marble.identity){
    if(station.parts.some(part=>part.enabled&&part.support==='part'&&part.mount==='subject-gimbal'))
      return say('Remove the mounted Machine part before seating the marble');
    const seat=opticsSubjectSeat(station,opticsParts,{bounds:scene.bounds,table:scene.table,unitM:scene.unitM});
    if(!seat||!aimed(seat.center,Math.max(seat.radiusM/scene.unitM,.15/scene.unitM)))
      return say('Aim at the subject gimbal within reach to seat the marble');
    inventory.place(marble.identity,seat.center,'studio/optics/subject-gimbal');
    studioLighting.optics.refresh();
    studioSceneRevision++;photo.sceneChanged();liveRay?.sceneChanged();
    return say('Seated marble in the gimbal · its identity and material are preserved');
  }
  if(marble.placement.custody==='placed'&&aimed(scene.subject.subjectCenter,scene.subject.subjectRadius)){
    if(!inventory.take(marble.identity))return say('No Living Map inventory slot is free');
    studioLighting.optics.refresh();
    studioSceneRevision++;photo.sceneChanged();liveRay?.pendingSave('Marble in player inventory; place it before tracing');
    return say(`Picked up marble · inventory slot ${inventory.hotbar.active_slot} · E seats it in the gimbal`);
  }
  for(const part of station.parts.filter(part=>part.enabled)){
    const identity=`studio/optics/${part.id}`,object=inventory.world.get(identity);
    if(!object||object.placement.custody!=='placed')continue;
    if(part.id==='subject-gimbal'&&marble.placement.custody==='placed')continue;
    if(station.parts.some(child=>child.enabled&&child.support==='part'&&child.mount===part.id))continue;
    const faces=scene.parts.filter(item=>item.id===`optics/${part.id}`||item.id.startsWith(`optics/${part.id}/`))
      .flatMap(item=>item.faces);
    if(!faces.length)continue;
    const points=faces.flatMap(face=>face.slice(0,3));
    const low=[0,1,2].map(i=>Math.min(...points.map(p=>p[i]))),high=[0,1,2].map(i=>Math.max(...points.map(p=>p[i])));
    const center=low.map((v,i)=>(v+high[i])/2),radius=Math.hypot(...high.map((v,i)=>(v-low[i])/2));
    if(!aimed(center,radius))continue;
    if(!inventory.take(identity))return say('No Living Map inventory slot is free');
    if(!studioLighting.optics.updatePart(part.id,{enabled:false})){
      inventory.place(identity,object.center,object.source_container);
      return say('The optics station rejected that pickup');
    }
    return say(`Picked up ${object.label} · inventory slot ${inventory.hotbar.active_slot} · E places it on the Plan grid`);
  }
  return say('Aim at a Machine part or marble within reach · E uses the selected inventory slot');
}
function lightStandFacesForStudio(channel="studio",fixtureRoles,onPart) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).lightStandFaces(fixtureRoles,responsePartCallback('stand',onPart));
}
function backdropSupportFacesForStudio(channel="studio",onPart) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).backdropHolderFaces(responsePartCallback('backdrop-holder',onPart));
}
function rebuildStandMeshes(fixtureRoles) {
  const state=studioRenderState("studio")?.lightStands??studioLighting?.lightStands?.getState();
  const material=state?.enabled?ids[state.material]:undefined;
  const key=JSON.stringify([state,fixtureRoles,studioRoomScale(),studioFloorDrop(),studioSubjectTransform(false).unitM,!!studioRenderState("studio")?.blackFelt,
    studioRenderState("studio")?.backdrops??studioLighting?.backdrops?.getState(),
    ["backdrop-layers","backdrop-material","backdrop-sweep"].map(id=>studioControlValue(id)),
    material===undefined?null:[read("pbr",material,5),read("pbr",material,7)]]);
  if(key===standMeshKey)return;
  const opaque=[],transparent=[];
  for(const face of [...withSceneCategory(lightStandFacesForStudio("studio",fixtureRoles),STUDIO_SCENE_PART_GROUP.lightStand),
    ...withSceneCategory(backdropSupportFacesForStudio("studio"),STUDIO_SCENE_PART_GROUP.backdropHolder)])
    (isOpaquePreviewMaterial(read("pbr",face[3],5),read("pbr",face[3],7))?opaque:transparent).push(face);
  dispose(standOpaque);dispose(standGlass);standOpaque=mesh(opaque);standGlass=transparentMesh(transparent);
  standTransparentFaces=transparent;standMeshKey=key;sceneGlassKey=null;
}
let shopEmissionProfiles;
function shopLightState(channel="studio") {
  return studioRenderState(channel)?.shopLights??studioLighting?.shopLights?.state();
}
function shopLightGeometryForStudio(channel="studio") {
  const geometry=createStudioSceneGeometry(studioBuilderOptions(channel)).shopLightGeometry();
  if(lightField?.responseInformationRequested===true)for(const part of geometry.parts)
    tagPartResponseFaces(part,`shop/${part.id}`,true);
  return geometry;
}
function shopLightFacesForStudio(channel="studio",onPart) {
  const geometry=shopLightGeometryForStudio(channel);
  for(const part of geometry.parts)onPart?.(part);
  return geometry.faces;
}
function rebuildShopMeshes() {
  const state=shopLightState(),materials=[state?.backingMaterial,state?.topMaterial].map(name=>ids[name]);
  const key=JSON.stringify([state,studioRenderState()?.lightingRacks,studioRoomScale(),studioFloorDrop(),studioSubjectTransform(false).unitM,
    materials.map(id=>id===undefined?null:[read("pbr",id,5),read("pbr",id,7)])]);
  if(key===shopMeshKey)return shopGeometry;
  const geometry=shopLightGeometryForStudio(),opaque=[],transparent=[];
  for(const face of withSceneCategory(geometry.faces,STUDIO_SCENE_PART_GROUP.shopLight))
    (isOpaquePreviewMaterial(read("pbr",face[3],5),read("pbr",face[3],7))?opaque:transparent).push(face);
  dispose(shopOpaque);dispose(shopGlass);shopOpaque=mesh(opaque);shopGlass=transparentMesh(transparent);
  shopTransparentFaces=transparent;shopMeshKey=key;shopGeometry=geometry;sceneGlassKey=null;
  return geometry;
}
function rebuildTable() {
  // The gobo front has its own canonical material row; populate it before
  // opaque/transparent partitioning, not only when the next frame starts.
  writeOpticsEmitterRows(tables.pbr.data,tables.pbr.table.floats_per_record,
    FIXTURE_MAT_BASE+STUDIO_OPTICS_MATERIAL_BASE,opticsStationState('studio'),
    opticsParts,shopEmissionProfiles,ids);
  tables.pbr.update();
  const r=studioTableState('studio').relief;
  if(r){
    writeReliefRows({data:tables.pbr.data,stride:tables.pbr.table.floats_per_record},FIXTURE_MAT_BASE+STUDIO_RELIEF_MATERIAL_BASE,r);
    tables.pbr.update();
  }
  const opaque=[],nextTransparentFaces=[];
  // Free-standing gobos share the existing furniture partition and world-space
  // glass sort, including when their front and back use different materials.
  const table=[];
  tableFaces("studio",part=>{
    for(const face of withSceneCategory(part.faces,STUDIO_SCENE_PART_GROUP.table)) {
      face.tabletop=part.id==="slab";
      if(face.tabletop)face.previewDepthCategory='table';
      table.push(face);
    }
  });
  const opticsScene=createStudioSceneGeometry(studioBuilderOptions('studio'));
  const nextOpticsEmitters=opticsScene.opticsGeometry().emitters;
  for(const face of [...table,
    ...withSceneCategory(programmerFaces(),STUDIO_SCENE_PART_GROUP.programmer),
    ...withSceneCategory(goboFaces(),STUDIO_SCENE_PART_GROUP.gobo),
    ...withSceneCategory(opticsScene.opticsFaces(responsePartCallback('optics')),STUDIO_SCENE_PART_GROUP.optics),
    ...withSceneCategory(opticsScene.opticsGeometry().presentationFaces,STUDIO_SCENE_PART_GROUP.optics)])
    (isOpaquePreviewMaterial(read("pbr",face[3],5),read("pbr",face[3],7))?opaque:nextTransparentFaces).push(face);
  const nextOpaque=mesh(opaque);
  dispose(tableOpaque);tableOpaque=nextOpaque;
  tableTransparentFaces=nextTransparentFaces;
  displayedOpticsEmitters=nextOpticsEmitters;
  sceneGlassKey=null;
}
// Furniture and subject glass share one world-space triangle sort. Drawing a
// whole transparent table before/after the marble is wrong at oblique views.
// Cache geometry until the subject transform or one of those meshes changes.
function transparentSet(model,includeSubject=true) {
  const key=Array.from(model).join(",")+':'+includeSubject+':'+cameraTripodKey+':'+cameraEyeView;
  if(sceneGlassKey!==key) {
    const normal=n=>{
      const p=[model[0]*n[0]+model[4]*n[1]+model[8]*n[2],model[1]*n[0]+model[5]*n[1]+model[9]*n[2],
        model[2]*n[0]+model[6]*n[1]+model[10]*n[2]];
      return p.map(v=>v/Math.hypot(...p));
    };
    const faces=(includeSubject?marbleTransparentFaces:[]).map(face=>{
      const [a,b,c,id,ns,gid=0]=face;
      return copyResponseIdentity(face,[transformPoint(model,a),transformPoint(model,b),transformPoint(model,c),id,ns.map(normal),gid]);
    });
    const replacing=!!importedSceneAsset&&$('scene-placement').value==='replace';
    dispose(sceneGlass);sceneGlass=transparentMesh([
      ...(!replacing?tableTransparentFaces:[]),...(!replacing?standTransparentFaces:[]),
      ...(!replacing?shopTransparentFaces:[]),
      ...(!replacing&&!cameraEyeView?cameraTripodTransparentFaces:[]),
      ...withSceneCategory(importedSceneTransparentFaces,'room'),
      ...withSceneCategory(faces,'subject')]);sceneGlassKey=key;
  }
  return sceneGlass;
}
function checkerboardFaces(channel="studio",onSurface) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).roomFaces(responsePartCallback('room',onSurface));
}
function checkerboard() { return mesh(checkerboardFaces()); }
// A real backdrop roll: a stack of flat material panels mounted just in
// front of the wall, narrower by default and independently sized, set
// slightly further forward by `step` (just enough to clear the previous
// layer, not enough to look detached) -- the classic studio technique of
// stacking seamless paper/gel layers so each edge reads as a visible
// colour-change border around the subject. "Sweep" drapes the whole stack
// down across the wall/floor bevel and out along the floor, like a real
// cyclorama, instead of hanging as a flat vertical sheet.
function backdropRollFaces(channel="studio",onPart) {
  return createStudioSceneGeometry(studioBuilderOptions(channel)).backdropRollFaces(responsePartCallback('backdrop',onPart));
}
function backdropRoll() { return mesh(backdropRollFaces()); }
function fabricStatus(message){const output=$('fabric-motion-status');if(output)output.textContent=message;}
async function fabricRequest(body){
  const response=await fetch('/api/studio/fabric',{method:'POST',headers:{'Content-Type':'application/json'},
    credentials:'same-origin',body:JSON.stringify(body)});
  let result;try{result=await response.json();}catch{if(response.ok)throw Error('fabric service answer was not JSON');result={};}
  if(!response.ok)throw Error(result?.error||`fabric service ${response.status}`);
  if(!result||typeof result!=='object'||Array.isArray(result))throw Error('fabric service answer was empty');
  return result;
}
async function stopFabricMotion(){
  const old=fabricMotion;fabricMotion=null;fabricPositions=[];
  $('fabric-motion-pause').disabled=true;$('fabric-motion-stop').disabled=true;
  if(old)try{await fabricRequest({action:'stop',token:old.token});}catch(error){fabricStatus(error.message);}
}
function fabricSource(index,layer,layers){
  const options=studioBuilderOptions(),lighting=options.lighting,table=lighting.table;
  const bounds=studioRoomBounds(Number(lighting.controls['room-scale']),tableFloorDrop(table));
  let source=null;
  backdropFaces({count:index+1,material:lighting.controls['backdrop-material'],
    sweep:false,layers:layers.map((item,i)=>i===index?{...item,surfaceBehavior:'cardstock'}:item),
    wallZ:bounds.backZ,floorY:bounds.floorY,table},ids,part=>{
      if(part.id===`layer-${index}-wall`)source=part.faces;
    });
  if(!source||source.length!==2)throw Error('Fabric needs a rectangular backdrop wall');
  const wall=fabricWallMesh(source,{side:layer.fabricGridSide??9});
  return layer.fabricPose==='table'?fabricTableDrapePose(wall,table):
    lighting.controls['backdrop-sweep']?fabricCycloramaPose(wall,{floorY:bounds.floorY}):wall;
}
async function pollFabricMotion(session){
  while(fabricMotion===session){
    try{
      const response=await fetch(`/api/studio/fabric?token=${encodeURIComponent(session.token)}`,{credentials:'same-origin'});
      let state;try{state=await response.json();}catch{if(response.ok)throw Error('fabric service answer was not JSON');state={};}
      if(!response.ok)throw Error(state?.error||`fabric service ${response.status}`);
      if(!state||typeof state!=='object'||Array.isArray(state))throw Error('fabric service answer was empty');
      if(!state.running){fabricStatus('Native fabric row stopped.');break;}
      if(state.frame&&state.frame.frame!==session.frame){
        session.frame=state.frame.frame;
        fabricPositions[session.index]=state.frame.positions;
        dispose(backdropMesh);backdropMesh=backdropRoll();
        fabricStatus(`Nodus fabric frame ${session.frame} · ${state.frozen?'paused':'reacting'}`);
      }
    }catch(error){fabricStatus(`Fabric stream: ${error.message}`);break;}
    await new Promise(resolve=>setTimeout(resolve,100));
  }
}
async function startFabricMotion(){
  if(fabricMotion)await stopFabricMotion();
  try{
    const active=studioBuilderLighting('studio');
    const layers=active.backdrops,count=Number(active.controls['backdrop-layers']);
    const index=layers.findIndex((layer,i)=>i<count&&layer.surfaceBehavior==='fabric');
    if(index<0)throw Error('Select a fabric backdrop layer first');
    const mesh=fabricSource(index,layers[index],layers);
    const packed=fabricLayerRowConfiguration(mesh,layers[index],{identity:1});
    const started=await fabricRequest({action:'start',side:mesh.columns,
      configuration:Array.from(packed.data),
      backend:$('fabric-compute-backend').value,
      substeps:Number($('fabric-substeps').value),
      gpuTargetMs:Number($('fabric-gpu-target-ms').value),
      floorY:active.controls['backdrop-sweep']?studioRoomBounds(
        Number(active.controls['room-scale']),tableFloorDrop(active.table)).floorY:null,
      tableContact:active.table?.enabled?Array.from(fabricTableContact(active.table)):null});
    const session={...started,index,frame:0};fabricMotion=session;
    if(layers[index].fabricFrozen){await fabricRequest({action:'pause',token:session.token});session.frozen=true;}
    $('fabric-motion-pause').disabled=false;$('fabric-motion-stop').disabled=false;
    $('fabric-motion-pause').textContent=session.frozen?'Resume fabric':'Pause fabric';
    fabricStatus(`Nodus fabric row starting on ${started.backend} · up to ${started.substeps} substeps…`);pollFabricMotion(session);
  }catch(error){fabricStatus(`Fabric motion unavailable: ${error.message}`);}
}
// Pure (no WebGL calls) fixture-role builder, shared by the Phong frame()
// draw loop AND the ray-traced photo bridge (marble_photo.js), so both are
// built from the same validated profile. A owns exposure; B resolves explicit
// Phong-only overrides. No Room override is read by the photo/live bridge.
function computeFixtureRoles(subjectPosition = [0,0,0], strengthChannel = "studio", poseOverride = null, sizeOverride = null, toolsOverride = null) {
  const lighting={...studioBuilderLighting(strengthChannel)};
  if(poseOverride)lighting.poses=poseOverride;if(sizeOverride)lighting.fixtureSizes=sizeOverride;if(toolsOverride)lighting.lightTools=toolsOverride;
  // The same Studio unit as createStudioSceneGeometry's geometrySubject, so Phong and the ray photo
  // build the same sheet-metal shells (a partly typed radius keeps the last valid unit).
  let unitMm;try{unitMm=studioSubjectTransform(false,strengthChannel).unitM*1000;}catch{unitMm=(lastPreviewSubjectTransform?.unitM??NaN)*1000;}
  return computeStudioFixtureRoles({lighting,ids,fixtureMaterialBase:FIXTURE_MAT_BASE,subjectPosition,solo:studioLighting?.strengths.getSolo?.(strengthChannel),emissionProfiles:shopEmissionProfiles,
    unitMm:Number.isFinite(unitMm)&&unitMm>0?unitMm:null});
}
// Pure (no WebGL calls) fixture mesh builder: the real 3D housing (box or
// tube) plus the glowing panel/disc face for each role, shared by frame()'s
// draw loop and the ray-traced photo bridge. `housingMat`/`labelMat` select
// which material ID the housing/label faces carry; frame() passes the live
// FIXTURE_HOUSING_MAT, the photo bridge passes its own compact table index.
function buildFixtureFaces(fixtureRoles, housingMat, onPart) {
  const callback=responsePartCallback('fixture',onPart);
  // The black felt override (lighting racks) covers the fixtures' own bodies; vertex-only
  // callers pass another housing row and need no materials.
  const felt=housingMat===FIXTURE_HOUSING_MAT?studioBlackFeltMapper(studioBuilderLighting("studio"),
    {ids,fixtureMaterialBase:FIXTURE_MAT_BASE,pbr:{data:tables.pbr.data,stride:tables.pbr.table.floats_per_record}}):null;
  if(!felt)return buildStudioFixtureFaces(fixtureRoles,housingMat,callback,ids);
  return felt.faces(buildStudioFixtureFaces(fixtureRoles,housingMat,felt.part(callback),ids));
}
// The ray-traced photo's entire non-marble scene, as one buffer, captured
// from the exact same pure face-builders frame() itself calls right now --
// floor, plaster wall (with its window), backdrop roll, and every light
// fixture (housings + panels), all in a single mesh+material upload. The
// marble keeps its own separate SHA256-verified path; this is everything
// else the Phong preview is currently showing, as it is, not a second,
// independently-maintained description of part of it.
//
// Spectral's own append_saved_studio_mesh_to_gpu_scene() already treats
// ANY uploaded triangle whose PBR row has nonzero emission as a genuine
// area light (MAT_FLAG_EMISSIVE) -- the same mechanism the saved marble's
// own glass/inclusions use. Room surfaces carry their real catalog PBR
// rows, read straight off the live MaterialDatabase texture (tables.pbr --
// the exact bytes the Phong shader already samples); fixtures carry their
// emission-only rows built the same way Studio's own FIXTURE_MAT_BASE rows
// are, since those live texture rows are per-session GL state, not
// something meaningful to re-key for an upload. Positions are Studio's own
// world units; the only transform needed is the same linear unit/centre
// conversion. The rig unit is independent of the saved object's physical
// radius. Explicit legacy profiles retain their original photo conversion.
let photoSceneCacheKey=null,photoSceneCacheValue=null;
export function sceneForPhoto(saved = true,{timedExposure=false,channel='exposure'}={}) {
  if(!studioMarbleInWorld())throw Error('Place the marble from your Living Map inventory before taking a photo');
  const builder=studioBuilderOptions(channel,saved);
  // The exposure clock may advance through many held ticks. Compare the
  // compact scene inputs before invoking the canonical triangle builders.
  const key=JSON.stringify([saved,timedExposure,channel,builder.lighting,builder.subject,
    builder.geometrySubject,builder.materials.pbr.data,shopEmissionProfiles,
    studioLighting?.strengths.getSolo?.(channel),studioSceneRevision,
    lightField?.responseInformationRequested===true,builder.importedScene?.digest,
    builder.importedScene?.mode,builder.importedScene?.scale]);
  if(key===photoSceneCacheKey)return photoSceneCacheValue;
  const value=buildStudioPhotoFixtures({...builder,rayOriginM:OBJECT_CENTER,shopEmissionProfiles,
    timedExposure,includeOpticsReceiverCandidates:true,
    ...(lightField?.responseInformationRequested===true?{lightFieldInformation:RESPONSE_INFORMATION}:{}),
    solo:studioLighting?.strengths.getSolo?.(channel),getOpticalRecord:id=>opticalControls?.sceneRecord(id)});
  photoSceneCacheKey=key;photoSceneCacheValue=value;
  return value;
}
let responseSourcesRequested=false;
function refreshResponseSources() {
  const requested=lightField?.responseInformationRequested===true;
  if(requested===responseSourcesRequested)return;
  responseSourcesRequested=requested;
  // Reuse existing builders at an actual opt-in change. No response buffer is
  // created here; a validated matching package is required before attribute 7.
  repartitionExterior(true);
  dispose(checkerMesh);checkerMesh=checkerboard();
  dispose(backdropMesh);backdropMesh=backdropRoll();
  standMeshKey=null;shopMeshKey=null;sceneGlassKey=null;
}
// Read-only capture for hidden native preparation. This deliberately does NOT
// use sceneForPhoto: Exposure is a separate saved profile/canonical pose. No
// simulation selection, camera change, light edit, GPU work or ray job occurs.
function captureCurrentStudioScene() {
  if(!studioMarbleInWorld())throw Error('Place the marble from your Living Map inventory before capturing the Studio scene');
  const displayed=lastStudioFrame;
  if(!displayed||displayed.engine!=="visual"||!["visual","scene-physics"].includes($("preview-engine").value))
    throw new Error("Current-scene capture needs a displayed Studio scene, not the compiled toy course");
  if(displayed.revision!==studioSceneRevision||displayed.geometry!==lastGeometry||
      !sameStudioTransitionState(displayed.lighting,studioRenderState("studio")))
    throw new Error("Wait for the latest Studio edit to reach its displayed frame before capturing");
  if(yaw!==displayed.orbit?.yaw||pitch!==displayed.orbit?.pitch||distance!==displayed.orbit?.distance||
      studioOrbitTarget.some((v,i)=>v!==displayed.orbit?.target[i]))
    throw new Error("Wait for the current camera movement to reach its displayed frame before capturing");
  if($("debug-coords")?.checked)throw new Error("Switch off coordinate glyphs before capturing the current scene");
  const parts=[],collect=prefix=>part=>parts.push({...part,id:`${prefix}/${part.id}`});
  const replacing=!!importedSceneAsset&&$("scene-placement").value==="replace";
  if(!replacing){
    if(studioControlValue("checker","studio")) {
      checkerboardFaces("studio",collect("room"));backdropRollFaces("studio",collect("backdrop"));
    }
    tableFaces("studio",collect("table"));programmerFaces("studio",collect("programmer"));goboFaces("studio",collect("gobo"));
    opticsFaces("studio",collect("optics"));
    buildFixtureFaces(displayed.fixtureRoles,FIXTURE_HOUSING_MAT,collect("fixture"));
    lightStandFacesForStudio("studio",displayed.fixtureRoles,collect("stand"));
    backdropSupportFacesForStudio("studio",collect("backdrop-holder"));
    shopLightFacesForStudio("studio",collect("shop"));
  }
  const scene=sceneGeometry('studio');
  if(scene)parts.push({id:`imported/${importedSceneAsset.digest}`,bodyId:`imported/${importedSceneAsset.digest}`,
    closed:false,convex:false,sourceAsset:importedSceneAsset.digest,faces:scene.faces});
  const data=tables.pbr.data.slice(),stride=tables.pbr.table.floats_per_record;
  writeStudioFixtureRows(data,stride,FIXTURE_MAT_BASE,displayed.roleColor,displayed.roleStrength);
  writeShopLightEmitterRows(data,stride,FIXTURE_MAT_BASE+STUDIO_FIXED_MATERIAL_ROWS,shopLightState("studio"),{profiles:shopEmissionProfiles});
  return {revision:studioSceneRevision,state:packStudioScene({channel:"studio",unitM:displayed.subject.unitM,
    rayOriginM:OBJECT_CENTER,room:replacing?null:displayed.room,parts,pbr:{data,stride},
    subject:{id:"subject",faces:[...lastGeometry.interior,...lastGeometry.glass],model:displayed.model,
      radius:displayed.subject.subjectRadius,motion:displayed.motion,
      mechanics:{mass:structuredClone(lastMass),physicsScale:+$("sim-scale").value,contact:{
        friction:+$("sim-mu").value,restitution:+$("sim-e").value,
        frequency:+$("sim-omega").value,rollingResistance:+$("sim-roll").value}},
      phong:{interiorCount:lastGeometry.interior.length,glassCount:lastGeometry.glass.length,bubbles:structuredClone(lastGeometry.bubbles??[])}},
    camera:{view:displayed.view,fovDegrees:displayed.fovDegrees,aspect:displayed.aspect,tilt_shift:displayed.tilt_shift},
    authoring:{object:captureObjectSnapshot(),lighting:displayed.lighting}})};
}
function syncMaterial() {
  const id = selected();
  $("albedo").value = hex([0,1,2].map((k) => read("pbr",id,k)));
  $("inner").value = hex([4,5,6].map((k) => read("phong",id,k)));
  $("emission").value = hex([8,9,10].map((k) => read("pbr",id,k)));
  $("enamel-color").value = hex([4,5,6].map((k) => read("enamel",id,k)));
  for (const [name,[table,offset,scale]] of Object.entries(properties)) {
    const actual = read(table,id,offset);
    $(name).value = String(actual*scale);
    $(name+"-out").value = actual.toFixed(name === "shininess" || name === "enamel-thickness" ? 0 : 2);
  }
  opticalControls?.refresh();
}
function rebuild(options = {}) {
  if ($("base-shape").value === "obj") $("photo-sphere-coverage").value = "mesh";
  // Initial geometry construction must not discard a resumed finished photo.
  if (options.invalidatePhoto !== false && !applyingObject) { photo.stale(); objectEdited(); }
  const design=readSubjectDesign();
  if(opticalControls&&opticalControls.mode!=='legacy')design.optical_authoring={version:1,mode:opticalControls.mode};
  for (const name of dimensions) $(name+"-out").value = $(name).value;
  let geometry;
  try {
    validateBubbleRadius(design,Number($("radius-mm").value));
    geometry=buildMarbleObjectGeometry(design,materialIdsForDesign(design,ids,
      {coated:coatedId,paintA:paintAId,paintB:paintBId}));
    let validationPbr={stride:tables.pbr.table.floats_per_record,data:tables.pbr.data};
    if(design.optical_authoring) {
      // Validate exactly the opted-in saved surfaces without mutating the
      // interactive legacy surface table or starting any ray work.
      validationPbr={stride:validationPbr.stride,data:Array.from(validationPbr.data)};
      prepareOpticalSnapshot({design:{...design,optical_authoring:opticalControls.capture(geometry)},
        materials:{tables:{pbr:validationPbr}},physical:{'radius-mm':Number($('radius-mm').value)}},geometry,ids[design.shell]);
    }
    validateBubbleHost(design,ids[design.shell],validationPbr);
    validateBubbleInclusions(geometry,validationPbr);
  } catch(error) {
    message.textContent=error.message+" Previous valid preview retained; current controls have not been saved.";
    return;
  }
  const {interior:inside,glass:outside,triangleCount}=geometry;
  lastGeometry=geometry;
  refreshRibbonMaterialTargets();
  opticalControls?.refresh();
  repartitionExterior(true);
  for (const name of dimensions) $(name+"-out").value = $(name).value;
  message.textContent = `${triangleCount.toLocaleString()} triangles · pattern #${seed}`+
    (geometry.inclusionFit?` · inclusion fit ×${geometry.inclusionFit.factor.toFixed(2)}`:"");
  if(geometry.bubbles?.length)message.textContent+=` | ${geometry.bubbles.length} air bubbles (live rays/photos only)`;
  reportMass(geometry);
}
function controls() {
  if(phongExposure){
    const showExposure=()=>{$("phong-exposure-out").value=Number(phongExposure.value)+" EV";};
    phongExposure.addEventListener("input",showExposure);showExposure();
  }
  const skipPhotoInvalidation=new Set(["studio-table-setup","studio-table-grid-pitch","object-name","saved-object","obj-asset","obj-file","obj-mtl","layer","preview-engine","preview-camera","preview-motion",
    "preview-axis","preview-hz","preview-phase","preview-arc","inertia-lock","roll-force-x","roll-force-z"]);
  const designChanged=(event)=>{
    if(event.target.closest?.('#camera-toolbox, #phong-light-field-controls, #phong-capture-controls, #camera-trigger-grid'))return;
    if(event.target.closest?.('#photo-camera-binding'))return;
    if(applyingObject||event.target.closest("#optical-material-controls")||event.target.closest("#room-profile-overrides")||event.target.closest("#live-ray-controls")||event.target.id==="object-autosave")return;
    if(event.target.id==="object-name"){objectEdited();return;}
    // This component invalidates photos/ray history only for exposure changes.
    // An unlinked Studio-only edit must not disturb an existing exposure.
    if(studioLighting?.strengths.ownsControl(event.target.id))return;
    if(studioLighting?.ownsPoseShortcut(event.target.id))return;
    if(studioLighting?.table.ownsControl(event.target.id))return;
    if(studioLighting?.gobos.ownsControl(event.target.id))return;
    if(studioLighting?.scale.ownsControl(event.target.id))return;
    if(studioLighting?.surfaces.ownsControl(event.target.id))return;
    if(event.target.closest("#studio-scene-controls, #lighting-profiles, #stage-programmer-rack, #light-pose-controls, #backdrop-layer-controls")||["checker","window-glass"].includes(event.target.id)){
      liveRay?.sceneChanged();photo.sceneChanged();return;
    }
    else if(!event.target.closest("#photo-controls") && !skipPhotoInvalidation.has(event.target.id))objectEdited();
    if(!event.target.closest("#photo-controls, #light-pose-controls, #lighting-profiles, #stage-programmer-rack, #backdrop-layer-controls") && !skipPhotoInvalidation.has(event.target.id)) photo.stale();
  };
  for(const id of ["reroll","reset-material"]) $(id).addEventListener("click",()=>{photo.stale();objectEdited();},true);
  $("photo-start").addEventListener("click",()=>photo.start(lastGeometry)
    .catch((error)=>photo.status(error.message||String(error))));
  const gemMode=$("phong-gem-cut"),gemStrength=$("phong-gem-strength"),gemStatus=$("phong-gem-status");
  const updateGem=()=>{
    $("phong-gem-strength-out").value=`${gemStrength.value}%`;
    try {
      if(gemMode.value!=="off"&&$("base-shape").value!=="marble")
        throw new Error("Choose Marble as the base shape for this first convex-shell trial.");
      repartitionExterior(true);
      gemStatus.value=gemMode.value==="off"?"Original Phong shell shown.":
        `${gemMode.selectedOptions[0].textContent} · ${gemPreviewCache.faces.length.toLocaleString()} closed-shell triangles. Preview only; saved object and ray exposures keep the original geometry.`;
    } catch(error) {gemMode.value="off";repartitionExterior(true);gemStatus.value=error.message;}
  };
  gemMode.addEventListener("change",updateGem);
  gemStrength.addEventListener("change",updateGem);
  gemStrength.addEventListener("input",()=>{$("phong-gem-strength-out").value=`${gemStrength.value}%`;});
  const diceCost=()=>{const kind=$("base-shape").value,
    factor={d4:12,d6:24,d8:24,d10:40,d12:60,d20:60}[kind]||0;
    $("dice-detail-cost").value=kind==="marble"?"Die detail applies to polyhedra":
      `Estimated ${kind.toUpperCase()}: ${(factor*(+$("dice-detail").value)**2).toLocaleString()} triangles`;
  };
  $("base-shape").addEventListener("change",()=>{
    if(!["marble","obj"].includes($("base-shape").value)&&!dieDefaultsApplied) {
      $("shell").value="ceramic_porcelain";$("mark-material").value="stone_onyx";
      $("die-shell-preset").value="porcelain";
      $("layer").value="mark";$("opaque").checked=false;opaqueSaved=null;
      yaw=-0.65;pitch=0.42;dieDefaultsApplied=true;copyCoating();
    }
    diceCost();rebuild();syncMaterial();
  });
  $("die-shell-preset").addEventListener("change",()=>{
    const preset=$("die-shell-preset").value;
    if(preset==="custom")return;
    $("shell").value={porcelain:"ceramic_porcelain",clear:"marble_clear_glass",milk:"marble_milk_glass"}[preset];
    $("mark-material").value="stone_onyx";$("opaque").checked=false;opaqueSaved=null;
    copyCoating();rebuild();syncMaterial();
  });
  for(const field of ["marking-mode","mark-material"]) $(field).addEventListener("change",()=>{rebuild();syncMaterial();});
  for(const field of ["dice-detail","dice-bevel","dice-face-relief","mark-scale","relief-depth"]) $(field).addEventListener("change",()=>{rebuild();syncMaterial();});
  $("die-inclusion-size").addEventListener("input",()=>{$("die-inclusion-size-out").value=`${$("die-inclusion-size").value}%`;});
  $("die-inclusion-size").addEventListener("change",()=>{rebuild();syncMaterial();});
  for(const field of ["dice-detail","dice-bevel","dice-face-relief","mark-scale","relief-depth"]) $(field).addEventListener("input",()=>{
    $(field+"-out").value=field==="dice-detail"?$(field).value:
      field==="mark-scale"?(+$(field).value/100).toFixed(2):(+$(field).value/1000).toFixed(3);
    if(field==="dice-detail")diceCost();
  });
  for(const field of ["dice-detail","dice-bevel","dice-face-relief","mark-scale","relief-depth"])
    $(field).dispatchEvent(new Event("input"));
  $("compensate-raised").addEventListener("change",()=>{rebuild();syncMaterial();});
  diceCost();
  const lightValue=(name)=>{const divisor=name.includes("strength")?10:100;
    return (+$(name).value/divisor).toFixed(2);};
  const lightFields=["light-strength-left","light-strength-right","light-x","light-y","light-z",
    "light-bg-strength","light-kicker-left-strength","light-kicker-right-strength","light-fill-upper-strength","light-fill-lower-strength",
    "light-table-left-strength","light-table-right-strength","light-under-strength"];
  for(const name of lightFields)
    $(name).addEventListener("input",()=>{$(name+"-out").value=lightValue(name);});
  for(const name of lightFields)
    $(name+"-out").value=lightValue(name);
  $("reset-roll").addEventListener("click",resetRoll);
  const syncPreviewMotion=()=>{
    const motion=$("preview-motion").value;
    $("preview-camera").disabled=$("preview-engine").value!=="particle";
    $("preview-arc").disabled=motion!=="rock";
    $("preview-hz-out").value=`${(+$("preview-hz").value).toFixed(2)} Hz`;
    $("preview-phase-out").value=`${$("preview-phase").value}°`;
    $("preview-arc-out").value=`${$("preview-arc").value}°`;
    if($("preview-engine").value==="particle"&&sim.runtime?.ready) {
      try {configureSimMotion();} catch(error) {sim.status=String(error.message||error);simStatus();}
    }
  };
  for(const name of ["preview-motion","preview-axis","preview-hz","preview-phase","preview-arc"])
    $(name).addEventListener("input",syncPreviewMotion);
  $("preview-engine").addEventListener("change",()=>{
    chaseCamera.clear();
    $("chase-recenter").disabled=!isMarbleChase();
    $("preview-camera").disabled=$("preview-engine").value!=="particle";
    $("drive-pad").hidden=!["particle","scene-physics"].includes($("preview-engine").value);
    if($("preview-engine").value==="scene-physics") {
      startScenePhysics();
    } else if($("preview-engine").value==="particle") {
      sim.status="Loading compiled particle and native containing case…";simStatus();
      startSim().catch((error)=>{sim.status=`Particle simulation unavailable: ${error.message||error}`;simStatus();});
    } else {drive.direction="neutral";drive.input?.clear();driveGravity();stopScenePhysics().catch(console.error);sim.runtime?.sync(null);sim.status="Visual preview: object motion only";simStatus();}
  });
  $("preview-camera").addEventListener("change",()=>{
    chaseCamera.clear();driveGravity();
    $("preview-camera").title=$("preview-camera").value==="case"?"Shows the whole containing course":
      "Stable chase: drag to orbit, scroll to zoom, R to recenter. Heading stays fixed while steering.";
    $("chase-recenter").disabled=!isMarbleChase();
  });
  $("chase-recenter").addEventListener("click",()=>{chaseCamera.recenter(performance.now()/1000);driveGravity();});
  canvas.addEventListener("keydown",event=>{
    if(event.code==="KeyR"&&!event.repeat&&!event.ctrlKey&&!event.metaKey&&!event.altKey&&!event.isComposing&&isMarbleChase()) {
      event.preventDefault();chaseCamera.recenter(performance.now()/1000);driveGravity();
    }
  });
  document.addEventListener('keydown',event=>{
    if(!studioWalker?.active||event.ctrlKey||event.altKey||event.metaKey||event.isComposing)return;
    if(event.code==='Escape'){
      activeStudioObjectId=null;studioSelectionCleared=true;activeStudioRegionIndex=0;
      activeObjectSelect.value='';closeStudioLightContext();
      $('studio-inventory-status').textContent='Object selection cleared · click an object to select it';
    }else if(event.code==='Tab'&&!event.repeat&&
      (document.activeElement===canvas||document.pointerLockElement===canvas)){
      if(cycleStudioWalkRegion(studioWalker.pose(),studioWalkScene()))event.preventDefault();
    }
  },true);
  drive.input=bindMarbleDriveInput(canvas,{
    enabled:()=>["particle","scene-physics"].includes($("preview-engine").value),
    onChange:axes=>{
      drive.keyboard=axes;
      if(axes.some(Boolean)&&$("preview-motion").value!=="off") {
        $("preview-motion").value="off";syncPreviewMotion();
      }
      driveGravity();
    },
  });
  const releaseDrive=()=>{drive.direction="neutral";drive.input.clear();driveGravity();};
  window.addEventListener("blur",releaseDrive);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)releaseDrive();});
  for(const button of $("drive-pad").querySelectorAll("button[data-drive]")) {
    const direction=button.dataset.drive;
    button.addEventListener("pointerdown",(event)=>{
      event.preventDefault();button.setPointerCapture(event.pointerId);
      if($("preview-motion").value!=="off") {$("preview-motion").value="off";syncPreviewMotion();}
      drive.direction=direction;if(direction==="neutral")drive.input.clear();driveGravity();
    });
    const release=()=>{if(drive.direction===direction){drive.direction="neutral";driveGravity();}};
    for(const type of ["pointerup","pointercancel","lostpointercapture"])button.addEventListener(type,release);
  }
  $("preview-camera").dispatchEvent(new Event("change"));
  for(const id of ["sim-radius","sim-rho","sim-mu","sim-e","sim-roll","sim-irr"])
    $(id).addEventListener("change",()=>{if($("preview-engine").value==="particle")startSim().catch((error)=>{sim.status=String(error.message||error);simStatus();});});
  $("preview-count").addEventListener("change",()=>{
    sim.base=null;
    if($("preview-engine").value==="particle")startSim().catch((error)=>{sim.status=String(error.message||error);simStatus();});
  });
  $("sim-contact-preset").addEventListener("change",()=>{
    if($("sim-contact-preset").value!=="custom")$("sim-omega").value=$("sim-contact-preset").value;
    if($("preview-engine").value==="particle")startSim().catch((error)=>{sim.status=String(error.message||error);simStatus();});
  });
  $("sim-omega").addEventListener("change",()=>{
    $("sim-contact-preset").value="custom";
    if($("preview-engine").value==="particle")startSim().catch((error)=>{sim.status=String(error.message||error);simStatus();});
  });
  syncPreviewMotion();
  $("inertia-lock").addEventListener("change",()=>{if(!$("inertia-lock").checked && !rollProps?.validForRoll) $("inertia-lock").checked=true;});
  for (const id of ["floor-pattern","floor-material-a","floor-material-b",
                     "wall-pattern","wall-material-a","wall-material-b",
                     "ceiling-pattern","ceiling-material-a","ceiling-material-b"])
    $(id)?.addEventListener("change",()=>{dispose(checkerMesh);checkerMesh=checkerboard();});
  for (const id of ["room-scale","window-glass","backdrop-layers","backdrop-material","backdrop-sweep"]) {
    const el=$(id); if (!el) continue;
    el.addEventListener(id==="window-glass"||id==="backdrop-sweep"?"change":"input",()=>{
      if ($(id+"-out")) $(id+"-out").value=el.value;
      if (id==="window-glass" || id==="room-scale") { dispose(checkerMesh); checkerMesh=checkerboard(); }
      studioLighting?.syncBackdropVisibility();
      dispose(backdropMesh); backdropMesh=backdropRoll();
    });
  }
  for (const name of dimensions) $(name).addEventListener("input", rebuild);
  for (const name of ["eye","accent","confetti-material"]) $(name).addEventListener("change", () => { rebuild(); syncMaterial(); });
  const syncKind=()=>{const hybrid=$("kind").value==="hybrid";
    for(const name of ["orientation-yaw","orientation-pitch","orientation-roll"]) {if(hybrid) $(name).value=0;$(name).disabled=hybrid;$(name+"-out").value=$(name).value;}};
  $("confetti-enabled").addEventListener("change",()=>{rebuild();syncMaterial();});
  $("kind").addEventListener("change", () => {if(["confetti","hybrid"].includes($("kind").value))$("confetti-enabled").checked=true;syncKind();rebuild();syncMaterial();});
  $("ribbon-layout").addEventListener("change", rebuild);
  $("shell").addEventListener("change", () => {$("die-shell-preset").value="custom";$("opaque").checked=false;opaqueSaved=null;copyCoating(); rebuild(); syncMaterial(); });
  for(const field of ["radius-mm","shell-density","eye-density","accent-density","confetti-density","enamel-density","mark-density"])
    $(field).addEventListener("input",()=>{
      // Do not enter mass or bubble geometry work for a partial number edit.
      // The unmodified input remains invalid for the save/photo validation.
      if (!syncSubjectSizeControls()) return;
      if(field==="radius-mm" && Number($("bubble-count").value)>0)rebuild();
      else if(lastGeometry) reportMass(lastGeometry);
    });
  $("radius-mm").addEventListener("input", syncSubjectSizeControls); syncSubjectSizeControls();
  $("marble-scale-slider").addEventListener("input", () => {
    $("radius-mm").value = String(Number(radiusFromSlider($("marble-scale-slider").value).toFixed(3)));
    $("radius-mm").dispatchEvent(new Event("input", {bubbles:true}));
  });
  $("photo-focus-target")?.addEventListener("click", () => {
    try {
      const camera = studioPhotoCamera($("photo-auto-snapshot")?.checked === false).camera;
      const focusM = Math.hypot(...camera.eye_m.map((v,i)=>v-camera.target_m[i]));
      photo.focusLensAt(focusM,{camera,custom:true});
      $("photo-camera").value = "studio";
      photo.status(`${camera.optical_mode==="compound-four-group"?"Physical four-group":"Custom analytical"} focus set to the camera target at ${(focusM*1000).toFixed(2)} mm; camera and aperture are unchanged. This does not certify focus through glass.`);
      liveRay?.cameraChanged();
    } catch (error) {photo.status(error.message);}
  });
  const viewCycleButton=$('studio-view-cycle'),aimToggleButton=$('studio-aim-toggle');
  const savedCamera=()=>studioPhotoCamera($('photo-auto-snapshot')?.checked===false,{usePhotoCamera:false});
  const parkCamera=()=>{photographicCameraBinding.hold(savedCamera());photographicCameraControls.refresh();
    $('photo-camera').value='studio';photo.sceneChanged();};
  const enterCameraView=()=>{
    if(cameraEyeView)return;
    if(photographicCameraBinding.followUser)parkCamera();
    const camera=photographicCameraBinding.resolve(savedCamera()).camera;
    const unitM=studioSubjectTransform(false,'studio').unitM;
    const stagePoint=point=>point.map((v,i)=>(v-OBJECT_CENTER[i])/unitM);
    const eye=stagePoint(camera.eye_m),target=stagePoint(camera.target_m);
    const delta=eye.map((v,i)=>v-target[i]),length=Math.hypot(...delta);
    if(!(length>0))throw Error('The tripod camera has no valid pose');
    cameraViewReturn={yaw,pitch,distance,freeEye:freeCameraEye?[...freeCameraEye]:null,
      orbitTarget:[...studioOrbitTarget],height:$('studio-camera-height').value,
      orbitLock:$('studio-orbit-lock').checked,walk:$('studio-walk-mode').checked};
    if(studioWalker?.active){studioWalker.disable();$('studio-walk-mode').checked=false;studioWalkLastFrame=0;}
    const orbitTarget=cameraAimMode==='orbit'?activeStudioAimPoint():target;
    const orbit=studioOrbitFromEye(eye,orbitTarget);
    ({yaw,pitch,distance}=orbit);cameraOrbitTarget=orbit.target;
    freeCameraEye=cameraAimMode==='free'?eye:null;
    $('studio-camera-height').value='';$('studio-orbit-lock').checked=cameraAimMode==='orbit';
    cameraEyeView=true;$('studio-table-setup').checked=false;
    document.querySelector('.stage-note').textContent='Looking through tripod camera · drag to aim · scroll to frame';
    liveRay?.cameraChanged();syncStudioCameraButtons();
  };
  const leaveCameraView=(resumeWalk=true)=>{
    if(!cameraEyeView)return;
    parkCamera();cameraEyeView=false;
    const prior=cameraViewReturn;cameraViewReturn=null;
    yaw=prior.yaw;pitch=prior.pitch;distance=prior.distance;freeCameraEye=prior.freeEye;
    studioOrbitTarget=prior.orbitTarget;$('studio-camera-height').value=prior.height;
    $('studio-orbit-lock').checked=prior.orbitLock;
    if(resumeWalk&&prior.walk&&studioWalker){$('studio-walk-mode').checked=true;studioWalker.enable();studioWalkLastFrame=performance.now();}
    document.querySelector('.stage-note').textContent=studioWalker?.active?
      'WASD to walk · mouse to look · Shift to run · Escape to release':
      'Drag to turn · scroll to zoom · hold D-pad to tilt the physical course';
    liveRay?.cameraChanged();syncStudioCameraButtons();
  };
  // Orbit is the perspective outside view the Studio starts in; Plan is only the orthographic table setup view.
  const studioViewMode=()=>cameraEyeView?'camera':$('studio-walk-mode').checked?'walk':
    $('studio-table-setup').checked?'plan':'orbit';
  const studioAimMode=()=>cameraEyeView?cameraAimMode:studioWalker?.active?studioWalker.aimMode:
    $('studio-orbit-lock').checked?'orbit':'free';
  syncStudioCameraButtons=()=>{
    const mode=studioViewMode(),next={camera:'walk',walk:'plan',plan:'camera',orbit:'camera'}[mode];
    viewCycleButton.textContent=mode[0].toUpperCase()+mode.slice(1);
    viewCycleButton.setAttribute('aria-label',`Studio view: ${viewCycleButton.textContent}; next ${next}`);
    viewCycleButton.title=`Switch to ${next}`;
    const aim=studioAimMode();
    aimToggleButton.textContent=aim==='orbit'?'Orbit lock on':'Orbit lock off';
    aimToggleButton.setAttribute('aria-pressed',String(aim==='orbit'));
    aimToggleButton.setAttribute('aria-label',aim==='orbit'?'Orbit lock on; switch it off':'Orbit lock off; switch it on');
  };
  viewCycleButton.addEventListener('click',()=>{
    const next={camera:'walk',walk:'plan',plan:'camera',orbit:'camera'}[studioViewMode()];
    const aim=studioAimMode();
    if($('preview-engine').value!=='visual'){$('preview-engine').value='visual';$('preview-engine').dispatchEvent(new Event('change',{bubbles:true}));}
    if(next==='camera'){
      cameraAimMode=aim;
      try{enterCameraView();}catch(error){showCameraEntryError(error);return;}
      clearCameraEntryError();return;
    }
    clearCameraEntryError();
    if(cameraEyeView)leaveCameraView(false);
    else if(photographicCameraBinding.followUser)parkCamera();
    if($('studio-walk-mode').checked){$('studio-walk-mode').checked=false;$('studio-walk-mode').dispatchEvent(new Event('change',{bubbles:true}));}
    $('studio-table-setup').checked=next==='plan';
    $('studio-orbit-lock').checked=aim==='orbit';
    $('studio-orbit-lock').dispatchEvent(new Event('change',{bubbles:true}));
    if(next==='walk'){
      $('studio-walk-mode').checked=true;$('studio-walk-mode').dispatchEvent(new Event('change',{bubbles:true}));
      studioWalker?.setAimMode(aim);
    }
    syncStudioCameraButtons();
  });
  aimToggleButton.addEventListener('click',()=>{
    const mode=studioAimMode()==='orbit'?'free':'orbit';
    if(cameraEyeView){
      if(mode==='orbit'){
        const eye=controlledStudioPose().eye;
        const target=activeStudioAimPoint();
        const orbit=studioOrbitFromEye(eye,target);
        ({yaw,pitch,distance}=orbit);cameraOrbitTarget=orbit.target;freeCameraEye=null;
      }
      cameraAimMode=mode;$('studio-orbit-lock').checked=mode==='orbit';
      $('studio-orbit-lock').dispatchEvent(new Event('change',{bubbles:true}));
    }else if(studioWalker?.active){studioWalker.setAimMode(mode);$('studio-orbit-lock').checked=mode==='orbit';}
    else {$('studio-orbit-lock').checked=mode==='orbit';$('studio-orbit-lock').dispatchEvent(new Event('change',{bubbles:true}));}
    syncStudioCameraButtons();
  });
  $('studio-orbit-lock').addEventListener('change',()=>{
    if($('studio-orbit-lock').checked)freeCameraEye=null;
    else {
      const pose=controlledStudioPose(),delta=pose.eye.map((v,i)=>v-pose.target[i]),d=Math.hypot(...delta);
      freeCameraEye=pose.eye;yaw=Math.atan2(-delta[0],delta[2]);pitch=Math.asin(delta[1]/d);
    }
    $('photo-camera').value='studio';liveRay?.cameraChanged();
  });
  $('studio-walk-mode').addEventListener('change',async()=>{
    const box=$('studio-walk-mode'),status=$('studio-walk-status');
    try{
      if(!box.checked){closeStudioLightContext();studioWalker?.disable();studioWalkLastFrame=0;
        document.querySelector('.stage-note').textContent='Drag to turn · scroll to zoom · hold D-pad to tilt the physical course';return;}
      if($('preview-engine').value!=='visual')
        throw Error('Choose Visual preview before walking in the Studio room');
      if(!studioWalker)studioWalker=createStudioWalk({canvas,scene:studioWalkScene,inventory:studioInventory,onUse:useStudioSceneObject,
        onSelect:selectStudioWalkObject,
        onCloseContextMenu:closeStudioLightContext,
        onStatus:message=>{status.textContent=message;}});
      studioWalker.refresh();studioWalkRevision=studioSceneRevision;
      status.textContent='Loading the Living Map compiled physics product…';
      await studioWalker.ready;
      if(!box.checked)return;
      studioWalker.enable();studioWalker.setAimMode($('studio-orbit-lock').checked?'orbit':'free');
      studioWalkLastFrame=performance.now();$('studio-table-setup').checked=false;
      document.querySelector('.stage-note').textContent='WASD to walk · mouse to look · Shift to run · Escape to release';
      liveRay?.cameraChanged();photo.sceneChanged();
    }catch(error){box.checked=false;studioWalker?.disable();status.textContent=error.message;}
    finally{syncStudioCameraButtons();}
  });
  $('studio-camera-height').addEventListener('input',()=>{
    $('photo-camera').value='studio';liveRay?.cameraChanged();
  });
  $("frame-marble").addEventListener("click", () => {
    freeCameraEye=null;$('studio-orbit-lock').checked=true;$('studio-camera-height').value='';
    try {
      if(isMarbleChase()){chaseCamera.recenter(performance.now()/1000);driveGravity();return;}
      const subject = studioSubjectTransform(false, "studio");
      const active=activeStudioObject(subject,studioDisplayedSubjectCenter(subject,rollState?.position??null));
      const framed = {...subject, subjectRadius:active?.placed?opticsPlacementRadius(active.placed,active.center):subject.subjectRadius,
        fovDegrees:photo.lensFov(subject.fovDegrees), focalLengthM:photo.lensFocalLength(subject.fovDegrees)};
      const nextDistance = studioFrameDistance(framed, Math.min(1, canvas.clientWidth / canvas.clientHeight), photo.lensMinimumFocus());
      if(photographicCameraBinding.followUser)photo.focusLensAt(nextDistance * subject.unitM);
      studioOrbitTarget = active?.center??studioDisplayedSubjectCenter(subject,rollState?.position??null);
      distance = nextDistance;
      if(photographicCameraBinding.followUser)$("photo-camera").value = "studio";
      photo.status(`User view analytical framing is centred on ${active?.label??'the displayed marble'} at ${(distance*subject.unitM*1000).toFixed(2)} mm. ${photographicCameraBinding.followUser?"Linked photographic camera follows.":"Held photographic camera is unchanged."}`);
      liveRay?.cameraChanged();
    } catch (error) {photo.status(error.message);}
  });
  for(const field of ["paint-a-color","paint-b-color"]) $(field).addEventListener("input",()=>{copyPaint();syncMaterial();});
  $("preset").addEventListener("change",()=>{
    const preset=$("preset").value;
    if(preset==="classic") {$("kind").value="cat_eye";$("shell").value="marble_clear_glass";$("ribbon-layout").value="axial";$("strands").value=2;$("curve").value=0;$("phase").value=45;$("twist").value=90;$("coverage").value=0;$("band-count").value=0;}
    if(preset==="galaxy") {$("kind").value="confetti";$("shell").value="marble_clear_glass";$("coverage").value=55;$("band-count").value=0;$("confetti-count").value=400;}
    if(preset==="uniform") {$("kind").value="confetti";$("shell").value="marble_clear_glass";$("coverage").value=0;$("band-count").value=0;$("confetti-count").value=500;}
    if(preset==="spiral" || preset==="rings") {$("kind").value=preset;$("shell").value="marble_clear_glass";$("coverage").value=0;$("band-count").value=0;}
    if(preset==="bare") {$("kind").value="clear";$("coverage").value=0;$("band-count").value=0;}
    if(preset==="porcelain") {$("kind").value="clear";$("shell").value="ceramic_porcelain";$("coverage").value=0;$("band-count").value=7;$("band-width").value=24;}
    $("confetti-enabled").checked=["confetti","hybrid"].includes($("kind").value);
    syncKind();copyCoating();rebuild();syncMaterial();
  });
  $("coverage").addEventListener("input", () => { if (+$("coverage").value > 0 && !read("enamel",coatedId,0)) write("enamel",coatedId,0,300); syncMaterial(); });
  $("opaque").addEventListener("change", () => {
    const id=idFor("glass");
    if ($("opaque").checked) {
      opaqueSaved=[read("pbr",id,5),read("pbr",id,7),read("pbr",coatedId,5),read("pbr",coatedId,7)];
      for (const target of [id,coatedId]) { write("pbr",target,5,0); write("pbr",target,7,1); }
    } else if (opaqueSaved) {
      for (const [k,target] of [id,coatedId].entries()) { write("pbr",target,5,opaqueSaved[k*2]); write("pbr",target,7,opaqueSaved[k*2+1]); }
      opaqueSaved=null;
    }
    repartitionExterior();
    syncMaterial();
  });
  document.addEventListener("scene-material-profile-restored",()=>{refreshSceneMaterialTargets();syncMaterial();});
  $("layer").addEventListener("focus",refreshSceneMaterialTargets);
  $("layer").addEventListener("change", () => {makeRibbonIndependent();syncMaterial();});
  // Materials the chosen engines leave off the dielectric and conductor paths.
  document.addEventListener('scene-engine-warnings',event=>{
    const list=event.detail??[],box=$('scene-engine-warnings');if(!box)return;
    box.hidden=!list.length;
    box.textContent=list.length?`Not on the physical path (${list.length}): `+[...new Map(list.map(w=>[`${w.part}|${w.reason}`,w])).values()]
      .map(w=>`${w.part}: ${w.reason}`).join('; '):'';
  });
  for(const id of ['scene-stage-engine','scene-room-engine'])$(id).addEventListener('change',()=>{
    opticalControls?.refresh();photo.sceneChanged();liveRay?.sceneChanged();
  });
  $("reroll").addEventListener("click", () => { seed = (Math.random() * 0x7fffffff) | 0; rebuild(); });
  $("reset-material").addEventListener("click", () => { const id = selected();
    if (id === coatedId) { copyCoating(); repartitionExterior();syncMaterial(); return; }
    if (id === paintAId || id === paintBId) { copyPaint(); repartitionExterior();syncMaterial(); return; }
    markSceneMaterialEdited();
    for (const table of Object.values(tables)) { const f = table.table.floats_per_record, start = id*f;
      table.data.set(table.original.subarray(start,start+f),start); table.update(); } repartitionExterior();syncMaterial(); });
  for (const [name,[table,offset,scale]] of Object.entries(properties)) $(name).addEventListener("input", () => {
    if ((name==="transmission" || name==="opacity") && ["glass","enamel"].includes($("layer").value)) {
      $("opaque").checked=false;opaqueSaved=null;
    }
    const value = +$(name).value; write(table,selected(),offset,value/scale);markSceneMaterialEdited();
    if(name==="transmission"||name==="opacity") {repartitionExterior();if(selectedSceneGroup())rebuildTable();opticalControls?.refresh();}
    $(name+"-out").value = (value/scale).toFixed(name === "shininess" || name === "enamel-thickness" ? 0 : 2);
    if(name==="enamel-thickness" && lastGeometry) reportMass(lastGeometry);
  });
  for (const [name,table,offset] of [["albedo","pbr",0],["inner","phong",4],["emission","pbr",8],["enamel-color","enamel",4]])
    $(name).addEventListener("input", () => { const id = selected(); rgb($(name).value).forEach((v,k) => { tables[table].data[slot(table,id,offset+k)] = v; }); tables[table].update();markSceneMaterialEdited(); });
  let last = null;
  // Match app.js camera gestures: track each pointer, zoom by the log of the
  // two-finger span ratio, and leave a lifted pinch's remaining finger idle.
  const cameraPointers=new Map();let cameraGesture="idle",pinchSpan=0;
  const cameraSpan=()=>{const [a,b]=cameraPointers.values();return Math.hypot(a[0]-b[0],a[1]-b[1]);};
  const zoomCamera=logScale=>{
    if(tableSetup.view)tableSetup.zoom=clampTableSetupZoom(tableSetup.zoom*Math.exp(-logScale));
    else if(isMarbleChase())chaseCamera.zoomBy(logScale);
    else {distance=Math.max(photo.lensMinimumFocus()/studioSubjectTransform().unitM,Math.min(100000,distance*Math.exp(logScale)));liveRay?.cameraChanged();}
  };
  canvas.addEventListener("pointerdown",event=>{
    if(event.pointerType==="mouse"&&event.button!==0)return;
    if(studioWalker?.active){if(studioWalker.captured)studioWalker.select();else studioWalker.enable();event.preventDefault();return;}
    if(lastStudioFrame?.engine==='visual'&&studioControlValue('stage-programmer-enabled','studio')){
      const rect=canvas.getBoundingClientRect();
      const key=pickStageProgrammer(lastStudioFrame,
        studioRoomBounds(studioRoomScale(),studioFloorDrop()),studioTableState(),
        (event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height);
      if(key){event.preventDefault();activateStageProgrammerKey(key);return;}
    }
    // Table setup view: a part standing on the table is picked up and moved
    // on the breadboard grid, instead of panning the view.
    if(tableSetup.view&&cameraPointers.size===0){
      const rect=canvas.getBoundingClientRect();
      const point=tableSetupPointAt(tableSetup.view,(event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height);
      const id=opticsTablePartAt(opticsStationState(),opticsParts,point,studioSubjectTransform().unitM);
      if(id){
        activeStudioObjectId=`studio/optics/${id}`;
        opticsDrag={pointerId:event.pointerId,id};
        event.preventDefault();try{canvas.setPointerCapture(event.pointerId);}catch(_){}
        return;
      }
    }
    cameraPointers.set(event.pointerId,[event.clientX,event.clientY]);
    if(cameraPointers.size===1){cameraGesture="orbit";last=[event.clientX,event.clientY];chaseCamera.drag(true,performance.now()/1000);}
    else if(cameraPointers.size===2&&cameraGesture==="orbit"){cameraGesture="pinch";pinchSpan=cameraSpan();last=null;}
    else {cameraGesture="dead";last=null;}
    event.preventDefault();try{canvas.setPointerCapture(event.pointerId);}catch(_){/* Pointer may already have been canceled. */}
  });
  canvas.addEventListener("pointermove",event=>{
    if(studioWalker?.active)return;
    if(opticsDrag?.pointerId===event.pointerId&&tableSetup.view){
      const rect=canvas.getBoundingClientRect();
      const [x,z]=tableSetupPointAt(tableSetup.view,(event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height);
      const part=opticsStationState().parts.find(candidate=>candidate.id===opticsDrag.id);
      const entry=opticsParts.get(part?.part);
      if(!entry)throw Error(`${opticsDrag.id}: no Machine catalogue entry`);
      try{
        const [sx,sz]=snapOpticsFootprint(x,z,entry,part.yaw,{table:studioTableState(),
          unitMm:studioSubjectTransform().unitM*1000,
          pitchMm:Number($('studio-table-grid-pitch')?.value)||25.4,mode:snapModeSelect.value});
        studioLighting.optics.placeOnTable(opticsDrag.id,sx,sz);
      }catch(error){$('optics-status').textContent=error.message;}
      event.preventDefault();return;
    }
    if(!cameraPointers.has(event.pointerId))return;
    cameraPointers.set(event.pointerId,[event.clientX,event.clientY]);
    if(cameraGesture==="pinch"&&cameraPointers.size===2){
      const span=cameraSpan();if(span>0&&pinchSpan>0&&span!==pinchSpan)zoomCamera(Math.log(pinchSpan/span));pinchSpan=span;
    }else if(cameraGesture==="orbit"&&cameraPointers.size===1&&last){
      const dx=(event.clientX-last[0])*.008,dy=(event.clientY-last[1])*.008;
      if(tableSetup.view)tableSetup.pan=panByPixels(tableSetup.view,{table:studioTableState(),pan:tableSetup.pan,dxPx:event.clientX-last[0],
        dyPx:event.clientY-last[1],canvasHeightPx:Math.max(1,canvas.clientHeight)});
      else if(isMarbleChase())chaseCamera.orbit(dx,dy,performance.now()/1000);
      else {yaw+=dx;pitch=Math.max(-Math.PI/2+.001,Math.min(Math.PI/2-.001,pitch+dy));liveRay?.cameraChanged();}
      last=[event.clientX,event.clientY];
    }
    event.preventDefault();
  });
  const releaseCameraPointer=event=>{
    if(opticsDrag?.pointerId===event.pointerId){
      opticsDrag=null;
      try{if(canvas.hasPointerCapture(event.pointerId))canvas.releasePointerCapture(event.pointerId);}catch(_){}
      return;
    }
    if(!cameraPointers.delete(event.pointerId))return;
    last=null;pinchSpan=0;cameraGesture=cameraPointers.size?"dead":"idle";
    if(!cameraPointers.size)chaseCamera.drag(false,performance.now()/1000);
    try{if(canvas.hasPointerCapture(event.pointerId))canvas.releasePointerCapture(event.pointerId);}catch(_){}
  };
  const releaseCamera=()=>{for(const pointerId of [...cameraPointers.keys()])releaseCameraPointer({pointerId});};
  for(const type of ["pointerup","pointercancel","lostpointercapture"])canvas.addEventListener(type,releaseCameraPointer);
  window.addEventListener("blur",releaseCamera);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)releaseCamera();});
  canvas.addEventListener("wheel",event=>{event.preventDefault();zoomCamera(event.deltaY*.001);},{passive:false});
  // Initialization dispatches synthetic inputs to populate labels, not edits.
  for(const eventName of ["input","change"]) $("view").closest("main").querySelector("aside")
    .addEventListener(eventName,designChanged,true);
}
async function frame(now=0) {
  const simOn=$("preview-engine").value==="particle";
  const recording=phongCapture.lockstep;
  const recordingRuntime=recording?(simOn&&sim.runtime?.ready?sim.runtime:
    $("preview-engine").value==="scene-physics"&&scenePhysics.active?.runtime.ready?
      scenePhysics.active.runtime:null):null;
  if(phongRecordingClock?.runtime && (!recording||phongRecordingClock.runtime!==recordingRuntime))
    phongRecordingClock.runtime.endLockstep();
  if(!recording)phongRecordingClock=null;
  else if(!phongRecordingClock)phongRecordingClock={modelNow:now/1000,runtime:null};
  let recordingSample=null;
  if(recording)try {
    if(recordingRuntime){
      if(!recordingRuntime.lockstep)await recordingRuntime.beginLockstep();
      phongRecordingClock.runtime=recordingRuntime;
      const sample=await recordingRuntime.stepLockstep();
      phongRecordingClock.modelNow=sample.modelSeconds;
      recordingSample={...sample,sourceDigest:recordingRuntime.rec?.source_digest??null};
    }else {
      phongRecordingClock.modelNow+=1/phongCapture.state.fps;
      recordingSample={modelSeconds:phongRecordingClock.modelNow};
    }
  }catch(error){
    phongRecordingClock?.runtime?.endLockstep();phongRecordingClock=null;
    phongCapture.fail(error);sim.status=`Frame recording stopped: ${error.message||error}`;simStatus();
  }
  const dt=exposureClock.active?exposureClock.dt:phongRecordingClock?
    (recordingRuntime?recordingRuntime.snap*recordingRuntime.manifest.law.dt:1/phongCapture.state.fps):
    (lastFrame?Math.min(0.025,(now-lastFrame)/1000):0);
  lastFrame=now;
  if(studioWalker?.active){
    if($('preview-engine').value!=='visual'){$('studio-walk-mode').checked=false;studioWalker.disable();}
    else {
      if(studioWalkRevision!==studioSceneRevision)try{studioWalker.refresh();studioWalkRevision=studioSceneRevision;}
        catch(error){$('studio-walk-mode').checked=false;studioWalker.disable();
          $('studio-walk-status').textContent=error.message;}
      const elapsed=Math.min(1,Math.max(0,(now-studioWalkLastFrame)/1000));
      studioWalkLastFrame=now;
      for(let remaining=elapsed;remaining>0;){const step=Math.min(.025,remaining);studioWalker.step(step);remaining-=step;}
      const eye=studioWalker.pose().eye.map(value=>(value*studioSubjectTransform(false,'studio').unitM).toFixed(2));
      $('studio-walk-status').textContent=`${studioWalker.captured?'Walking':'Released · click the preview to resume'} · position ${eye.join(', ')} m (X, Y, Z) · slot ${studioWalker.inventory.hotbar.active_slot??'none'}: ${studioWalker.inventory.selected()?.name??'empty'} · WASD, mouse look, E use, 1–0 slots, Escape release`;
    }
  }
  if(exposureClock.active)exposureClock.modelNow+=dt;
  const sceneNow=exposureClock.active?exposureClock.modelNow*1000:phongRecordingClock?phongRecordingClock.modelNow*1000:now;
  if(simOn&&sim.runtime?.ready) {
    if(drive.active&&drive.yaw!==driveViewYaw())driveGravity();
    sim.runtime.frame(sceneNow/1000);
    if($("preview-motion").value==="flip"&&sim.runtime.shown!=null&&sim.runtime.steps>=sim.nextFlipStep) {
      const hz=+$("preview-hz").value;
      const turn=sim.runtime.startCaseFlip(Math.min(0.7/hz,1/hz),1,$("preview-axis").value);
      if(turn) {sim.flipSeconds=turn.seconds;sim.nextFlipStep=sim.runtime.steps+Math.ceil(Math.max(turn.seconds,1/hz)/sim.runtime.manifest.law.dt);
        sim.status=`Compiled toy course · physical Flip ${turn.seconds.toFixed(2)} s about ${turn.axis.toUpperCase()} · physical angular mesh pose`;simStatus();}
    }
  }
  if($("preview-engine").value==="scene-physics"&&scenePhysics.active)try {
    const active=scenePhysics.active,runtime=active.runtime;
    if(drive.active&&drive.yaw!==driveViewYaw())driveGravity();
    if(active.capture.revision!==studioSceneRevision)throw new Error("Studio geometry or lighting changed during the compiled run");
    if(!runtime.ready||runtime.error)throw new Error(runtime.error||"Compiled physics stopped");
    runtime.frame(sceneNow/1000);
    if(runtime.shown!==active.shown){
      const step=runtime.shown*runtime.snap;
      const sample=studioDisplayedRuntimePose(active.capture,active.frame,runtime);
      // The same Studio mesh buffers stay resident. Only its authored model
      // transform changes to the compiled, recorded pose. Full transformed
      // triangles are made on demand for ray/checkpoint export, not uploaded
      // and read back on every displayed physics frame.
      active.model=sample.model;active.shown=runtime.shown;
      scenePhysics.status=`Compiled full-scene motion · frame ${runtime.shown} · step ${step}`;simStatus();
    }
  }catch(error){
    scenePhysics.status=`Full-scene physics stopped: ${error.message||error}`;
    sim.status=scenePhysics.status;
    $("preview-engine").value="visual";await stopScenePhysics();simStatus();
  }
  if(!simOn&&$("preview-engine").value!=="scene-physics"&&dt>0 && rollState && rollProps?.validForRoll && !$("inertia-lock").checked) {
    try {rollState=rollingStep(rollState,rollProps,[+$("roll-force-x").value/1000,0,+$("roll-force-z").value/1000],
      dt,+$("radius-mm").value/1000);
      $("roll-status").textContent=`Rolling · angular speed ${Math.hypot(...rollState.angularVelocity).toFixed(2)} rad/s · contact force ${Math.hypot(...rollState.contactForce).toFixed(3)} N`;
    } catch(error) {$("inertia-lock").checked=true;$("roll-status").textContent=`Roll unavailable: ${error.message}`;}
  }
  const w=Math.max(1,Math.round(canvas.clientWidth*devicePixelRatio)), h=Math.max(1,Math.round(canvas.clientHeight*devicePixelRatio));
  if (canvas.width!==w || canvas.height!==h) { canvas.width=w; canvas.height=h; }
  let dofActive=false,secondaryActive=false;
  // The table setup view is an orthographic preview: no lens/DOF pass, no ray field, never while recording.
  const tableSetupPreview=!!$('studio-table-setup')?.checked&&$("preview-engine").value!=="particle"&&!phongCapture.lockstep&&!phongCapture.trackingLens;
  syncStudioCameraButtons();
  const ordinaryPrimary=P;
  const wantsSecondary=!!(!tableSetupPreview&&P&&interior&&secondaryField&&lightField?.hasResponses&&lightField?.hasReceivers&&$("phong-field-secondary")?.checked&&photo.lensProjection()==="rectilinear");
  const recordingLens=phongCapture.trackingLens;
  const linearRecording=!!recordingLens;
  // The lens pass always runs: an aperture always dims, even when its blur preview is off.
  if(!tableSetupPreview&&P&&interior&&studioDof)try{studioDof.begin(w,h,{singleSample:wantsSecondary,sceneLinear:linearRecording});dofActive=true;}
  catch(error){$("studio-dof").checked=false;dofStatus(`Phong DOF unavailable: ${error.message}`);if(recordingLens)phongCapture.fail(error);}
  try {
  if(wantsSecondary) {
    P=fieldPrimary;
    try{secondaryActive=secondaryField.begin(w,h);}
    catch(error){P=ordinaryPrimary;secondaryActive=false;
      $("phong-secondary-status").textContent=`Native response application unavailable: ${error.message}`;}
  }
  gl.viewport(0,0,w,h);
  // Inverse of the canonical display curve for the existing backdrop only.
  // It must be linear before glass blends over it; no radiance is normalized.
  if(secondaryActive)gl.clearColor(0.007880049518042097,0.014670364583228053,0.023430969800125,1);
  else gl.clearColor(0.035,0.075,0.12,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  if (P && interior) {
    refreshSceneMesh();
    const replacingScene=!!importedSceneAsset&&$('scene-placement').value==='replace';
    const follow=isMarbleChase();
    let cameraDistance=simOn?Math.max(distance,7):distance;
    const baseView=multiply(translate(-cameraDistance),multiply(rotateX(pitch),rotateY(yaw)));
    const subject=studioPreviewSubjectTransform();
    // The actual view below feeds both the focus warning and raster blur,
    // including player/chase mode. Saved photo-camera controls stay unchanged.
    const roll=rollState?rotateQuaternion(rollState.orientation):identity();
    const subjectPosition=studioDisplayedSubjectCenter(subject,rollState?.position??null);
    if(!simOn)studioOrbitTarget=importedSceneAsset?[...sceneGeometry().frame.center]:
      [...(activeStudioObject(subject,subjectPosition)?.center??subjectPosition)];
    if(!tripodCameraSeeded&&!simOn){
      photographicCameraBinding.hold(studioPhotoCamera(false,{usePhotoCamera:false}));
      photographicCameraControls.refresh();$('photo-camera').value='studio';tripodCameraSeeded=true;
    }
    if(!simOn){
      if(cameraEyeView)photographicCameraBinding.hold(studioPhotoCamera(false,{usePhotoCamera:false}));
      else updateCameraTripod();
    }
    let object=multiply(translate3(...subjectPosition),
      multiply(rotation3(subject.subjectRotation),multiply(roll,scale3(subject.subjectRadius))));
    const angle=previewMotionAngle($("preview-motion").value,+$("preview-hz").value,+$("preview-phase").value,+$("preview-arc").value,sceneNow/1000);
    const axis=$("preview-axis").value;
    const preview=axis==="x"?rotateX(angle):axis==="z"?rotateZ(angle):rotateY(angle);
    let caseM=identity(),haveParticle=true,particleWorld=null,particleRadius=null,particleObjects=[];
    if(simOn) {
      const runtime=sim.runtime,points=runtime?.points(),lead=livePreviewParticle(points);
      haveParticle=!!(runtime?.ready&&lead&&sim.map);
      if(runtime?.ready&&runtime.shown!=null) caseM=caseModel(runtime.caseAngleAt(runtime.shown*runtime.snap),0,0,runtime.caseAxis||axis,0);
      if(haveParticle) for(let id=0;id<(sim.spec.studio_count||1);id++) {
        const pt=livePreviewParticle(points,id);if(!pt)continue;
        const p=sim.map.point([pt.x,pt.y,pt.z]);
        if(id===0) {particleWorld=transformPoint(caseM,p);particleRadius=pt.radius*sim.map.scale;}
        const q=(id===0?runtime.rotation():runtime.rotationFor?.(id))?.quaternion;
        const pose=q?multiply(rotateX(-Math.PI/2),multiply(rotateQuaternion([q[3],q[0],q[1],q[2]]),rotateX(Math.PI/2))):identity();
        particleObjects.push(multiply(caseM,multiply(translate3(...p),multiply(pose,scale3(pt.radius*sim.map.scale)))));
      }
    }
    // The law position is in the case frame. Apply the same physical case
    // transform as the containing mesh before anchoring the camera to it.
    const chase=follow&&particleWorld?chaseCamera.update({position:particleWorld,radius:particleRadius,
      sampleSeconds:sim.runtime.shown*sim.runtime.snap*sim.runtime.manifest.law.dt,nowSeconds:sceneNow/1000,
      epoch:sim.epoch,steering:drive.active,autoHeading:$("preview-camera").value==="marble"}):null;
    if(chase)cameraDistance=chase.distance;
    // The default overlight is at Y=5.2 with a broad black rear housing. Keep the
    // setup camera below it and above the table optics, so it sees the breadboard.
    const tableView=tableSetupPreview&&!chase?tableSetupView({table:studioTableState(),aspect:w/h,pan:tableSetup.pan,zoom:tableSetup.zoom,clearance:4.5}):null;
    tableSetup.view=tableView;
    const view=chase?chaseViewMatrix(chase):simOn?baseView:studioWalker?.active?
      chaseViewMatrix(studioWalker.pose()):tableView?tableView.viewMatrix:chaseViewMatrix(controlledStudioPose());
    if($("preview-engine").value==="scene-physics"&&scenePhysics.active)object=scenePhysics.active.model;
    const mv=multiply(view,simOn?object:multiply(object,preview));
    gl.useProgram(P);
    let dofCamera=dofCameraFromView(view,{unitM:subject.unitM,targetDistance:cameraDistance,
      fovDegrees:simOn?360/7:subject.fovDegrees});
    let opticsError=null;
    const resolvedOptics=camera=>({fov_degrees:camera.fov_degrees,focus_distance_m:camera.focus_distance_m,
      aperture_radius_m:camera.aperture_radius_m,film_irradiance_ratio:camera.film_irradiance_ratio});
    try {dofCamera=photo.applyLensCamera(dofCamera,w/h);lastDofOptics=resolvedOptics(dofCamera);}
    catch(error){opticsError=error.message;if(lastDofOptics)dofCamera={...dofCamera,...lastDofOptics};}
    if(recordingLens){
      if(opticsError)throw Error(opticsError);
      const center=particleWorld??(scenePhysics.active?.model.slice(12,15)??subjectPosition);
      const model=simOn?particleObjects[0]:multiply(object,preview);
      dofCamera=phongCapture.recordingCamera({camera:dofCamera,view,subjectCenterM:center.map(x=>x*subject.unitM),
        subjectPointM:local=>transformPoint(model,local).map(x=>x*subject.unitM),
        subjectGeometry:simOn?null:lastGeometry});
    }else dofCamera=autofocus.camera(dofCamera);
    // Autofocus and recorded shots move the focus: the lens moves with it, so the field and
    // the light on the film follow the focus actually used for this frame.
    if(dofCamera.focal_length_m&&!opticsError){
      try{dofCamera=cameraWithBack(dofCamera,dofCamera.camera_back??null,w/h);lastDofOptics=resolvedOptics(dofCamera);}
      catch(error){opticsError=error.message;if(lastDofOptics)dofCamera={...dofCamera,...lastDofOptics};}
    }
    const viewFovDegrees=dofCamera.fov_degrees;
    // A projection family other than rectilinear: Phong draws the cube about the pupil into the
    // lens pass's atlas and the lens pass resamples it by direction, over the whole sphere.
    // Frame records keep the camera's own fov_degrees.
    let phongCube=null;
    if(dofActive&&!opticsError&&!secondaryActive)try{
      phongCube=phongCubeLayout(dofCamera,w/h,h,{maxTexture:gl.getParameter(gl.MAX_TEXTURE_SIZE)});
      if(phongCube){studioDof.cancel();studioDof.begin(3*phongCube.faceSize,2*phongCube.faceSize,{singleSample:true,sceneLinear:linearRecording});}
    }catch(error){if(phongCube){studioDof.cancel();dofActive=false;}phongCube=null;opticsError=error.message;}
    const clip=studioCameraClip(subject,cameraDistance,studioRoomBounds(studioRoomScale(),studioFloorDrop()),studioOrbitTarget);
    const viewFar=simOn?30:clip.far,viewNear=chase?Math.min(.01,chase.radius*.2):simOn ? .01 : clip.near;
    let drawingProgram=P;
    let shadowMatrices=[];
    // While a cube face is drawn every view-space matrix turns into that face's camera, and the
    // projection is the face's 90 degree square; otherwise this is the camera's own projection.
    let faceRotation=null;
    const faced=matrix=>faceRotation?multiply(faceRotation,matrix):matrix;
    const cameraProjection=tableView?tableView.projection:shiftedProjection(perspective(w/h,viewFovDegrees,viewFar,viewNear),dofCamera);
    const faceProjection=perspective(1,90,viewFar,viewNear);
    const setTransform=(matrix,shadowModel=null)=>{ const m=faced(matrix);gl.uniformMatrix4fv(loc(drawingProgram,"uMV"),false,m);
      gl.uniformMatrix4fv(loc(drawingProgram,"uMVP"),false,multiply(faceRotation?faceProjection:cameraProjection,m));
      if(shadowMatrices.length)gl.uniformMatrix4fv(loc(drawingProgram,"uShadowMatrices[0]"),false,
        new Float32Array(shadowMatrices.flatMap(light=>Array.from(shadowModel?multiply(light,shadowModel):light)))); };
    const opaqueDraws=[],transparentDraws=[];
    let scalarFieldActive=false;
    const setFieldCategory=category=>{
      const enabled=fieldCategoryEnabled(lightField?.categoryMask??0,category);
      integer(drawingProgram,"uFieldCategoryDisabled",Number(!enabled));
      if(!secondaryActive)field(drawingProgram,"uFieldGain",Number(scalarFieldActive&&enabled));
    };
    const drawOwnedMesh=(resource,category=null)=>{
      if(secondaryActive)lightField.bindResponseLineage(resource);
      gl.bindVertexArray(resource.vao);
      if(secondaryActive||scalarFieldActive)for(const run of resource.categoryRuns) {
        setFieldCategory(run.category??category);gl.drawArrays(gl.TRIANGLES,run.first,run.count);
      } else gl.drawArrays(gl.TRIANGLES,0,resource.count);
    };
    const drawOwnedTransparent=(resource,matrix,category=null)=>{
      if(secondaryActive)lightField.bindResponseLineage(resource);
      return drawTransparent(resource,faced(matrix),secondaryActive||scalarFieldActive?group=>setFieldCategory(group??category):null);
    };
    const drawOpaqueMesh=(resource,matrix,emissionDirect=false,category=null,shadowModel=null)=>{
      if(!resource?.count)return;
      setTransform(matrix,shadowModel);drawOwnedMesh(resource,category);
      if(secondaryActive)opaqueDraws.push({resource,matrix,emissionDirect,category});
    };
    const drawGlassMesh=(resource,matrix,sorted=true,category=null,shadowModel=null)=>{
      if(!resource?.count)return;
      if(secondaryActive||dofActive)transparentDraws.push({resource,matrix,sorted,category});
      if(secondaryActive)return;
      setTransform(matrix,shadowModel);if(sorted)drawOwnedTransparent(resource,matrix,category);
      else drawOwnedMesh(resource,category);
    };
    // Real room fixtures, each a fixed scene object nailed in place in the
    // room, exactly like the checkerboard backdrop/floor -- none of them
    // move with the camera. Positions/colours shared with studioLightRig()
    // via computeFixtureRoles()/ROOM_FIXTURES so the ray-traced photo
    // bridge renders the identical rig, not an independently-guessed one.
    // Rigid physics moves the subject inside the captured static Studio.
    // Re-aiming the fixtures at its moving COM also rebuilds their housings
    // and stands, silently changing the rendered collision environment.
    const lightTarget=scenePhysics.active?.capture.state.subject.position??
      (simOn&&particleWorld?particleWorld:[object[12],object[13],object[14]]);
    const {fixtureRoles, roleColor, roleStrength}=computeFixtureRoles(lightTarget);
    const manualFlash=triggerGrid?.levels(performance.now());
    if(manualFlash)for(let i=0;i<roleStrength.length;i++)if(manualFlash.active.has(`studio:${i}`))
      roleStrength[i]*=manualFlash.gains[`studio:${i}`]??0;
    if(manualFlash)for(let i=0;i<roleColor.length;i++)for(let channel=0;channel<3;channel++){
      const receiver=`filter:studio:${i}:${'rgb'[channel]}`;
      if(manualFlash.active.has(receiver))roleColor[i][channel]*=Math.min(1,manualFlash.gains[receiver]??0);
    }
    rebuildStandMeshes(fixtureRoles);
    const previewShops=structuredClone(shopLightState());
    if(manualFlash){
      previewShops.fixtures.forEach((fixture,i)=>{
        const receiver=`shop:${fixture.id}`;
        if(manualFlash.active.has(receiver))fixture.dimmer*=manualFlash.gains[receiver]??0;
        else if(manualFlash.shopCutoff)fixture.dimmer=0;
      });
    }
    writeShopLightEmitterRows(tables.pbr.data,tables.pbr.table.floats_per_record,FIXTURE_MAT_BASE+STUDIO_FIXED_MATERIAL_ROWS,previewShops,{profiles:shopEmissionProfiles});
    // The same emissive rows feed Phong and its particulate ribbons. The
    // MachineSim solve sets each placed laser's power; the trigger grid can
    // then switch its already powered output for a flash.
    const opticsState=opticsStationState();
    const previewLighting=studioBuilderLighting('studio'),previewTable=previewLighting.table;
    const electricalOptions={station:opticsState,catalogue:opticsParts,
      bounds:studioRoomBounds(Number(previewLighting.controls['room-scale']),tableFloorDrop(previewTable)),
      table:previewTable,unitM:studioSubjectTransform(false,'studio').unitM};
    const electricalGains=previewStudioElectricalGains(electricalOptions);
    for(const [id,gain] of Object.entries(electricalGains)){
      const readout=$(`optics-${id}-solved`);
      if(readout)readout.value=Number(gain).toFixed(2);
    }
    const cable=previewStudioElectricalCables(electricalOptions);
    if(cable!==cableMeshSource){
      dispose(cableOpaque);cableOpaque=null;cableMeshSource=cable;
      if(cable){
        const cableFaces=[];
        for(let triangle=0;triangle<cable.materials.length;triangle++){
          const material=ids[cable.materials[triangle]],v=cable.vertices_m;
          if(!Number.isSafeInteger(material)||v.length!==9*cable.materials.length)
            throw Error('Machine cable mesh has no Studio material or complete triangles');
          const point=k=>[0,1,2].map(axis=>v[triangle*9+k*3+axis]/electricalOptions.unitM);
          cableFaces.push([point(0),point(1),point(2),material]);
        }
        cableOpaque=mesh(cableFaces);
      }
    }
    const laserGains=Object.fromEntries(opticsState.parts.filter(p=>p.part==='laser-module'||
      p.part.startsWith('laser-module/')).map(p=>{
        const receiver=`laser:${p.id}`;
        const flash=manualFlash?.active.has(receiver)?manualFlash.gains[receiver]??0:1;
        return [p.id,(p.level>0?(electricalGains[p.id]??0)/p.level:0)*flash];
      }));
    writeOpticsEmitterRows(tables.pbr.data,tables.pbr.table.floats_per_record,FIXTURE_MAT_BASE+STUDIO_OPTICS_MATERIAL_BASE,
      opticsState,opticsParts,shopEmissionProfiles,ids,laserGains);
    studioUvMaterial();
    const displayedShop=rebuildShopMeshes();
    // Real emitter registration (the same process spectral-analyzer's own
    // camera uses to derive lights from emissive material groups:
    // _derive_gl_lights in demo_pluck_gl.py -- position = the emitter's own
    // centroid, intensity = its physical area, so the shader's existing
    // inverse-square + emitter-radius-softening falloff (uLightIntensity
    // interpreted as area, "emitter_r2 = area/(4*pi)") is genuinely
    // physically driven, not an arbitrary point-light guess). Each fixture
    // is tagged with its own group id (shared with its mesh's aGroupId, see
    // quadFace/circleFace calls below) so it excludes itself from its own
    // light per the shader's `uLightGroupId[i] == vGroupId` self-skip.
    // Spot cone angles come from the authored shape vocabulary shared with
    // the ray-traced photo path (ray_order.py's scrim/grid/snoot/bare).
    const coneAngles={bare:null, scrim:[70,40], grid:[45,25], snoot:[18,8]};
    const lightPos=[], lightColor=[], lightIntensity=[], lightGroup=[], lightSpotDir=[], lightSpotCone=[];
    // Shop fixtures enter the same registration loop as the original disk/panel
    // fixtures. Their position and area come from the actual emissive mesh;
    // no separate triangle sample lights or invented directional cones.
    // Preserve every laser when the shader's 100-light array cannot hold every
    // forward-face triangle. The single centroid keeps the same total area.
    const useOpticsFaceSamples=fixtureRoles.length+displayedShop.emitters.length+
      displayedOpticsEmitters.reduce((n,emitter)=>n+emitter.samples.length,0)<=100;
    // Pluck's shadow array is indexed by light number. Put the two table
    // fixtures first so their depth layers cover the assembled Machine parts.
    const fixtureOrder=[7,8,...fixtureRoles.map((_,i)=>i).filter(i=>i!==7&&i!==8)];
    const registeredFixtures=[...fixtureOrder.map(i=>({...fixtureRoles[i],color:roleColor[i],strength:roleStrength[i]})),
      ...displayedShop.emitters.map(emitter=>({pos:emitter.position,area:emitter.surfaceAreaStudio,
        mat:emitter.groupId,shape:"bare",strength:1,
        color:Array.from(tables.pbr.data.slice(emitter.materialId*tables.pbr.table.floats_per_record+8,
          emitter.materialId*tables.pbr.table.floats_per_record+11))})),
      ...displayedOpticsEmitters.flatMap(emitter=>(useOpticsFaceSamples?emitter.samples:
        [{position:emitter.position,areaStudio:emitter.surfaceAreaStudio}]).map(sample=>{
        const angular=shopEmissionProfiles.records.find(record=>record.key===emitter.profile)?.preview_phong_angular;
        return {pos:sample.position,area:sample.areaStudio,mat:emitter.groupId,
          dir:emitter.direction,coneCos:angular?[angular.cos_inner,angular.cos_outer]:null,
          angularGain:angular?.radiance_gain??1,strength:1,shape:'bare',
          color:Array.from(tables.pbr.data.slice(emitter.materialId*tables.pbr.table.floats_per_record+8,
            emitter.materialId*tables.pbr.table.floats_per_record+11))};
      }))];
    const setLights=()=>{
    const lightView=faced(view);
    lightPos.length=lightColor.length=lightIntensity.length=lightGroup.length=lightSpotDir.length=lightSpotCone.length=0;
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
    gl.uniform1i(loc(P,"uNumLights"),lightPos.length);
    for (let i=0;i<lightPos.length;i++) {
      gl.uniform3fv(loc(P,`uLightPos[${i}]`),lightPos[i]);
      gl.uniform3fv(loc(P,`uLightColor[${i}]`),lightColor[i]);
      gl.uniform1f(loc(P,`uLightIntensity[${i}]`),lightIntensity[i]);
      gl.uniform1i(loc(P,`uLightGroupId[${i}]`),lightGroup[i]);
      gl.uniform3fv(loc(P,`uLightSpotDir[${i}]`),lightSpotDir[i]);
      gl.uniform2fv(loc(P,`uLightSpotCone[${i}]`),lightSpotCone[i]);
    }
    };
    // Fixture geometry and its material rows are built once per frame, before any face is drawn.
    {
      const pbrStride=tables.pbr.table.floats_per_record;
      writeStudioFixtureRows(tables.pbr.data,pbrStride,FIXTURE_MAT_BASE,roleColor,roleStrength);
      tables.pbr.update();
    }
    const fixtureFaces=buildFixtureFaces(fixtureRoles, FIXTURE_HOUSING_MAT);
    // Debug-only coordinate labels: real extruded glyph geometry (not an
    // HTML overlay) floated above each fixture, spelling its world X/Y/Z so
    // the position is readable directly off the rendered scene. No
    // minus-sign glyph exists in the exported alphabet, so a negative value
    // is spelled with a leading "N" (e.g. "Y" "N34" means Y = -34).
    if ($("debug-coords") && $("debug-coords").checked) {
      const fmt=(n)=>(n<0?"N":"")+String(Math.round(Math.abs(n)));
      for (const role of fixtureRoles) {
        const labelPos=role.pos.map((x,i)=>x+(i===1?0.6:0));
        const text=`X${fmt(role.pos[0])}Y${fmt(role.pos[1])}Z${fmt(role.pos[2])}`;
        fixtureFaces.push(...stringFaces(text, labelPos, role.dir, 0.3, FIXTURE_LABEL_MAT));
      }
    }
    if (fixtureMeshes) dispose(fixtureMeshes);
    fixtureMeshes=mesh(fixtureFaces);
    // One view of the scene: the camera's, or one cube face.
    let shadowPrepared=false;
    const drawScene=()=>{
    if(!shadowPrepared){
      const casters=[];
      const add=(resource,model=null)=>{if(resource?.count)casters.push({resource,model});};
      if(!simOn&&!replacingScene){
        add(tableOpaque);add(cableOpaque);add(standOpaque);add(shopOpaque);
        if(studioControlValue('checker')){add(checkerMesh);add(backdropMesh);}
      }
      add(importedSceneMesh);
      if(simOn){add(sim.cageOpaque,caseM);for(const model of particleObjects)add(interior,model);}
      else if(studioMarbleInWorld()){
        const model=multiply(object,preview);add(interior,model);add(glassOpaque,model);
      }
      const room=studioRoomBounds(studioRoomScale(),studioFloorDrop());
      const far=Math.hypot(room.rightX-room.leftX,room.ceilingY-room.floorY,room.frontZ-room.backZ)+8;
      shadowMatrices=studioShadow.render(registeredFixtures.slice(0,2),casters,far);
      shadowPrepared=true;
    }
    opaqueDraws.length=0;transparentDraws.length=0;scalarFieldActive=false;
    setTransform(mv);setLights();
    field(P,"uLightCalibration",1); field(P,"uExposure",2**Number(phongExposure?.value??0)); field(P,"uFieldGain",0);
    integer(P,"uLinearOutput",Number(secondaryActive||linearRecording&&dofActive));
    if(!secondaryActive&&lightField?.hasReceivers)scalarFieldActive=lightField.bind(P,faced(view),subject.unitM,OBJECT_CENTER);
    field(P,"uAmbientFloorGain",0); // no invisible indirect-light floor: pure emitter lighting only
    gl.uniformMatrix3fv(loc(P,"uCatCcmMatrix"),false,new Float32Array([1,0,0,0,1,0,0,0,1]));
    integer(P,"uEnableSpecular",1); integer(P,"uEnableEmissionDirect",0); integer(P,"uRenderPass",0);
    integer(P,"uThermalEmission",0); field(P,"uThermalGain",0); field(P,"uThermalRefK",1000); field(P,"uThermalFloorK",720);
    integer(P,"uShadowEnabled",Number(shadowMatrices.length>0)); integer(P,"uShadowLightCount",shadowMatrices.length);
    gl.uniform2f(loc(P,"uShadowTexelSize"),1/studioShadow.size,1/studioShadow.size);
    field(P,"uShadowBias",.0015);
    if(shadowMatrices.length)gl.uniformMatrix4fv(loc(P,"uShadowMatrices[0]"),false,
      new Float32Array(shadowMatrices.flatMap(matrix=>Array.from(matrix))));
    gl.vertexAttribI4i(4,0,0,0,0); gl.vertexAttribI4i(5,1,0,0,0); gl.vertexAttrib3f(6,0,0,0); gl.vertexAttrib2f(3,0,0);
    gl.vertexAttribI4ui(7,0,0,0,0);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND); gl.depthMask(true);
    if (!simOn&&!replacingScene&&tableOpaque?.count) {
      drawOpaqueMesh(tableOpaque,view);setTransform(mv);
    }
    if(!simOn&&!replacingScene&&cableOpaque?.count){
      drawOpaqueMesh(cableOpaque,view);setTransform(mv);
    }
    if(!simOn&&!replacingScene&&!cameraEyeView&&cameraTripodMesh?.count){
      drawOpaqueMesh(cameraTripodMesh,view);setTransform(mv);
    }
    if(tableView){const grid=tableSetupGridMesh(tableView,h,subject.unitM*1000);if(grid?.count){drawOpaqueMesh(grid,view);setTransform(mv);}}
    if(!replacingScene&&standOpaque?.count) {
      drawOpaqueMesh(standOpaque,view);setTransform(mv);
    }
    if (simOn&&sim.cageOpaque) {
      drawOpaqueMesh(sim.cageOpaque,multiply(view,caseM));setTransform(mv);
    } else if (!simOn&&!replacingScene&&studioControlValue("checker") && checkerMesh) {
      drawOpaqueMesh(checkerMesh,view,false,STUDIO_SCENE_PART_GROUP.room);
      if (backdropMesh && backdropMesh.count) {
        drawOpaqueMesh(backdropMesh,view,false,STUDIO_SCENE_PART_GROUP.backdrop);
      }
      setTransform(mv);
    }
    if(importedSceneMesh?.count){
      integer(P,"uEnableEmissionDirect",1);
      drawOpaqueMesh(importedSceneMesh,view,false,STUDIO_SCENE_PART_GROUP.room);
      integer(P,"uEnableEmissionDirect",0);setTransform(mv);
    }
    // Real emissive light-fixture geometry: visible quads, sized and shaped
    // per photographic role, each with its own PBR row (not shared) so its
    // glow brightness is genuinely linked to its own power slider below --
    // rewritten every frame as baseColor*liveStrength, not a fixed boot-time
    // value. A slightly larger, slightly recessed black "housing" quad sits
    // behind each glowing panel (its own non-emissive matte material), so
    // every fixture reads as a real light body with a visible lit face, not
    // a bare floating rectangle. These are what the user actually sees as
    // "the lights" -- not an invisible point the uLightPos/uLightIntensity
    // uniforms above still separately drive for the marble's own shading.
    // Each panel faces the subject at the room's origin (aimAt below).
    integer(P,"uEnableEmissionDirect",1);
    // key/background/kickerL/kickerR/fill are real world-space coordinates
    // (fixed room constants, or the live camera axis for fill), exactly
    // like the checkerboard backdrop and the marble itself -- drawn with
    // the same `view` matrix, not an identity-transform shortcut.
    if(!replacingScene)drawOpaqueMesh(fixtureMeshes,view,true,STUDIO_SCENE_PART_GROUP.fixture);
    if(!replacingScene&&shopOpaque?.count)drawOpaqueMesh(shopOpaque,view,true);
    integer(P,"uEnableEmissionDirect",0);
    setTransform(mv);
    if(haveParticle&&(simOn||studioMarbleInWorld())) for(const model of simOn?particleObjects:[object]) {
      const modelView=simOn?multiply(view,model):mv;
      setTransform(modelView);
      gl.disable(gl.BLEND);gl.depthMask(true);
      drawOpaqueMesh(interior,modelView,false,simOn?null:"subject",model);
      gl.disable(gl.BLEND);gl.depthMask(true);
      drawOpaqueMesh(glassOpaque,modelView,false,simOn?null:"subject",model);
      gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
      if(!simOn&&(tableTransparentFaces.length||standTransparentFaces.length||shopTransparentFaces.length||cameraTripodTransparentFaces.length||importedSceneTransparentFaces.length)) {
        drawGlassMesh(transparentSet(multiply(object,preview)),view);
      } else drawGlassMesh(glass,modelView,true,simOn?null:"subject",model);
    }
    if(!simOn&&!studioMarbleInWorld()&&
       (tableTransparentFaces.length||standTransparentFaces.length||shopTransparentFaces.length||cameraTripodTransparentFaces.length||importedSceneTransparentFaces.length))
      drawGlassMesh(transparentSet(multiply(object,preview),false),view);
    if(simOn&&sim.cageGlass) {
      setTransform(multiply(view,caseM));gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
      drawGlassMesh(sim.cageGlass,multiply(view,caseM),false);
    }
    if(simOn&&standGlass?.count) {
      setTransform(view);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);drawGlassMesh(standGlass,view);
    }
    if(simOn&&shopGlass?.count) {
      setTransform(view);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);drawGlassMesh(shopGlass,view);
    }
    if(secondaryActive) {
      secondaryField.finish({linearOutput:linearRecording&&dofActive,
        bind:shader=>lightField.bindSecondary(shader,view,subject.unitM,OBJECT_CENTER),
        drawOpaque(shader){drawingProgram=shader;for(const {resource,matrix,emissionDirect,category}of opaqueDraws){
          integer(shader,"uEnableEmissionDirect",Number(emissionDirect));setTransform(matrix);
          drawOwnedMesh(resource,category);}},
        drawTransparent(shader){drawingProgram=shader;integer(shader,"uEnableEmissionDirect",0);
          for(const {resource,matrix,sorted,category}of transparentDraws){setTransform(matrix);
            if(sorted)drawOwnedTransparent(resource,matrix,category);else drawOwnedMesh(resource,category);}}});
      drawingProgram=P;gl.useProgram(P);setTransform(mv);
    }
    if(dofActive&&transparentDraws.length) {
      // The color pass blended glass without writing depth. Give the lens its
      // nearest visible glass depth instead of the opaque table behind it.
      // This depth-only pass does not alter any of the finished glass colors.
      const priorDepthFunc=gl.getParameter(gl.DEPTH_FUNC),priorColorMask=gl.getParameter(gl.COLOR_WRITEMASK);
      gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);gl.disable(gl.BLEND);
      gl.colorMask(false,false,false,false);gl.depthMask(true);
      try {
        for(const {resource,matrix} of transparentDraws) {
          setTransform(matrix);gl.bindVertexArray(resource.vao);
          gl.drawArrays(gl.TRIANGLES,0,resource.count);
        }
      } finally {
        gl.bindVertexArray(null);gl.colorMask(...priorColorMask);gl.depthFunc(priorDepthFunc);
      }
    }
    // Live rays owns its laser image through the native T5 sensor and air medium.
    // The Phong beam display belongs only to the Phong preview.
    if(!simOn&&!replacingScene&&!$('live-rays')?.checked&&laserRibbons){
      const sigma=Number(studioControlValue('atmosphere-extinction')??0);
      const albedo=Number(studioControlValue('atmosphere-albedo')??0)/100;
      const g=Number(studioControlValue('atmosphere-g')??0)/100;
      const previewGain=Number(studioControlValue('laser-haze')??25)/100;
      const room=studioRoomBounds(studioRoomScale(),studioFloorDrop());
      const roomDepthM=(room.frontZ-room.backZ)*subject.unitM;
      const haze=particulatePreviewHaze(sigma,albedo,roomDepthM,previewGain);
      const extinctionOut=$("atmosphere-extinction-out");if(extinctionOut)extinctionOut.textContent=`${sigma.toFixed(1)} m⁻¹`;
      const albedoOut=$("atmosphere-albedo-out");if(albedoOut)albedoOut.textContent=`${Math.round(albedo*100)}%`;
      const gOut=$("atmosphere-g-out");if(gOut)gOut.textContent=g.toFixed(2);
      const hazeOut=$("laser-haze-out");if(hazeOut)hazeOut.textContent=`${Math.round(previewGain*100)}%`;
      const ribbonEye=tableView?.eye??(studioWalker?.active?studioWalker.pose().eye:controlledStudioPose().eye);
      laserRibbons.draw({emitters:displayedOpticsEmitters,
        nativeSegments:nativeBeamReadyScene===nativeBeamSceneKey()?nativeBeamSegments:[],
        rayOriginM:OBJECT_CENTER,pbr:tables.pbr.data,
        stride:tables.pbr.table.floats_per_record,haze,unitM:subject.unitM,
        asymmetryG:g,cameraEye:ribbonEye,
        mvp:multiply(faceRotation?faceProjection:cameraProjection,faced(view)),
        time:sceneNow/1000,exposure:2**Number(phongExposure?.value??0),
        linearOutput:linearRecording&&dofActive});
      gl.useProgram(P);setTransform(mv);
    }
    gl.depthMask(true); gl.disable(gl.BLEND); gl.bindVertexArray(null);
    };
    if(phongCube){
      // Each face draws into its own tile of the atlas; faces the frame never reaches stay cleared.
      const N=phongCube.faceSize;gl.enable(gl.SCISSOR_TEST);
      try{
        for(const face of phongCube.faces){
          const x=face.tile[0]*N,y=face.tile[1]*N;gl.viewport(x,y,N,N);gl.scissor(x,y,N,N);
          gl.depthMask(true);gl.colorMask(true,true,true,true);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
          if(!face.needed)continue;
          faceRotation=face.matrix;drawScene();
        }
      }finally{faceRotation=null;gl.disable(gl.SCISSOR_TEST);gl.viewport(0,0,w,h);}
      setTransform(mv);
    } else drawScene();
    const lighting=studioRenderState("studio");
    if(lastStudioFrame&&(lastStudioFrame.geometry!==lastGeometry||
        !sameStudioTransitionState(lastStudioFrame.lighting,lighting)))studioSceneRevision++;
    const mode=$("preview-motion").value,rollLocked=$("inertia-lock").checked;
    // Reuse rollingStep's existing no-slip velocity at the displayed angular
    // state. Visual preview motion has no native velocity handoff yet.
    const omega=rollState&&!rollLocked?rollState.angularVelocity:[0,0,0],r=subject.radiusM;
    const motion={mode,axis,angle,roll:rollState?structuredClone(rollState):null,rollLocked,age:0,
      velocityM:mode==="off"?[-r*omega[2],0,r*omega[0]]:null,
      angularVelocity:mode==="off"?[...omega]:null};
    lastStudioFrame={revision:studioSceneRevision,engine:simOn?"particle":scenePhysics.active?"scene-physics":"visual",geometry:lastGeometry,lighting,
      subject,model:simOn?null:multiply(object,preview),view,fovDegrees:viewFovDegrees,aspect:w/h,tilt_shift:dofCamera.tilt_shift,fixtureRoles,roleColor,roleStrength,
      orbit:{yaw,pitch,distance,target:[...studioOrbitTarget]},
      room:studioControlValue("checker","studio")?studioRoomBounds(studioRoomScale("studio"),studioFloorDrop("studio")):null,motion};
    void updateNativeBeams();
    updateActiveBounds(subject,multiply(object,preview),multiply(cameraProjection,view),w,h);
    if(dofActive)try {
      const blur=!!($("studio-dof")?.checked||recordingLens),film=filmIrradianceRatio(dofCamera),eyeGain=viewerEyeHeld?(film>0?1/film:1):viewerEye.gain(film);
      studioDof.eyeCurve(eyeCurve.learning&&!viewerEyeHeld?eyeCurve.weights:[0,0,0]);
      studioDof.lowLightRange(viewerEyeHeld?0:Number($("viewer-eye-low-light")?.value??0));
      studioDof.finish(dofCamera,{unitM:subject.unitM,near:viewNear,far:viewFar,blur,gain:film*eyeGain,
        exposure:2**Number(phongExposure?.value??0),cube:phongCube,output:[w,h]});
      meterViewerEye(recordingLens);
      const lightText=film>0?`Film light ${Math.log2(film).toFixed(2)} stops of scene radiance (π a²/v²${dofCamera.working_f_number?`, working f/${dofCamera.working_f_number.toFixed(2)}`:""}); viewer's eye ${(viewerEye.stops??0).toFixed(2)} stops, ${viewerEye.adapting&&!recordingLens?"adapting":"held"}${eyeCurve.learning?`; learned curve darks ${eyeCurve.weights.map(v=>(v>=0?"+":"")+v.toFixed(2)).join(", mids ").replace(/, mids ([^,]*), mids /,", mids $1, highs ")} stops`:""}.`:"No pupil: no light reaches the film.";
      const eyeStatus=$("viewer-eye-status");if(eyeStatus&&eyeStatus.textContent!==lightText)eyeStatus.textContent=lightText;
      const warpText=phongCube?` Preview resampled to the ${phongCube.projection} projection from ${phongCube.faces.filter(f=>f.needed).length} cube faces of ${phongCube.faceSize} px about the pupil.`:"";
      dofStatus((opticsError?`Showing last valid Phong optics: ${opticsError}`:blur?
        `Phong DOF: focus ${(dofCamera.focus_distance_m*1000).toFixed(1)} mm, pupil diameter ${(dofCamera.aperture_radius_m*2000).toFixed(2)} mm. Nearest-surface depth; 64 px blur-radius limit.`:
        "Phong DOF blur off; the aperture still sets the light on the film. Photos and live rays retain their lens settings.")+warpText);
    }catch(error){studioDof.cancel();$("studio-dof").checked=false;if(recordingLens)throw error;dofStatus(`Phong DOF unavailable: ${error.message}`);}
    else if(!$("studio-dof")?.checked&&!$("studio-dof-status")?.textContent.startsWith("Phong DOF unavailable"))dofStatus("Phong DOF off. Photos and live rays retain their lens settings.");
    if(dofActive && $("studio-dof")?.checked && !opticsError && !recordingLens)autofocus.frame(dofCamera);
  }
    // Copies the finished primary/secondary/DOF output, never the ray overlay.
    if(P&&interior)await phongCapture.frame(recordingSample);
    if(message.textContent.startsWith('Studio preview unavailable: '))message.textContent='';
  } catch(error) {
    autofocus.cancel(`Autofocus stopped: ${error.message}`);
    phongCapture.fail(error);
    lastStudioFrame=null;message.textContent='Studio preview unavailable: '+(error.message||String(error));
  } finally {secondaryField?.cancel();if(dofActive)studioDof.cancel();P=ordinaryPrimary;if(P)gl.useProgram(P);}
  exposureClock.completeTick();
  renderStudioHotbar();
  try{rememberStudioAssembly();}catch(error){$('studio-inventory-status').textContent=`Studio assembly save unavailable: ${error.message}`;}
  requestAnimationFrame(frame);
}
async function boot() {
  const loading = window.meowdokuLoading;
  try {
    if (!gl) return;
    const [vertex,fragment,assets]=await Promise.all([
      fetch("shaders/base_material.webgl.studio.vert.glsl").then((r)=>{ if(!r.ok) throw Error(`vertex shader ${r.status}`); return r.text(); }),
      fetch("shaders/base_material.webgl.shadow.frag.glsl").then((r)=>{ if(!r.ok) throw Error(`fragment shader ${r.status}`); return r.text(); }),
      fetch("assets.json").then((r)=>{ if(!r.ok) throw Error(`materials ${r.status}`); return r.json(); })]);
    loading?.initializing("Marble Studio shaders and materials");
    shopEmissionProfiles=assets.emitterProfiles;
    opticsParts=opticsCatalogue(assets.lightTableParts);
    studioProgrammerMachine=assets.lightTableParts.programmer;
    studioPlayerRecord=assets.studioPlayer;
    ids=assets.material_index || {};
    glyphMeshes=assets.meshes||{};
    for (const name of ["marble_clear_glass","marble_milk_glass","marble_cat_eye_blue","marble_cat_eye_green","marble_cat_eye_amber"])
      if (!Number.isInteger(ids[name])) throw Error(`material ${name} is absent from assets.json; export the catalogue`);
    const source=fragment.replace(/^(#version[^\n]*\n)/,"$1#define PLUCK_TRANSMISSION 1\n#define PLUCK_PREMULTIPLIED_GLASS 1\n");
    P=program(vertex,source);
    laserRibbons=createLaserRibbonRenderer(gl);
    try {
      fieldPrimary=program(vertex,source);
      secondaryField=createStudioSecondaryField({gl,primary:fieldPrimary,secondary:program(vertex,secondaryFieldFragment(source))});
    }
    catch(error){$("phong-field-secondary").checked=false;$("phong-field-secondary").disabled=true;
      $("phong-secondary-status").textContent=`Secondary passes unavailable: ${error.message}`;}
    gl.useProgram(P);
    const extra=studioMaterialExtras(assets), authoredRows=studioMaterialBase(assets,extra);
    coatedId=extra.coated; paintAId=extra.paintA; paintBId=extra.paintB;
    tables=Object.fromEntries(Object.entries(assets.materials).map(([name,table])=>[name,floatTexture(table,{pbr:0,phong:1,enamel:2,texstack:3}[name],authoredRows)]));
    // Twelve reserved spare PBR rows floatTexture() already over-allocates
    // beyond every named and private authored row -- real material-table
    // slots, not a side channel: 10 distinct emissive rows, one per light
    // role, plus one shared matte-black "housing" row. Pure emitters: black
    // albedo (nothing to reflect), emission holds the glow colour; frame()
    // rewrites each row's emission every frame as baseColor*liveStrength, so
    // the fixture's own glow is actually linked to its power slider, not a
    // fixed boot-time value. Housing: non-zero albedo but zero emission, a
    // visible dark body behind each glowing panel.
    const pbrStride=tables.pbr.table.floats_per_record;
    FIXTURE_MAT_BASE=authoredRows;
    FIXTURE_HOUSING_MAT=FIXTURE_MAT_BASE+STUDIO_LIGHTS.length;
    initializeStudioFixtureRows(tables.pbr.data,pbrStride,FIXTURE_MAT_BASE);
    FIXTURE_LABEL_MAT=FIXTURE_MAT_BASE+STUDIO_LIGHTS.length+1;
    tables.pbr.update();
    // The PBR table's emission colour is gated by the texstack table's own
    // per-material emit_gain (tx_emit_gain, texstack offset 8): zero by
    // default for these spare rows, which silently zeroed every fixture's
    // glow no matter what the PBR emission or the power sliders said. Set
    // emit_gain=1 and emit_layer=-1 (no UV emission texture override) for
    // all reserved rows so the emission written to pbr.data above actually
    // reaches the screen.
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
    const names=Object.keys(ids).filter((name)=>Number.isInteger(ids[name])).sort();
    registerMaterialFeatures(ids,id=>Array.from({length:16},(_,k)=>read('pbr',id,k)));
    for (const [select,initial] of [["shell","marble_clear_glass"],["confetti-material","metal_gold"],["mark-material","metal_gold"],["backdrop-material","stone_onyx"],
      ["floor-material-a","white_plaster"],["floor-material-b","white_plaster"],
      ["wall-material-a","white_plaster"],["wall-material-b","white_plaster"],
      ["ceiling-material-a","white_plaster"],["ceiling-material-b","white_plaster"]]) {
      if (!$(select)) continue;
      for (const name of names) { const option=document.createElement("option"); option.value=name; option.textContent=materialLabel(name); $(select).append(option); }
      $(select).value=initial;
    }
    studioLighting=setupStudioLighting(document,computeFixtureRoles().fixtureRoles,names,{
      captureMaterials:captureSceneMaterialEdits,restoreMaterials:restoreSceneMaterialEdits,opticsParts,
      getSubjectInSeat:()=>studioInventory?.objectFor('studio/subject').placement.custody==='placed',
      loadOpticalTransform:loadGimbalOpticalTransform,
      scanOpticalTransform:scanGimbalOpticalTransform,
      previewOpticalScanPose:previewGimbalOpticalScanPose,
      finishOpticalScanPreview:finishGimbalOpticalScanPreview,
      fitOpticalTransform:fitGimbalOpticalTransform,
      buildPointKernel:buildGimbalPointKernel,
      validatePointKernel:validateGimbalPointKernel,
      sendPoseMixer:sendStudioPoseMixer,
      setPoseMixerCables:setStudioPoseCables,
      validateShopPlacement:profile=>{
        const subject=studioScaleTransform(profile.scale,Number($("radius-mm").value),profile.table.enabled);
        studioShopLightGeometry(profile.shopLights,ids,shopLightEmitterAllocations(profile.shopLights,FIXTURE_MAT_BASE+STUDIO_FIXED_MATERIAL_ROWS),{
          bounds:studioRoomBounds(Number(profile.controls["room-scale"]),tableFloorDrop(profile.table)),unitMm:subject.unitM*1000});
      },
      lightGuideRole:(id,subject,poses,sizes,tools)=>computeFixtureRoles(subject,"exposure",poses,sizes,tools).fixtureRoles[STUDIO_LIGHTS.findIndex(light=>light.id===id)],
      standWarnings:profile=>{
        const subject=studioScaleTransform(profile.scale,Number($("radius-mm").value),profile.table.enabled);
        const bounds=studioRoomBounds(Number(profile.controls["room-scale"]),tableFloorDrop(profile.table));
        const roles=computeFixtureRoles(subject.subjectCenter,"exposure",profile.poses,profile.fixtureSizes,profile.lightTools).fixtureRoles;
        const warnings=lightStandPlacementWarnings(profile.lightStands,roles,bounds.floorY,{bounds,unitMm:subject.unitM*1000,
          fixtureVertices:role=>buildFixtureFaces([role],FIXTURE_HOUSING_MAT).flatMap(face=>face.slice(0,3))});
        if(profile.lightStands.enabled&&profile.lightStands.backdropSupport){
          const faces=backdropFaces({count:Number(profile.controls['backdrop-layers']),material:profile.controls['backdrop-material'],
            sweep:profile.controls['backdrop-sweep'],layers:profile.backdrops,wallZ:bounds.backZ,floorY:bounds.floorY,table:profile.table},ids);
          const layout=backdropSupportLayout(faces.flatMap(face=>face.slice(0,3)),bounds.floorY,{bounds,unitMm:subject.unitM*1000});
          if(!layout.available)warnings.push({lightId:'Backdrop holder',message:layout.reason});
        }
        return warnings;
      },
      fixtureVertices:(poseId,state,subject,sizes,tools)=>{
        const index=STUDIO_LIGHTS.findIndex(light=>light.id===poseId);
        const role=computeFixtureRoles(subject,"exposure",state,sizes,tools).fixtureRoles[index];
        return buildFixtureFaces([role],0).flatMap(face=>face.slice(0,3));
      },
      onChange:()=>{photo.sceneChanged();liveRay?.sceneChanged();},
      onBackdropChange:()=>{if(fabricMotion)stopFabricMotion();dispose(backdropMesh);backdropMesh=backdropRoll();},
      onGoboChange:()=>rebuildTable(),
      onRoomChange:()=>{dispose(checkerMesh);checkerMesh=checkerboard();rebuildTable();},
    });
    let savedAssembly=null;
    if(studioPlayerRecord.persistence)try{
      studioAssemblyStore=studioAssemblyPersistence(studioPlayerRecord);
      savedAssembly=studioAssemblyStore.load();
      if(savedAssembly?.station)studioLighting.optics.setState(savedAssembly.station);
    }catch(error){$('studio-inventory-status').textContent=`Saved Studio assembly unavailable: ${error.message}`;}
    const initialWalkScene=studioWalkScene();
    studioInventory=createStudioInventory(studioPlayerRecord,initialWalkScene.objects);
    if(savedAssembly?.player)try{
      studioInventory.restore(savedAssembly.player,initialWalkScene.objectIds);
      $('studio-inventory-status').textContent='Restored the Living Map inventory and placed Studio objects.';
    }catch(error){$('studio-inventory-status').textContent=`Saved inventory unavailable: ${error.message}`;}
    studioLighting.optics.refresh();
    studioAssemblyStationKey=JSON.stringify(studioLighting.optics.getState());
    $('fabric-tall-preset').addEventListener('click',()=>{
      const layers=studioLighting.backdrops.getState();
      layers[0]=tallMountedFabricLayer(layers[0]);
      studioLighting.backdrops.setState(layers);
      studioLighting.surfaces.advancedBackdropChanged();
      $('backdrop-material').value='fabric_muslin_white';
      $('backdrop-layers').value='1';
      studioLighting.invalidateRenderState();
      $('backdrop-layers').dispatchEvent(new Event('input',{bubbles:true}));
      photo.sceneChanged();liveRay?.sceneChanged();
      fabricStatus('Tall 16 × 16 fabric mounted. Save the lighting profile to keep it.');
    });
    $('fabric-motion-start').addEventListener('click',startFabricMotion);
    $('fabric-motion-pause').addEventListener('click',async()=>{
      if(!fabricMotion)return;
      const next=fabricMotion.frozen?'resume':'pause';
      try{await fabricRequest({action:next,token:fabricMotion.token});
        fabricMotion.frozen=next==='pause';
        $('fabric-motion-pause').textContent=fabricMotion.frozen?'Resume fabric':'Pause fabric';
        fabricStatus(fabricMotion.frozen?'Nodus fabric paused.':'Nodus fabric reacting.');
      }catch(error){fabricStatus(error.message);}
    });
    $('fabric-motion-stop').addEventListener('click',async()=>{await stopFabricMotion();
      dispose(backdropMesh);backdropMesh=backdropRoll();fabricStatus('Fabric motion stopped.');});
    if (!publishedStudio) triggerGrid=mountMarbleTriggerGrid({doc:document,getReceivers:()=>[
      ...STUDIO_LIGHTS.map((_,i)=>`studio:${i}`),
      ...shopLightState().fixtures.map(fixture=>`shop:${fixture.id}`),
      ...opticsReceivers(opticsStationState(),opticsParts),
      ...STUDIO_LIGHTS.flatMap((_,i)=>['r','g','b'].map(channel=>`filter:studio:${i}:${channel}`))]});
    mountStageProgrammer();
    $('stage-programmer-enabled').addEventListener('change',()=>{
      rebuildTable();photo.sceneChanged();liveRay?.sceneChanged();
    });
    copyCoating(); copyPaint(); checkerMesh=checkerboard(); backdropMesh=backdropRoll();rebuildTable();
    if ($("backdrop-layers-out")) $("backdrop-layers-out").value=$("backdrop-layers").value;
    if ($("room-scale-out")) $("room-scale-out").value=$("room-scale").value;
    for(const shader of [P,fieldPrimary].filter(Boolean)) {
      gl.useProgram(shader);
      for (const [name,unit] of Object.entries({turing_ssbo_pbr:0,turing_ssbo_phong:1,turing_ssbo_enamel:2,turing_ssbo_texstack:3,
        uEmitUv:4,uColorUv:5,uDepthUv:6,uRemitUv:7,uFieldVolume:8,uShadowMaps:9,turing_ssbo_thermal_k:10})) integer(shader,name,unit);
    }
    gl.useProgram(P);
    studioUvEmit=flatArray(4,[0,255,128,255],256);
    studioUvColor=flatArray(5,[255,255,255,255],256);
    flatArray(6,[128,255,255,255]); flatArray(7,[0,0,0,0]);
    photo.subscribeCompletedHdr(async source=>{
      const token=++studioUvToken;
      if(!source){studioUvSourceId=null;setStudioUvPage(null);return;}
      if(source.id===studioUvSourceId&&studioUvPage)return;
      try{
        const digest=source.id.slice(0,64);
        const response=await fetch(`/api/marble_photo?digest=${digest}`,{cache:'no-store'});
        if(!response.ok)throw Error(`Studio photo status HTTP ${response.status}`);
        const status=await response.json();
        if(token!==studioUvToken)return;
        const uvReceipt=status.uv_footprints||status.uv_footprint_slices?.[0];
        if(status.state!=='complete'||status.digest!==digest||!uvReceipt){
          studioUvSourceId=null;setStudioUvPage(null);return;
        }
        const decoded=await fetchStudioUvFootprints(digest,uvReceipt);
        if(token!==studioUvToken)return;
        if(decoded.receipt.parts.length!==1)throw Error('Studio UV preview needs one gobo surface');
        const part=decoded.receipt.parts[0];
        const pixels=studioUvPreviewPixels(decoded,part);
        studioUvSourceId=source.id;setStudioUvPage({part,...pixels});
      }catch(error){
        if(token!==studioUvToken)return;
        studioUvSourceId=null;setStudioUvPage(null);
        studioUvNote.textContent=`Gobo UV preview unavailable: ${error.message}`;
        studioUvNote.hidden=false;
      }
    }, {allowMinimized:true});
    const volume=gl.createTexture(); gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_3D,volume);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.NEAREST); gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    gl.texImage3D(gl.TEXTURE_3D,0,gl.RGBA8,1,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
    studioShadow=createStudioShadowPass(gl);
    floatTexture({data:[0],floats_per_record:1},10);
    lightField=createStudioLightField({gl,doc:document,fallbackTexture:volume,getSceneKey:fieldSceneKey,getSceneMaterials:fieldMaterialRows,onChange:()=>{refreshResponseSources();liveRay?.sceneChanged();}});
    refreshResponseSources();
    controls(); syncMaterial(); rebuild({invalidatePhoto:false});
    opticalControls=createOpticalMaterialControls({getContext:()=>({geometry:lastGeometry,
      design:readSubjectDesign(),shell:ids[$('shell').value],selectedMaterial:selected(),
      selectedGroup:selectedSceneGroup(),sceneEngines:{stage:$('scene-stage-engine').value,room:$('scene-room-engine').value},
      updateMaterialTables:()=>tables.pbr.update(),
      names:Object.fromEntries(Object.entries(ids).map(([name,id])=>[id,materialLabel(name)])),
      pbr:{stride:tables.pbr.table.floats_per_record,data:tables.pbr.data}}),
      onChange(change){if(change?.modeChanged)rebuild();else{if(change?.sceneChanged)markSceneMaterialEdited();photo.stale();objectEdited();}}});
    refreshSceneMaterialTargets();
    if (!publishedStudio) objectLibraryControls();
    objectKey=objectSnapshotKey(captureObjectSnapshot());
    if (!publishedStudio) liveRay=createLiveRayView({doc:document,canvas,fieldView,getGeometry:()=>savedObjectSnapshot?.geometry??lastGeometry,
      getOpticalMode:()=>opticalControls?.mode??'legacy',
      ensureSaved:async()=>{if(objectAutosave.enabled)await saveObject();else if(objectAutosave.dirty)throw new Error("Save your object changes or enable autosave first.");},
      getScene:async()=>{const scene=currentCameraOptions(false,{usePhotoCamera:false,channel:'studio'});
        return {...scene,fixtures:studioFixtureWithEmissiveIds(await resolvePhotoElectricalFixture(scene.fixtures,'studio'))};},
      getPose:()=>validatePhotoFocus(studioPhotoCamera(true,{usePhotoCamera:false,channel:'studio'}).camera),
      getFilmResponse:()=>photo.filmResponse()});
    try{enterCameraView();clearCameraEntryError();}
    catch(error){showCameraEntryError(error);}
    frame();
    if (publishedStudio) return;
    initCalibration(document, { saveObject, getGeometry: () => lastGeometry,
      getCameraOptions: () => ({...currentCameraOptions(), filmResponse:photo.filmResponse()}),
      getCalibrationCameraOptions:()=>{
        const base={...currentCameraOptions(),filmResponse:photo.filmResponse()};
        const card=studioLighting.gobos.getState().gobos.find(g=>g.enabled&&g.artwork?.rectangles?.[0]?.id.startsWith('exposure-'));
        if(!card)throw Error('The exposure card is unavailable');
        const subject=studioSubjectTransform(false,'exposure'),marble=studioPhotoSubjectCenter(false);
        const cardCenter=OBJECT_CENTER.map((v,i)=>v+[card.x,card.y,card.z][i]*subject.unitM);
        const target=cardCenter.map((v,i)=>(v+marble[i])/2);
        const eye=[target[0],target[1],target[2]+.28];
        return {...base,camera:{resolution:512,eye_m:eye,target_m:target,
          fov_degrees:25,aperture_radius_m:.0005,focus_distance_m:.28}};
      },
      getSceneRevision:()=>studioSceneRevision,
      // The line chart's pose for registration through the camera law (calibration round-up).
      getLineChartPose:()=>{const gobo=studioLighting.gobos.getState().gobos.find(g=>g.enabled&&g.artwork?.rectangles?.some(r=>r.id.startsWith('star-')));
        return gobo?{gobo,unitM:studioPhotoScale(),objectCenter:[...OBJECT_CENTER]}:null;},
      holdViewerEye:()=>{viewerEyeHeld=true;return ()=>{viewerEyeHeld=false;};},
      assertStaticCalibrationScene:()=>{
        if($('preview-motion').value!=='off'||!$('inertia-lock').checked||
            rollState?.orientation.some((v,i)=>v!==[1,0,0,0][i])||rollState?.position.some(v=>v!==0))
          throw Error('The two-camera calibration requires a static, unrolled Studio scene');
      },
      getGobos:()=>studioLighting.gobos.getState(),
      getPeanutCameraOptions:(base)=>{
        const card=studioLighting.gobos.getState().gobos.find(g=>g.enabled&&g.artwork?.rectangles?.[0]?.id.startsWith('exposure-'));
        if(!card)throw Error('The exposure card is unavailable');
        const subject=studioSubjectTransform(false,'exposure'),marble=studioPhotoSubjectCenter(false);
        const target=OBJECT_CENTER.map((v,i)=>v+[card.x,card.y,card.z][i]*subject.unitM);
        const eye=[marble[0]+Math.max(.03,subject.radiusM*2.5),marble[1],
          Math.max(marble[2]+.09,target[2]+.15)];
        return {...base,camera:{resolution:512,eye_m:eye,target_m:target,
          fov_degrees:30,aperture_radius_m:.0005,
          focus_distance_m:Math.hypot(...eye.map((v,i)=>v-target[i]))},filmResponse:undefined};
      },gl, canvas });
  } catch (error) { message.textContent=String(error.message||error); console.error("[marble studio]",error); }
  finally { loading?.done(); loading?.release("boot"); }
}
boot();
// Allocates and verifies invisible buffers only. A caller still needs the
// real ray acknowledgment and the final unchanged-scene ownership transfer.
const stageCurrentStudioPhong=(capture,dynamic,{signal}={})=>{
  if(!P||!gl.getProgramParameter(P,gl.LINK_STATUS))throw new Error("The actual Studio Phong program is not ready");
  return stageStudioPhong({gl,mesh,transparentMesh,dispose,capture,dynamic,signal});
};
export {captureCurrentStudioScene,stageCurrentStudioPhong};
