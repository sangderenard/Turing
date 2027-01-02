// One Studio Phong picture from a settings record, with no page: the headless
// Studio host's frame. Every piece is the page's own: the same scene geometry
// builders, emitter row writers, light registration, GL resources and
// studioPhongScenePass draw. What the page reads from its controls is read
// here from the settings record (object, lighting, camera, scene).
import {createStudioPhongGl,initializeStudioPhongRuntimeRows,studioSceneGlassFaces} from './studio_phong_gl.js';
import {studioPhongLights,studioPhongEmissiveMeshLights,studioPhongReferenceProgram,STUDIO_PHONG_MAX_LIGHTS} from './studio_phong_lights.js';
import {studioPhongScenePass} from './studio_phong_draw.js';
import {createStudioShadowPass} from './marble_studio_shadow.js';
import {STUDIO_SCENE_PART_GROUP,computeStudioFixtureRoles,createStudioSceneGeometry,seatStudioSubject} from './studio_scene_builder.js';
import {studioSceneMaterials} from './studio_scene_builder.js';
import {opticsCatalogue} from './marble_optics_station.js';
import {writeStudioFixtureRows} from './marble_studio_scene.js';
import {writeShopLightEmitterRows} from './marble_shop_lights.js';
import {writeOpticsEmitterRows} from './marble_optics_station.js';
import {writeReliefRows} from './marble_relief.js';
import {previewStudioElectricalGains,previewStudioElectricalCables} from './marble_studio_electrical.js';
import {STUDIO_FIXED_MATERIAL_ROWS,STUDIO_RELIEF_MATERIAL_BASE,STUDIO_OPTICS_MATERIAL_BASE} from './marble_materials.js';
import {STUDIO_LIGHTS} from './marble_light_strengths.js';
import {studioScaleTransform,studioCameraClip} from './marble_studio_scale.js';
import {studioRoomBounds} from './marble_room.js';
import {tableFloorDrop} from './marble_studio_table.js';
import {isOpaquePreviewMaterial} from './marble_glass_preview.js';
import {withSceneCategory} from './marble_field_categories.js';
import {chaseViewMatrix} from './marble_chase_camera.js';
import {shiftedProjection} from './marble_camera_movements.js';
import {createStudioDof,filmIrradianceRatio} from './marble_studio_dof.js';
import {createViewerEye} from './viewer_eye.js';
import {applyLightingRackOverrides} from './marble_lighting_rack_override.js';
import {OBJECT_CENTER} from './marble_photo.js';
import {machinePageCamera,machinePageLayout} from './studio_machine_page.js';

const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function multiply(a,b){const o=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];return o;}
const translate3=(x,y,z)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
const scale3=s=>new Float32Array([s,0,0,0,0,s,0,0,0,0,s,0,0,0,0,1]);
const rotation3=rows=>new Float32Array([rows[0][0],rows[1][0],rows[2][0],0,
  rows[0][1],rows[1][1],rows[2][1],0,rows[0][2],rows[1][2],rows[2][2],0,0,0,0,1]);
// The camera that sees exactly the `tile` (top-left pixels) of camera's width x height sensor:
// the same eye and lens, a field of view narrowed to the tile's height and a lens shift that
// moves its centre there (NDC: x_tile = sx x_full + tx, the same sub-frustum). Its pixel scale
// (dofParameters: height / 2 tan(fov/2)) is the full sensor's, so blur matches across tiles.
export function tileCamera(camera,width,height,tile){
  const {x,y,width:w,height:h}=tile;
  if(![x,y,w,h].every(Number.isInteger)||x<0||y<0||w<1||h<1||x+w>width||y+h>height)
    throw new Error('A tile must lie inside the sensor');
  const sx=width/w,sy=height/h,tx=(width-2*x-w)/w,ty=(2*y+h-height)/h;
  const half=Math.tan(camera.fov_degrees*Math.PI/360)*h/height;
  const shift=camera.tilt_shift??[0,0];
  return {...camera,fov_degrees:Math.atan(half)*360/Math.PI,tilt_shift:[sx*shift[0]-tx,sy*shift[1]-ty]};
}
function perspective(aspect,fovDegrees,far,near){
  const f=1/Math.tan(fovDegrees*Math.PI/360);
  return new Float32Array([f/aspect,0,0,0,0,f,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0]);
}
// gl: a WebGL2 context sized width x height. shaders: the page's vertex and
// fragment sources. prepared: prepareObjectSnapshot's result for settings.object.
// importedScene: the agent's resolved product-stage scene, or null.
// machinePage: {page, camera (the settings record's, with its photographic
// lens and back)} to photograph the imported machine for a web interface
// (studio_machine_page.js): the camera is solved, and the crop and regions returned.
// tile: {x,y,width,height} of the width x height sensor (top-left pixels): gl is sized to the
// tile, and the tile is drawn at native resolution as the full camera sees it (tileCamera), so a
// sensor larger than one canvas is rendered as tiles that join exactly.
export function renderStudioPhongFrame({gl,assets,shaders,lighting,prepared,camera,importedScene=null,width,height,exposureStops=0,machinePage=null,tile=null,referenceLights=false}){
  // The page passes studioLighting.renderState(), which has already resolved
  // the Shop lights and Studio lights master dimmers. A settings record still
  // carries their authored rack values, so resolve them through that owner.
  lighting=applyLightingRackOverrides(lighting,lighting.lightingRacks);
  const G=createStudioPhongGl(gl),opticsParts=opticsCatalogue(assets.lightTableParts);
  // referenceLights: no light ceiling but the GPU's, a second compile of the
  // same source (studioPhongReferenceProgram); ordinary frames keep 100
  const prepare=fragment=>fragment.replace(/^(#version[^\n]*\n)/,"$1#define PLUCK_TRANSMISSION 1\n#define PLUCK_PREMULTIPLIED_GLASS 1\n");
  const {program:P,maxLights}=referenceLights?studioPhongReferenceProgram(gl,G.program,shaders.vertex,shaders.fragment,prepare):
    {program:G.program(shaders.vertex,prepare(shaders.fragment)),maxLights:STUDIO_PHONG_MAX_LIGHTS};
  gl.useProgram(P);
  // Material tables: catalogue rows, the subject's saved rows and the lighting's
  // material edits (studioSceneMaterials), then the page's runtime-row setup.
  const materials=studioSceneMaterials(assets,prepared.value,lighting);
  const base=materials.fixtureMaterialBase,ids=materials.ids;
  const tables=Object.fromEntries(Object.entries(materials.tables).map(([name,{table,data}])=>
    [name,G.floatTexture({...table,data},{pbr:0,phong:1,enamel:2,texstack:3}[name],base)]));
  initializeStudioPhongRuntimeRows(tables,ids,base);
  G.bindStudioPhongSamplers(P);gl.useProgram(P);
  G.flatArray(4,[0,255,128,255],256);G.flatArray(5,[255,255,255,255],256);
  G.flatArray(6,[128,255,255,255]);G.flatArray(7,[0,0,0,0]);
  const volume=gl.createTexture();gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_3D,volume);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  gl.texImage3D(gl.TEXTURE_3D,0,gl.RGBA8,1,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
  const studioShadow=createStudioShadowPass(gl);
  G.floatTexture({data:[0],floats_per_record:1},10);
  const pbr={data:tables.pbr.data,stride:tables.pbr.table.floats_per_record};
  const read=(id,offset)=>pbr.data[id*pbr.stride+offset];
  const opaqueRow=face=>isOpaquePreviewMaterial(read(face[3],5),read(face[3],7));

  // The subject, placed as the page places it.
  const subject=seatStudioSubject(studioScaleTransform(lighting.scale,Number(prepared.value.physical['radius-mm']),lighting.table.enabled,lighting.table.relief),
    {station:lighting.opticsStation,opticsParts,roomScale:Number(lighting.controls['room-scale']||3),table:lighting.table});
  const object=multiply(translate3(...subject.subjectCenter),multiply(rotation3(subject.subjectRotation),scale3(subject.subjectRadius)));
  const scene=createStudioSceneGeometry({lighting,materials:{ids,fixtureMaterialBase:base,pbr},subject,
    opticsParts:opticsParts,programmerMachine:assets.lightTableParts?.programmer??null,importedScene});
  const roleSet=computeStudioFixtureRoles({lighting,ids,fixtureMaterialBase:base,subjectPosition:subject.subjectCenter,
    emissionProfiles:assets.emitterProfiles,unitMm:subject.unitM*1000});
  const {fixtureRoles,roleColor,roleStrength}=roleSet;

  // Emitter rows, as frame() writes them before drawing.
  if(lighting.table?.relief)writeReliefRows(pbr,base+STUDIO_RELIEF_MATERIAL_BASE,lighting.table.relief);
  writeShopLightEmitterRows(pbr.data,pbr.stride,base+STUDIO_FIXED_MATERIAL_ROWS,lighting.shopLights,{profiles:assets.emitterProfiles});
  const room=studioRoomBounds(Number(lighting.controls['room-scale']||3),tableFloorDrop(lighting.table));
  const electricalOptions={station:lighting.opticsStation,catalogue:opticsParts,bounds:room,table:lighting.table,unitM:subject.unitM};
  const electricalGains=previewStudioElectricalGains(electricalOptions);
  const laserGains=Object.fromEntries((lighting.opticsStation?.parts??[]).filter(p=>p.part==='laser-module'||
    p.part.startsWith('laser-module/')).map(p=>[p.id,p.level>0?(electricalGains[p.id]??0)/p.level:0]));
  writeOpticsEmitterRows(pbr.data,pbr.stride,base+STUDIO_OPTICS_MATERIAL_BASE,lighting.opticsStation,opticsParts,assets.emitterProfiles,ids,laserGains);
  writeStudioFixtureRows(pbr.data,pbr.stride,base,roleColor,roleStrength);
  tables.pbr.update();

  // Scene meshes, partitioned opaque/transparent by the page's rule.
  const split=faces=>{const opaque=[],transparent=[];for(const f of faces)(opaqueRow(f)?opaque:transparent).push(f);return {opaque,transparent};};
  const replacing=importedScene?.mode==='replace';
  const tableFaces=[];
  if(!replacing)scene.tableFaces(part=>{for(const face of withSceneCategory(part.faces,STUDIO_SCENE_PART_GROUP.table)){
    face.tabletop=part.id==='slab';if(face.tabletop)face.previewDepthCategory='table';tableFaces.push(face);}});
  const opticsGeometry=scene.opticsGeometry();
  const tableSet=split(replacing?[]:[...tableFaces,
    ...withSceneCategory(scene.programmerFaces(),STUDIO_SCENE_PART_GROUP.programmer),
    ...withSceneCategory(scene.goboFaces(),STUDIO_SCENE_PART_GROUP.gobo),
    ...withSceneCategory(scene.opticsFaces(),STUDIO_SCENE_PART_GROUP.optics),
    ...withSceneCategory(opticsGeometry.presentationFaces,STUDIO_SCENE_PART_GROUP.optics)]);
  const standSet=split(replacing?[]:[...withSceneCategory(scene.lightStandFaces(fixtureRoles),STUDIO_SCENE_PART_GROUP.lightStand),
    ...withSceneCategory(scene.backdropHolderFaces(),STUDIO_SCENE_PART_GROUP.backdropHolder)]);
  const shopGeometry=scene.shopLightGeometry();
  const shopSet=split(replacing?[]:withSceneCategory(shopGeometry.faces,STUDIO_SCENE_PART_GROUP.shopLight));
  const importedSet=split(importedScene?scene.importedSceneFaces():[]);
  const subjectInterior=split(prepared.geometry.interior),subjectGlass=split(prepared.geometry.glass);
  const subjectTransparent=[...subjectInterior.transparent,...subjectGlass.transparent];
  const cable=previewStudioElectricalCables(electricalOptions);
  const cableFaces=[];
  if(cable)for(let t=0;t<cable.materials.length;t++){
    const v=cable.vertices_m,point=k=>[0,1,2].map(axis=>v[t*9+k*3+axis]/subject.unitM);
    cableFaces.push([point(0),point(1),point(2),ids[cable.materials[t]]]);
  }
  const sceneGlass=G.transparentMesh(studioSceneGlassFaces({model:object,subjectFaces:subjectTransparent,
    worldFaces:[...tableSet.transparent,...standSet.transparent,...shopSet.transparent],importedFaces:importedSet.transparent}));
  const studioLights=studioPhongLights({fixtureRoles,roleColor,roleStrength,shopEmitters:replacing?[]:shopGeometry.emitters,
    opticsEmitters:replacing?[]:opticsGeometry.emitters,pbr,emissionProfiles:assets.emitterProfiles});
  const registeredFixtures=[...studioLights,...studioPhongEmissiveMeshLights(importedScene?.faces??[],pbr,
    {budget:maxLights-studioLights.length})];
  if(registeredFixtures.length>maxLights)throw new Error(`Studio Phong has ${registeredFixtures.length} emissive surfaces, `+
    `more than its ${maxLights} lights${referenceLights?' (all this GPU holds)':' (a reference render takes the ceiling out)'}`);

  // The photographic camera: metres about OBJECT_CENTER, in Studio units.
  const studio=m=>m.map((v,i)=>(v-OBJECT_CENTER[i])/subject.unitM);
  let solved=null;
  if(machinePage){
    if(!importedScene)throw new Error('A machine page photographs an imported product-stage scene');
    solved=machinePageCamera({camera:machinePage.camera,scene:importedScene,unitM:subject.unitM,objectCenter:OBJECT_CENTER,
      aspect:width/height,page:machinePage.page});
    camera=solved.camera;
  }
  const eye=studio(camera.eye_m),target=studio(camera.target_m);
  const view=chaseViewMatrix({eye,target});
  const clip=studioCameraClip(subject,Math.hypot(...eye.map((v,i)=>v-target[i])),room,target);
  const fullProjection=shiftedProjection(perspective(width/height,camera.fov_degrees,clip.far,clip.near),camera);
  // The lens samples the complete sensor (or, for a tile, the full camera's own
  // sub-frustum). A requested animation window is cropped only after this same
  // in-view lens pass has finished.
  const lensCamera=tile?tileCamera(camera,width,height,tile):camera;
  const [drawW,drawH]=tile?[tile.width,tile.height]:[width,height];
  const cameraProjection=tile?shiftedProjection(perspective(drawW/drawH,lensCamera.fov_degrees,clip.far,clip.near),lensCamera)
    :fullProjection;
  const mv=multiply(view,object);
  const studioDof=createStudioDof(gl);
  studioDof.begin(drawW,drawH);
  gl.viewport(0,0,drawW,drawH);gl.clearColor(0.035,0.075,0.12,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const pass=studioPhongScenePass({gl,P,view,mv,simOn:false,replacingScene:replacing,subject,lightField:null,tableView:null,
    sim:null,dofActive:true,secondaryActive:false,linearRecording:false,preview:identity(),object,caseM:identity(),
    particleObjects:[],haveParticle:true,interior:G.mesh(subjectInterior.opaque),glassOpaque:G.mesh(subjectGlass.opaque),
    glass:G.transparentMesh(subjectTransparent),tableOpaque:G.mesh(tableSet.opaque),cableOpaque:cableFaces.length?G.mesh(cableFaces):null,
    standOpaque:G.mesh(standSet.opaque),shopOpaque:G.mesh(shopSet.opaque),
    checkerMesh:replacing?null:G.mesh(scene.roomFaces()),backdropMesh:replacing?null:G.mesh(scene.backdropRollFaces()),
    importedSceneMesh:importedScene?G.mesh(importedSet.opaque):null,cameraTripodMesh:null,cameraEyeView:true,
    fixtureMeshes:G.mesh(replacing?[]:scene.fixtureFaces(fixtureRoles)),standGlass:G.transparentMesh(standSet.transparent),
    shopGlass:G.transparentMesh(shopSet.transparent),studioShadow,registeredFixtures,secondaryField:null,laserRibbons:null,
    displayedOpticsEmitters:opticsGeometry.emitters,tables,sceneNow:0,cameraProjection,
    faceProjection:perspective(1,90,clip.far,clip.near),drawTransparent:G.drawTransparent,transparentSet:()=>sceneGlass,
    checker:!!lighting.controls.checker,marbleInWorld:true,roomBounds:room,exposureStops,tableGridMesh:null,
    sceneGlass:sceneGlass.count>0,liveRays:false,atmosphere:{sigma:0,albedo:0,g:0,previewGain:0},ribbonEye:eye,nativeBeamSegments:[]});
  pass.drawScene();
  const film=filmIrradianceRatio(camera);
  const lens=studioDof.finish(lensCamera,{unitM:subject.unitM,near:clip.near,far:clip.far,
    blur:true,gain:film*createViewerEye().gain(film),exposure:2**exposureStops,output:[drawW,drawH]});
  studioDof.dispose();
  gl.finish();
  let page=null;
  if(machinePage){
    const PV=multiply(fullProjection,view);
    const project=p=>{const v=[0,0,0,0];for(let r=0;r<4;r++)v[r]=PV[r]*p[0]+PV[4+r]*p[1]+PV[8+r]*p[2]+PV[12+r];
      return [(v[0]/v[3]+1)/2*width,(1-v[1]/v[3])/2*height];};
    page={...machinePageLayout({project,scene:importedScene,page:machinePage.page,width,height}),
      product_triangles:importedSet.opaque.length+importedSet.transparent.length,
      camera:{resolved:camera,eye_m:camera.eye_m,distance_m:solved.distance_m,shift:solved.shift,fov_degrees:camera.fov_degrees,
        focal_length_m:camera.focal_length_m,camera_back:camera.camera_back??null}};
  }
  return {machinePage:page,lens,lights:registeredFixtures.length,triangles:[tableSet,standSet,shopSet,importedSet,subjectInterior,subjectGlass]
    .reduce((n,set)=>n+set.opaque.length+set.transparent.length,0)};
}
