// One Phong view of the Studio scene: the page's own draw, shared with the
// headless Studio host so that a REST picture and the page preview are the
// same frame. Moved verbatim from marble_studio.js frame(); every page value
// it read is now a named input, and the page's control reads and readouts
// stay in the page. The caller sets faceRotation per cube face.
import {STUDIO_SCENE_PART_GROUP} from "./studio_scene_builder.js";
import {OBJECT_CENTER} from "./marble_photo.js";
import {fieldCategoryEnabled} from "./marble_field_categories.js";
import {particulatePreviewHaze} from "./marble_laser_ribbons.js";
import {setStudioPhongLights} from "./studio_phong_lights.js";

function multiply(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    for (let k = 0; k < 4; k++) o[c*4+r] += a[k*4+r] * b[c*4+k];
  return o;
}

export function studioPhongScenePass(input) {
  const propertyMeshes=input.propertyMeshes??[];
  const {gl,view,mv,simOn,replacingScene,subject,lightField,tableView,sim,dofActive,secondaryActive,linearRecording,preview,object,caseM,particleObjects,haveParticle,interior,glassOpaque,glass,tableOpaque,cableOpaque,standOpaque,shopOpaque,checkerMesh,backdropMesh,importedSceneMesh,cameraTripodMesh,cameraEyeView,fixtureMeshes,standGlass,shopGlass,studioShadow,registeredFixtures,secondaryField,laserRibbons,displayedOpticsEmitters,tables,sceneNow,cameraProjection,faceProjection,drawTransparent,transparentSet,checker,marbleInWorld,roomBounds,exposureStops,tableGridMesh,sceneGlass,liveRays,atmosphere,ribbonEye,nativeBeamSegments}=input;
  let {P}=input;
  const loc = (p, name) => gl.getUniformLocation(p, name);
  const field = (p, name, value) => gl.uniform1f(loc(p, name), value);
  const integer = (p, name, value) => gl.uniform1i(loc(p, name), value);
  let drawingProgram=P;
    let shadowMatrices=[];
    // While a cube face is drawn every view-space matrix turns into that face's camera, and the
    // projection is the face's 90 degree square; otherwise this is the camera's own projection.
    let faceRotation=null;
    const faced=matrix=>faceRotation?multiply(faceRotation,matrix):matrix;
    const setTransform=(matrix,shadowModel=null)=>{ const m=faced(matrix);gl.uniformMatrix4fv(loc(drawingProgram,"uMV"),false,m);
      gl.uniformMatrix4fv(loc(drawingProgram,"uMVP"),false,multiply(faceRotation?faceProjection:cameraProjection,m));
      if(shadowMatrices.length)gl.uniformMatrix4fv(loc(drawingProgram,"uShadowMatrices[0]"),false,
        new Float32Array(shadowMatrices.flatMap(light=>Array.from(shadowModel?multiply(light,shadowModel):light)))); };
    const setLights=()=>setStudioPhongLights(gl,P,registeredFixtures,faced(view));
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
    // One view of the scene: the camera's, or one cube face.
    let shadowPrepared=false;
    const drawScene=()=>{
    if(!shadowPrepared){
      const casters=[];
      const add=(resource,model=null)=>{if(resource?.count)casters.push({resource,model});};
      if(!simOn&&!replacingScene){
        add(tableOpaque);add(cableOpaque);add(standOpaque);add(shopOpaque);
        if(checker){add(checkerMesh);add(backdropMesh);}
      }
      add(importedSceneMesh);
      for(const part of input.propertyShadowMeshes??propertyMeshes)if(part.visible!==false)add(part.solid,part.matrix);
      if(simOn){add(sim.cageOpaque,caseM);for(const model of particleObjects)add(interior,model);}
      else if(marbleInWorld){
        const model=multiply(object,preview);add(interior,model);add(glassOpaque,model);
      }
      const room=roomBounds;
      const far=Math.hypot(room.rightX-room.leftX,room.ceilingY-room.floorY,room.frontZ-room.backZ)+8;
      shadowMatrices=studioShadow.render(registeredFixtures.slice(0,2),casters,far);
      shadowPrepared=true;
    }
    opaqueDraws.length=0;transparentDraws.length=0;scalarFieldActive=false;
    setTransform(mv);setLights();
    field(P,"uLightCalibration",1); field(P,"uExposure",2**exposureStops); field(P,"uFieldGain",0);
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
    if(tableView){const grid=tableGridMesh;if(grid?.count){drawOpaqueMesh(grid,view);setTransform(mv);}}
    if(!replacingScene&&standOpaque?.count) {
      drawOpaqueMesh(standOpaque,view);setTransform(mv);
    }
    if (simOn&&sim.cageOpaque) {
      drawOpaqueMesh(sim.cageOpaque,multiply(view,caseM));setTransform(mv);
    } else if (!simOn&&!replacingScene&&checker && checkerMesh) {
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
    if(propertyMeshes.length){
      integer(P,"uEnableEmissionDirect",1);
      for(const part of propertyMeshes)if(part.visible!==false)drawOpaqueMesh(part.solid,multiply(view,part.matrix),true,null,part.matrix);
      integer(P,"uEnableEmissionDirect",0);
      gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
      for(const part of propertyMeshes)if(part.visible!==false)drawGlassMesh(part.glass,multiply(view,part.matrix),true,null,part.matrix);
      gl.disable(gl.BLEND);gl.depthMask(true);setTransform(mv);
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
    if(haveParticle&&(simOn||marbleInWorld)) for(const model of simOn?particleObjects:[object]) {
      const modelView=simOn?multiply(view,model):mv;
      setTransform(modelView);
      gl.disable(gl.BLEND);gl.depthMask(true);
      drawOpaqueMesh(interior,modelView,false,simOn?null:"subject",model);
      gl.disable(gl.BLEND);gl.depthMask(true);
      drawOpaqueMesh(glassOpaque,modelView,false,simOn?null:"subject",model);
      gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
      if(!simOn&&sceneGlass) {
        drawGlassMesh(transparentSet(multiply(object,preview)),view);
      } else drawGlassMesh(glass,modelView,true,simOn?null:"subject",model);
    }
    if(!simOn&&!marbleInWorld&&sceneGlass)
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
    if(!simOn&&!replacingScene&&!liveRays&&laserRibbons){
      const {sigma,albedo,g,previewGain}=atmosphere;
      const roomDepthM=(roomBounds.frontZ-roomBounds.backZ)*subject.unitM;
      const haze=particulatePreviewHaze(sigma,albedo,roomDepthM,previewGain);
      laserRibbons.draw({emitters:displayedOpticsEmitters,
        nativeSegments:nativeBeamSegments,
        rayOriginM:OBJECT_CENTER,pbr:tables.pbr.data,
        stride:tables.pbr.table.floats_per_record,haze,unitM:subject.unitM,
        asymmetryG:g,cameraEye:ribbonEye,
        mvp:multiply(faceRotation?faceProjection:cameraProjection,faced(view)),
        time:sceneNow/1000,exposure:2**exposureStops,
        linearOutput:linearRecording&&dofActive});
      gl.useProgram(P);setTransform(mv);
    }
    gl.depthMask(true); gl.disable(gl.BLEND); gl.bindVertexArray(null);
    };
  return {drawScene,setTransform,set faceRotation(value){faceRotation=value;}};
}
