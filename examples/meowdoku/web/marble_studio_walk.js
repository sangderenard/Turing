// The Living Data Map's position-driven player controls, attached to the
// displayed Studio room. Studio supplies the room and part colliders; the
// incumbent Living Map controller owns movement, look and actor state.
import {
  createLivingMapControlState,createLivingMapWalkController,
  LIVING_MAP_VIEWPORT_BINDINGS,LIVING_MAP_VIEWPORT_POLICY_DEFAULTS,
  LIVING_MAP_INPUT_CONTRACT,
} from './living_map_walk_controls.js';

const moveActions=new Set(['move-forward','move-backward','strafe-left','strafe-right','run','look']);
const unsupported=name=>()=>{throw Error(`Studio walk has no ${name} action`);};
const boundsOf=faces=>{
  const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
  for(const face of faces)for(const point of face.slice(0,3))
    for(let i=0;i<3;i++){low[i]=Math.min(low[i],point[i]);high[i]=Math.max(high[i],point[i]);}
  return low.every(Number.isFinite)?{minimum:low,maximum:high}:null;
};
export function studioWalkColliders({bounds,parts=[]}){
  const {leftX,rightX,backZ,frontZ,floorY,ceilingY}=bounds;
  const wall=(identity,minimum,maximum)=>({identity,minimum,maximum});
  const colliders=[
    wall('room/left',[leftX-.1,floorY,backZ],[leftX,ceilingY,frontZ]),
    wall('room/right',[rightX,floorY,backZ],[rightX+.1,ceilingY,frontZ]),
    wall('room/back',[leftX,floorY,backZ-.1],[rightX,ceilingY,backZ]),
    wall('room/front',[leftX,floorY,frontZ],[rightX,ceilingY,frontZ+.1]),
  ];
  for(const part of parts){
    const box=boundsOf(part.faces??[]);
    if(box)colliders.push({identity:part.id,...box});
  }
  return colliders;
}
export function createStudioWalk({canvas,scene,onStatus=()=>{}}){
  let setup=scene();
  const makeBody=()=>{
    const {bounds,table,unitM}=setup;
    if(!(unitM>0))throw Error('Studio walk needs a physical Studio scale');
    const eyeHeight=1.65/unitM,radius=.25/unitM;
    if(eyeHeight+radius>=bounds.ceilingY-bounds.floorY)
      throw Error('The Living Map player does not fit this Studio scale and room height');
    const z=Math.min(bounds.frontZ-radius-.2,
      (table.enabled?table.length/2:0)+radius+.8);
    if(z>=bounds.frontZ-radius||z<=bounds.backZ+radius)
      throw Error('The Studio room has no space for the player');
    return {eyeHeight,radius,start:[0,bounds.floorY+eyeHeight,z]};
  };
  const body=makeBody(),actorId='studio/player';
  const policy={identity:'studio/walk',actor:actorId,...structuredClone(LIVING_MAP_VIEWPORT_POLICY_DEFAULTS),
    bindings:structuredClone(LIVING_MAP_VIEWPORT_BINDINGS.filter(b=>moveActions.has(b.action))),
    move_speed:1.65/setup.unitM,run_multiplier:2};
  const model={viewer:{camera:{eye_height:body.eyeHeight,collision_radius:body.radius},
    control_policy:policy},document_geometry:{},
    input_contract:{...structuredClone(LIVING_MAP_INPUT_CONTRACT),
      commands:LIVING_MAP_INPUT_CONTRACT.commands.filter(c=>c.action==='back')}};
  const state=createLivingMapControlState(model);
  const entityState=new Map([[actorId,{worldPosition:[...body.start],velocity:[0,0,0],facing:[0,-1,0]}]]);
  const physicsRuntime={verticalVelocity:0,grounded:true,supportSuppressedUntil:0,
    parameters:new Map([['radius',body.radius]]),instance:null,plugin:null};
  const shaderViewer={element:canvas,canvas,mapElement:null,active:false,shaderOnly:false,
    geometry:[],colliders:studioWalkColliders(setup),inhabitedCameraFacing:[0,0,-1]};
  const controlFocus={mode:'game',dialogue:null};
  const context={model,viewportControls:state,shaderViewer,entityState,physicsRuntime,
    portalRuntime:{transits:new Map()},mobileControlState:{move:[0,0],look:[0,0],touchLookSpeed:2.4},
    vehicleRuntime:{active:null,parkedState:null},controlFocus,
    stateLoopRuntime:{ready:false,worker:null,actorRegistered:false,bodies:new Map()},
    latestControlInput:{position:null},primaryActionState:{down:false},secondaryActionState:{down:false},
    navigator,document,performance,
    setShaderOnlyMode:unsupported('shader-only'),closeToolDialogue:unsupported('dialogue'),
    selectHotbarSlot:unsupported('hotbar'),cycleActiveToolMode:unsupported('tool mode'),
    clearActiveVehicle:unsupported('vehicle'),setActiveVehicle:unsupported('vehicle'),
    closeSceneContextMenu:()=>{},beginViewportPrimary:unsupported('primary'),
    endViewportPrimary:unsupported('primary'),beginViewportSecondary:unsupported('secondary'),
    endViewportSecondary:unsupported('secondary'),respawnViewportActor:()=>{state.position=[...body.start];},
    controlVehicleTransmission:unsupported('vehicle'),controlVehicleAuxiliary:unsupported('vehicle'),
    controlVehicleFuelIgnition:unsupported('vehicle'),cancelEntityNavigation:()=>{},
    updateActiveVehicle:unsupported('vehicle'),requestRepresentationTransition:unsupported('transition'),
    sampleContactSurface:()=>null,reservePhysicsSnapshotSlot:unsupported('physics worker'),
    runCompiledPhysicsState:unsupported('compiled physics'),
  };
  const walk=createLivingMapWalkController(context),detach=walk.attach({keyboard:document,pointer:document,element:canvas,host:window});
  let active=false;
  let aimMode='free';
  const aimAtSubject=()=>{
    const target=setup.target;
    if(!Array.isArray(target)||target.length!==3)return;
    const eye=state.position??body.start,delta=target.map((v,i)=>v-eye[i]);
    const horizontal=Math.hypot(delta[0],delta[2]);
    if(horizontal>1e-8){state.yaw=Math.atan2(delta[2],delta[0]);state.pitch=Math.atan2(delta[1],horizontal);}
  };
  const pose=()=>{
    const eye=state.position??body.start,c=Math.cos(state.pitch);
    const forward=[Math.cos(state.yaw)*c,Math.sin(state.pitch),Math.sin(state.yaw)*c];
    return {eye:[...eye],target:eye.map((v,i)=>v+forward[i]),body:{position:[...eye],
      eyeHeight:body.eyeHeight,radius:body.radius,unitM:setup.unitM}};
  };
  return {
    get active(){return active;},
    get captured(){return state.highlighted;},
    get aimMode(){return aimMode;},
    setAimMode(mode){if(mode!=='orbit'&&mode!=='free')throw Error('Unknown walking aim mode');aimMode=mode;if(mode==='orbit')aimAtSubject();},
    pose,
    enable(){active=true;walk.requestViewportControls();onStatus('Walking in the Studio room · WASD, mouse look, Shift to run, Escape to release');},
    disable(){active=false;walk.setViewportControlHighlight(false);onStatus('Studio walk stopped');},
    step(dt){if(active){walk.updateViewportControls(dt);if(aimMode==='orbit')aimAtSubject();}},
    refresh(){const next=scene();if(next.unitM!==setup.unitM)
      throw Error('Studio scale changed; leave walk mode before changing the player body');
      setup=next;shaderViewer.colliders=studioWalkColliders(setup);},
    dispose(){active=false;detach();},
  };
}
