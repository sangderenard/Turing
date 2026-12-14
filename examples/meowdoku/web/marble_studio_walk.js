// The Living Data Map's position-driven player controls, attached to the
// displayed Studio room. Studio supplies the room and part colliders; the
// incumbent Living Map controller owns movement, look and actor state.
import {
  createLivingMapControlState,createLivingMapWalkController,
} from './living_map_walk_controls.js';
import {createStudioInventory} from './marble_studio_inventory.js';
import {createLivingMapPhysicsStepper,instantiateLivingMapPhysics} from './living_map_world_physics.js';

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
const walkColliders=setup=>setup.navigation?.colliders??studioWalkColliders(setup);
export function createStudioWalk({canvas,scene,inventory:sharedInventory=null,onStatus=()=>{},onUse=()=>false,onSelect=()=>false,onCloseContextMenu=()=>{}}){
  let setup=scene();
  const makeBody=()=>{
    const {bounds,table,unitM}=setup;
    if(!(unitM>0))throw Error('Studio walk needs a physical Studio scale');
    const eyeHeight=1.65/unitM,radius=.25/unitM;
    if(setup.navigation)return {eyeHeight,radius,start:[...setup.navigation.spawn]};
    if(eyeHeight+radius>=bounds.ceilingY-bounds.floorY)
      throw Error('The Living Map player does not fit this Studio scale and room height');
    const z=Math.min(bounds.frontZ-radius-.2,
      (table.enabled?table.length/2:0)+radius+.8);
    if(z>=bounds.frontZ-radius||z<=bounds.backZ+radius)
      throw Error('The Studio room has no space for the player');
    return {eyeHeight,radius,start:[0,bounds.floorY+eyeHeight,z]};
  };
  const body=makeBody(),actorId='studio/player';
  if(setup.player?.control_policy?.actor!==actorId)
    throw Error('Studio walk needs its exported Living Map player');
  const policy={...structuredClone(setup.player.control_policy),move_speed:2.1/setup.unitM,
    jump_speed:3.6/setup.unitM};
  const model={viewer:{camera:{eye_height:body.eyeHeight,collision_radius:body.radius},
    control_policy:policy},document_geometry:{},
    input_contract:structuredClone(setup.player.input_contract)};
  if(setup.gardenTools)model.input_contract.commands.push({
    action:'fill-terrain',keys:{KeyF:null},routes:['game'],forward:true,
  });
  const inventory=sharedInventory??createStudioInventory(setup.player,setup.objects);
  const state=createLivingMapControlState(model);
  const entityState=new Map([[actorId,{worldPosition:[...body.start],velocity:[0,0,0],facing:[0,-1,0]}]]);
  const product=setup.player.physics;
  if(product?.program?.schema!=='abstract-ui-symbolic-world-physics-v0')
    throw Error('Studio walk needs the Living Map compiled physics program');
  const physicsRuntime={verticalVelocity:0,grounded:true,supportSuppressedUntil:0,
    parameters:new Map(product.program.parameters.map(parameter=>[parameter.name,parameter.default])),
    instance:null,plugin:product.plugin};
  const setRoomPhysics=()=>{
    const {bounds,unitM}=setup,p=physicsRuntime.parameters;
    for(const [name,value] of Object.entries({radius:body.radius,gravity_y:-9.81/unitM,
      minimum_x:bounds.leftX,maximum_x:bounds.rightX,
      minimum_y:bounds.floorY+body.eyeHeight-body.radius,maximum_y:bounds.ceilingY,
      minimum_z:bounds.backZ,maximum_z:bounds.frontZ}))p.set(name,value);
  };
  setRoomPhysics();
  const shaderViewer={element:canvas,canvas,mapElement:null,active:false,shaderOnly:false,
    geometry:[],colliders:walkColliders(setup),inhabitedCameraFacing:setup.navigation?.heading??[0,0,-1]};
  const runCompiledPhysicsState=createLivingMapPhysicsStepper({physicsRuntime,shaderViewer});
  const ready=instantiateLivingMapPhysics(product.plugin).then(instance=>{physicsRuntime.instance=instance;});
  const controlFocus={mode:'game',dialogue:null};
  const context={model,viewportControls:state,shaderViewer,entityState,physicsRuntime,
    portalRuntime:{transits:new Map()},mobileControlState:{move:[0,0],look:[0,0],touchLookSpeed:2.4},
    vehicleRuntime:{active:null,parkedState:null},controlFocus,
    stateLoopRuntime:{ready:false,worker:null,actorRegistered:false,bodies:new Map()},
    latestControlInput:{position:null},primaryActionState:{down:false},secondaryActionState:{down:false},
    navigator,document,performance,
    setShaderOnlyMode:unsupported('shader-only'),closeToolDialogue:unsupported('dialogue'),
    selectHotbarSlot:number=>{inventory.selectSlot(number);onStatus(`Inventory slot ${number} · ${inventory.selected()?.name??'empty'}`);},
    cycleActiveToolMode:unsupported('tool mode'),
    clearActiveVehicle:unsupported('vehicle'),setActiveVehicle:unsupported('vehicle'),
    closeSceneContextMenu:onCloseContextMenu,
    forwardControlAction:({action})=>{
      if(action==='interact'||action==='fill-terrain')onUse({pose:pose(),inventory,scene:setup,action});
    },
    beginViewportPrimary:()=>{if(!context.primaryActionState.down){context.primaryActionState.down=true;onSelect({pose:pose(),inventory,scene:setup});}},
    endViewportPrimary:()=>{context.primaryActionState.down=false;},beginViewportSecondary:unsupported('secondary'),
    endViewportSecondary:unsupported('secondary'),respawnViewportActor:()=>{state.position=[...body.start];},
    controlVehicleTransmission:unsupported('vehicle'),controlVehicleAuxiliary:unsupported('vehicle'),
    controlVehicleFuelIgnition:unsupported('vehicle'),cancelEntityNavigation:()=>{},
    updateActiveVehicle:unsupported('vehicle'),requestRepresentationTransition:unsupported('transition'),
    sampleContactSurface:(_x,_z,previousFoot,nextFoot,verticalVelocity,reach=.08)=>{
      if(setup.navigation)return setup.navigation.sampleContactSurface(_x,_z,previousFoot,nextFoot,verticalVelocity);
      const floor=setup.bounds.floorY;
      if(verticalVelocity>.2||previousFoot<floor-reach||nextFoot>floor+reach)return null;
      return {supported:true,height:floor,gradient:[0,0],normal:[0,1,0],
        identity:'room/floor',runtimePartId:0};
    },reservePhysicsSnapshotSlot:unsupported('physics worker'),
    runCompiledPhysicsState,
  };
  const walk=createLivingMapWalkController(context),detach=walk.attach({keyboard:document,pointer:document,element:canvas,host:window});
  let active=false;
  let aimMode='free';
  const aimAtActiveObject=()=>{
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
    inventory,
    ready,
    get aimMode(){return aimMode;},
    setAimMode(mode){if(mode!=='orbit'&&mode!=='free')throw Error('Unknown walking aim mode');aimMode=mode;if(mode==='orbit')aimAtActiveObject();},
    pose,
    visit({eye,heading}){
      state.position=[...eye];
      entityState.get(actorId).worldPosition=[...eye];
      state.yaw=Math.atan2(heading[2],heading[0]);
      state.pitch=Math.asin(heading[1]);
      physicsRuntime.verticalVelocity=0;
      physicsRuntime.grounded=false;
    },
    use(options={}){return onUse({pose:pose(),inventory,scene:setup,...options});},
    select(){return onSelect({pose:pose(),inventory,scene:setup});},
    releaseForContextMenu(){walk.setViewportControlHighlight(false);document.exitPointerLock?.();},
    enable(){if(!physicsRuntime.instance)throw Error('Living Map physics is still loading');
      active=true;walk.requestViewportControls();onStatus('Walking in the Studio room · WASD, mouse look, Shift to run, Escape to release');},
    disable(){active=false;walk.setViewportControlHighlight(false);onStatus('Studio walk stopped');},
    step(dt){if(active){setup.navigation?.step(dt);walk.updateViewportControls(dt);walk.stepCompiledWorldPhysics(dt);
      if(aimMode==='orbit')aimAtActiveObject();}},
    refresh(){const next=scene();if(next.unitM!==setup.unitM)
      throw Error('Studio scale changed; leave walk mode before changing the player body');
      setup=next;inventory.syncObjects(setup.objects,setup.objectIds);shaderViewer.colliders=walkColliders(setup);setRoomPhysics();},
    dispose(){active=false;detach();},
  };
}
