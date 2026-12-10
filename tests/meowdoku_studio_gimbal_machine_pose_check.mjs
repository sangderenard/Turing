import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {freshOpticsStation,opticsCatalogue,opticsPlacements,opticsSubjectSeat} from '../examples/meowdoku/web/marble_optics_station.js';

const raw=JSON.parse(readFileSync(process.argv[2]??0,'utf8'));
const catalogue=opticsCatalogue(raw.lightTableParts??raw);
const setting={bounds:{leftX:-10,rightX:10,backZ:-10,frontZ:10,floorY:-1,ceilingY:10},
  table:{enabled:true,width:4,length:4},unitM:.1};
const state=freshOpticsStation();
assert.equal(state.parts.length,2);
assert.equal(state.parts[1].mount,state.parts[0].id);
const placed=opticsPlacements(state,catalogue,setting);
const post=placed.find(p=>p.part.id==='subject-post');
const gimbal=placed.find(p=>p.part.id==='subject-gimbal');
const fixture=post.entry.ports.find(p=>p.port_role==='fixture-mount');
assert.deepEqual(gimbal.origin,[
  ...fixture.position.map((_,i)=>post.origin[i]+fixture.position[i]/setting.unitM)]);
const pose=gimbal.gimbalPose;
assert.deepEqual(pose.seatCenterStudio,opticsSubjectSeat(state,catalogue,setting).center);
assert.equal(pose.mountId,'subject-post');
assert.equal(pose.setScrews.length,4);
for(const screw of pose.setScrews){
  const radial=Math.hypot(...screw.restTipStudio.map((v,i)=>v-pose.seatCenterStudio[i]))*setting.unitM;
  assert.ok(Math.abs(radial-(pose.seatRadiusM-.001))<1e-8);
  assert.ok(radial+screw.lengthM>pose.ringOuterRadiusM+.008);
  assert.equal(screw.depthM,0);
}
const moved=structuredClone(state);
moved.parts[0].part='post-mount/4in';
moved.parts[0].jointHeightM=.005;
moved.parts[1].jointYaw=25;
moved.parts[1].jointPitch=17;
moved.parts[1].screwDepthsM=[.003,0,0,0];
const posed=opticsPlacements(moved,catalogue,setting).find(p=>p.part.id==='subject-gimbal').gimbalPose;
assert.ok(Math.abs(posed.seatCenterStudio[1]-pose.seatCenterStudio[1]-
  (0.0254+.005)/setting.unitM)<1e-8);
const screw=posed.setScrews[0];
assert.ok(Math.hypot(...screw.centerStudio.map((v,i)=>v-screw.restCenterStudio[i]-
  screw.axisStudio[i]*.003/setting.unitM))<1e-8);
assert.ok(Math.hypot(...posed.pitchPivotStudio.map((v,i)=>v-posed.seatCenterStudio[i]))<1e-8);
const before=opticsSubjectSeat(moved,catalogue,setting);
moved.parts[1].objectYaw=30;
const after=opticsSubjectSeat(moved,catalogue,setting);
assert.deepEqual(after.center,before.center);
const c=Math.cos(Math.PI/6),s=Math.sin(Math.PI/6);
for(let i=0;i<3;i++){
  assert.ok(Math.abs(after.rotation[i][0]-(c*before.rotation[i][0]-s*before.rotation[i][2]))<1e-8);
  assert.ok(Math.abs(after.rotation[i][2]-(s*before.rotation[i][0]+c*before.rotation[i][2]))<1e-8);
}
assert.deepEqual(after.gimbalPose.heldObjectOffsetDegrees,[30,0,0]);
console.log('Machine post-mounted gimbal pose, length, joints, screws and held-object offset passed');
