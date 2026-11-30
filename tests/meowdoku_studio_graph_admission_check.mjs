import assert from 'node:assert/strict';
import {packStudioScene} from '../examples/meowdoku/web/marble_studio_scene.js';
import {studioCapturedPhysicsFrame,STUDIO_NATIVE_STATE} from '../examples/meowdoku/web/marble_studio_physics.js';
import {admitStudioCompiledCandidate,prepareStudioNativeCandidate} from '../examples/meowdoku/web/marble_studio_native.js';
import {encodeStateStart} from '../examples/meowdoku/web/compute_state.js';

const face=[[0,0,0],[1,0,0],[0,1,0],0,[[0,0,1],[0,0,1],[0,0,1]]];
const capture={revision:7,state:packStudioScene({channel:'studio',unitM:.01,rayOriginM:[0,0,.18],
  parts:[],pbr:{stride:16,data:new Float32Array(16)},
  subject:{id:'subject',faces:[face],model:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],radius:1,
    motion:{mode:'off',velocityM:[0,0,0],angularVelocity:[0,0,0],age:0}},
  camera:{view:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],fovDegrees:45},
  authoring:{object:{design:{'base-shape':'d20'}}},
  room:{leftX:-10,rightX:10,floorY:-4,ceilingY:8,backZ:-10,frontZ:10}})};
const frame=studioCapturedPhysicsFrame(capture),meshDigest='a'.repeat(64);
const state=Object.fromEntries(STUDIO_NATIVE_STATE.map(name=>[name,[0,0,0,0]]));
for(const [i,p] of [[0,[0,0,0]],[1,[.01,0,0]],[2,[0,.01,0]],[3,[0,0,.01]]])
  for(const [axis,name] of ['x','y','z'].entries())state[name][i]=frame.toNative(p)[axis];
state.age.fill(0);state.rs.fill(.001);
const start=encodeStateStart(state,4,STUDIO_NATIVE_STATE);
const uniforms={emit_rate:0,spring_intergrain:0};
for(let i=0;i<4;i++){uniforms[`r${i}`]=Math.fround(.001);uniforms[`swell${i}`]=0;}
for(const side of ['low','high'])for(const [i,axis] of ['x','y','z'].entries())
  uniforms[`studio_room_${side}_${axis}`]=Math.fround(frame.room[side][i]);
const rigid={schema:'turing.studio-rigid-scene.v1',frame:{unitM:frame.unitM,originM:frame.originM},
  room:frame.room,parts:[],sourceRevision:capture.revision,sourceMeshDigest:meshDigest};
const manifest={scene_schema:rigid.schema,source_frame:rigid.frame,source_topology:[],
  source_capture:{capture_digest:null,mesh_digest:meshDigest,revision:capture.revision},
  sizes:{studio:{n:4,pad:4,display_stride:1,wgsl:'graph.wgsl',wgsl_sha256:null,uniforms}},
  law:{state:STUDIO_NATIVE_STATE,dt:1/360,spring_slots:3,pair_contacts:false},
  initial_state_f32:start.state_f32,
  spring_graph:{digest:'b'.repeat(64),nodes:4,edges:6,exteriorStart:0,
    restVertices:[[0,0,0],[.01,0,0],[0,.01,0],[0,0,.01]],triangles:[[0,1,2]],
    sourceTriangleIds:['subject:0'],intergrain:false,
    material:{nodeRadiusM:.001,density:1200,stiffness:1,damping:0}}};
const hash=async text=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(text)))]
  .map(v=>v.toString(16).padStart(2,'0')).join('');
async function bundle() {
  const files={'scene.capture.json':JSON.stringify(capture),'scene.rigid.json':JSON.stringify(rigid),
    'scene.mesh.json':JSON.stringify({schema:'turing.studio-whole-mesh-bake.v1',digest:meshDigest}),
    'graph.wgsl':'@compute fn unused() {}'};
  const captureDigest=await hash(files['scene.capture.json']);
  rigid.sourceCaptureDigest=captureDigest;manifest.source_capture.capture_digest=captureDigest;
  manifest.sizes.studio.wgsl_sha256=await hash(files['graph.wgsl']);
  files['scene.rigid.json']=JSON.stringify(rigid);
  files['graph.manifest.json']=JSON.stringify(manifest);
  const receipts=Object.fromEntries(await Promise.all(Object.entries(files).map(async([name,body])=>
    [name,{sha256:await hash(body),bytes:new TextEncoder().encode(body).length}])));
  return {files,manifestUrl:'https://example.test/graph.manifest.json',receipt:{
    schema:'turing.studio-compiled-candidate.v1',stage:'compiled-not-executed',
    sourceRevision:capture.revision,captureDigest,meshDigest,subjectMotionModel:'spring-graph-v1',
    nativeStepRequired:true,rendererStagingRequired:true,revisionCheckRequired:true,
    capture:'scene.capture.json',rigidScene:'scene.rigid.json',wholeMesh:'scene.mesh.json',
    manifest:'graph.manifest.json',files:receipts}};
}
const admitted=await admitStudioCompiledCandidate(capture,await bundle());
assert.equal(admitted.spec.studio_count,4);
assert.deepEqual(admitted.spec.start.state_f32,start.state_f32);
manifest.spring_graph.triangles=[[0,1,4]];
await assert.rejects(admitStudioCompiledCandidate(capture,await bundle()),/topology/);
manifest.spring_graph.triangles=[[0,1,2]];
const points=new Float32Array(20);
for(let i=0;i<4;i++){
  points.set([state.x[i],state.y[i],state.z[i]],5*i);points[5*i+4]=210;
}
const candidate=await prepareStudioNativeCandidate({capture,compiled:await bundle(),createRuntime:()=>({
  spec:null,product:null,ready:false,preparing:false,retiring:false,
  async preparePausedFirstFrame(spec,{validateManifest}){
    validateManifest(manifest,spec);
    this.spec=spec;this.ready=true;this.running=false;this.handoffPaused=true;
    this.shown=1;this.steps=6;
    return {frame:1,step:6,seconds:1/60,uniforms};
  },points:()=>points,async disposeAfterIdle(){throw Error('Unexpected cleanup');}
})});
assert.equal(candidate.dynamic.poseSource,'compiled-spring-graph-sample');
assert.equal(candidate.dynamic.subject.faces.length,1);
assert.equal(candidate.dynamic.step,6);
console.log('Compiled graph admission: exact capture, full graph state, material and topology passed');
