// Connect the existing compiled-scene receipt to the existing hidden runtime.
// No scheduler, renderer, active-scene mutation, fetch endpoint or UI lives here.
import {sameStudioTransitionState} from "./marble_studio_transition.js";
import {studioCapturedPhysicsFrame,STUDIO_NATIVE_STATE} from "./marble_studio_physics.js";
import {studioDisplayedStart,studioDynamicGeometry,studioGraphDynamicGeometry} from "./marble_studio_dynamic.js";
import {validateStudioRigidBinding} from "./marble_studio_checkpoint.js";
import {decodeStateStart} from "./compute_state.js";

const encoder=new TextEncoder(),digestPattern=/^[0-9a-f]{64}$/;
const same=(a,b)=>sameStudioTransitionState(a,b);
const abort=signal=>{if(signal?.aborted)throw new Error("Hidden Studio preparation was canceled");};
const sha=async bytes=>[...new Uint8Array(await crypto.subtle.digest("SHA-256",bytes))]
  .map(x=>x.toString(16).padStart(2,"0")).join("");
const filename=value=>typeof value==="string"&&/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(value)&&!value.includes("..");
const COMPUTE_BODY_LIMIT=32*1024*1024-4096,MAX_CAPTURE_BYTES=256*1024*1024;

export async function packStudioCaptureForRequest(capture) {
  const bytes=encoder.encode(JSON.stringify(capture));
  if(bytes.length>MAX_CAPTURE_BYTES)throw new Error("The Studio capture exceeds the scene transport budget");
  // The ordinary JSON request also carries a request id and spring contract.
  // Compress before Nodus admission when the capture approaches its 32 MiB
  // PayloadStore ceiling; the worker verifies the original bytes by SHA-256.
  if(bytes.length<COMPUTE_BODY_LIMIT-8192)return {capture};
  if(typeof CompressionStream!=="function")throw new Error("This browser cannot compress the displayed Studio scene");
  const zipped=new Uint8Array(await new Response(
    new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer());
  if(zipped.length>24*1024*1024)throw new Error("The compressed Studio scene exceeds the Nodus request budget");
  let encoded="";
  for(let at=0;at<zipped.length;at+=32766)
    encoded+=btoa(String.fromCharCode(...zipped.subarray(at,at+32766)));
  return {capture_gzip_b64:encoded,capture_sha256:await sha(bytes)};
}

export async function requestStudioCompiledProduct(capture,springMaterial,{signal,fetcher=fetch,pollMs=250,timeoutMs=240000}={}) {
  if(!Number.isSafeInteger(pollMs)||pollMs<1||!Number.isSafeInteger(timeoutMs)||timeoutMs<1)
    throw new RangeError("Invalid Studio compile polling interval");
  const requestId=crypto.randomUUID().replaceAll("-","");
  const call=async(url,options={})=>{
    abort(signal);
    const response=await fetcher(url,{cache:"no-store",credentials:"same-origin",signal,...options});
    const value=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(value.error||`Studio compilation HTTP ${response.status}`);
    abort(signal);
    return value;
  };
  const arguments_=await packStudioCaptureForRequest(capture);
  const body=JSON.stringify({request_id:requestId,operation:"studio.scene-physics",
    arguments:{...arguments_,spring_material:springMaterial}});
  if(encoder.encode(body).length>COMPUTE_BODY_LIMIT)
    throw new Error("The Studio scene request exceeds the Nodus transport budget");
  const submitted=await call("/api/compute/requests",{method:"POST",headers:{"Content-Type":"application/json"},body});
  const id=submitted.compute_id;
  if(typeof id!=="string"||!/^[0-9a-f]{32}$/.test(id)||submitted.operation!=="studio.scene-physics")
    throw new Error("Studio compiler did not return its owned request identity");
  const statusUrl=`/api/compute/requests/${id}`,started=performance.now();
  let status=submitted;
  while(!["committed","refused","failed","uncertain"].includes(status.state)) {
    if(performance.now()-started>timeoutMs)throw new Error("Studio compilation did not finish within its request window");
    await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{signal?.removeEventListener("abort",onAbort);resolve();},pollMs);
      const onAbort=()=>{clearTimeout(timer);reject(new Error("Hidden Studio preparation was canceled"));};
      signal?.addEventListener("abort",onAbort,{once:true});
      if(signal?.aborted)onAbort();
    });
    status=await call(statusUrl);
  }
  if(status.state!=="committed")throw new Error(status.detail||`Studio compilation ${status.state}`);
  const productUrl=`${statusUrl}/product`;
  if(status.result?.product_url!==productUrl)throw new Error("Studio compiler returned an unrelated product URL");
  const product=await call(productUrl);
  if(product.schema!=="turing.studio-scene-physics-product.v1"||
      product.manifestUrl!==`${statusUrl}/files/${product.receipt?.manifest}`)
    throw new Error("Studio compiler returned an unrelated manifest");
  return product;
}

// The server's raw bytes carry its canonical number spelling. Hash those
// exact bytes, then compare parsed captures structurally; never recreate a
// Python JSON digest using JavaScript's different float serialization.
export async function admitStudioCompiledCandidate(capture,compiled,{signal}={}) {
  const saved=structuredClone(capture),bundle=structuredClone(compiled),receipt=bundle?.receipt;
  abort(signal);
  if(receipt?.schema!=="turing.studio-compiled-candidate.v1"||receipt.stage!=="compiled-not-executed"||
      receipt.sourceRevision!==saved.revision||!digestPattern.test(receipt.captureDigest)||!digestPattern.test(receipt.meshDigest)||
      receipt.nativeStepRequired!==true||receipt.rendererStagingRequired!==true||receipt.revisionCheckRequired!==true)
    throw new Error("A complete unexecuted Studio product receipt is required");
  const parsed={};let total=0;
  for(const key of ["capture","rigidScene","wholeMesh","manifest"]) {
    const name=receipt[key],record=receipt.files?.[name],text=bundle.files?.[name];
    if(!filename(name)||typeof text!=="string"||!digestPattern.test(record?.sha256)||
        !Number.isSafeInteger(record.bytes)||record.bytes<1)
      throw new Error(`Missing ${key} artifact receipt`);
    const bytes=encoder.encode(text);total+=bytes.length;
    // The payload is already resident in the caller's bundle. A fixed JSON
    // byte ceiling here only rejects complex imported scenes after transport;
    // exact byte length and SHA remain the admission authority.
    if(!Number.isSafeInteger(total)||bytes.length!==record.bytes||await sha(bytes)!==record.sha256)
      throw new Error(`${key} artifact bytes differ from the compiled scene`);
    abort(signal);parsed[key]=JSON.parse(text);
  }
  if(receipt.files[receipt.capture].sha256!==receipt.captureDigest||!same(saved,parsed.capture))
    throw new Error("Compiled product is not for this exact displayed Studio capture");
  const frame=studioCapturedPhysicsFrame(saved),manifest=parsed.manifest,rigidScene=parsed.rigidScene,mesh=parsed.wholeMesh;
  const source=manifest.source_capture,rec=manifest.sizes?.studio;
  if(source?.capture_digest!==receipt.captureDigest||source.mesh_digest!==receipt.meshDigest||source.revision!==saved.revision||
      rigidScene.sourceCaptureDigest!==receipt.captureDigest||rigidScene.sourceMeshDigest!==receipt.meshDigest||rigidScene.sourceRevision!==saved.revision||
      mesh.schema!=="turing.studio-whole-mesh-bake.v1"||mesh.digest!==receipt.meshDigest)
    throw new Error("Capture, whole mesh and native product identities differ");
  if(!same(rigidScene.frame,{unitM:frame.unitM,originM:frame.originM})||!same(rigidScene.room,frame.room))
    throw new Error("Compiled native frame differs from the displayed Studio room");
  const graph=receipt.subjectMotionModel==="spring-graph-v1"?manifest.spring_graph:null;
  const graphProduct=!!graph;
  const exteriorStart=graph?.exteriorStart;
  const subjectFaces=saved.state.subject.faces;
  if(!Number.isSafeInteger(rec?.n)||!Number.isSafeInteger(rec?.pad)||rec.n<1||rec.pad<rec.n||
      (graphProduct?(rec.n!==rec.pad||rec.n!==graph.nodes||rec.n>100000||
        graph.intergrain!==false||manifest.law?.pair_contacts!==false||
        !Number.isSafeInteger(exteriorStart)||exteriorStart<0||exteriorStart>=subjectFaces.length||
        (exteriorStart>0&&(saved.state.authoring?.object?.design?.["base-shape"]!=="d20"||
          exteriorStart!==saved.state.subject.phong?.interiorCount))||
        !Array.isArray(graph.restVertices)||graph.restVertices.length!==rec.n||
        graph.restVertices.some(v=>!Array.isArray(v)||v.length!==3||!v.every(Number.isFinite))||
        !Array.isArray(graph.triangles)||graph.triangles.length!==subjectFaces.length-exteriorStart||
        !Array.isArray(graph.sourceTriangleIds)||graph.sourceTriangleIds.some((id,i)=>id!==`subject:${exteriorStart+i}`)):
        (receipt.subjectMotionModel!=="single-marble-v1"||rec.n!==1||rec.pad>16))||rec.display_stride!==1||
      !same(manifest.law?.state,STUDIO_NATIVE_STATE)||!Number.isFinite(manifest.law.dt)||manifest.law.dt<=0||
      !filename(rec.wgsl)||!digestPattern.test(rec.wgsl_sha256)||receipt.files[rec.wgsl]?.sha256!==rec.wgsl_sha256||
      !Number.isSafeInteger(receipt.files[rec.wgsl]?.bytes)||receipt.files[rec.wgsl].bytes<1)
    throw new Error("Compiled product does not contain this exact Studio native ABI");
  // The current isolated builder emits WGSL only. A future WASM lane needs
  // equivalent binary/ABI receipt checking before it can join this boundary.
  if(rec.wasm||rec.wasm_abi)throw new Error("Hidden Studio WASM byte admission is not implemented");
  if(graphProduct) {
    if(!digestPattern.test(graph.digest)||!Number.isSafeInteger(manifest.law.spring_slots)||manifest.law.spring_slots<1||
        graph.triangles.some(triangle=>!Array.isArray(triangle)||triangle.length!==3||
          new Set(triangle).size!==3||triangle.some(i=>!Number.isSafeInteger(i)||i<0||i>=rec.n))||
        !Number.isFinite(graph.material?.density)||graph.material.density<=0||
        !Number.isFinite(graph.material?.stiffness)||graph.material.stiffness<=0||
        !Number.isFinite(graph.material?.damping)||graph.material.damping<0||
        rec.uniforms?.spring_intergrain!==0)
      throw new Error("Compiled graph topology or material is invalid");
    decodeStateStart({state_f32:manifest.initial_state_f32},rec.pad,STUDIO_NATIVE_STATE);
    const contact=manifest.indexed_contact;
    if(!contact||!filename(contact.wgsl)||!digestPattern.test(contact.wgsl_sha256)||
       receipt.files?.[contact.wgsl]?.sha256!==contact.wgsl_sha256||
       !Number.isSafeInteger(contact.rounds)||contact.rounds<1||
       !Number.isSafeInteger(contact.pad)||contact.pad<rec.pad||
       contact.radius!==Math.fround(graph.material.nodeRadiusM)||
       !["scene_contact_distance","scene_contact_nx","scene_contact_ny","scene_contact_nz"]
         .every(name=>rec.wgsl_abi.feed_slots[name]!==undefined))
      throw new Error("Compiled spring graph lacks its exact indexed scene contact product");
  }
  const uniforms=rec.uniforms;
  const contactRadius=graphProduct?graph.material?.nodeRadiusM:frame.radiusM;
  if(!Number.isFinite(contactRadius)||contactRadius<=0||contactRadius>frame.radiusM)
    throw new Error("Native subject contact radius is invalid");
  for(let i=0;i<4;i++)if(uniforms?.[`r${i}`]!==Math.fround(contactRadius)||uniforms?.[`swell${i}`]!==0)
    throw new Error("Native species radius differs from the compiled subject contract");
  if(uniforms.emit_rate!==0)throw new Error("Hidden preparation may not emit replacement particles");
  validateStudioRigidBinding({handoff:{uniforms},manifest,rigidScene,rayOriginM:saved.state.frame.rayOriginM});
  const url=new URL(bundle.manifestUrl,globalThis.location?.href??"http://localhost/");
  if(!["http:","https:"].includes(url.protocol)||url.username||url.password||url.search||url.hash||
      url.pathname.split("/").at(-1)!==receipt.manifest)
    throw new Error("Native product needs its explicit immutable manifest URL");
  const seed=graphProduct?{state_f32:structuredClone(manifest.initial_state_f32)}:
    studioDisplayedStart(saved,frame,rec.pad).start;
  const spec={manifest:url.href,size:"studio",epoch:saved.revision,studio_count:rec.n,
    relativeProductAssets:true,uniforms:structuredClone(uniforms),start:seed};
  // ComputeRuntime invokes this before capability/device work and again after
  // its await. It verifies what it fetched, not only the caller's metadata.
  const validateManifest=(loaded,request)=>{
    abort(signal);
    if(!same(loaded,manifest)||!same(request,spec))throw new Error("Fetched native product or full-state request changed after scene admission");
    return true;
  };
  return {capture:saved,frame,manifest,rigidScene,receipt,spec,validateManifest};
}

export async function prepareStudioNativeCandidate({capture,compiled,createRuntime,signal,maxNativeSteps=96}) {
  if(typeof createRuntime!=="function")throw new TypeError("A fresh ComputeRuntime factory is required");
  const admitted=await admitStudioCompiledCandidate(capture,compiled,{signal});abort(signal);
  const runtime=createRuntime();
  // Never retire a visible runtime supplied by mistake. Ownership starts only
  // after this fresh, empty instance check; the active scene is not an input.
  if(!runtime||runtime.spec||runtime.product||runtime.ready||runtime.preparing||runtime.retiring||
      typeof runtime.preparePausedFirstFrame!=="function"||typeof runtime.disposeAfterIdle!=="function")
    throw new Error("The native candidate factory must return a fresh detached ComputeRuntime");
  try {
    const checkpoint=await runtime.preparePausedFirstFrame(admitted.spec,{signal,maxNativeSteps,
      validateManifest:admitted.validateManifest});
    abort(signal);
    if(runtime.running!==false||runtime.handoffPaused!==true||runtime.shown!==checkpoint.frame||runtime.steps!==checkpoint.step)
      throw new Error("Native candidate is not paused at its actual displayed first frame");
    validateStudioRigidBinding({handoff:checkpoint,manifest:admitted.manifest,rigidScene:admitted.rigidScene,
      rayOriginM:admitted.capture.state.frame.rayOriginM});
    const graph=admitted.manifest.spring_graph;
    const dynamic=graph?studioGraphDynamicGeometry(admitted.capture,admitted.frame,graph,runtime.points(),checkpoint):
      studioDynamicGeometry(admitted.capture,admitted.frame,checkpoint,admitted.manifest.sizes.studio.pad);
    return {runtime,checkpoint,dynamic,frame:admitted.frame,manifest:admitted.manifest,
      rigidScene:admitted.rigidScene,receipt:admitted.receipt};
  } catch(error) {
    try {await runtime.disposeAfterIdle();}
    catch(cleanup){throw new AggregateError([error,cleanup],"Hidden native candidate failed and cleanup also failed");}
    throw error;
  }
}
