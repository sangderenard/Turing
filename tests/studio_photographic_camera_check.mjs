// A REST camera set by the page's photographic controls: the lens panel's
// custom lens on a film back, focused, with camera movements. Resolved by the
// page's own cameraWithLens/cameraMovements, so the field of view comes from
// the lens and back, and shift reaches the projection as tilt_shift.
import assert from 'node:assert/strict';
const {resolveStudioPhotographicCamera}=await import('../examples/meowdoku/web/marble_studio_agent.js');
const tripod={eye_m:[0.2,0,1.6],target_m:[0.2,0,0.6],fov_degrees:18,aperture_radius_m:.002,focus_distance_m:1.4};
const photographic={lens:'custom',focal_mm:210,f_number:16,focus_mm:1400,back:{key:'large_4x5'},shift:[-.5,-.7]};
const camera=resolveStudioPhotographicCamera({...tripod,photographic},4/3);
const v=.21*1.4/(1.4-.21),gate=Math.min(.095,.12/(4/3));
assert.ok(Math.abs(camera.fov_degrees-2*Math.atan(gate/(2*v))*180/Math.PI)<1e-9,'field from lens, focus and back');
assert.deepEqual(camera.tilt_shift,[-.5,-.7]);
assert.equal(camera.camera_back.key,'large_4x5');
assert.equal(camera.focal_length_m,.21);
assert.ok(Math.abs(camera.aperture_radius_m-.21/32)<1e-12);
assert.equal(camera.photographic,undefined);
assert.deepEqual(resolveStudioPhotographicCamera(tripod,1),tripod,'a direct camera is unchanged');
for(const bad of [{lens:'zeiss-planar'},{shift:[1.2,0]},{tilt_degrees:[40,0]},{focal_mm:900},{focus_mm:100},{back:{key:'nope'}},{unknown:1}])
  assert.throws(()=>resolveStudioPhotographicCamera({...tripod,photographic:{...photographic,...bad}},4/3),undefined,JSON.stringify(bad));
console.log('studio photographic camera: ok');
