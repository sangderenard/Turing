import assert from 'node:assert/strict';
import {studioScaleTransform,studioFrameDistance} from '../examples/meowdoku/web/marble_studio_scale.js';
import {cameraWithLens,fovFromFocal} from '../examples/meowdoku/web/marble_lens_controls.js';
import {photoCameraFromStudio} from '../examples/meowdoku/web/marble_photo.js';
for(const unitMm of [.1,1,10,200])for(const radiusMm of [.1,1,2,10,200])for(const aspect of [.5,1,2]){
 const subject=studioScaleTransform({version:1,mode:'fixed',unitMm},radiusMm,false);
 // A tripod camera: fovDegrees is the 50 mm lens at infinity focus; focusing at m moves the lens
 // to v = f m / (m - f), so the field at that focus is tighter, by (1 - f/m) in tangent.
 const framed={...subject,fovDegrees:fovFromFocal(.05),focalLengthM:.05};
 const fits=subject.radiusM*1.2<=10*Math.sin(Math.atan(Math.tan(framed.fovDegrees*Math.PI/360)*Math.min(1,aspect)*(1-.05/10)));
 if(!fits){assert.throws(()=>studioFrameDistance(framed,aspect),/10 m focus range/);continue;}
 const d=studioFrameDistance(framed,aspect),m=d*subject.unitM;
 assert(m>.05&&m<=10,'Focus lies beyond the focal length');
 const half=Math.atan(Math.tan(framed.fovDegrees*Math.PI/360)*Math.min(1,aspect)*(1-.05/m));
 assert(subject.radiusM*1.2<=m*Math.sin(half)*(1+1e-9),'Whole sphere and margin fit the field at that focus');
 assert(subject.radiusM*1.2>=m*Math.sin(half)*(1-1e-6)||m<=.05*(1+1e-6),'Nearest fitting focus, not a looser one');
 const scene=photoCameraFromStudio(-.3,.2,d,subject.unitM,framed.fovDegrees,subject.subjectCenter);
 const camera=cameraWithLens(scene.camera,{key:'custom',focusMm:m*1000,focalMm:50,fNumber:16});
 assert(Math.abs(Math.hypot(...camera.eye_m.map((v,i)=>v-camera.target_m[i]))-camera.focus_distance_m)<1e-12);
 assert(Math.abs(Math.tan(camera.fov_degrees*Math.PI/360)-Math.tan(framed.fovDegrees*Math.PI/360)*(1-.05/m))<1e-12,'Camera field equals the framing field');
 const conservative=studioFrameDistance(framed,aspect,.23)*subject.unitM;
 assert(conservative>=.23,'Source minimum remains enforced');
}
// A 2 mm radius marble with a 50 mm lens needs about 2.1x magnification: focus just beyond f.
{const s=studioScaleTransform({version:1,mode:'fixed',unitMm:1},2,false),m=studioFrameDistance({...s,fovDegrees:fovFromFocal(.05),focalLengthM:.05},1)*s.unitM;
 assert(m>.05&&m<.08,`2 mm radius macro at ${m}`);}
const tiny={...studioScaleTransform({version:1,mode:'fixed',unitMm:10},.1,false),fovDegrees:90};
assert.equal(studioFrameDistance(tiny)*tiny.unitM,.001);
assert.throws(()=>studioFrameDistance(tiny,1,.0009));
assert.throws(()=>studioFrameDistance({...tiny,subjectRadius:100000}));
console.log('PASS macro framing: selected FOV, physical unit invariance, target focus,1mm numerical domain and source minima');
