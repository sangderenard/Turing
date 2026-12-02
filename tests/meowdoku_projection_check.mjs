// Article 262a5e39 section 3: projection geometry apart from the lens prescription (page side).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {PROJECTIONS,halfFieldLimit,imageCircleRadius,imageRadius,fieldAngle,gateFields} from '../examples/meowdoku/web/marble_projection.js';
import {cameraWithLens,rectilinearFieldText} from '../examples/meowdoku/web/marble_lens_controls.js';
import {cameraBack} from '../examples/meowdoku/web/marble_camera_back.js';
const cases=JSON.parse(fs.readFileSync(new URL('./meowdoku_projection_cases.json',import.meta.url),'utf8'));
const close=(a,b,what)=>assert(Math.abs(a-b)<=1e-9*Math.max(1,Math.abs(b)),`${what}: ${a} != ${b}`);
const radians=d=>d*Math.PI/180;
assert.deepEqual(PROJECTIONS,['rectilinear','equidistant','equisolid','stereographic','orthographic']);
for(const c of cases.forward){
  const r=imageRadius(c.projection,radians(c.theta_degrees),c.focal_length_m);
  close(r,c.radius_m,`${c.projection} forward`);
  // The inverse returns the same direction everywhere inside the domain.
  close(fieldAngle(c.projection,r,c.focal_length_m),radians(c.theta_degrees),`${c.projection} inverse`);
}
for(const projection of PROJECTIONS){
  const {limit,closed}=halfFieldLimit(projection);
  // One-to-one: radius grows with angle right up to the family's limit.
  let last=-1;for(let i=0;i<=400;i++){const t=limit*i/400;if(i===400&&!closed)break;const r=imageRadius(projection,t,.015);assert(r>last,`${projection} is monotonic`);last=r;}
  assert.equal(imageCircleRadius(projection,.015)===Infinity,!closed);
  assert.throws(()=>imageRadius(projection,.1,0),/positive and finite/);
}
for(const g of cases.gates){
  const fields=gateFields(g.projection,g.gate_width_m,g.gate_height_m,g.focal_length_m);
  for(const key of ['image_circle_radius_m','horizontal_degrees','vertical_degrees','diagonal_degrees'])
    if(g[key]===null)assert.equal(fields[key],null,`${g.projection} ${key}`);else close(fields[key],g[key],`${g.projection} ${key}`);
}
for(const [projection,degrees] of cases.refuse_forward)assert.throws(()=>imageRadius(projection,radians(degrees),.015),RangeError,`${projection} at ${degrees}`);
for(const [projection,radius,f] of cases.refuse_inverse)assert.throws(()=>fieldAngle(projection,radius,f),RangeError,`${projection} at ${radius}`);
assert.throws(()=>imageRadius('fisheye',.1,.015),/Unknown projection/);
// 180 degrees is the rectilinear family's boundary, not the camera's: the same 6 x 6 gate at 15 mm.
const six=cases.gates.filter(g=>g.gate_width_m===.056);
assert(six.find(g=>g.projection==='rectilinear').diagonal_degrees<180);
assert(six.find(g=>g.projection==='equidistant').horizontal_degrees>180);
// The camera the page resolves today is the rectilinear family: its field is this law's vertical field.
const base={eye_m:[0,0,.07],target_m:[0,0,.18],focus_distance_m:.11,fov_degrees:18,aperture_radius_m:.002};
for(const aspect of [1,1.5,2]){
  const camera=cameraWithLens(base,{key:'custom',focusMm:110,focalMm:15,fNumber:8,back:cameraBack('film_6x6')},[],aspect);
  // A tripod camera focused at 110 mm: the rectilinear law applies at the lens-to-film distance v, not at f.
  assert(Math.abs(camera.image_distance_m-.015*.11/(.11-.015))<1e-15);
  const fields=gateFields('rectilinear',camera.sensor_gate.width_m,camera.sensor_gate.height_m,camera.image_distance_m);
  close(fields.vertical_degrees,camera.fov_degrees,'vertical field');
  close(Math.tan(radians(fields.horizontal_degrees)/2),aspect*Math.tan(radians(camera.fov_degrees)/2),'horizontal slope');
  assert(fields.diagonal_degrees>fields.horizontal_degrees&&fields.diagonal_degrees<180);
}
// The lens status names all three fields; no single "FOV" stands for them.
const sixCamera=cameraWithLens(base,{key:'custom',focusMm:110,focalMm:15,fNumber:8,back:cameraBack('film_6x6')});
assert.equal(rectilinearFieldText(sixCamera),'Rectilinear field 116.38° horizontal, 116.38° vertical, 132.63° diagonal');
assert.equal(rectilinearFieldText(cameraWithLens(base,{key:'custom',focusMm:110,focalMm:50,fNumber:8,back:cameraBack('full_frame')},[],1.5),1.5),
  'Rectilinear field 22.22° horizontal, 14.92° vertical, 26.56° diagonal');
assert.equal(rectilinearFieldText(cameraWithLens(base,{key:'unchanged'})),'Rectilinear field 5.64° horizontal, 5.64° vertical, 7.98° diagonal');
// Focused far away the same lenses give their infinity fields back: 6 x 6 at 15 mm, 10 m focus.
assert.equal(rectilinearFieldText(cameraWithLens(base,{key:'custom',focusMm:10000,focalMm:15,fNumber:8,back:cameraBack('film_6x6')})),
  'Rectilinear field 123.57° horizontal, 123.57° vertical, 138.45° diagonal');
console.log('PASS projection families: closed forms, inverses, one-to-one domains, image circles, gate fields and the rectilinear camera');
