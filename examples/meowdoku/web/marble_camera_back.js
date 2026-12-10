// Physical dimensions, independent of pixel resolution and tile allocation.
import {PROJECTIONS, gateFields} from "./marble_projection.js";
export const CAMERA_BACK_SCHEMA = "studio-camera-back-v1";
export const CAMERA_BACK_PRESETS = Object.freeze([
  {key:"micro_four_thirds",label:"Micro Four Thirds",width_m:.0173,height_m:.013},
  {key:"aps_c",label:"APS-C",width_m:.0236,height_m:.0157},
  {key:"full_frame",label:"35 mm full frame",width_m:.036,height_m:.024},
  {key:"medium_44x33",label:"Medium format",width_m:.044,height_m:.033},
  {key:"film_6x6",label:"6 × 6 film (active area)",width_m:.056,height_m:.056},
  {key:"large_4x5",label:"4 × 5 film (active area)",width_m:.120,height_m:.095},
]);
const number = (v, low, high, name) => {
  if(typeof v!=="number" || !Number.isFinite(v) || v<low || v>high)throw new RangeError(`${name} must be between ${low} and ${high}.`);
  return v;
};
export function cameraBack(key, widthMm, heightMm) {
  if(key==null || key==="reference")return null;
  const preset=CAMERA_BACK_PRESETS.find(p=>p.key===key);
  if(!preset && key!=="custom")throw new RangeError("Unknown camera back.");
  return {schema:CAMERA_BACK_SCHEMA,key,width_m:preset?.width_m??number(widthMm/1000,.001,.3,"Back width (m)"),
    height_m:preset?.height_m??number(heightMm/1000,.001,.3,"Back height (m)"),fit:"center_crop"};
}
export function sensorGate(back, aspect=1) {
  number(aspect,.01,100,"Output aspect");
  if(!back)return {width_m:.024*aspect,height_m:.024,output_aspect:aspect,fit:"reference_height"};
  number(back.width_m,.001,.3,"Back width (m)");number(back.height_m,.001,.3,"Back height (m)");
  const height=Math.min(back.height_m,back.width_m/aspect);
  return {width_m:height*aspect,height_m:height,output_aspect:aspect,fit:"center_crop"};
}
// Fields this resolver derives; a camera passed in again is resolved from its inputs, never from these.
const THIN_LENS_FIELDS=["camera_back","sensor_gate","back_reference_fov_degrees","focal_length_m","image_distance_m",
  "working_f_number","film_irradiance_ratio","lens_magnification","projection_fields"];
export const REFERENCE_GATE_HEIGHT_M=.024;
// The analytical lens's projection family (marble_projection.js); rectilinear when the camera names none.
// The other families focus on a sphere about the pupil, so they take no lens tilt.
export function lensProjection(camera) {
  const projection=camera.lens_projection??"rectilinear";
  if(!PROJECTIONS.includes(projection))throw new RangeError(`Unknown lens projection ${projection}; the families are ${PROJECTIONS.join(", ")}.`);
  if(projection!=="rectilinear"&&(camera.lens_tilt??[]).some(Boolean))
    throw new RangeError(`A ${projection} lens focuses on a sphere about its pupil and takes no lens tilt.`);
  return projection;
}
// Thin-lens conjugate: a lens of focal length f focused on a plane at axial distance u
// stands v = f u / (u - f) in front of the film. Nothing nearer than f can be focused.
export function imageDistance(focalLengthM, focusDistanceM) {
  const f=focalLengthM,u=focusDistanceM;
  if(typeof f!=="number"||!Number.isFinite(f)||!(f>0))throw new RangeError("This lens has no image: the focal length must be positive and finite.");
  if(typeof u!=="number"||!Number.isFinite(u)||!(u>f))
    throw new RangeError(`A ${(f*1000).toFixed(2)} mm lens cannot focus at ${Number.isFinite(u)?(u*1000).toFixed(2)+" mm":u}: a thin lens forms an image only of planes farther than its focal length.`);
  return f*u/(u-f);
}
// Axial focus range of a lens whose own focusing travel moves it from v=f (infinity) to
// v=f u_min/(u_min - f), with an extension (tube or bellows) of e between lens and film.
export function focusRange(focalLengthM, extensionM=0, lensMinimumFocusM=null) {
  const f=focalLengthM,e=number(extensionM,0,Infinity,"Lens extension (m)");
  const vMax=lensMinimumFocusM==null?Infinity:imageDistance(f,lensMinimumFocusM)+e,vMin=f+e;
  const conjugate=v=>v===Infinity?f:f*v/(v-f);
  // Without extension the range is the lens's own, stated exactly rather than through two conjugates.
  return {nearest_m:e===0?(lensMinimumFocusM??f):conjugate(vMax),farthest_m:e>0?conjugate(vMin):Infinity,
    nearest_reachable:lensMinimumFocusM!=null||e>0};
}
// A tripod camera: the film gate, the lens's focal length and the focus distance fix the
// lens-to-film distance v. The field (gate/2v), the magnification (v/f - 1) and the film
// irradiance per unit scene radiance (pi a^2 / v^2 for entrance pupil radius a) all follow it.
export function cameraWithBack(camera, back, aspect=1) {
  const result={...camera};
  const reference=camera.back_reference_fov_degrees??camera.fov_degrees;
  for(const key of THIN_LENS_FIELDS)delete result[key];
  const f=camera.lens_selection?.focal_length_m ??
    REFERENCE_GATE_HEIGHT_M/(2*Math.tan(number(reference,Number.MIN_VALUE,179.999999,"Reference field of view")*Math.PI/360));
  const infinityReference=(2*Math.atan(REFERENCE_GATE_HEIGHT_M/(2*f)))*(180/Math.PI);
  const projection=lensProjection(camera);
  const gate=back?sensorGate(back,aspect):null,film=gate??sensorGate(null,aspect),height=film.height_m;
  const extension=camera.lens_extension_m??0;
  number(extension,0,Infinity,"Lens extension (m)");
  const v=imageDistance(f,camera.focus_distance_m);
  if(v<f+extension*(1-1e-12))throw new RangeError(`With ${(extension*1000).toFixed(2)} mm of extension this lens cannot focus farther than ${(focusRange(f,extension).farthest_m*1000).toFixed(2)} mm.`);
  // The analytical camera is rectilinear: its ray slope is tan(field/2) = gate/(2v),
  // finite for every positive v. Its housing sits behind the pupil and clips no ray.
  // (180/pi) grouped as in Python's math.degrees, so the page and server agree to the last bit.
  const fov=(2*Math.atan(height/(2*v)))*(180/Math.PI);
  if(!(fov>0&&fov<180))throw new RangeError("This back and lens give no rectilinear field of view.");
  const a=Number(camera.aperture_radius_m)||0;
  // fov_degrees stays the film's slope angle for every family; the shader turns it back into film
  // coordinates. A family other than rectilinear reports its own three fields beside it.
  if(projection!=="rectilinear")result.projection_fields=gateFields(projection,film.width_m,film.height_m,v);
  return {...result,...(back?{camera_back:{...back},sensor_gate:gate}:{}),back_reference_fov_degrees:infinityReference,
    fov_degrees:fov,focal_length_m:f,image_distance_m:v,lens_magnification:v/f-1,
    working_f_number:a>0?v/(2*a):Infinity,film_irradiance_ratio:Math.PI*a*a/(v*v)};
}
