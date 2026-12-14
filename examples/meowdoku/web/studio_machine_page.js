// A machine page: a photograph of a machine for a web interface, made with
// Studio's photographic camera as a view camera is used on a product. The
// film stays parallel to the machine's front (the camera points straight
// along -Z at a front facing +Z), so the front comes out a true rectangle and
// its controls square; the camera stands up and to the side of the front by
// `oblique` (a fraction of its distance), so the top and side recede behind
// it; rise and cross shift (camera movements) bring the machine back to the
// centre of the frame. The lens and film back are the request's photographic
// choice; the distance is solved so the machine fills the frame less `pad`,
// and the shift must lie within the movements' travel or the request fails.
// Regions (the machine's controls, jacks, label regions and raster, in its
// OBJ coordinates) are carried through the imported scene's own placement and
// projected by the frame's own matrices into the cropped picture; a region
// that declares the way it faces (normal_m) is kept only if it faces the camera,
// so a back view maps the back's sockets and not the front's knobs behind it.
import {resolveStudioPhotographicCamera} from './marble_studio_agent.js';
import {FOCUS_MAX_M} from './marble_lens_controls.js';

const finite=(x,lo,hi,name)=>{if(typeof x!=='number'||!Number.isFinite(x)||x<lo||x>hi)throw new RangeError(`${name} must be between ${lo} and ${hi}`);return x;};

export function validateMachinePage(page){
  if(!page||typeof page!=='object'||Array.isArray(page))throw new Error('machine_page must be an object');
  const extra=Object.keys(page).filter(k=>!['regions','obj_bounds_m','oblique','pad','margin'].includes(k));
  if(extra.length)throw new Error('Unknown machine_page field '+extra[0]);
  const oblique=page.oblique??[0.12,0.12];
  if(!Array.isArray(oblique)||oblique.length!==2)throw new Error('machine_page oblique is [across, up]');
  oblique.forEach((v,i)=>finite(v,-0.5,0.5,`machine_page oblique[${i}]`));
  const pad=finite(page.pad??0.04,0,0.4,'machine_page pad'),margin=finite(page.margin??0.01,0,0.2,'machine_page margin');
  const regions=page.regions??[];
  if(!Array.isArray(regions)||regions.length>512)throw new Error('machine_page regions must be a list of at most 512');
  for(const r of regions){
    if(!r||typeof r!=='object'||typeof r.id!=='string'||typeof r.role!=='string'||!Array.isArray(r.points_m)||
        !r.points_m.length||r.points_m.length>8||!r.points_m.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)))
      throw new Error('Each machine_page region has an id, a role and 1..8 points_m');
    if(r.normal_m!==undefined&&!(Array.isArray(r.normal_m)&&r.normal_m.length===3&&r.normal_m.every(Number.isFinite)))
      throw new Error('A machine_page region normal_m is three numbers');
  }
  // The OBJ's own box: the asset geometry is the importer's recentred, uniformly
  // rescaled copy of the OBJ, so the two boxes fix the map between them exactly.
  const bounds=page.obj_bounds_m;
  if(regions.length&&!(bounds&&[bounds.min,bounds.max].every(v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite))&&bounds.max[0]>bounds.min[0]))
    throw new Error('machine_page regions need the OBJ box obj_bounds_m {min, max}');
  return {oblique,pad,margin,regions,objBounds:bounds??null};
}

// The machine in Studio units (the imported scene's placement): its box, and
// every vertex it is drawn with, which fix the fit and the crop to its outline.
// A scene placed in a shot's frame fits and crops to that frame's corners
// instead, so every state of the shot comes out in one camera and one crop.
function sceneBox(scene){
  const {width,height,depth}=scene.bounds,y0=scene.frame.center[1]-height/2;
  const lo=[-width/2,y0,-depth/2],hi=[width/2,y0+height,depth/2];
  if(scene.framePoints)return {lo,hi,points:scene.framePoints};
  const seen=new Set(),points=[];
  for(const face of scene.faces)for(let k=0;k<3;k++){const p=face[k],key=p.join(',');if(!seen.has(key)){seen.add(key);points.push(p);}}
  return {lo,hi,points};
}

// The camera: eye and aim in metres about OBJECT_CENTER, lens and back from the
// request's photographic record, focused on the front plane, shifted to centre.
export function machinePageCamera({camera,scene,unitM,objectCenter,aspect,page}){
  const photographic=camera.photographic;
  if(!photographic)throw new Error('A machine page takes its lens and film back from settings.camera.photographic');
  const {lo,hi,points}=sceneBox(scene),c=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2],front=hi[2];
  const metres=p=>p.map((v,i)=>objectCenter[i]+v*unitM);
  const at=distance=>{
    const eye=[c[0]+page.oblique[0]*distance,c[1]+page.oblique[1]*distance,front+distance];
    const lens=resolveStudioPhotographicCamera({eye_m:metres(eye),target_m:metres([eye[0],eye[1],eye[2]-1]),
      fov_degrees:camera.fov_degrees??18,aperture_radius_m:camera.aperture_radius_m??.001,focus_distance_m:distance*unitM,
      photographic:{...photographic,focus_mm:distance*unitM*1000,shift:[0,0],tilt_degrees:[0,0]}},aspect);
    const tv=Math.tan(lens.fov_degrees*Math.PI/360),th=tv*aspect;
    let u0=Infinity,u1=-Infinity,w0=Infinity,w1=-Infinity;
    for(const p of points){const d=eye[2]-p[2],u=(p[0]-eye[0])/d,w=(p[1]-eye[1])/d;u0=Math.min(u0,u);u1=Math.max(u1,u);w0=Math.min(w0,w);w1=Math.max(w1,w);}
    return {eye,tv,th,fill:Math.max((u1-u0)/(2*th),(w1-w0)/(2*tv)),centre:[(u0+u1)/2,(w0+w1)/2]};
  };
  // nearest focus: just beyond the lens's focal length
  let near=1.02*photographic.focal_mm/1000/unitM,far=FOCUS_MAX_M/unitM;
  if(at(far).fill>1-page.pad)throw new Error('The machine does not fit this lens and back from any distance');
  if(at(near).fill<=1-page.pad)far=near;
  for(let i=0;i<80&&far-near>1e-9;i++){const mid=(near+far)/2;(at(mid).fill>1-page.pad?near=mid:far=mid);}
  const solved=at(far),shift=[solved.centre[0]/solved.th,solved.centre[1]/solved.tv];
  const resolved=resolveStudioPhotographicCamera({eye_m:metres(solved.eye),target_m:metres([solved.eye[0],solved.eye[1],solved.eye[2]-1]),
    fov_degrees:camera.fov_degrees??18,aperture_radius_m:camera.aperture_radius_m??.001,focus_distance_m:far*unitM,
    photographic:{...photographic,focus_mm:far*unitM*1000,shift,tilt_degrees:[0,0]}},aspect);
  return {camera:resolved,distance_m:far*unitM,shift};
}

// After the draw: the crop (the machine's projected outline, widened by margin) and
// every region's box in the cropped picture's pixels.
export function machinePageLayout({project,scene,page,width,height}){
  const {points}=sceneBox(scene);
  const box=list=>{let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;
    for(const p of list){const [x,y]=project(p);x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x);y1=Math.max(y1,y);}
    return [x0,y0,x1,y1];};
  const m=page.margin*height,b=box(points);
  const crop=[Math.max(0,Math.floor(b[0]-m)),Math.max(0,Math.floor(b[1]-m)),Math.min(width,Math.ceil(b[2]+m)),Math.min(height,Math.ceil(b[3]+m))];
  const round=v=>Math.round(v*10)/10;
  const g=scene.geometryBounds,o=page.objBounds;
  const k=o?(g.max[0]-g.min[0])/(o.max[0]-o.min[0]):1;
  const toGeometry=p=>p.map((v,i)=>g.min[i]+(v-o.min[i])*k);
  // the camera looks along -Z at the front (machinePageCamera): a region whose
  // face turns away from it (normal_m, the way it faces) is on a hidden side
  const facing=r=>r.normal_m===undefined||r.normal_m[2]>0;
  // Keep the original OBJ-space points with the cropped hit rectangles.
  // A placed 3D client can transform those same points with its machine pose.
  const regions=page.regions.filter(facing).map(r=>{const q=box(r.points_m.map(p=>scene.place(toGeometry(p))));
    return {...r,box_px:[q[0]-crop[0],q[1]-crop[1],q[2]-crop[0],q[3]-crop[1]].map(round)};});
  return {crop:{x:crop[0],y:crop[1],width:crop[2]-crop[0],height:crop[3]-crop[1]},regions};
}
