import {pipeFaces,LIGHT_STAND_DIMENSIONS} from './marble_light_stands.js';
const vector=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite);
const unsupported=reason=>({attached:false,reason,faces:[],components:[]});
const poseKey=c=>JSON.stringify([c.eye_m,c.target_m,c.aperture_radius_m??.005,
  c.aperture_blades??0,c.aperture_rotation_radians??0,c.optical_mode??'analytical',
  c.focus_distance_m??null,c.compound_zoom??null,c.compound_glass??null,c.lens_selection??null]);
/** Decorative Phong silhouette from the native housing vertices. The native
 * endpoint does not export face materials, so this material is preview-only. */
export function cameraHousingPreviewFaces({housingSource,unitM,originM,material,glassMaterial=material}){
  if(housingSource?.schema!=='native-camera-housing-mount.v1'||
      !Array.isArray(housingSource.housingVerticesM)||!Number.isSafeInteger(housingSource.triangle_count)||
      housingSource.housingVerticesM.length!==housingSource.triangle_count*3||
      !(unitM>0)||!vector(originM)||!Number.isSafeInteger(material)||material<0||
      !Number.isSafeInteger(glassMaterial)||glassMaterial<0||
      !Number.isSafeInteger(housingSource.glass_triangle_count??0)||
      (housingSource.glass_triangle_count??0)<0||
      (housingSource.glass_triangle_count??0)>housingSource.triangle_count)
    throw new RangeError('Native camera housing preview needs its complete vertex record and Studio material');
  const faces=[];
  for(let i=0;i<housingSource.housingVerticesM.length;i+=3){
    const points=housingSource.housingVerticesM.slice(i,i+3);
    if(points.some(p=>!vector(p)))throw new RangeError('Native camera housing has a non-finite vertex');
    const [a,b,c]=points.map(p=>p.map((v,j)=>(v-originM[j])/unitM));
    const u=b.map((v,j)=>v-a[j]),v=c.map((x,j)=>x-a[j]);
    const normal=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const length=Math.hypot(...normal);if(!(length>0))continue;
    const n=normal.map(x=>x/length);
    faces.push([a,b,c,i/3<(housingSource.glass_triangle_count??0)?glassMaterial:material,[n,n,n]]);
  }
  return faces;
}
/** Physical support for an already positioned native camera. The caller owns
 * that camera and its authoritative housing geometry. No body is invented and
 * the camera pose is never edited. Native geometry transport is separate. */
export function cameraMountGeometry({camera,unitM,originM,floorY,bounds,material,housingVerticesM,housingSource}={}){
  if(!camera||!vector(camera.eye_m)||!vector(camera.target_m)||!vector(originM)||!Number.isFinite(unitM)||unitM<=0||
      !Number.isFinite(floorY)||!Number.isSafeInteger(material)||material<0)
    throw new RangeError('Camera mount needs the actual camera pose, metre conversion, floor and shared material ID');
  if(!bounds||!['leftX','rightX','floorY','ceilingY','backZ','frontZ'].every(k=>Number.isFinite(bounds[k]))||bounds.floorY!==floorY)
    throw new RangeError('Camera mount needs the actual room bounds');
  if(housingSource){
    if(housingSource.schema!=='native-camera-housing-mount.v1'||!housingSource.camera||poseKey(housingSource.camera)!==poseKey(camera))
      return unsupported('Native camera housing is missing or belongs to another camera pose/settings. Refresh its geometry before attaching the mount.');
    housingVerticesM=housingSource.housingVerticesM;
  }
  if(!Array.isArray(housingVerticesM)||!housingVerticesM.length)
    return unsupported('Native camera housing vertices are unavailable. The camera remains unattached; no substitute body or attachment was inferred.');
  if(housingVerticesM.some(p=>!vector(p)))throw new RangeError('Camera housing must contain finite world-metre vertices');
  let minY=Infinity;for(const p of housingVerticesM)minY=Math.min(minY,p[1]);
  const bottom=[...new Map(housingVerticesM.filter(p=>p[1]===minY).map(p=>[p.join(','),p])).values()];
  const attachmentM=[0,1,2].map(i=>bottom.reduce((n,p)=>n+p[i],0)/bottom.length);
  const attachment=attachmentM.map((v,i)=>(v-originM[i])/unitM);
  // Nominal support hardware in metres, independent of subject/camera size.
  const columnRadius=.012/unitM,footRadius=.008/unitM,spread=.3/unitM,plateRadius=.025/unitM,plateDepth=.012/unitM;
  const plateBottom=[attachment[0],attachment[1]-plateDepth,attachment[2]],base=[attachment[0],floorY+footRadius,attachment[2]];
  if(plateBottom[1]<=base[1])return unsupported('The native camera underside is too close to or below the room floor for this mount. Move the camera explicitly or leave it unattached.');
  const fits=segment=>{
    const axis=segment.end.map((v,i)=>v-segment.start[i]),length=Math.hypot(...axis);
    return [[0,bounds.leftX,bounds.rightX],[1,bounds.floorY,bounds.ceilingY],[2,bounds.backZ,bounds.frontZ]].every(([i,low,high])=>{
      const r=segment.radius*Math.sqrt(Math.max(0,1-(axis[i]/length)**2));
      return Math.min(segment.start[i],segment.end[i])-r>=low&&Math.max(segment.start[i],segment.end[i])+r<=high;
    });
  };
  let segments;
  for(let rotation=0;rotation<12;rotation++){
    const candidate=[{id:'mounting-plate',start:plateBottom,end:attachment,radius:plateRadius},
      {id:'column',start:base,end:plateBottom,radius:columnRadius}];
    for(let i=0;i<3;i++){const angle=rotation*Math.PI/6+i*2*Math.PI/3;candidate.push({id:`foot-${i}`,start:[...base],
      end:[base[0]+spread*Math.cos(angle),base[1],base[2]+spread*Math.sin(angle)],radius:footRadius});}
    if(candidate.every(fits)){segments=candidate;break;}
  }
  if(!segments)return unsupported('The camera mount plate, column and feet cannot fit this room at the current camera pose. Move the camera explicitly or leave it unattached.');
  const faces=[],components=[],bodyId='native-camera-mount';
  for(const segment of segments){
    const firstTriangle=faces.length,part=pipeFaces(segment,material,0);faces.push(...part);
    components.push({id:segment.id,bodyId,firstTriangle,triangleCount:part.length,sourceConstruction:'nativeCameraMountPipe',
      intendedShape:'capped-polygonal-cylinder',constructionArguments:{start:[...segment.start],end:[...segment.end],radius:segment.radius,
        segments:LIGHT_STAND_DIMENSIONS.segments},contactAdmission:'unverified'});
  }
  return {attached:true,faces,components,bodyId,attachmentM,attachment,source:'actual-native-housing-vertices',
    construction:'camera-floor-mount',contactOwnership:'shared-body-union-required',mechanicalAttachment:'support-plane-contact-not-certified',
    camera:structuredClone(camera)};
}
