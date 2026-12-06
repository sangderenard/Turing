// Screen-space Phong preview only. This is the analytical camera's geometric
// circle of confusion, not compound-lens transport or refractive autofocus.
const positive=(x,name)=>{x=Number(x);if(!Number.isFinite(x)||x<=0)throw new Error(`${name} must be positive`);return x;};
export function dofParameters(camera,{unitM,near,far,height,maxRadius=64}) {
  const focus=positive(camera?.focus_distance_m,"Focus distance"),aperture=Number(camera?.aperture_radius_m);
  const fov=positive(camera?.fov_degrees,"Field of view");
  if(fov>=179||!Number.isFinite(aperture)||aperture<0)throw new Error("Invalid DOF camera");
  unitM=positive(unitM,"Scene metres per unit");near=positive(near,"Near plane");far=positive(far,"Far plane");
  height=positive(height,"Image height");maxRadius=positive(maxRadius,"Preview radius limit");
  if(far<=near||maxRadius>128)throw new Error("Invalid DOF bounds");
  // A tripod camera's lens moves with its focus: when the camera says where its lens stood
  // (image distance v for focus u, focal length f), refocusing to another distance moves the
  // lens to v' = f u'/(u'-f) and scales the image by v'/v. This is exact thin-lens geometry;
  // the blur radius a v |1/u - 1/z| in film units follows from the same v.
  let scale=1;
  const f=Number(camera?.focal_length_m),v=Number(camera?.image_distance_m);
  if(f>0&&v>0&&Number.isFinite(f)&&Number.isFinite(v)){
    if(!(focus>f))throw new Error(`A ${(f*1000).toFixed(2)} mm lens cannot focus at ${(focus*1000).toFixed(2)} mm.`);
    scale=f*focus/(focus-f)/v;
  }
  return {focus,aperture,unitM,near,far,height,maxRadius,pixelScale:scale*height/(2*Math.tan(fov*Math.PI/360))};
}
// Film irradiance per unit scene radiance for a thin lens: pi a^2 / v^2 (entrance pupil radius a,
// lens-to-film distance v), before cos^4 falloff. Refocusing moves v, so the light moves with it.
export function filmIrradianceRatio(camera,focus=camera?.focus_distance_m) {
  const a=Number(camera?.aperture_radius_m)||0,f=Number(camera?.focal_length_m),u=Number(focus);
  if(!(a>0))return 0;
  if(!(f>0)||!(u>f))return Number(camera?.film_irradiance_ratio)||0;
  const v=f*u/(u-f);return Math.PI*a*a/(v*v);
}
export function dofAxialDepth(depth,near,far) {
  if(!Number.isFinite(depth)||depth<0||depth>1||!(near>0&&far>near))throw new Error("Invalid projected depth");
  return near*far/(far-depth*(far-near));
}
export function dofCircleRadius(depthM,p) {
  depthM=positive(depthM,"Axial depth");
  return p.aperture*p.pixelScale*(1/p.focus-1/depthM);
}
// Invert a rigid world-to-camera view, including the current chase/player pose.
// Translation is expressed in metres. The optical axis is camera -Z.
export function dofCameraFromView(view,{unitM,targetDistance,fovDegrees,apertureRadiusM=.002}) {
  if(!view||view.length!==16||!Array.from(view).every(Number.isFinite))throw new Error("Invalid camera view");
  unitM=positive(unitM,"Scene metres per unit");targetDistance=positive(targetDistance,"Camera target distance");
  const eye=[0,1,2].map(i=>-(view[i*4]*view[12]+view[i*4+1]*view[13]+view[i*4+2]*view[14])*unitM);
  return {eye_m:eye,target_m:eye.map((v,i)=>v-view[i*4+2]*targetDistance*unitM),
    fov_degrees:fovDegrees,focus_distance_m:targetDistance*unitM,aperture_radius_m:apertureRadiusM};
}

export function dofFocusAt(uv,p,camera,aspect=1) {
  const shift=camera.tilt_shift??[0,0],tilt=camera.lens_tilt??[0,0],t=Math.tan(camera.fov_degrees*Math.PI/360);
  return p.focus/Math.max(.005,1-(2*uv[0]-1+shift[0])*t*aspect*Math.tan(tilt[1])-(2*uv[1]-1+shift[1])*t*Math.tan(tilt[0]));
}

// World-space metres relative to the Studio origin. The DOF pass measures
// axial depth, including the slopes of a tilted focal plane.
export function focusLensOnPoint(camera,view,focus_target_m,aperture_radius_m=camera.aperture_radius_m) {
  if(focus_target_m?.length!==3||!Array.from(focus_target_m).every(Number.isFinite))
    throw new RangeError('Recording needs a finite focus target in metres.');
  const delta=Array.from(focus_target_m,(x,i)=>x-camera.eye_m[i]);
  const component=row=>delta.reduce((sum,x,i)=>sum+x*view[i*4+row],0);
  const [tiltX,tiltY]=camera.lens_tilt??[0,0];
  return {focus_target_m:Array.from(focus_target_m),aperture_radius_m,
    focus_distance_m:-component(2)-component(0)*Math.tan(tiltY)-component(1)*Math.tan(tiltX)};
}
// Projection families on the Phong preview. Phong rasterizes straight lines, so it draws only
// rectilinear images. For any other family the preview draws the scene as the faces of a cube
// about the pupil (six 90 degree rectilinear views, only those the frame reaches) into one atlas,
// and the lens pass looks each screen pixel up by direction: film point (units of the lens-to-film
// distance v, with the film shift) -> field angle by the family's law -> direction -> cube face.
// Every direction on the sphere has a face, so the preview covers the family's whole domain,
// to 180 degrees from the axis. Codes match Spectral's STUDIO_PROJECTION_CODES and the ray
// shader's studio_projection_angle.
export const PHONG_PROJECTION_CODES=Object.freeze({rectilinear:0,equidistant:1,equisolid:2,stereographic:3,orthographic:4});
// Largest cube face edge in pixels: the atlas is 3 x 2 faces, single-sampled.
export const PHONG_CUBE_MAX_FACE=1024;
export function projectionAngle(code,filmR){
  if(code===1)return filmR<=Math.PI?filmR:-1;
  if(code===2)return filmR<=2?2*Math.asin(.5*filmR):-1;
  if(code===3)return 2*Math.atan(.5*filmR);
  if(code===4)return filmR<=1?Math.asin(filmR):-1;
  return -1;
}
// Film length per radian of field angle at theta, in units of v: along the radius (g') and
// around it (g / sin theta). Their larger value sets how many screen pixels a radian spans there.
export function projectionScales(code,theta){
  const g=code===1?theta:code===2?2*Math.sin(theta/2):code===3?2*Math.tan(theta/2):Math.sin(theta);
  const radial=code===1?1:code===2?Math.cos(theta/2):code===3?1/Math.cos(theta/2)**2:Math.cos(theta);
  return {radial,tangential:theta>1e-9?g/Math.sin(theta):1};
}
// The cube about the pupil, in view space (camera looks down -Z, +Y up). Index order is the
// face lookup's: +X, -X, +Y, -Y, +Z, -Z. Each face is a 90 degree camera looking along its axis.
const CUBE_AXES=[[[1,0,0],[0,1,0]],[[-1,0,0],[0,1,0]],[[0,1,0],[0,0,1]],[[0,-1,0],[0,0,-1]],[[0,0,1],[0,1,0]],[[0,0,-1],[0,1,0]]];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
export const PHONG_CUBE_FACES=Object.freeze(CUBE_AXES.map(([axis,up],index)=>{
  const rows=[cross(axis,up),up,axis.map(x=>-x)];   // face camera: right, up, back
  return Object.freeze({index,axis,tile:[index%3,Math.floor(index/3)],rows,
    // Column-major 4 x 4 (view -> face camera) and 3 x 3 (the shader's lookup).
    matrix:new Float32Array([rows[0][0],rows[1][0],rows[2][0],0,rows[0][1],rows[1][1],rows[2][1],0,rows[0][2],rows[1][2],rows[2][2],0,0,0,0,1]),
    matrix3:new Float32Array([rows[0][0],rows[1][0],rows[2][0],rows[0][1],rows[1][1],rows[2][1],rows[0][2],rows[1][2],rows[2][2]])});
}));
export function cubeFaceOf(d){
  const a=d.map(Math.abs);
  if(a[0]>=a[1]&&a[0]>=a[2])return d[0]>0?0:1;
  if(a[1]>=a[2])return d[1]>0?2:3;
  return d[2]>0?4:5;
}
// Screen point (uv in [0,1], y up) -> view-space direction, or null outside the image circle.
export function projectionDirection(layout,uv){
  const film=[(2*uv[0]-1+layout.shift[0])*layout.film[0],(2*uv[1]-1+layout.shift[1])*layout.film[1]];
  const r=Math.hypot(...film),theta=projectionAngle(layout.code,r);
  if(theta<0)return null;
  const az=r>1e-12?film.map(x=>x/r):[1,0];
  return {theta,film,direction:[az[0]*Math.sin(theta),az[1]*Math.sin(theta),-Math.cos(theta)]};
}
// The cube a projection needs: null for rectilinear (drawn directly). Faces the frame reaches,
// with the blur's reach around each direction, are drawn; the face edge matches the screen's
// finest pixels per radian, up to PHONG_CUBE_MAX_FACE.
export function phongCubeLayout(camera,aspect,outHeight,{maxFace=PHONG_CUBE_MAX_FACE,maxTexture=Infinity,maxRadiusPx=64}={}){
  const projection=camera?.lens_projection??"rectilinear",code=PHONG_PROJECTION_CODES[projection];
  if(code===undefined)throw new RangeError(`Unknown lens projection ${projection}.`);
  if(code===0)return null;
  const t=Math.tan(positive(camera.fov_degrees,"Field of view")*Math.PI/360);
  outHeight=positive(outHeight,"Image height");
  const layout={projection,code,film:[t*aspect,t],shift:[...(camera.tilt_shift??[0,0])]};
  const needed=new Set(),pxPerFilm=outHeight/(2*t),G=48;
  let finest=0;
  for(let i=0;i<=G;i++)for(let j=0;j<=G;j++){
    const point=projectionDirection(layout,[i/G,j/G]);if(!point)continue;
    const d=point.direction;needed.add(cubeFaceOf(d));
    const {radial,tangential}=projectionScales(code,point.theta);
    finest=Math.max(finest,pxPerFilm*Math.max(radial,tangential));
    // The blur gathers up to maxRadiusPx screen pixels away, in angle.
    const reach=Math.min(.6,maxRadiusPx/Math.max(1e-9,pxPerFilm*Math.min(radial,tangential)))+2*Math.PI/G;
    const t1=Math.abs(d[2])<.9?cross([0,0,1],d):cross([1,0,0],d),n1=Math.hypot(...t1),u1=t1.map(x=>x/n1),u2=cross(d,u1);
    for(const [a,b] of [[1,0],[-1,0],[0,1],[0,-1],[.7071,.7071],[-.7071,.7071],[.7071,-.7071],[-.7071,-.7071]])
      needed.add(cubeFaceOf(d.map((x,k)=>x+(a*u1[k]+b*u2[k])*Math.tan(reach))));
  }
  const cap=Math.max(64,Math.min(maxFace,Math.floor(maxTexture/3)));
  return {...layout,faceSize:Math.max(64,Math.min(cap,Math.ceil(2*finest))),finestPixelsPerRadian:finest,
    faces:PHONG_CUBE_FACES.map(face=>({...face,needed:needed.has(face.index)}))};
}
const VERTEX=`#version 300 es
void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.0-1.0,0.0,1.0);}`;
const FRAGMENT=`#version 300 es
precision highp float;
uniform sampler2D uColor;
uniform highp sampler2D uDepth;
uniform vec2 uSize;
uniform vec2 uClip;
uniform vec4 uPlane; // tan(tiltY), tan(tiltX), tan(fov/2)*aspect, tan(fov/2)
uniform vec2 uShift;
uniform vec4 uOptics; // physical unit, focus metres, aperture*pixelScale, radius cap
uniform float uGain;  // light on the film (pi a^2/v^2) times the viewer eye's gain; linear
uniform float uExposure; // camera compensation, applied once to scene-linear film light
uniform bool uSceneLinear;
uniform vec3 uEyeCurve; // the viewer eye's learned curve: darks, mids, highs gains in stops (viewer_eye.js)
uniform float uLowLightStops;
vec3 eyeCurve(vec3 c){float l=dot(c,vec3(.2126,.7152,.0722));if(!(l>0.0))return c;
  vec3 d=(vec3(log2(l/.18))-vec3(-4.0,0.0,2.0))/2.0;return c*exp2(dot(uEyeCurve,exp(-.5*d*d)));}
vec3 lowLightRange(vec3 c){float l=dot(c,vec3(.2126,.7152,.0722));if(!(l>0.0))return c;
  float below=clamp(log2(.18/l)/8.0,0.0,1.0);return c*exp2(uLowLightStops*below);}
out vec4 color;
float axial(vec2 uv){float d=texture(uDepth,uv).r;return uClip.x*uClip.y/(uClip.y-d*(uClip.y-uClip.x))*uOptics.x;}
float coc(float z,vec2 uv){float d=max(.005,1.0-dot((2.0*uv-1.0+uShift)*uPlane.zw,uPlane.xy));return clamp(uOptics.z*(d/uOptics.y-1.0/z),-uOptics.w,uOptics.w);}
vec3 linearColor(vec3 s){return mix(s/12.92,pow((s+0.055)/1.055,vec3(2.4)),step(vec3(0.04045),s));}
vec3 displayColor(vec3 s){return mix(s*12.92,1.055*pow(max(s,vec3(0)),vec3(1.0/2.4))-0.055,step(vec3(0.0031308),s));}
vec3 sourceColor(vec3 c){return uSceneLinear?c:linearColor(c);}
vec3 resolveColor(vec3 c){
  c=max(c*uGain,vec3(0.0));
  if(uSceneLinear){c*=uExposure;c=clamp((c*(2.51*c+0.03))/(c*(2.43*c+0.59)+0.14),0.0,1.0);}
  return displayColor(lowLightRange(eyeCurve(c)));
}
void main(){
  vec2 uv=gl_FragCoord.xy/uSize;
  vec4 center=texture(uColor,uv);
  float z=axial(uv),c=coc(z,uv),r=abs(c);
  if(r<0.5){color=vec4(resolveColor(sourceColor(center.rgb)),center.a);return;}
  vec3 sum=sourceColor(center.rgb);float total=1.0;
  // Stable per-pixel rotation breaks ring/banding artifacts without temporal
  // swimming. Forty-eight equal-area disk samples, not an image-wide blur.
  float rotation=6.28318530718*fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),vec2(0.06711056,0.00583715))));
  for(int i=0;i<48;i++){
    float fraction=(float(i)+0.5)/48.0,dist=r*sqrt(fraction),angle=rotation+float(i)*2.39996322973;
    vec2 q=uv+vec2(cos(angle),sin(angle))*dist/uSize;
    if(any(lessThan(q,vec2(0)))||any(greaterThan(q,vec2(1))))continue;
    float qz=axial(q),qc=coc(qz,q);
    // Reject background samples through a nearer foreground silhouette.
    // A nearer sample contributes only if its own blur disk reaches this pixel.
    // This avoids color leaking over in-focus foreground edges; it cannot
    // reconstruct surfaces hidden behind them or transparent glass depth.
    float tolerance=max(z*0.002,0.0000001);
    if(qz>z+tolerance && c<0.0)continue;
    if(qz<z-tolerance && abs(qc)+0.5<dist)continue;
    float weight=1.0;
    sum+=sourceColor(texture(uColor,q).rgb)*weight;total+=weight;
  }
  color=vec4(resolveColor(sum/total),center.a);
}`;

// The lens pass for every projection family but rectilinear: look the screen pixel up in the
// cube atlas by direction, then gather the blur around that direction on the sphere, so the
// gather crosses face seams. Focus is the sphere of radius focus about the pupil: the circle of
// confusion is the angle a |1/focus - 1/r| for distance r along the ray.
const CUBE_FRAGMENT=`#version 300 es
precision highp float;
uniform sampler2D uColor;
uniform highp sampler2D uDepth;
uniform vec2 uOutSize;
uniform float uTile;   // face edge in pixels
uniform vec2 uClip;
uniform vec2 uShift;
uniform vec2 uFilm;    // tan(fov/2)*aspect, tan(fov/2): screen to film in units of v
uniform int uProjection;
uniform mat3 uFace[6]; // view -> face camera, PHONG_CUBE_FACES order
uniform vec4 uOptics;  // physical unit, focus metres, aperture radius metres (0: no blur), radius cap px
uniform float uGain;
uniform float uExposure;
uniform bool uSceneLinear;
uniform vec3 uEyeCurve; // the viewer eye's learned curve: darks, mids, highs gains in stops (viewer_eye.js)
uniform float uLowLightStops;
vec3 eyeCurve(vec3 c){float l=dot(c,vec3(.2126,.7152,.0722));if(!(l>0.0))return c;
  vec3 d=(vec3(log2(l/.18))-vec3(-4.0,0.0,2.0))/2.0;return c*exp2(dot(uEyeCurve,exp(-.5*d*d)));}
vec3 lowLightRange(vec3 c){float l=dot(c,vec3(.2126,.7152,.0722));if(!(l>0.0))return c;
  float below=clamp(log2(.18/l)/8.0,0.0,1.0);return c*exp2(uLowLightStops*below);}
out vec4 color;
float projectionAngle(int code,float r){
  if(code==1){if(r<=3.14159265359)return r;}
  else if(code==2){if(r<=2.0)return 2.0*asin(0.5*r);}
  else if(code==3){return 2.0*atan(0.5*r);}
  else if(code==4){if(r<=1.0)return asin(r);}
  return -1.0;
}
vec2 projectionScales(int code,float th){
  float g=code==1?th:code==2?2.0*sin(0.5*th):code==3?2.0*tan(0.5*th):sin(th);
  float radial=code==1?1.0:code==2?cos(0.5*th):code==3?1.0/(cos(0.5*th)*cos(0.5*th)):cos(th);
  return vec2(radial,th>1e-6?g/sin(th):1.0);
}
int faceOf(vec3 d){vec3 a=abs(d);
  if(a.x>=a.y&&a.x>=a.z)return d.x>0.0?0:1;
  if(a.y>=a.z)return d.y>0.0?2:3;
  return d.z>0.0?4:5;}
vec2 atlas(vec3 d,out float cosine){
  int f=faceOf(d);vec3 p=uFace[f]*d;cosine=-p.z;
  vec2 t=clamp(p.xy/cosine*0.5+0.5,vec2(0.5/uTile),vec2(1.0-0.5/uTile));
  return (vec2(float(f-3*(f/3)),float(f/3))+t)/vec2(3.0,2.0);}
float along(vec2 q,float cosine){float d=texture(uDepth,q).r;return uClip.x*uClip.y/(uClip.y-d*(uClip.y-uClip.x))*uOptics.x/cosine;}
vec3 linearColor(vec3 s){return mix(s/12.92,pow((s+0.055)/1.055,vec3(2.4)),step(vec3(0.04045),s));}
vec3 displayColor(vec3 s){return mix(s*12.92,1.055*pow(max(s,vec3(0)),vec3(1.0/2.4))-0.055,step(vec3(0.0031308),s));}
vec3 sourceColor(vec3 c){return uSceneLinear?c:linearColor(c);}
vec3 resolveColor(vec3 c){
  c=max(c*uGain,vec3(0.0));
  if(uSceneLinear){c*=uExposure;c=clamp((c*(2.51*c+0.03))/(c*(2.43*c+0.59)+0.14),0.0,1.0);}
  return displayColor(lowLightRange(eyeCurve(c)));
}
void main(){
  vec2 uv=gl_FragCoord.xy/uOutSize;
  vec2 film=(2.0*uv-1.0+uShift)*uFilm;float fr=length(film),th=projectionAngle(uProjection,fr);
  if(th<0.0){color=vec4(0.0,0.0,0.0,1.0);return;}  // outside the image circle: no light
  vec2 az=fr>1e-12?film/fr:vec2(1.0,0.0);
  vec3 d=normalize(vec3(az*sin(th),-cos(th)));
  float k;vec2 q=atlas(d,k);vec4 center=texture(uColor,q);
  vec2 sc=projectionScales(uProjection,th);
  float pxPerRad=uOutSize.y/(2.0*uFilm.y)*max(sc.x,sc.y),cap=uOptics.w/pxPerRad;
  float z=along(q,k),c=clamp(uOptics.z*(1.0/uOptics.y-1.0/z),-cap,cap),rad=abs(c);
  if(rad*pxPerRad<0.5){color=vec4(resolveColor(sourceColor(center.rgb)),center.a);return;}
  vec3 t1=normalize(cross(abs(d.z)<0.9?vec3(0,0,1):vec3(1,0,0),d)),t2=cross(d,t1);
  vec3 sum=sourceColor(center.rgb);float total=1.0;
  float rotation=6.28318530718*fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),vec2(0.06711056,0.00583715))));
  for(int i=0;i<48;i++){
    float fraction=(float(i)+0.5)/48.0,dist=rad*sqrt(fraction),angle=rotation+float(i)*2.39996322973;
    vec3 dq=normalize(d+(t1*cos(angle)+t2*sin(angle))*tan(dist));
    float kq;vec2 qq=atlas(dq,kq);
    float qz=along(qq,kq),qc=clamp(uOptics.z*(1.0/uOptics.y-1.0/qz),-cap,cap);
    // The same silhouette rules as the rectilinear pass, in angle and distance along the ray.
    float tolerance=max(z*0.002,0.0000001);
    if(qz>z+tolerance && c<0.0)continue;
    if(qz<z-tolerance && abs(qc)+0.5/pxPerRad<dist)continue;
    sum+=sourceColor(texture(uColor,qq).rgb);total+=1.0;
  }
  color=vec4(resolveColor(sum/total),center.a);
}`;

function program(gl,fragment=FRAGMENT) {
  const shaders=[];let p=null;
  try {
    for(const [type,source] of [[gl.VERTEX_SHADER,VERTEX],[gl.FRAGMENT_SHADER,fragment]]){
      const shader=gl.createShader(type);if(!shader)throw new Error("Cannot allocate DOF shader");shaders.push(shader);
      gl.shaderSource(shader,source);gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(shader)||"DOF shader compilation failed");
    }
    p=gl.createProgram();if(!p)throw new Error("Cannot allocate DOF program");
    for(const shader of shaders)gl.attachShader(p,shader);gl.linkProgram(p);
    if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p)||"DOF link failed");
    return p;
  } catch(error){if(p)gl.deleteProgram(p);throw error;}
  finally{for(const shader of shaders)gl.deleteShader(shader);}
}

export function createStudioDof(gl,{samples=4,maxRadius=64}={}) {
  let p=null,cubeProgram=null,vao=null,target=null,pending=null,disposed=false,eyeCurveWeights=[0,0,0],lowLightStops=0;
  const caps=[gl.DEPTH_TEST,gl.BLEND,gl.CULL_FACE,gl.SCISSOR_TEST,gl.STENCIL_TEST,gl.RASTERIZER_DISCARD,gl.SAMPLE_ALPHA_TO_COVERAGE,gl.SAMPLE_COVERAGE];
  const units=[gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)-2,gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)-1];
  function textureState(){const active=gl.getParameter(gl.ACTIVE_TEXTURE),textures=units.map(unit=>{
    gl.activeTexture(gl.TEXTURE0+unit);return {texture:gl.getParameter(gl.TEXTURE_BINDING_2D),sampler:gl.getParameter(gl.SAMPLER_BINDING)};});
    gl.activeTexture(active);return {active,textures};}
  function restoreTextures(s){units.forEach((unit,i)=>{gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,s.textures[i].texture);gl.bindSampler(unit,s.textures[i].sampler);});gl.activeTexture(s.active);}
  function release(t){if(!t)return;for(const x of [t.color,t.depth])if(x)gl.deleteTexture(x);for(const x of [t.msColor,t.msDepth])if(x)gl.deleteRenderbuffer(x);for(const x of [t.fbo,t.msFbo])if(x)gl.deleteFramebuffer(x);}
  function allocate(w,h,sceneLinear){
    if(sceneLinear&&(!gl.getExtension('EXT_color_buffer_float')||!gl.getExtension('EXT_float_blend')))
      throw new Error("Scene-linear recording needs floating-point color and blending.");
    const read=gl.getParameter(gl.READ_FRAMEBUFFER_BINDING),draw=gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING),rb=gl.getParameter(gl.RENDERBUFFER_BINDING),tex=textureState();
    const colorFormat=sceneLinear?gl.RGBA16F:gl.RGBA8;
    const formatSamples=sceneLinear?Array.from(gl.getInternalformatParameter(gl.RENDERBUFFER,colorFormat,gl.SAMPLES)):null;
    const sampleLimit=sceneLinear?Math.max(0,...formatSamples):gl.getParameter(gl.MAX_SAMPLES);
    const t={w,h,sceneLinear,samples:Math.max(0,Math.min(Math.floor(samples),sampleLimit))};
    try {
      t.fbo=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,t.fbo);
      for(const [key,format,attachment] of [["color",colorFormat,gl.COLOR_ATTACHMENT0],["depth",gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT]]){
        t[key]=gl.createTexture();if(!t[key])throw new Error("Cannot allocate DOF textures");
        gl.activeTexture(gl.TEXTURE0+units[0]);gl.bindTexture(gl.TEXTURE_2D,t[key]);gl.texStorage2D(gl.TEXTURE_2D,1,format,w,h);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.framebufferTexture2D(gl.FRAMEBUFFER,attachment,gl.TEXTURE_2D,t[key],0);
      }
      if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error("DOF color/depth target is incomplete");
      if(t.samples>1){
        t.msFbo=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,t.msFbo);
        for(const [key,format,attachment] of [["msColor",colorFormat,gl.COLOR_ATTACHMENT0],["msDepth",gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT]]){
          t[key]=gl.createRenderbuffer();gl.bindRenderbuffer(gl.RENDERBUFFER,t[key]);gl.renderbufferStorageMultisample(gl.RENDERBUFFER,t.samples,format,w,h);
          gl.framebufferRenderbuffer(gl.FRAMEBUFFER,attachment,gl.RENDERBUFFER,t[key]);
        }
        if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error("DOF multisample target is incomplete");
      }
      return t;
    }catch(error){release(t);throw error;}
    finally{gl.bindFramebuffer(gl.READ_FRAMEBUFFER,read);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,draw);gl.bindRenderbuffer(gl.RENDERBUFFER,rb);restoreTextures(tex);}
  }
  // Caller has bound the draw framebuffer and saved state; finish() restores it.
  function finishCube(camera,cube,output,{unitM,near,far,blur,gain,exposure,params,multisample}){
    if(!Array.isArray(output)||output.length!==2||!output.every(v=>Number.isInteger(v)&&v>0))throw new Error("Cube lens pass needs the output size");
    if(target.w!==3*cube.faceSize||target.h!==2*cube.faceSize)throw new Error("Cube atlas size disagrees with its layout");
    if(!cubeProgram)cubeProgram=program(gl,CUBE_FRAGMENT);
    const u=name=>gl.getUniformLocation(cubeProgram,name);
    gl.viewport(0,0,output[0],output[1]);
    caps.forEach(x=>gl.disable(x));gl.depthMask(false);gl.colorMask(true,true,true,true);
    gl.useProgram(cubeProgram);gl.bindVertexArray(vao);
    for(const [i,key,uniform] of [[0,"color","uColor"],[1,"depth","uDepth"]]){gl.activeTexture(gl.TEXTURE0+units[i]);gl.bindTexture(gl.TEXTURE_2D,target[key]);gl.bindSampler(units[i],null);gl.uniform1i(u(uniform),units[i]);}
    gl.uniform2f(u("uOutSize"),output[0],output[1]);gl.uniform1f(u("uTile"),cube.faceSize);
    gl.uniform2f(u("uClip"),near,far);gl.uniform2f(u("uShift"),...cube.shift);gl.uniform2f(u("uFilm"),...cube.film);
    gl.uniform1i(u("uProjection"),cube.code);
    const faces=new Float32Array(54);cube.faces.forEach((face,i)=>faces.set(face.matrix3,9*i));
    gl.uniformMatrix3fv(u("uFace[0]"),false,faces);
    gl.uniform4f(u("uOptics"),unitM,params.focus,blur?params.aperture:0,maxRadius);
    gl.uniform1f(u("uGain"),gain);gl.uniform1f(u("uExposure"),exposure);
    gl.uniform1i(u("uSceneLinear"),Number(target.sceneLinear));gl.uniform3f(u("uEyeCurve"),...eyeCurveWeights);gl.uniform1f(u("uLowLightStops"),lowLightStops);
    gl.drawArrays(gl.TRIANGLES,0,3);
    return {samples:multisample?target.samples:0,diskSamples:48,maxRadius,depthMode:"opaque",colorMode:target.sceneLinear?"scene-linear":"display-linearized",blur,gain,
      cube:{projection:cube.projection,faceSize:cube.faceSize,facesDrawn:cube.faces.filter(f=>f.needed).length},...params};
  }
  return {
    // The viewer eye's learned curve (viewer_eye.createEyeCurve); zeros are the identity.
    eyeCurve(weights){if(!Array.isArray(weights)||weights.length!==3||!weights.every(Number.isFinite))throw new Error('Eye curve needs three finite gains');eyeCurveWeights=[...weights];},
    lowLightRange(stops){if(!Number.isFinite(stops)||stops<0||stops>6)throw new RangeError('Low light range needs 0–6 stops');lowLightStops=stops;},
    begin(width,height,{singleSample=false,sceneLinear=false}={}){
      if(disposed||pending||gl.isContextLost())throw new Error("DOF renderer is not available");
      if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||Math.max(width,height)>gl.getParameter(gl.MAX_TEXTURE_SIZE))throw new Error("Invalid DOF image size");
      if(!p){p=program(gl);vao=gl.createVertexArray();}
      if(!target||target.w!==width||target.h!==height||target.sceneLinear!==!!sceneLinear){
        const next=allocate(width,height,!!sceneLinear);release(target);target=next;
      }
      // A secondary linear renderer resolves color and copies opaque depth to
      // this target. WebGL forbids single-sample -> multisample depth blits.
      pending={read:gl.getParameter(gl.READ_FRAMEBUFFER_BINDING),draw:gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING),
        multisample:!!target.msFbo&&!singleSample};
      gl.bindFramebuffer(gl.FRAMEBUFFER,pending.multisample?target.msFbo:target.fbo);
    },
    // blur=false keeps the aperture's light (gain) and drops only its blur, so dimming always applies.
    // cube: phongCubeLayout(...) when the frame was drawn as cube faces into the atlas;
    // output: [width, height] of the screen it is resampled onto.
    finish(camera,{unitM,near,far,blur=true,gain=1,exposure=1,cube=null,output=null}){
      if(typeof gain!=="number"||!Number.isFinite(gain)||gain<0)throw new Error("Invalid film light gain");
      if(typeof exposure!=="number"||!Number.isFinite(exposure)||exposure<0)throw new Error("Invalid film exposure");
      if(!pending)throw new Error("DOF frame has not begun");
      const original=pending;pending=null;
      const saved={program:gl.getParameter(gl.CURRENT_PROGRAM),vao:gl.getParameter(gl.VERTEX_ARRAY_BINDING),viewport:gl.getParameter(gl.VIEWPORT),
        depthMask:gl.getParameter(gl.DEPTH_WRITEMASK),colorMask:gl.getParameter(gl.COLOR_WRITEMASK),caps:caps.map(x=>gl.isEnabled(x)),textures:textureState()};
      try {
        // The cube pass needs only focus and pupil: its blur is an angle, not a rectilinear pixel scale.
        const params=dofParameters(cube?{...camera,fov_degrees:90}:camera,{unitM,near,far,height:cube?output[1]:target.h,maxRadius});
        if(original.multisample){gl.bindFramebuffer(gl.READ_FRAMEBUFFER,target.msFbo);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,target.fbo);
          gl.disable(gl.SCISSOR_TEST);gl.blitFramebuffer(0,0,target.w,target.h,0,0,target.w,target.h,gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT,gl.NEAREST);}
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,original.draw);
        if(cube)return finishCube(camera,cube,output,{unitM,near,far,blur,gain,exposure,params,multisample:original.multisample});
        gl.viewport(0,0,target.w,target.h);
        caps.forEach(x=>gl.disable(x));gl.depthMask(false);gl.colorMask(true,true,true,true);
        gl.useProgram(p);gl.bindVertexArray(vao);
        for(const [i,key,uniform] of [[0,"color","uColor"],[1,"depth","uDepth"]]){gl.activeTexture(gl.TEXTURE0+units[i]);gl.bindTexture(gl.TEXTURE_2D,target[key]);gl.bindSampler(units[i],null);gl.uniform1i(gl.getUniformLocation(p,uniform),units[i]);}
        gl.uniform2f(gl.getUniformLocation(p,"uSize"),target.w,target.h);gl.uniform2f(gl.getUniformLocation(p,"uClip"),near,far);
        gl.uniform4f(gl.getUniformLocation(p,"uOptics"),unitM,params.focus,blur?params.aperture*params.pixelScale:0,maxRadius);
        gl.uniform1f(gl.getUniformLocation(p,"uGain"),gain);gl.uniform1f(gl.getUniformLocation(p,"uExposure"),exposure);
        gl.uniform1i(gl.getUniformLocation(p,"uSceneLinear"),Number(target.sceneLinear));
        gl.uniform3f(gl.getUniformLocation(p,"uEyeCurve"),...eyeCurveWeights);gl.uniform1f(gl.getUniformLocation(p,"uLowLightStops"),lowLightStops);
        const tilt=camera.lens_tilt??[0,0],shift=camera.tilt_shift??[0,0],t=Math.tan(camera.fov_degrees*Math.PI/360);
        gl.uniform4f(gl.getUniformLocation(p,"uPlane"),Math.tan(tilt[1]),Math.tan(tilt[0]),t*target.w/target.h,t);
        gl.uniform2f(gl.getUniformLocation(p,"uShift"),...shift);
        gl.drawArrays(gl.TRIANGLES,0,3);
        return {samples:original.multisample?target.samples:0,diskSamples:48,maxRadius,depthMode:"opaque",colorMode:target.sceneLinear?"scene-linear":"display-linearized",blur,gain,...params};
      }finally{
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER,original.read);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,original.draw);
        gl.useProgram(saved.program);gl.bindVertexArray(saved.vao);gl.viewport(...saved.viewport);gl.depthMask(saved.depthMask);gl.colorMask(...saved.colorMask);
        caps.forEach((x,i)=>saved.caps[i]?gl.enable(x):gl.disable(x));restoreTextures(saved.textures);
      }
    },
    cancel(){if(pending){gl.bindFramebuffer(gl.READ_FRAMEBUFFER,pending.read);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,pending.draw);pending=null;}},
    dispose(){this.cancel();release(target);target=null;if(p)gl.deleteProgram(p);if(cubeProgram)gl.deleteProgram(cubeProgram);if(vao)gl.deleteVertexArray(vao);p=null;cubeProgram=null;vao=null;disposed=true;},
  };
}
