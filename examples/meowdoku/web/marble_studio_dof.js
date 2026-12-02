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
// Projection families on the Phong preview. Phong rasterizes straight lines, so it can only
// draw a rectilinear image. For any other family the preview draws one wider, unshifted
// rectilinear source image and the lens pass resamples it: each screen pixel is a film point
// (in units of the lens-to-film distance v, with the film shift), the family's law gives its
// field angle, and the source is sampled along that direction. Codes match Spectral's
// STUDIO_PROJECTION_CODES and the ray shader's studio_projection_angle.
export const PHONG_PROJECTION_CODES=Object.freeze({rectilinear:0,equidistant:1,equisolid:2,stereographic:3,orthographic:4});
// One rectilinear source reaches no ray at 90 degrees; past this half-angle its centre
// resolution falls too far. Directions beyond it are left dark in the preview.
export const PHONG_WARP_MAX_HALF_DEGREES=80;
export function projectionAngle(code,filmR){
  if(code===1)return filmR<=Math.PI?filmR:-1;
  if(code===2)return filmR<=2?2*Math.asin(.5*filmR):-1;
  if(code===3)return 2*Math.atan(.5*filmR);
  if(code===4)return filmR<=1?Math.asin(filmR):-1;
  return -1;
}
// The source image a projection needs: null for rectilinear (drawn directly). Otherwise the
// film scale, the source's slope scale and field, and the largest half-angle it holds.
export function phongProjectionWarp(camera,aspect=1){
  const projection=camera?.lens_projection??"rectilinear",code=PHONG_PROJECTION_CODES[projection];
  if(code===undefined)throw new RangeError(`Unknown lens projection ${projection}.`);
  if(code===0)return null;
  const t=Math.tan(positive(camera.fov_degrees,"Field of view")*Math.PI/360),shift=camera.tilt_shift??[0,0];
  const cap=PHONG_WARP_MAX_HALF_DEGREES*Math.PI/180;
  let sx=0,sy=0,beyond=false;
  // Along each direction from the axis the source slope grows with film radius, so the widest
  // slope the frame needs lies on its edge, or on the cap's circle where the edge reaches past it.
  // Sample the edge densely; a small margin covers the spacing between samples.
  const N=256;
  for(let k=0;k<4*N;k++){
    const s=(k%N)/N*2-1,side=Math.floor(k/N),x=side===0?s:side===1?1:side===2?-s:-1,y=side===0?-1:side===1?s:side===2?1:-s;
    const fx=(x+shift[0])*t*aspect,fy=(y+shift[1])*t,r=Math.hypot(fx,fy);if(!(r>0))continue;
    let theta=projectionAngle(code,r);
    if(theta<0||theta>cap){beyond=true;theta=cap;}
    const slope=Math.tan(theta)/r;sx=Math.max(sx,Math.abs(fx)*slope/aspect);sy=Math.max(sy,Math.abs(fy)*slope);
  }
  const ts=Math.min(Math.max(sx,sy,1e-6)*1.002,Math.tan(cap));
  return {projection,code,film:[t*aspect,t],source:[ts*aspect,ts],maxTheta:cap,beyond,
    sourceFovDegrees:(2*Math.atan(ts))*(180/Math.PI)};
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
uniform int   uProjection; // 0 rectilinear (no resampling); see PHONG_PROJECTION_CODES
uniform vec2  uFilm;       // output film slope scale: tan(fov/2)*aspect, tan(fov/2)
uniform vec2  uSource;     // source image slope scale, the same for the wider rectilinear draw
uniform float uMaxTheta;   // largest half-angle the source holds
out vec4 color;
float projectionAngle(int code,float r){
  if(code==1){if(r<=3.14159265359)return r;}
  else if(code==2){if(r<=2.0)return 2.0*asin(0.5*r);}
  else if(code==3){return 2.0*atan(0.5*r);}
  else if(code==4){if(r<=1.0)return asin(r);}
  return -1.0;
}
float axial(vec2 uv){float d=texture(uDepth,uv).r;return uClip.x*uClip.y/(uClip.y-d*(uClip.y-uClip.x))*uOptics.x;}
float coc(float z,vec2 uv){
  // Every family but rectilinear focuses on a sphere about the pupil: compare distance along the ray.
  if(uProjection!=0){vec2 s=(2.0*uv-1.0)*uSource;return clamp(uOptics.z*(1.0/uOptics.y-1.0/(z*sqrt(1.0+dot(s,s)))),-uOptics.w,uOptics.w);}
  float d=max(.005,1.0-dot((2.0*uv-1.0+uShift)*uPlane.zw,uPlane.xy));return clamp(uOptics.z*(d/uOptics.y-1.0/z),-uOptics.w,uOptics.w);}
vec3 linearColor(vec3 s){return mix(s/12.92,pow((s+0.055)/1.055,vec3(2.4)),step(vec3(0.04045),s));}
vec3 displayColor(vec3 s){return mix(s*12.92,1.055*pow(max(s,vec3(0)),vec3(1.0/2.4))-0.055,step(vec3(0.0031308),s));}
void main(){
  vec2 uv=gl_FragCoord.xy/uSize;
  if(uProjection!=0){
    // Screen pixel -> film point -> field angle by the family's law -> source sample.
    vec2 film=(2.0*uv-1.0+uShift)*uFilm;float r=length(film),theta=projectionAngle(uProjection,r);
    if(theta<0.0||theta>uMaxTheta){color=vec4(0.0,0.0,0.0,1.0);return;}
    uv=(r>0.0?film/r*tan(theta):vec2(0.0))/uSource*0.5+0.5;
    if(any(lessThan(uv,vec2(0)))||any(greaterThan(uv,vec2(1)))){color=vec4(0.0,0.0,0.0,1.0);return;}
  }
  vec4 center=texture(uColor,uv);
  float z=axial(uv),c=coc(z,uv),r=abs(c);
  if(r<0.5){color=vec4(displayColor(linearColor(center.rgb)*uGain),center.a);return;}
  vec3 sum=linearColor(center.rgb);float total=1.0;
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
    sum+=linearColor(texture(uColor,q).rgb)*weight;total+=weight;
  }
  color=vec4(displayColor(sum/total*uGain),center.a);
}`;

function program(gl) {
  const shaders=[];let p=null;
  try {
    for(const [type,source] of [[gl.VERTEX_SHADER,VERTEX],[gl.FRAGMENT_SHADER,FRAGMENT]]){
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
  let p=null,vao=null,target=null,pending=null,disposed=false;
  const caps=[gl.DEPTH_TEST,gl.BLEND,gl.CULL_FACE,gl.SCISSOR_TEST,gl.STENCIL_TEST,gl.RASTERIZER_DISCARD,gl.SAMPLE_ALPHA_TO_COVERAGE,gl.SAMPLE_COVERAGE];
  const units=[gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)-2,gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)-1];
  function textureState(){const active=gl.getParameter(gl.ACTIVE_TEXTURE),textures=units.map(unit=>{
    gl.activeTexture(gl.TEXTURE0+unit);return {texture:gl.getParameter(gl.TEXTURE_BINDING_2D),sampler:gl.getParameter(gl.SAMPLER_BINDING)};});
    gl.activeTexture(active);return {active,textures};}
  function restoreTextures(s){units.forEach((unit,i)=>{gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,s.textures[i].texture);gl.bindSampler(unit,s.textures[i].sampler);});gl.activeTexture(s.active);}
  function release(t){if(!t)return;for(const x of [t.color,t.depth])if(x)gl.deleteTexture(x);for(const x of [t.msColor,t.msDepth])if(x)gl.deleteRenderbuffer(x);for(const x of [t.fbo,t.msFbo])if(x)gl.deleteFramebuffer(x);}
  function allocate(w,h){
    const read=gl.getParameter(gl.READ_FRAMEBUFFER_BINDING),draw=gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING),rb=gl.getParameter(gl.RENDERBUFFER_BINDING),tex=textureState();
    const t={w,h,samples:Math.max(0,Math.min(Math.floor(samples),gl.getParameter(gl.MAX_SAMPLES)))};
    try {
      t.fbo=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,t.fbo);
      for(const [key,format,attachment] of [["color",gl.RGBA8,gl.COLOR_ATTACHMENT0],["depth",gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT]]){
        t[key]=gl.createTexture();if(!t[key])throw new Error("Cannot allocate DOF textures");
        gl.activeTexture(gl.TEXTURE0+units[0]);gl.bindTexture(gl.TEXTURE_2D,t[key]);gl.texStorage2D(gl.TEXTURE_2D,1,format,w,h);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.framebufferTexture2D(gl.FRAMEBUFFER,attachment,gl.TEXTURE_2D,t[key],0);
      }
      if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error("DOF color/depth target is incomplete");
      if(t.samples>1){
        t.msFbo=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,t.msFbo);
        for(const [key,format,attachment] of [["msColor",gl.RGBA8,gl.COLOR_ATTACHMENT0],["msDepth",gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT]]){
          t[key]=gl.createRenderbuffer();gl.bindRenderbuffer(gl.RENDERBUFFER,t[key]);gl.renderbufferStorageMultisample(gl.RENDERBUFFER,t.samples,format,w,h);
          gl.framebufferRenderbuffer(gl.FRAMEBUFFER,attachment,gl.RENDERBUFFER,t[key]);
        }
        if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error("DOF multisample target is incomplete");
      }
      return t;
    }catch(error){release(t);throw error;}
    finally{gl.bindFramebuffer(gl.READ_FRAMEBUFFER,read);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,draw);gl.bindRenderbuffer(gl.RENDERBUFFER,rb);restoreTextures(tex);}
  }
  return {
    begin(width,height,{singleSample=false}={}){
      if(disposed||pending||gl.isContextLost())throw new Error("DOF renderer is not available");
      if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||Math.max(width,height)>gl.getParameter(gl.MAX_TEXTURE_SIZE))throw new Error("Invalid DOF image size");
      if(!p){p=program(gl);vao=gl.createVertexArray();}
      if(!target||target.w!==width||target.h!==height){const next=allocate(width,height);release(target);target=next;}
      // A secondary linear renderer resolves color and copies opaque depth to
      // this target. WebGL forbids single-sample -> multisample depth blits.
      pending={read:gl.getParameter(gl.READ_FRAMEBUFFER_BINDING),draw:gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING),
        multisample:!!target.msFbo&&!singleSample};
      gl.bindFramebuffer(gl.FRAMEBUFFER,pending.multisample?target.msFbo:target.fbo);
    },
    // blur=false keeps the aperture's light (gain) and drops only its blur, so dimming always applies.
    // warp: phongProjectionWarp(camera, aspect) when the frame was drawn as its wider source.
    finish(camera,{unitM,near,far,blur=true,gain=1,warp=null}){
      if(typeof gain!=="number"||!Number.isFinite(gain)||gain<0)throw new Error("Invalid film light gain");
      if(!pending)throw new Error("DOF frame has not begun");
      const original=pending;pending=null;
      const saved={program:gl.getParameter(gl.CURRENT_PROGRAM),vao:gl.getParameter(gl.VERTEX_ARRAY_BINDING),viewport:gl.getParameter(gl.VIEWPORT),
        depthMask:gl.getParameter(gl.DEPTH_WRITEMASK),colorMask:gl.getParameter(gl.COLOR_WRITEMASK),caps:caps.map(x=>gl.isEnabled(x)),textures:textureState()};
      try {
        // Blur is gathered in the source image, so its pixel scale is the source's.
        const params=dofParameters(warp?{...camera,fov_degrees:warp.sourceFovDegrees}:camera,{unitM,near,far,height:target.h,maxRadius});
        if(original.multisample){gl.bindFramebuffer(gl.READ_FRAMEBUFFER,target.msFbo);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,target.fbo);
          gl.disable(gl.SCISSOR_TEST);gl.blitFramebuffer(0,0,target.w,target.h,0,0,target.w,target.h,gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT,gl.NEAREST);}
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,original.draw);gl.viewport(0,0,target.w,target.h);
        caps.forEach(x=>gl.disable(x));gl.depthMask(false);gl.colorMask(true,true,true,true);
        gl.useProgram(p);gl.bindVertexArray(vao);
        for(const [i,key,uniform] of [[0,"color","uColor"],[1,"depth","uDepth"]]){gl.activeTexture(gl.TEXTURE0+units[i]);gl.bindTexture(gl.TEXTURE_2D,target[key]);gl.bindSampler(units[i],null);gl.uniform1i(gl.getUniformLocation(p,uniform),units[i]);}
        gl.uniform2f(gl.getUniformLocation(p,"uSize"),target.w,target.h);gl.uniform2f(gl.getUniformLocation(p,"uClip"),near,far);
        gl.uniform4f(gl.getUniformLocation(p,"uOptics"),unitM,params.focus,blur?params.aperture*params.pixelScale:0,maxRadius);
        gl.uniform1f(gl.getUniformLocation(p,"uGain"),gain);
        const tilt=camera.lens_tilt??[0,0],shift=camera.tilt_shift??[0,0],t=Math.tan(camera.fov_degrees*Math.PI/360);
        gl.uniform4f(gl.getUniformLocation(p,"uPlane"),Math.tan(tilt[1]),Math.tan(tilt[0]),t*target.w/target.h,t);
        gl.uniform2f(gl.getUniformLocation(p,"uShift"),...shift);
        gl.uniform1i(gl.getUniformLocation(p,"uProjection"),warp?.code??0);
        gl.uniform2f(gl.getUniformLocation(p,"uFilm"),...(warp?.film??[1,1]));
        gl.uniform2f(gl.getUniformLocation(p,"uSource"),...(warp?.source??[1,1]));
        gl.uniform1f(gl.getUniformLocation(p,"uMaxTheta"),warp?.maxTheta??Math.PI);
        gl.drawArrays(gl.TRIANGLES,0,3);
        return {samples:original.multisample?target.samples:0,diskSamples:48,maxRadius,depthMode:"opaque",colorMode:"display-linearized",blur,gain,warp,...params};
      }finally{
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER,original.read);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,original.draw);
        gl.useProgram(saved.program);gl.bindVertexArray(saved.vao);gl.viewport(...saved.viewport);gl.depthMask(saved.depthMask);gl.colorMask(...saved.colorMask);
        caps.forEach((x,i)=>saved.caps[i]?gl.enable(x):gl.disable(x));restoreTextures(saved.textures);
      }
    },
    cancel(){if(pending){gl.bindFramebuffer(gl.READ_FRAMEBUFFER,pending.read);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,pending.draw);pending=null;}},
    dispose(){this.cancel();release(target);target=null;if(p)gl.deleteProgram(p);if(vao)gl.deleteVertexArray(vao);p=null;vao=null;disposed=true;},
  };
}
