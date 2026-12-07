// Fast Phong-only visualization of particulate light along placed laser axes.
// These are viewable ribbons, not surfaces in the native photo scene.
const VERT=`#version 300 es
layout(location=0) in vec3 aPosition;
layout(location=1) in vec2 aRibbon;
layout(location=2) in vec3 aColor;
uniform mat4 uMVP;
out vec2 vRibbon;
out vec3 vColor;
void main(){gl_Position=uMVP*vec4(aPosition,1.0);vRibbon=aRibbon;vColor=aColor;}`;
const FRAG=`#version 300 es
precision highp float;
in vec2 vRibbon;
in vec3 vColor;
uniform float uTime;
uniform float uHaze;
uniform float uExposure;
uniform int uLinearOutput;
out vec4 fragColor;
float hash(float x){return fract(sin(x*127.1)*43758.5453);}
void main(){
  float edge=pow(max(0.0,1.0-abs(vRibbon.y)),2.0);
  float cell=floor(vRibbon.x*48.0),mixing=fract(vRibbon.x*48.0);
  float grain=mix(hash(cell+floor(uTime*2.0)),hash(cell+1.0+floor(uTime*2.0)),mixing);
  float flutter=0.58+0.42*grain;
  float fade=smoothstep(0.0,0.07,vRibbon.x)*(1.0-smoothstep(0.88,1.0,vRibbon.x));
  float alpha=uHaze*edge*flutter*fade;
  vec3 linear=vColor*alpha*uExposure;
  fragColor=vec4(uLinearOutput!=0?linear:1.0-exp(-linear),alpha);
}`;
const finite3=v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=v=>{const n=Math.hypot(...v);return n>0?v.map(x=>x/n):null;};

export function particulatePreviewHaze(sigma,albedo,depthM,previewGain=1){
  if(![sigma,albedo,depthM,previewGain].every(Number.isFinite)||sigma<0||depthM<0||
     albedo<0||albedo>1||previewGain<0||previewGain>1)throw RangeError('Invalid particulate preview state');
  return albedo*(1-Math.exp(-sigma*depthM))*previewGain;
}

/** Interleaved XYZ, longitudinal fraction, transverse fraction, linear RGB.
 * The coloured source is the same live material row used by the laser face.
 * Thus a zeroed programmer/trigger-grid laser has no ribbon. */
export function buildLaserRibbons(emitters,pbr,stride,{haze=0.25,unitM=0.3048,segments=32,asymmetryG=0,cameraEye=null}={}){
  if(!Number.isFinite(haze)||haze<0||haze>1||!Number.isFinite(unitM)||unitM<=0||
     !Number.isFinite(asymmetryG)||Math.abs(asymmetryG)>.9||
     (cameraEye!==null&&!finite3(cameraEye))||
     !Number.isInteger(segments)||segments<2||segments>128)throw RangeError('Invalid laser ribbon settings');
  const vertices=[];
  if(haze===0)return new Float32Array(vertices);
  for(const emitter of emitters){
    if(!finite3(emitter.position)||!finite3(emitter.direction)||!Number.isSafeInteger(emitter.materialId))
      throw Error('Laser ribbon needs a placed emitting face');
    const direction=unit(emitter.direction);if(!direction)throw Error('Laser ribbon direction is zero');
    const base=emitter.materialId*stride,raw=Array.from(pbr.slice(base+8,base+11));
    if(raw.length!==3||!raw.every(Number.isFinite))throw Error('Laser material row is incomplete');
    const peak=Math.max(...raw);if(peak<=0)continue;
    const length=Math.min(4,0.5/unitM);
    const width=Math.max(0.025,(emitter.beamDiameterM??0.0035)/unitM)*1.2;
    const midpoint=emitter.position.map((v,k)=>v+direction[k]*length*.5);
    const towardEye=cameraEye===null?null:unit(cameraEye.map((v,k)=>v-midpoint[k]));
    const cosine=towardEye?direction.reduce((sum,v,k)=>sum+v*towardEye[k],0):0;
    // Henyey-Greenstein relative to isotropic scattering. Native T5 uses the
    // same authored g in its medium; this is only the fast view-angle preview.
    const angular=towardEye?(1-asymmetryG*asymmetryG)/
      Math.pow(1+asymmetryG*asymmetryG-2*asymmetryG*cosine,1.5):1;
    const color=raw.map(c=>Math.max(0,c)/peak*Math.min(2.5,0.7+Math.log1p(peak))*angular);
    const reference=Math.abs(direction[1])<0.9?[0,1,0]:[1,0,0];
    const right=unit(cross(direction,reference)),up=unit(cross(direction,right));
    const emit=(t,side,axis,phase)=>{
      const wave=0.12*width*Math.sin(25*t+phase);
      const p=emitter.position.map((v,k)=>v+direction[k]*length*t+axis[k]*width*side+up[k]*wave);
      vertices.push(...p,t,side,...color);
    };
    for(const [phase,axis] of [right,up].entries())for(let i=0;i<segments;i++){
      const a=i/segments,b=(i+1)/segments;
      emit(a,-1,axis,phase);emit(a,1,axis,phase);emit(b,1,axis,phase);
      emit(a,-1,axis,phase);emit(b,1,axis,phase);emit(b,-1,axis,phase);
    }
  }
  return new Float32Array(vertices);
}


/** Phong presentation of completed native T5 segments. Native owns every hit,
 * branch and spectral beta; this only draws a camera-facing volume ribbon. */
export function buildNativeLaserRibbons(nativeSegments,emitters,pbr,stride,
  {haze=0.25,unitM,rayOriginM,cameraEye=null,asymmetryG=0}={}){
  if(!Number.isFinite(haze)||haze<0||haze>1||
     !Number.isFinite(unitM)||unitM<=0||!finite3(rayOriginM)||
     !Number.isFinite(asymmetryG)||Math.abs(asymmetryG)>.9||
     (cameraEye!==null&&!finite3(cameraEye)))
    throw RangeError('Invalid native laser ribbon frame');
  // The shader applies uHaze to intensity for both ribbon paths. Skip the
  // native geometry at zero haze as the legacy path already does.
  if(haze===0)return new Float32Array();
  const byId=new Map(emitters.map(emitter=>[emitter.id,emitter]));
  const vertices=[];
  for(const segment of nativeSegments){
    const emitter=byId.get(segment.laser_id);
    if(!emitter||!finite3(segment.start_m)||!finite3(segment.end_m)||
       !Number.isFinite(segment.strength)||segment.strength<0||
       !Number.isFinite(segment.source_beta)||segment.source_beta<=0)
      throw Error('Native laser segment has no placed source or finite amplitude');
    const start=segment.start_m.map((v,i)=>(v-rayOriginM[i])/unitM);
    const end=segment.end_m.map((v,i)=>(v-rayOriginM[i])/unitM);
    const delta=end.map((v,i)=>v-start[i]),length=Math.hypot(...delta);
    if(length<=1e-7)continue;
    const direction=delta.map(v=>v/length);
    const raw=Array.from(pbr.slice(emitter.materialId*stride+8,emitter.materialId*stride+11));
    if(raw.length!==3||!raw.every(Number.isFinite))throw Error('Native laser material row is incomplete');
    if(Math.max(...raw)<=0)continue;
    const attenuation=segment.strength/segment.source_beta;
    if(!(attenuation>0))continue;
    const width=Math.max(.001/unitM,(emitter.beamDiameterM??.0035)/unitM*
      Math.sqrt(Math.min(4,attenuation)))*1.2;
    const midpoint=start.map((v,i)=>(v+end[i])/2);
    const towardEye=cameraEye===null?null:unit(cameraEye.map((v,i)=>v-midpoint[i]));
    const cosine=towardEye?direction.reduce((sum,v,i)=>sum+v*towardEye[i],0):0;
    const angular=towardEye?(1-asymmetryG*asymmetryG)/
      Math.pow(1+asymmetryG*asymmetryG-2*asymmetryG*cosine,1.5):1;
    const color=raw.map(c=>Math.max(0,c)*attenuation*angular);
    const reference=Math.abs(direction[1])<.9?[0,1,0]:[1,0,0];
    const right=unit(cross(direction,reference)),up=unit(cross(direction,right));
    const emit=(t,side,axis,phase)=>{
      const wave=.12*width*Math.sin(25*t+phase);
      const p=start.map((v,i)=>v+delta[i]*t+axis[i]*width*side+up[i]*wave);
      vertices.push(...p,t,side,...color);
    };
    for(const [phase,axis] of [right,up].entries())for(let i=0;i<8;i++){
      const a=i/8,b=(i+1)/8;
      emit(a,-1,axis,phase);emit(a,1,axis,phase);emit(b,1,axis,phase);
      emit(a,-1,axis,phase);emit(b,1,axis,phase);emit(b,-1,axis,phase);
    }
  }
  return new Float32Array(vertices);
}

export function createLaserRibbonRenderer(gl){
  const compile=(type,source)=>{const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));return shader;};
  const program=gl.createProgram(),vs=compile(gl.VERTEX_SHADER,VERT),fs=compile(gl.FRAGMENT_SHADER,FRAG);
  gl.attachShader(program,vs);gl.attachShader(program,fs);gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  gl.deleteShader(vs);gl.deleteShader(fs);
  const vao=gl.createVertexArray(),buffer=gl.createBuffer();gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
  for(const [index,size,offset] of [[0,3,0],[1,2,12],[2,3,20]]){
    gl.enableVertexAttribArray(index);gl.vertexAttribPointer(index,size,gl.FLOAT,false,32,offset);
  }
  gl.bindVertexArray(null);
  return {draw({emitters,pbr,stride,haze,unitM,rayOriginM=null,nativeSegments,asymmetryG=0,cameraEye=null,mvp,time,exposure=1,linearOutput=false}){
    const vertices=nativeSegments===undefined?
      buildLaserRibbons(emitters,pbr,stride,{haze,unitM,asymmetryG,cameraEye}):
      buildNativeLaserRibbons(nativeSegments,emitters,pbr,stride,{haze,unitM,rayOriginM,cameraEye,asymmetryG});
    if(!vertices.length)return;
    gl.useProgram(program);gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(gl.getUniformLocation(program,'uMVP'),false,mvp);
    gl.uniform1f(gl.getUniformLocation(program,'uTime'),time);
    gl.uniform1f(gl.getUniformLocation(program,'uHaze'),haze);
    gl.uniform1f(gl.getUniformLocation(program,'uExposure'),exposure);
    gl.uniform1i(gl.getUniformLocation(program,'uLinearOutput'),Number(linearOutput));
    const cullWasEnabled=gl.isEnabled(gl.CULL_FACE);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.DEPTH_TEST);gl.depthMask(false);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);
    try{gl.drawArrays(gl.TRIANGLES,0,vertices.length/8);}
    finally{
      gl.bindVertexArray(null);gl.disable(gl.BLEND);gl.depthMask(true);
      if(cullWasEnabled)gl.enable(gl.CULL_FACE);
    }
  },dispose(){gl.deleteBuffer(buffer);gl.deleteVertexArray(vao);gl.deleteProgram(program);}};
}
