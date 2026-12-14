// Studio's depth-map producer for Pluck's PLUCK_SHADOW_MAP fragment contract.
// The same authored mesh VAOs used by the visible pass are the depth casters.
const DEPTH_VERTEX=`#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main(){gl_Position=uMVP*vec4(aPos,1.0);}`;
const DEPTH_FRAGMENT=`#version 300 es
precision highp float;
void main(){}`;
export const STUDIO_SHADOW_SIZE=1024;

const unit=vector=>{const length=Math.hypot(...vector);if(!(length>0))throw Error('Shadow light has no direction');
  return vector.map(value=>value/length);};
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot=(a,b)=>a.reduce((sum,value,i)=>sum+value*b[i],0);
const multiply=(a,b)=>{const out=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)out[c*4+r]+=a[k*4+r]*b[c*4+k];
  return out;};
export function studioShadowMatrix(position,direction,far){
  if(!Array.isArray(position)||position.length!==3||!position.every(Number.isFinite)||
     !Array.isArray(direction)||direction.length!==3||!direction.every(Number.isFinite)||
     !(Number.isFinite(far)&&far>.05))throw Error('Shadow light needs a finite pose and room reach');
  const z=unit(direction.map(value=>-value)),up=Math.abs(z[1])>.98?[0,0,1]:[0,1,0];
  const x=unit(cross(up,z)),y=cross(z,x),f=1/Math.tan(110*Math.PI/360),near=.02;
  const view=new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,
    -dot(x,position),-dot(y,position),-dot(z,position),1]);
  const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,(far+near)/(near-far),-1,
    0,0,2*far*near/(near-far),0]);
  return multiply(projection,view);
}
export function studioSunShadowMatrix(direction,lo,hi){
  const z=unit(direction.map(value=>-value)),up=Math.abs(z[1])>.98?[0,0,1]:[0,1,0];
  const x=unit(cross(up,z)),y=cross(z,x);
  const rows=[x,y,z].map((axis,index)=>{
    const min=axis.reduce((v,a,i)=>v+a*(a<0?hi[i]:lo[i]),0)-.08;
    const max=axis.reduce((v,a,i)=>v+a*(a<0?lo[i]:hi[i]),0)+.08;
    const sign=index===2?-1:1;
    return [...axis.map(a=>sign*2*a/(max-min)),-sign*(max+min)/(max-min)];
  });
  return new Float32Array([rows[0][0],rows[1][0],rows[2][0],0,
    rows[0][1],rows[1][1],rows[2][1],0,rows[0][2],rows[1][2],rows[2][2],0,
    rows[0][3],rows[1][3],rows[2][3],1]);
}

export function createStudioShadowPass(gl,{layers=2,size=STUDIO_SHADOW_SIZE}={}){
  const compile=(type,source)=>{const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));return shader;};
  const vertex=compile(gl.VERTEX_SHADER,DEPTH_VERTEX),fragment=compile(gl.FRAGMENT_SHADER,DEPTH_FRAGMENT);
  const program=gl.createProgram();gl.attachShader(program,vertex);gl.attachShader(program,fragment);gl.linkProgram(program);
  gl.deleteShader(vertex);gl.deleteShader(fragment);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  const priorTexture=gl.getParameter(gl.ACTIVE_TEXTURE),priorFbo=gl.getParameter(gl.FRAMEBUFFER_BINDING);
  const texture=gl.createTexture(),fbo=gl.createFramebuffer();
  gl.activeTexture(gl.TEXTURE9);gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);
  gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl.DEPTH_COMPONENT24,size,size,layers);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_COMPARE_MODE,gl.NONE);
  gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,texture,0,0);
  gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
  if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Studio shadow framebuffer is incomplete');
  gl.bindFramebuffer(gl.FRAMEBUFFER,priorFbo);gl.activeTexture(priorTexture);
  const mvp=gl.getUniformLocation(program,'uMVP');
  return {size,layers,texture,
    render(lights,casters,far){
      const matrices=lights.slice(0,layers).map(light=>light.shadowMatrix??studioShadowMatrix(light.pos,light.dir,far));
      if(!matrices.length)return matrices;
      const prior={fbo:gl.getParameter(gl.FRAMEBUFFER_BINDING),viewport:gl.getParameter(gl.VIEWPORT),
        program:gl.getParameter(gl.CURRENT_PROGRAM),mask:gl.getParameter(gl.COLOR_WRITEMASK),
        depthMask:gl.getParameter(gl.DEPTH_WRITEMASK),depth:gl.isEnabled(gl.DEPTH_TEST),blend:gl.isEnabled(gl.BLEND),
        cull:gl.isEnabled(gl.CULL_FACE),offset:gl.isEnabled(gl.POLYGON_OFFSET_FILL)};
      try{
        gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.viewport(0,0,size,size);gl.useProgram(program);
        gl.colorMask(false,false,false,false);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);
        gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(2,4);
        for(let i=0;i<matrices.length;i++){
          gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,texture,0,i);
          gl.clear(gl.DEPTH_BUFFER_BIT);
          for(const {resource,model} of casters){if(!resource?.count)continue;
            gl.uniformMatrix4fv(mvp,false,model?multiply(matrices[i],model):matrices[i]);
            gl.bindVertexArray(resource.vao);gl.drawArrays(gl.TRIANGLES,0,resource.count);
          }
        }
      }finally{
        gl.bindVertexArray(null);gl.bindFramebuffer(gl.FRAMEBUFFER,prior.fbo);
        gl.viewport(...prior.viewport);gl.useProgram(prior.program);gl.colorMask(...prior.mask);
        gl.depthMask(prior.depthMask);prior.blend?gl.enable(gl.BLEND):gl.disable(gl.BLEND);
        prior.depth?gl.enable(gl.DEPTH_TEST):gl.disable(gl.DEPTH_TEST);
        prior.cull?gl.enable(gl.CULL_FACE):gl.disable(gl.CULL_FACE);
        prior.offset?gl.enable(gl.POLYGON_OFFSET_FILL):gl.disable(gl.POLYGON_OFFSET_FILL);
      }
      return matrices;
    },
  };
}
