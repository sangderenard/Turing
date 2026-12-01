// Browser binding for a baked ascii_diff checkpoint. One instance owns one stream.
function asciiGridShape(profile, columns, width, height) {
  if (!Number.isInteger(columns) || columns < 1 || columns > 256 ||
      !(width > 0 && height > 0)) throw new RangeError('Invalid ASCII grid or source size');
  const idealRows=columns*profile.w*height/(width*profile.h);
  const rows=Math.min(2*columns,Math.max(1,Math.round(idealRows)));
  if(idealRows>rows+.5)columns=Math.max(1,Math.round(rows*profile.h*width/(height*profile.w)));
  return {width: columns * profile.w, height: rows * profile.h, rows};
}


let sharedRaster;
let scaleKernelReady;
async function bindScaleKernel(){
  const {entry,reserved,batch,wasm}=asciiScaleKernel;
  const {instance}=await WebAssembly.instantiate(decodeAscii(wasm),{math:Math});
  const mem=instance.exports.memory,first=Math.ceil(reserved/8)*8;
  const buffers=[0,1,2].map(i=>first+i*batch*8),end=first+3*batch*8;
  if(end>mem.buffer.byteLength)mem.grow(Math.ceil((end-mem.buffer.byteLength)/65536));
  const [distance,atCenter,taps]=buffers.map(p=>new Float64Array(mem.buffer,p,batch));
  return function axisTable(input,output,stride){
    const table=new Float32Array(stride*output),indices=new Uint32Array(batch);
    const scale=Math.min(1,output/input),radius=3/scale;
    let count=0;
    function flush(){
      instance.exports[entry](...buffers);
      for(let j=0;j<count;j++)table[indices[j]]=taps[j];
      count=0;
    }
    for(let i=0;i<output;i++){
      const at=i*stride;
      if(input===output){table.set([i,1,1],at);continue;}
      const center=(i+.5)*input/output-.5;
      const first=Math.max(0,Math.ceil(center-radius)),last=Math.min(input-1,Math.floor(center+radius));
      table[at]=first;table[at+1]=last-first+1;
      for(let j=first;j<=last;j++){
        const d=(j-center)*scale;
        distance[count]=d;atCenter[count]=Number(d===0);indices[count++]=at+2+j-first;
        if(count===batch)flush();
      }
    }
    if(count)flush();
    return table;
  };
}

function sourceDimensions(source){
  return [source.videoWidth??source.displayWidth??source.naturalWidth??source.width,
          source.videoHeight??source.displayHeight??source.naturalHeight??source.height];
}

function rasterDevice() {
  if (sharedRaster && !sharedRaster.gl.isContextLost()) return sharedRaster;
  const canvas = typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(1,1) : document.createElement('canvas');
  const gl = canvas.getContext('webgl2', {antialias:false, depth:false, stencil:false});
  if (!gl) throw new Error('The ASCII image pass requires WebGL2.');
  function shader(type, source) {
    const s=gl.createShader(type);
    gl.shaderSource(s,source);gl.compileShader(s);
    if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  const vertex=shader(gl.VERTEX_SHADER,asciiShaders.vertex);
  function program(fragment) {
    const p=gl.createProgram(), f=shader(gl.FRAGMENT_SHADER,fragment);
    gl.attachShader(p,vertex);gl.attachShader(p,f);gl.linkProgram(p);gl.deleteShader(f);
    if (!gl.getProgramParameter(p,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
  const pack=program(asciiShaders.pack), paint=program(asciiShaders.atlas);
  const ghost=program(asciiShaders.ghost);
  const resize=gl.getExtension('EXT_color_buffer_float')?program(asciiShaders.resize):null;
  gl.deleteShader(vertex);
  gl.disable(gl.DITHER);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  gl.bindFramebuffer(gl.FRAMEBUFFER,gl.createFramebuffer());
  function texture() {
    const id=gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,id);
    for(const flag of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,flag,gl.NEAREST);
    for(const flag of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,flag,gl.CLAMP_TO_EDGE);
    return {id,width:0,height:0};
  }
  const input=texture(), target=texture(), glyphs=texture(), atlas=texture();
  const intermediate=texture(),axisPlans=[texture(),texture()];
  const trails=[texture(),texture()];
  function upload(tex,unit,w,h,internal,format,data) {
    gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,tex.id);
    if(tex.width!==w || tex.height!==h) {
      gl.texImage2D(gl.TEXTURE_2D,0,internal,w,h,0,format,gl.UNSIGNED_BYTE,data);
      tex.width=w;tex.height=h;
    } else if(data) gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,w,h,format,gl.UNSIGNED_BYTE,data);
  }
  function render(p,w,h,dest) {
    upload(target,3,w,h,gl.RGBA8,gl.RGBA,null);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,target.id,0);
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Incomplete ASCII framebuffer');
    gl.viewport(0,0,w,h);gl.drawArrays(gl.TRIANGLES,0,3);
    gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,dest);
  }
  const uniform=(p,name)=>gl.getUniformLocation(p,name);
  const packGrid=uniform(pack,'cell'),packCols=uniform(pack,'columns'),packWidth=uniform(pack,'packedWidth');
  const paintGrid=uniform(paint,'cell');
  gl.useProgram(pack);gl.uniform1i(uniform(pack,'sourceImage'),0);
  gl.useProgram(paint);gl.uniform1i(uniform(paint,'glyphIndices'),1);gl.uniform1i(uniform(paint,'atlas'),2);
  const limit=gl.getParameter(gl.MAX_TEXTURE_SIZE);
  gl.useProgram(ghost);gl.uniform1i(uniform(ghost,'currentFrame'),0);gl.uniform1i(uniform(ghost,'historyFrame'),1);
  const retention=uniform(ghost,'persistence'),lighten=uniform(ghost,'lighten');
  let trailResult,trailIndex=0,hasTrail=false;
  const axis=resize&&uniform(resize,'horizontal');
  if(resize){
    gl.useProgram(resize);gl.uniform1i(uniform(resize,'sourceImage'),0);gl.uniform1i(uniform(resize,'tapTable'),1);
  }
  let scaled;
  function bindTexture(tex,unit){
    gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,tex.id);
  }
  sharedRaster = {
    gl,limit,
    resetGhost(){hasTrail=false;},
    ghostFrame(frame,mode,persistence){
      const {width:w,height:h}=frame;
      if(!hasTrail||trails[trailIndex].width!==w||trails[trailIndex].height!==h){
        upload(trails[trailIndex],1,w,h,gl.RGBA8,gl.RGBA,frame.data);
        hasTrail=true;return frame;
      }
      gl.useProgram(ghost);gl.uniform1f(retention,persistence);gl.uniform1i(lighten,mode==='lighten');
      upload(input,0,w,h,gl.RGBA8,gl.RGBA,frame.data);bindTexture(trails[trailIndex],1);
      trailIndex=1-trailIndex;
      const dest=trails[trailIndex];upload(dest,3,w,h,gl.RGBA8,gl.RGBA,null);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,dest.id,0);
      gl.viewport(0,0,w,h);gl.drawArrays(gl.TRIANGLES,0,3);
      if(trailResult?.width!==w||trailResult.height!==h)trailResult=new ImageData(w,h);
      gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,trailResult.data);
      return trailResult;
    },
    scale(source,ctx,buildTable){
      const [sw,sh]=sourceDimensions(source),{width:w,height:h}=ctx.canvas;
      const stride=(n,m)=>2+(n===m?1:Math.min(n,Math.ceil(6*Math.max(1,n/m))+1));
      const sx=stride(sw,w),sy=stride(sh,h),identity=sw===w&&sh===h;
      if(identity||!resize||Math.max(sw,sh,w,h,sx,sy)>limit){
        ctx.fillStyle='#000';ctx.fillRect(0,0,w,h);
        ctx.imageSmoothingQuality='high';ctx.drawImage(source,0,0,w,h);
        return identity?'Native size':'Browser · high quality';
      }
      function bindPlan(index,n,m,span){
        const plan=axisPlans[index];bindTexture(plan,1);
        if(plan.input===n&&plan.output===m)return;
        gl.texImage2D(gl.TEXTURE_2D,0,gl.R32F,span,m,0,gl.RED,gl.FLOAT,buildTable(n,m,span));
        plan.input=n;plan.output=m;
      }
      gl.useProgram(resize);
      upload(input,0,sw,sh,gl.RGBA8,gl.RGBA,null);
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,gl.RGBA,gl.UNSIGNED_BYTE,source);
      bindTexture(intermediate,3);
      if(intermediate.width!==w||intermediate.height!==sh){
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,w,sh,0,gl.RGBA,gl.FLOAT,null);
        intermediate.width=w;intermediate.height=sh;
      }
      bindPlan(0,sw,w,sx);gl.uniform1i(axis,1);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,intermediate.id,0);
      if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Incomplete Lanczos framebuffer');
      gl.viewport(0,0,w,sh);gl.drawArrays(gl.TRIANGLES,0,3);
      bindTexture(intermediate,0);bindPlan(1,sh,h,sy);gl.uniform1i(axis,0);
      if(scaled?.width!==w||scaled.height!==h)scaled=new ImageData(w,h);
      render(resize,w,h,scaled.data);ctx.putImageData(scaled,0,0);
      return 'Lanczos-3';
    },
    packFrame(image,profile,width,height,dest) {
      gl.useProgram(pack);gl.uniform2i(packGrid,profile.w,profile.h);
      gl.uniform1i(packCols,image.width/profile.w);gl.uniform1i(packWidth,width);
      upload(input,0,image.width,image.height,gl.RGBA8,gl.RGBA,image.data);
      render(pack,width,height,dest);
    },
    paintFrame(profile,ids,masks,output) {
      gl.useProgram(paint);gl.uniform2i(paintGrid,profile.w,profile.h);
      upload(glyphs,1,3*output.width/profile.w,output.height/profile.h,gl.R8UI,gl.RED_INTEGER,ids);
      upload(atlas,2,profile.w*profile.h,masks.length/(profile.w*profile.h),gl.R8,gl.RED,masks);
      render(paint,output.width,output.height,output.data);
    }
  };
  return sharedRaster;
}

const decodeAscii=s=>Uint8Array.from(atob(s),ch=>ch.charCodeAt(0));
const decodeWeights=s=>new Float64Array(decodeAscii(s).buffer);

async function bindSiteKernel(kernel){
  const {instance}=await WebAssembly.instantiate(decodeAscii(kernel.wasm),{math:Math});
  let end=Math.ceil(kernel.reserved/8)*8;
  const sizes=kernel.shapes.map(shape=>shape.reduce((n,v)=>n*v,1));
  const ptr=sizes.map(n=>{const at=end;end+=n*8;return at;});
  const mem=instance.exports.memory;
  if(end>mem.buffer.byteLength)mem.grow(Math.ceil((end-mem.buffer.byteLength)/65536));
  const views=ptr.map((at,i)=>{
    const Type=i===ptr.length-1&&kernel.dtype==='int64'?BigInt64Array:Float64Array;
    return new Type(mem.buffer,at,sizes[i]);
  });
  return {v:views,out:views.at(-1),run:()=>instance.exports[kernel.entry](...ptr)};
}

function bindSiteHead(kernel,projection,synthesis){
  const encoded=new WeakMap();
  projection.v[0].set(synthesis);
  return {
    patches:kernel.v[0],winners:kernel.out,
    bind(matrices,bias){
      const encoder=matrices[0];
      if(!encoded.has(encoder)){
        projection.v[1].set(encoder);projection.run();encoded.set(encoder,projection.out.slice());
      }
      kernel.v[2].set(encoded.get(encoder));
      kernel.v[3].set(matrices[0]);kernel.v[4].set(matrices[1]);
      for(let row=0;row<64;row++)kernel.v[5].set(bias,row*bias.length);
    },
    run(weights,rows,start,n){
      if(!weights)kernel.v[1].fill(0);
      else if(rows){
        for(let i=0;i<n;i++){
          const at=8*rows[start+i];
          kernel.v[1].set(weights.subarray(at,at+8),i*8);
        }
      }else kernel.v[1].set(weights.subarray(start*8,(start+n)*8));
      kernel.run();
    }
  };
}

function decayBank(kernel,weights){
  for(let start=0;start<weights.length;start+=kernel.out.length){
    const batch=weights.subarray(start,start+kernel.out.length);
    kernel.v[0].set(batch);kernel.run();batch.set(kernel.out.subarray(0,batch.length));
  }
}

async function bindAsciiClassifier(binary,entry,reserved,area,matrixSizes,count) {
  const {instance}=await WebAssembly.instantiate(decodeAscii(binary),{math:Math});
  const mem=instance.exports.memory, infer=instance.exports[entry], batch=64;
  let end=Math.ceil(reserved/8)*8;
  const ptr=[batch*area,...matrixSizes,batch*count,batch].map(size=>{const at=end;end+=8*size;return at;});
  if(end>mem.buffer.byteLength)mem.grow(Math.ceil((end-mem.buffer.byteLength)/65536));
  const patches=new Float64Array(mem.buffer,ptr[0],batch*area);
  const matrices=matrixSizes.map((size,i)=>new Float64Array(mem.buffer,ptr[i+1],size));
  const biases=new Float64Array(mem.buffer,ptr.at(-2),batch*count);
  const winners=new BigInt64Array(mem.buffer,ptr.at(-1),batch);
  function bind(weights,bias) {
    weights.forEach((values,i)=>matrices[i].set(values));
    for(let i=0;i<batch;i++)biases.set(bias,i*count);
  }
  return {patches,winners,bind,run:()=>infer(...ptr)};
}

async function bindAsciiRefiner(spec,area,groups,liveHead) {
  const {features,slots}=spec;
  const model=liveHead??await bindAsciiClassifier(spec.wasm,spec.entry,spec.reserved,area,[area*features,features*slots],slots);
  const bins=decodeAscii(spec.bins);
  const enc=decodeWeights(spec.encoder),dec=decodeWeights(spec.decoder),bias=decodeWeights(spec.bias);
  const bank=Array.from({length:groups},(_,g)=>({
    weights:[enc.subarray(g*area*features,(g+1)*area*features),dec.subarray(g*features*slots,(g+1)*features*slots)],
    bias:bias.subarray(g*slots,(g+1)*slots),ids:bins.subarray(g*slots,(g+1)*slots),rows:[],
  }));
  return {
    reset(){for(const expert of bank)expert.rows.length=0;},
    queue(group,row){bank[group].rows.push(row);},
    apply(packed,normalized,ids,weights){
      for(const expert of bank){
        if(!expert.rows.length)continue;
        model.bind(expert.weights,expert.bias);
        for(let start=0;start<expert.rows.length;start+=64){
          const n=Math.min(64,expert.rows.length-start);
          for(let i=0;i<n;i++){
            const src=expert.rows[start+i]*area;
            for(let j=0;j<area;j++)model.patches[i*area+j]=normalized[packed[src+j]];
          }
          model.run(weights,expert.rows,start,n);
          for(let i=0;i<n;i++)ids[expert.rows[start+i]]=expert.ids[Number(model.winners[i])];
        }
      }
    },
  };
}

async function instantiateAsciiPass(profile) {
  const buildTable=await (scaleKernelReady??=bindScaleKernel());
  const count=profile.ramp.length,area=profile.w*profile.h;
  const weights=(profile.encoder?[profile.encoder,profile.decoder]:[profile.weights]).map(decodeWeights);
  const model=await bindAsciiClassifier(profile.classifierWasm,profile.classifierEntry,profile.classifierReserved,
    area,weights.map(w=>w.length),count);
  model.bind(weights,decodeWeights(profile.bias));
  const refiner=profile.refiner?await bindAsciiRefiner(profile.refiner,area,count):null;
  const masks=decodeAscii(profile.refiner?.atlas??profile.atlas);
  const normalized=new Float32Array(decodeAscii(profile.normalizedBytes).buffer);
  let output, packed, previous, ids, stage, revision=0;
  function apply(image,force=false,liveFast=null) {
    const head=liveFast?.head??model,{patches,winners}=head;
    const {width,height,data}=image;
    if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<=0||height<=0||
        width%profile.w||height%profile.h||data?.BYTES_PER_ELEMENT!==1||data.length!==4*width*height)
      throw new RangeError('Expected top-down glyph-aligned RGBA8');
    const warm=liveFast?.weights&&output?.width===width&&output.height===height;
    const device=rasterDevice(),samples=3*width*height;
    const pw=Math.min(Math.ceil(samples/4),device.limit,Math.max(width,1024));
    const ph=Math.ceil(samples/(4*pw));
    if(Math.max(width,height,3*width/profile.w,ph)>device.limit)throw new RangeError('ASCII raster exceeds WebGL texture size');
    if(output?.width!==width||output.height!==height) {
      output=new ImageData(width,height);
      packed=new Uint8Array(4*pw*ph);previous=new Uint8Array(packed.length);
      ids=new Uint8Array(samples/area);force=true;
    }
    device.packFrame(image,profile,pw,ph,packed);
    // On a new source frame, refresh every learned Fast prediction. Reusing a
    // previous frame on weight delivery alone would create a training feedback loop.
    if(!force&&liveFast?.weights){
      for(let j=0;j<samples;j++)if(packed[j]!==previous[j]){force=true;break;}
    }
    let changed=false;
    refiner?.reset();
    for(let at=0;at<samples;at+=patches.length) {
      const length=Math.min(patches.length,samples-at);
      let same=!force;
      for(let j=0;same&&j<length;j++)same=packed[at+j]===previous[at+j];
      if(same)continue;
      changed=true;
      for(let j=0;j<length;j++)patches[j]=normalized[packed[at+j]];
      head.run(liveFast?.weights,null,at/area,length/area);
      if(warm){
        const {project,accept,centers}=liveFast;
        project.v[0].set(patches);project.run();accept.v[0].set(project.out);
        for(let j=0;j<length/area;j++){
          const prev=ids[at/area+j]*8,next=Number(winners[j])*8;
          accept.v[1].set(centers.subarray(prev,prev+8),j*8);
          accept.v[2].set(centers.subarray(next,next+8),j*8);
        }
        accept.run();
      }
      for(let j=0;j<length/area;j++){
        if(warm&&liveFast.accept.out[j]===0n)continue;
        const row=at/area+j, winner=Number(winners[j]);
        if(refiner)refiner.queue(winner,row);
        else ids[row]=winner;
      }
    }
    if(changed){
      revision++;
      refiner?.apply(packed,normalized,ids);
      device.paintFrame(profile,ids,masks,output);
    }
    [previous,packed]=[packed,previous];
    return output;
  }
  function draw(source,target,columns=96) {
    const [w,h]=sourceDimensions(source);
    const grid=asciiGridShape(profile,columns,w,h);
    if(!stage) {
      const c=typeof OffscreenCanvas==='function'?new OffscreenCanvas(1,1):document.createElement('canvas');
      stage=c.getContext('2d',{willReadFrequently:true});
    }
    for(const c of [stage.canvas,target.canvas]) {
      if(c.width!==grid.width)c.width=grid.width;
      if(c.height!==grid.height)c.height=grid.height;
    }
    scale(source,stage);
    target.putImageData(apply(stage.getImageData(0,0,grid.width,grid.height)),0,0);
  }
  function snapshot(){
    return {revision,packed:previous,ids,width:output.width,height:output.height};
  }
  function scale(source,context){return rasterDevice().scale(source,context,buildTable);}
  return {apply,draw,snapshot,scale};
}
