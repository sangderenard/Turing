// Local media stays in the browser. File framing is separate from pixel decoding.
async function bitmapFromBlob(blob){
  if(typeof createImageBitmap==='function'){
    try{return await createImageBitmap(blob);}catch{/* Some native image formats require an image element. */}
  }
  const url=URL.createObjectURL(blob),image=new Image();
  try{image.src=url;await image.decode();return image;}finally{URL.revokeObjectURL(url);}
}

function animatedPng(bytes){
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const shared=[],frames=[];
  let header,plays=1,frame,animated=false;
  for(let pos=8;pos+12<=bytes.length;){
    const length=view.getUint32(pos),end=pos+12+length;
    if(end>bytes.length)throw Error('Truncated PNG chunk.');
    const kind=String.fromCharCode(...bytes.subarray(pos+4,pos+8)),body=bytes.subarray(pos+8,end-4);
    if(kind==='IHDR')header=body;
    else if(kind==='acTL'){animated=true;plays=view.getUint32(pos+12)||Infinity;}
    else if(kind==='fcTL'){
      const at=pos+12;
      frame={w:view.getUint32(at),h:view.getUint32(at+4),x:view.getUint32(at+8),y:view.getUint32(at+12),
        ms:1000*view.getUint16(at+16)/(view.getUint16(at+18)||100),
        disposal:body[24],replace:body[25]===0,parts:[]};
      frames.push(frame);
    }else if(kind==='IDAT'&&frame)frame.parts.push(bytes.subarray(pos,end));
    else if(kind==='fdAT'&&frame)frame.parts.push(pngChunk('IDAT',body.subarray(4)));
    else if(['PLTE','tRNS','sRGB','iCCP','gAMA','cHRM','cICP'].includes(kind))shared.push(bytes.subarray(pos,end));
    pos=end;
  }
  if(!animated)return null;
  if(!header||!frames.length)throw Error('Animated PNG has no frames.');
  return {w:view.getUint32(16),h:view.getUint32(20),plays,frames,blob(f){
    const ihdr=header.slice(),size=new DataView(ihdr.buffer);
    size.setUint32(0,f.w);size.setUint32(4,f.h);
    return new Blob([bytes.subarray(0,8),pngChunk('IHDR',ihdr),...shared,...f.parts,pngChunk('IEND',new Uint8Array())],{type:'image/png'});
  }};
}

function pngChunk(kind,body){
  const chunk=new Uint8Array(body.length+12),view=new DataView(chunk.buffer);
  view.setUint32(0,body.length);chunk.set(new TextEncoder().encode(kind),4);chunk.set(body,8);
  let crc=0xffffffff;
  for(const value of chunk.subarray(4,-4)){
    crc^=value;
    for(let bit=0;bit<8;bit++)crc=(crc>>>1)^((crc&1)?0xedb88320:0);
  }
  view.setUint32(chunk.length-4,~crc);return chunk;
}

function animatedGif(bytes){
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),u16=at=>view.getUint16(at,true);
  const palette=flag=>(flag&128)?3*(1<<((flag&7)+1)):0;
  const head=13+palette(bytes[10]),frames=[];
  const bg=13+3*bytes[11];
  const background=(bytes[10]&128)?'rgb('+Array.from(bytes.subarray(bg,bg+3)).join(',')+')':null;
  let pos=head,control=null,plays=1;
  function skipBlocks(){
    while(pos<bytes.length){
      const n=bytes[pos++];if(!n)return;
      pos+=n;
    }
    throw Error('Truncated GIF data.');
  }
  while(pos<bytes.length){
    const tag=bytes[pos++];
    if(tag===0x3b)break;
    if(tag===0x21){
      const kind=bytes[pos++],at=pos;skipBlocks();
      if(kind===0xf9&&bytes[at]===4)control=bytes.subarray(at-2,pos);
      if(kind===0xff&&bytes[at]===11&&['NETSCAPE2.0','ANIMEXTS1.0'].includes(String.fromCharCode(...bytes.subarray(at+1,at+12)))&&bytes[at+13]===1){
        const repeats=u16(at+14);plays=repeats?repeats+1:Infinity;
      }
    }else if(tag===0x2c){
      const at=pos-1,x=u16(pos),y=u16(pos+2),w=u16(pos+4),h=u16(pos+6);
      pos+=9+palette(bytes[pos+8])+1;skipBlocks();
      const dispose=control?(control[3]>>2)&7:0;
      frames.push({x,y,w,h,ms:control?(control[4]+256*control[5])*10:0,
        disposal:dispose===2?1:dispose===3?2:0,background:control?.[3]&1?null:background,
        control,at,end:pos,replace:false});
      control=null;
    }else throw Error('Invalid GIF block.');
  }
  if(frames.length<=1)return null;
  return {w:u16(6),h:u16(8),frames,plays,blob(f){
    const prefix=bytes.slice(0,head),descriptor=bytes.slice(f.at,f.at+10);
    const dim=new DataView(prefix.buffer);dim.setUint16(6,f.w,true);dim.setUint16(8,f.h,true);
    descriptor.fill(0,1,5);
    return new Blob([prefix,...(f.control?[f.control]:[]),descriptor,bytes.subarray(f.at+10,f.end),new Uint8Array([0x3b])],{type:'image/gif'});
  }};
}

function compositedFrames(animation){
  const canvas=document.createElement('canvas');canvas.width=animation.w;canvas.height=animation.h;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  let prior,restore;
  function clear(x,y,w,h,background){
    ctx.clearRect(x,y,w,h);
    if(background){ctx.fillStyle=background;ctx.fillRect(x,y,w,h);}
  }
  return {count:animation.frames.length,plays:animation.plays,close(){canvas.width=canvas.height=0;},async read(i){
    const f=animation.frames[i],patch=await bitmapFromBlob(animation.blob(f));
    try{
      if(i===0)clear(0,0,canvas.width,canvas.height,f.background);
      else if(prior?.disposal===1)clear(prior.x,prior.y,prior.w,prior.h,prior.background);
      else if(prior?.disposal===2&&restore)ctx.putImageData(restore,prior.x,prior.y);
      restore=f.disposal===2?ctx.getImageData(f.x,f.y,f.w,f.h):null;
      if(f.replace)ctx.clearRect(f.x,f.y,f.w,f.h);
      ctx.drawImage(patch,f.x,f.y);prior=f;
      return {image:canvas,ms:f.ms||100};
    }finally{patch.close?.();}
  }};
}

async function openImageFile(file){
  const signature=new Uint8Array(await file.slice(0,12).arrayBuffer());
  const png=signature[0]===137&&String.fromCharCode(...signature.subarray(1,4))==='PNG';
  const gif=String.fromCharCode(...signature.subarray(0,3))==='GIF';
  if(png||gif){
    const data=await file.arrayBuffer(),type=png?'image/png':'image/gif';
    if(globalThis.ImageDecoder&&await ImageDecoder.isTypeSupported(type)){
      const codec=new ImageDecoder({data,type,preferAnimation:true});
      try{
        await codec.tracks.ready;
        const track=codec.tracks.selectedTrack;
        if(!track?.frameCount)throw Error('No complete image frames.');
        return {count:track.frameCount,plays:1+track.repetitionCount,close:()=>codec.close(),async read(index){
          const {image}=await codec.decode({frameIndex:index});
          return {image,ms:(image.duration??0)/1000||100};
        }};
      }catch{codec.close();}
    }
    const animation=(png?animatedPng:animatedGif)(new Uint8Array(data));
    if(animation)return compositedFrames(animation);
  }
  return {count:1,plays:1,close(){},async read(){return {image:await bitmapFromBlob(file),ms:Infinity};}};
}

