// Read the native T3 screen pages carried by a completed Studio photo.
// Values are forward amplitude magnitudes, not irradiance or camera RGB.
import {parseNpz} from './npz.js';

const DIGEST=/^[0-9a-f]{64}$/;
const FILE=/^uv-footprints(?:-slice-[0-9]{3})?\.npz$/;
const PART=/^[a-z0-9-]{1,40}$/;
export const MAX_STUDIO_UV_BYTES=32*1024*1024;

export function validateStudioUvReceipt(receipt){
  if(!receipt||typeof receipt!=='object'||!FILE.test(receipt.file)||
      receipt.resolution!==256||!Array.isArray(receipt.parts)||
      !receipt.parts.length||receipt.parts.length>32||
      receipt.parts.some(part=>typeof part!=='string'||!PART.test(part))||
      new Set(receipt.parts).size!==receipt.parts.length||
      (receipt.populations!==undefined&&(!Number.isSafeInteger(receipt.populations)||receipt.populations<1)))
    throw new Error('Invalid native Studio UV footprint receipt');
  return {file:receipt.file,parts:[...receipt.parts],resolution:256,
    ...(receipt.populations===undefined?{}:{populations:receipt.populations})};
}

const typed=(array,shape,name)=>{
  if(array?.dtype!=='<f4'||JSON.stringify(array.shape)!==JSON.stringify(shape)||
      array.data?.length!==shape.reduce((a,b)=>a*b,1)||
      !array.data.every(Number.isFinite))
    throw new Error(`Invalid native Studio UV ${name}`);
  return array.data;
};

export async function decodeStudioUvFootprints(buffer,receipt){
  const meta=validateStudioUvReceipt(receipt);
  if(!(buffer instanceof ArrayBuffer)||buffer.byteLength<1||buffer.byteLength>MAX_STUDIO_UV_BYTES)
    throw new Error('Native Studio UV archive exceeds its byte limit');
  const arrays=await parseNpz(buffer,['forward_mag','hit_count','wavelengths_nm','rgb_weights','populations']);
  const count=meta.parts.length,res=meta.resolution;
  const forward=typed(arrays.get('forward_mag'),[count,3,res,res],'forward magnitude');
  const hits=typed(arrays.get('hit_count'),[count,res,res],'hit counts');
  const wavelengths=typed(arrays.get('wavelengths_nm'),[3],'wavelengths');
  const weights=typed(arrays.get('rgb_weights'),[3,3],'display weights');
  if(wavelengths.some((value,i)=>Math.abs(value-[450,550,650][i])>1e-3)||
      forward.some(value=>value<0)||hits.some(value=>value<0))
    throw new Error('Native Studio UV page differs from fixed:3 transport');
  const populations=arrays.get('populations');
  if(meta.populations!==undefined&&(
      populations?.dtype!=='<i8'||populations.shape?.length!==0||
      populations.data?.[0]!==BigInt(meta.populations)))
    throw new Error('Native Studio UV population receipt differs from the archive');
  const page=res*res;
  return {receipt:meta,wavelengths_nm:[...wavelengths],rgb_weights:new Float32Array(weights),
    surfaces:new Map(meta.parts.map((part,i)=>[part,{
      forward_mag:forward.slice(i*3*page,(i+1)*3*page),
      hit_count:hits.slice(i*page,(i+1)*page)}]))};
}

// Two existing Pluck texture-stack layers for a diagnostic gobo preview.
// The page is amplitude magnitude, so its peak sets a display scale only;
// this is neither calibrated irradiance nor a second optical transport.
export function studioUvPreviewPixels(decoded,part){
  const surface=decoded?.surfaces?.get(part),weights=decoded?.rgb_weights;
  const res=decoded?.receipt?.resolution,page=res*res;
  if(!surface||res!==256||weights?.length!==9||surface.forward_mag?.length!==3*page)
    throw new Error('Native Studio UV preview lacks its declared screen page');
  const amplitude=surface.forward_mag,emit=new Uint8Array(4*page),color=new Uint8Array(4*page);
  let peak=0;
  for(let i=0;i<page;i++)for(let c=0;c<3;c++){
    const value=amplitude[i]*weights[c]+amplitude[page+i]*weights[3+c]+amplitude[2*page+i]*weights[6+c];
    peak=Math.max(peak,value);
  }
  for(let i=0;i<page;i++){
    const rgb=[0,1,2].map(c=>amplitude[i]*weights[c]+amplitude[page+i]*weights[3+c]+amplitude[2*page+i]*weights[6+c]);
    const local=Math.max(...rgb),mask=peak>0?Math.sqrt(Math.min(1,local/peak)):0,b=4*i;
    emit[b+1]=Math.round(255*mask);emit[b+2]=128;emit[b+3]=255;
    for(let c=0;c<3;c++)color[b+c]=local>0?Math.round(255*rgb[c]/local):0;
    color[b+3]=Math.round(255*mask);
  }
  return {resolution:res,emit,color,peakAmplitude:peak};
}

export async function fetchStudioUvFootprints(digest,receipt,fetchImpl=fetch){
  const meta=validateStudioUvReceipt(receipt);
  if(typeof digest!=='string'||!DIGEST.test(digest))throw new Error('Invalid Studio photo digest');
  const response=await fetchImpl(`/api/marble_photo/hdr?digest=${digest}&name=${encodeURIComponent(meta.file)}`,{cache:'no-store'});
  if(!response.ok)throw new Error(`Native Studio UV archive HTTP ${response.status}`);
  const length=Number(response.headers?.get('Content-Length'));
  if(Number.isFinite(length)&&length>MAX_STUDIO_UV_BYTES)
    throw new Error('Native Studio UV archive exceeds its byte limit');
  return decodeStudioUvFootprints(await response.arrayBuffer(),meta);
}
