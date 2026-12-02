import assert from 'node:assert/strict';
import {launch} from './meowdoku_cdp.mjs';

// Keep the camera and lights fixed. Track the same white pixels as exposure drops.
async function measure() {
  const el=id=>document.getElementById(id);
  const nextFrame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
  for(let i=0;i<300&&el('phong-capture-start')?.disabled!==false;i++)await nextFrame();
  const slider=el('phong-exposure'), canvas=el('view');
  const sample=document.createElement('canvas');
  sample.width=128;sample.height=128;
  const ctx=sample.getContext('2d',{willReadFrequently:true});
  const gl=canvas.getContext('webgl2');
  async function at(ev){
    slider.value=ev;slider.dispatchEvent(new Event('input',{bubbles:true}));
    await nextFrame();await nextFrame();
    const program=gl.getParameter(gl.CURRENT_PROGRAM);
    const gain=gl.getUniform(program,gl.getUniformLocation(program,'uExposure'));
    ctx.drawImage(canvas,0,0,sample.width,sample.height);
    return {gain,rgba:ctx.getImageData(0,0,sample.width,sample.height).data};
  }
  const bright=await at(6),neutral=await at(0),low=await at(-4);
  let white=0,recovered=0;
  const tones=new Set();
  for(let i=0;i<bright.rgba.length;i+=4){
    if(Math.min(...bright.rgba.subarray(i,i+3))<250)continue;
    white++;
    if(low.rgba[i]<245&&low.rgba[i]<=neutral.rgba[i]){
      recovered++;tones.add(low.rgba[i]);
    }
  }
  return {gains:[bright.gain,neutral.gain,low.gain],white,recovered,tones:tones.size};
}
const browser=await launch({port:9395,width:1000,height:600});
try{
  await browser.goto(process.argv[2]);
  const result=await browser.eval('('+measure.toString()+')()');
  console.log(result);
  assert.deepEqual(result.gains,[64,1,1/16]);
  assert(result.recovered>100&&result.tones>8,'Lower exposure should reveal gradation in overlit pixels.');
}finally{browser.close();}
