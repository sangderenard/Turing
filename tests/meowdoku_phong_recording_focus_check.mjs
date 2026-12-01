import assert from 'node:assert/strict';
import {launch} from './meowdoku_cdp.mjs';

// Check the actual WebGL uniform at the point where the recorder copies pixels.
const browser=await launch({port:9394,width:1000,height:600});
try{
  await browser.goto(process.argv[2]);
  const result=await browser.eval(`(async()=>{
    const el=id=>document.getElementById(id),sleep=ms=>new Promise(r=>setTimeout(r,ms));
    for(let i=0;i<200&&el('phong-capture-start').disabled;i++)await sleep(100);
    const {startStudioPhongRecording}=await import('./marble_studio.js');
    const gl=el('view').getContext('webgl2'),locations=new WeakSet(),samples=[];
    const lookup=gl.getUniformLocation.bind(gl),upload=gl.uniform4f.bind(gl);
    let actual,expected;
    gl.getUniformLocation=(p,name)=>{const u=lookup(p,name);if(u&&name==='uOptics')locations.add(u);return u;};
    gl.uniform4f=(loc,a,b,c,d)=>{if(locations.has(loc))actual=[b,c];return upload(loc,a,b,c,d);};
    const draw=CanvasRenderingContext2D.prototype.drawImage;
    CanvasRenderingContext2D.prototype.drawImage=function(source,...args){
      if(expected&&source===el('view'))samples.push({expected,actual});
      return draw.call(this,source,...args);
    };
    try{
      const result=startStudioPhongRecording({fps:24,lensForFrame:({frameIndex,camera,view})=>{
        const focus=[.022,.033,.045][frameIndex%3],pupil=[0,.0005,.0008][frameIndex%3];
        const point=camera.eye_m.map((x,i)=>x-view[i*4+2]*focus);
        const pixelScale=el('view').height/(2*Math.tan(camera.fov_degrees*Math.PI/360));
        expected=[focus,pupil*pixelScale];
        return {focus_distance_m:focus,focus_target_m:point,aperture_radius_m:pupil};
      }});
      result.catch(()=>{});
      const start=performance.now();
      for(let i=0;i<200&&(samples.length<24||performance.now()-start<4500);i++)await Promise.race([sleep(100),result]);
      el('phong-capture-stop').click();
      const {blob}=await result;return {samples,bytes:blob.size};
    }finally{gl.getUniformLocation=lookup;gl.uniform4f=upload;CanvasRenderingContext2D.prototype.drawImage=draw;}
  })()`);
  assert(result.bytes>0);
  assert(result.samples.length>=9);
  for(const {actual,expected} of result.samples)assert.deepEqual(actual,expected);
  assert.equal(new Set(result.samples.map(s=>s.actual[0])).size,3);
  console.log(result.samples.length,'completed canvas copies matched their requested focus and aperture at the GPU;',result.bytes,'encoded bytes.');
}finally{browser.close();}
