import assert from 'node:assert/strict';
import {launch} from './meowdoku_cdp.mjs';

const fixtures={"GIF":{"base64":"R0lGODlhDAAIAIEAAAAAAP8KFAAAAAAAACH/C05FVFNDQVBFMi4wAwEBAAAh+QQFEgAAACwAAAAADAAIAAAIHgABCBxIUGCAgwEKDkSYUCEAhg4fIowIMaLFiwQDAgAh+QQJGAAAACwAAAEABwAFAIEAAAAAvm4AAAAAAAAIFAABCAxAMIBAAAUNDix4MGHDggEBACH5BAUeAAAALAAAAAAMAAgAgQAAAAAU/wAAAAAAAAgdAAEIHEiw4MAACAMYFJhQ4cKGCwFAfJgwokWLAQEAOw==","hashes":["d210357709d890890da31e97a7aabc0079adc5c3c502f98956a90ccebb36d7da","af2b4881c539777c928089f9e8f3ebb51549e87bd1c0bfd2a113540387407d1c","437660c72b530aeb192e193de06e2be3beced0be98f6725650715030c2a78faf"]},"PNG":{"base64":"iVBORw0KGgoAAAANSUhEUgAAAAwAAAAICAYAAADN5B7xAAAACGFjVEwAAAADAAAAAbnqilYAAAAaZmNUTAAAAAAAAAAMAAAACAAAAAAAAAAAALQD6AAAe9KbxAAAACJJREFUeJxjYCARMP7nEvmPIvDtDSM+DUyk2sA0+DTQHgAAPc4EChr0IdMAAAAaZmNUTAAAAAEAAAAHAAAABQAAAAAAAAABAPAD6AIB+G0/GQAAABtmZEFUAAAAAnicY2RABvvy/iNzmVAk0QCNJAEdCgI1/36xJQAAABpmY1RMAAAAAwAAAAoAAAAFAAAAAAAAAAEBLAPoAAGXv1+wAAAAHGZkQVQAAAAEeJxjZMAFRP7/R+Yy4VSIBgZQIQB0dgIchT+/4gAAAABJRU5ErkJggg==","hashes":["d210357709d890890da31e97a7aabc0079adc5c3c502f98956a90ccebb36d7da","af2b4881c539777c928089f9e8f3ebb51549e87bd1c0bfd2a113540387407d1c","a4b1c29ac8cdd66c95a73f62c5d225ba7092c0877ed9ecc400e0f88e18113b2f"]}};
const page=process.argv[2]??new URL('../examples/meowdoku/web/ascii-motion.html',import.meta.url).href;
const b=await launch({port:9367});
const wait=async expression=>{
  for(let i=0;i<200;i++){
    if(await b.eval(expression))return;
    await new Promise(ok=>setTimeout(ok,75));
  }
  throw Error(expression+' '+await b.eval("document.querySelector('#status')?.textContent")+' '+b.logs.join('\n'));
};
try{
  await b.goto(page);
  await wait("document.querySelector('#toggle')?.disabled===false");
  await b.eval("el('train').checked=true;el('train').dispatchEvent(new Event('change'))");
  await wait('pipeline!==null');
  await b.eval(`window.openFixture=(blob,name)=>{const dt=new DataTransfer();dt.items.add(new File([blob],name,{type:blob.type}));file.files=dt.files;file.dispatchEvent(new Event('change'));};
    detail.value='24';resize();
    window.seen=[];const originalDisplay=displayRaster;
    displayRaster=img=>{originalDisplay(img);if(still())seen.push([pipeline?.step??0,performance.now()]);};
    (async()=>{const c=document.createElement('canvas');c.width=71;c.height=53;const v=c.getContext('2d');
      for(let i=0;i<71;i++){v.fillStyle='rgb('+i*3+',100,'+(255-i*2)+')';v.fillRect(i,0,1,53);}
      openFixture(await new Promise(ok=>c.toBlob(ok)),'gradient.png');})()`);
  await wait("still()&&pipeline?.step>=4");
  assert.equal(await b.eval("el('pace').value"),'250');
  const events=await b.eval('seen.filter(e=>e[0]>0).slice(0,4)');
  assert.deepEqual(events.map(e=>e[0]),[1,2,3,4]);
  assert(events.slice(1).every((e,i)=>e[1]-events[i][1]>=245));
  await b.eval('pause.click()');
  const held=await b.eval('pipeline.step');
  await new Promise(ok=>setTimeout(ok,400));
  assert.equal(await b.eval('pipeline.step'),held);
  await b.eval("el('pace').value='0';pace();pause.click()");
  await wait('pipeline.finished&&pipeline.stats.visits.every(x=>x>0)');
  const still=await b.eval('({source:statusLine.textContent,step:pipeline.step,visits:pipeline.stats.visits})');
  const cleared=await b.eval(`(()=>{
    pause.click();
    el('decay').value='7.5';el('decay').dispatchEvent(new Event('input'));
    const source=imageFrame;window.previousPipeline=pipeline;
    el('clear-weights').click();
    return [pipeline===null,source===imageFrame,playing,el('decay-value').textContent,statusLine.textContent];
  })()`);
  assert.deepEqual(cleared,[true,true,false,'7.5%','gradient.png']);
  await wait('pipeline!==null&&pipeline!==previousPipeline');
  await new Promise(ok=>setTimeout(ok,350));
  assert(await b.eval('pipeline.fast.weights===null&&pipeline.step===0'));
  await b.eval('pause.click()');
  const ghost=await b.eval(`(()=>{
    const device=rasterDevice(),pixel=x=>new ImageData(new Uint8ClampedArray([x,0,0,255]),1,1);
    device.resetGhost();device.ghostFrame(pixel(200),'blend',.5);
    const mixed=device.ghostFrame(pixel(40),'blend',.5).data[0];
    device.resetGhost();device.ghostFrame(pixel(200),'lighten',.5);
    const lighter=device.ghostFrame(pixel(40),'lighten',.5).data[0];
    device.resetGhost();return [mixed,lighter];})()`);
  assert.deepEqual(ghost,[120,100]);
  const sizing=await b.eval(`(async()=>{
    const c=document.createElement('canvas');c.width=73;c.height=59;
    const context=c.getContext('2d');context.fillStyle='#fff';context.fillRect(0,0,c.width,c.height);
    openFixture(await new Promise(ok=>c.toBlob(ok)),'white.png');
    while(statusLine.textContent!=='white.png')await new Promise(ok=>setTimeout(ok,25));
    const pixels=ctx.getImageData(0,0,src.width,src.height).data;
    const grid=asciiGridShape(profile,24,73,5900),rect=dst.getBoundingClientRect();
    return [src.width%profile.w,src.height%profile.h,pixels.every(v=>v>=254),
      grid.width<24*profile.w,grid.height===48*profile.h,
      Math.round(rect.width*devicePixelRatio)%(dst.width/profile.w),
      Math.round(rect.height*devicePixelRatio)%(dst.height/profile.h)];
  })()`);
  assert.deepEqual(sizing,[0,0,true,true,true,0,0]);
  for(const [format,f] of Object.entries(fixtures)){
    const mime=format==='GIF'?'image/gif':'image/png',name=format==='GIF'?'moving.gif':'moving.apng';
    const results=await b.eval(`(async()=>{
      const blob=new Blob([bytes('${f.base64}')],{type:'${mime}'});
      const loops=[];
      for(const fallback of [false,true]){
        const saved=globalThis.ImageDecoder;if(fallback)globalThis.ImageDecoder=undefined;
        let source;
        try{
          source=await openImageFile(blob);const hashes=[],durations=[];
          for(let index=0;index<source.count;index++){
            const frame=await source.read(index),c=document.createElement('canvas');c.width=12;c.height=8;
            const ctx=c.getContext('2d');ctx.drawImage(frame.image,0,0);frame.image.close?.();durations.push(frame.ms);
            const digest=await crypto.subtle.digest('SHA-256',ctx.getImageData(0,0,12,8).data);
            hashes.push(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join(''));
          }
          loops.push({hashes,durations});
        }finally{source?.close();if(fallback)globalThis.ImageDecoder=saved;}
      }
      openFixture(blob,'${name}');return loops;})()`);
    for(const variant of results){
      assert.deepEqual(variant.hashes,f.hashes,format+' frame composition');
      assert.deepEqual(variant.durations,[180,240,300]);
    }
    await wait("imageSource?.count===3&&imageIndex===1&&statusLine.textContent==="+JSON.stringify(name));
    await wait('imageIndex===2');
  }
  await b.eval("picker.value='roll';changeSource()");
  assert(await b.eval("!imageSource&&!imageFrame&&el('pace-row').hidden"));
  for(const [id,material,width] of [['studio-phong-solids','black felt',480],['studio-jade-ruby-d20','jade',480],['studio-default-marble','marble',1280],['studio-stanford-bunny','Bunny',1280]]){
    assert(await b.eval(`[...picker.options].some(o=>o.value===${JSON.stringify(id)}&&o.text.includes(${JSON.stringify(material)}))`));
    await b.eval(`picker.value=${JSON.stringify(id)};picker.dispatchEvent(new Event('change'))`);
    await wait(`mode===${JSON.stringify(id)}&&video.currentSrc===recordings.get(mode).url&&video.currentTime>.15&&pipeline?.stats.frames>1`);
    assert(await b.eval('statusLine.textContent===recordings.get(mode).label&&video.videoWidth==='+width));
  }
  const share=await b.eval(`(async()=>{
    el('decay').value='31';el('persistence').value='42';
    Object.defineProperty(navigator,'share',{configurable:true,value:async({url})=>{window.sharedURL=url}});
    el('share').click();return window.sharedURL;
  })()`);
  await b.goto(share);
  await wait("document.querySelector('#share')?.disabled===false&&mode==='studio-stanford-bunny'&&video.videoWidth===1280");
  assert.equal(await b.eval('settingsLink()'),share);
  const local=new URL(share),params=new URLSearchParams(local.hash.slice(1));params.set('source','image');local.hash=params;
  await b.goto(local.href);await wait("document.querySelector('#share')?.disabled===false&&mode==='image'&&waitingForMedia");
  assert.equal(await b.eval("imageFile===undefined&&pause.disabled"),true);
  params.set('source','camera');local.hash=params;await b.goto(local.href);
  await wait("document.querySelector('#share')?.disabled===false&&mode==='camera'&&waitingForMedia");
  assert(await b.eval("!cameraStream&&!el('start-camera').hidden"));
  assert.deepEqual(b.logs.filter(v=>v.startsWith('EXCEPTION')),[]);
  console.log(JSON.stringify({still,steps:events.map(e=>e[0]),ghost,animations:['GIF','APNG']}));
}finally{b.close();}

