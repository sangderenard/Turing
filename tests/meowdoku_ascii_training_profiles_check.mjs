import assert from 'node:assert/strict';
import {launch} from './meowdoku_cdp.mjs';

const page=process.argv[2]??new URL('../examples/meowdoku/web/ascii-motion.html',import.meta.url).href;
const b=await launch({port:9511,width:420,height:900});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
try{
  await b.goto(page+'?demo=still');
  for(let i=0;i<200&&!await b.eval("document.querySelector('#share')?.disabled===false");i++)await sleep(100);
  const choices=await b.eval("[...profilePicker.options].map(x=>({name:x.text,value:x.value}))");
  assert.equal(choices.length,6);
  for(const mode of ['rgb','mono'])for(const choice of choices){
    await b.eval(`el('train').checked=false;profilePicker.value=${JSON.stringify(choice.value)};el('color-mode').value=${JSON.stringify(mode)};activateProfile();resize();el('train').checked=true;activateProfile();resize();`);
    for(let i=0;i<120&&!await b.eval("workerError||pipeline?.step>0");i++)await sleep(100);
    const result=await b.eval("({set:selectedProfile.glyphSet,mode:selectedProfile.colorMode,coarse:profile.glyphSet,train:adaptive,step:pipeline?.step??0,error:workerError,cell:el('cell').textContent})");
    console.log(JSON.stringify(result));
    assert.equal(result.set,choice.name.split(' · ')[0]);
    assert.equal(result.mode,mode);
    assert.equal(result.train,true);
    assert.equal(result.error,null);
    assert(result.step>0);
    if(mode==='mono')assert.equal(await b.eval("(()=>{const ids=activePass.snapshot().ids;for(let i=0;i<ids.length;i+=3)if(ids[i]!==ids[i+1]||ids[i]!==ids[i+2])return false;return true})()"),true);
  }
  assert.equal(await b.eval("!!document.querySelector('#copy-text')"),false);
  assert.equal(await b.eval("(()=>{el('train-budget').value='2';el('steady-share').value='8';el('burst-share').value='25';el('burst-after').value='1000';const q=new URL(settingsLink()).hash,p=new URLSearchParams(q.slice(1));return p.get('train')==='1'&&p.get('train-budget')==='2'&&p.get('steady-share')==='8'&&p.get('burst-share')==='25'&&p.get('burst-after')==='1000'})()"),true);
}finally{b.close();}
