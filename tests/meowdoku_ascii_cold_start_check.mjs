import assert from 'node:assert/strict';
import {launch} from './meowdoku_cdp.mjs';

const page=process.argv[2]??new URL('../examples/meowdoku/web/ascii-motion.html',import.meta.url).href;
const b=await launch({port:9521,width:620,height:840});
const wait=async expression=>{
  for(let i=0;i<200;i++){
    if(await b.eval(expression))return;
    await new Promise(r=>setTimeout(r,100));
  }
  throw Error(expression+' '+await b.eval("document.querySelector('#status')?.textContent")+' '+b.logs.join('\n'));
};
try{
  await b.goto(page+'?demo=still');
  await wait("document.querySelector('#share')?.disabled===false");
  await b.eval("pause.click();const spec=model.adaptive['mono:Original'];spec.fast.encoder=spec.fast.decoder=spec.fast.bias=spec.encoder=spec.decoder=spec.bias='';profilePicker.value=String(model.profiles.findIndex(p=>p.glyphSet==='Original'&&p.colorMode==='rgb'));el('color-mode').value='mono';el('cold-start').click()");
  await wait('pipeline!==null');
  assert.equal(await b.eval("el('train').checked"),true);
  const blank=await b.eval("(()=>{const spec=model.adaptive['mono:Original'].cold,decoder=decodeWeights(spec.decoder),pixels=out.getImageData(0,0,dst.width,dst.height).data;return {zero:decoder.every(x=>x===0),black:pixels.every(x=>x===0),updates:pipeline.stats.coldUpdates,share:new URLSearchParams(new URL(settingsLink()).hash.slice(1)).get('cold')}})()");
  assert.deepEqual(blank,{zero:true,black:true,updates:0,share:'1'});
  await b.eval("el('pace').value='0';pace();pause.click()");
  await wait('pipeline?.stats.coldUpdates>=1&&pipeline?.step>=1');
  const advanced=await b.eval("({updates:pipeline.stats.coldUpdates,step:pipeline.step,visits:pipeline.stats.visits.slice(),magnitude:pipeline.stats.coldMagnitude})");
  assert(advanced.visits.some(x=>x>0));
  assert(advanced.magnitude>0);
  await b.eval("pause.click();el('clear-weights').click()");
  await wait('pipeline!==null&&pipeline.stats.coldUpdates===0');
  const reset=await b.eval("({updates:pipeline.stats.coldUpdates,black:out.getImageData(0,0,dst.width,dst.height).data.every(x=>x===0)})");
  assert.deepEqual(reset,{updates:0,black:true});
  await b.eval("pause.click()");
  for(const mode of ['rgb','mono'])for(const set of ['Original','Blocks','Detailed','Printable ASCII','Reversible ink','Extended refiner']){
    await b.eval(`profilePicker.value=String(model.profiles.findIndex(p=>p.glyphSet===${JSON.stringify(set)}&&p.colorMode==='rgb'));el('color-mode').value=${JSON.stringify(mode)};activateProfile();resize()`);
    await wait('workerError||pipeline?.stats.coldUpdates>0');
    assert.equal(await b.eval('workerError'),null);
    assert.equal(await b.eval('pipeline.stats.coldUpdates>0'),true);
    assert.equal(await b.eval('pipeline.stats.coldMagnitude>0'),true);
  }
  console.log({blank,advanced,reset});
}finally{b.close();}
