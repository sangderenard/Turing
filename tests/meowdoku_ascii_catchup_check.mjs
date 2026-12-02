import assert from 'node:assert/strict';
import {launch} from './meowdoku_cdp.mjs';

const page=process.argv[2]??new URL('../examples/meowdoku/web/ascii-motion.html',import.meta.url).href;
const browser=await launch({port:9525,width:960,height:800});
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
try{
  await browser.goto(page+'?demo=robot-plastic');
  for(let i=0;i<200&&!await browser.eval("document.querySelector('#share')?.disabled===false");i++)await sleep(100);
  assert.equal(await browser.eval("document.querySelector('#share')?.disabled"),false,browser.logs.join('\n'));
  await browser.eval("detail.value='192';detail.dispatchEvent(new Event('change'));el('burst-after').value='500';el('steady-share').value='0';el('burst-share').value='30';el('train-budget').value='1';setImpatience();pause.click()");
  await sleep(6000);
  const result=await browser.eval("({frames:pipeline?.stats.frames,attempts:pipeline?.stats.burstAttempts,productive:pipeline?.stats.bursts,empty:pipeline?.stats.emptyBursts,updates:pipeline?.stats.trainingUpdates,last:pipeline?.stats.lastBudget,error:workerError})");
  assert.equal(result.error,null);
  assert(result.frames>2,result);
  assert(result.attempts>0,result);
  assert(result.productive>0,result);
  assert(result.updates>0,result);
  assert.equal(result.productive+result.empty,result.attempts);
  assert.equal(result.last?.currentId,result.last?.id);
  console.log(result);
}finally{browser.close();}
