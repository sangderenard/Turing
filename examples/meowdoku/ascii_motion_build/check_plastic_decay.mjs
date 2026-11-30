// Exercise the shipped worker, its trained heads, and the WASM update chain.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

const html=await readFile(process.argv[2]??new URL('../web/ascii-motion.html',import.meta.url),'utf8');
const profile=JSON.parse(/^const model=(.*);$/m.exec(html)[1]).profiles.find(p=>p.refiner);
const worker=JSON.parse(/^const siteWorkerSource=(.*);$/m.exec(html)[1]);
const bindings=html.slice(html.indexOf('const decodeAscii='),html.indexOf('async function instantiateAsciiPass('));
const exercise=new Function('assert','profile','self',bindings+'\n'+worker+`
return (async()=>{
  const info={spec:profile.refiner,groups:profile.ramp.length,normalized:profile.normalizedBytes,fast:profile};
  await initialize(info);
  const set=profile.refiner.plastic.kernels;
  assert.equal(new Set(tiers.map(t=>set[t].wasm)).size,3);
  for(const tier of tiers){
    const kernel=models[tier];
    assert.equal(kernel.out.BYTES_PER_ELEMENT,8);
    // Hold input and decoder fixed and change only the site's own eight weights.
    if(tier==='plastic'){
      kernel.v[0].fill(0);kernel.v[2].set(banks[0].decoder);kernel.v[3].set(banks[0].bias);
    }else{
      const head=bindSiteHead(kernel,models[tier+'_encoder'],decodeWeights(info.spec.plastic.synthesis));
      const enc=tier==='fast'?profile.encoder:info.spec.encoder,dec=tier==='fast'?profile.decoder:info.spec.decoder;
      const bias=tier==='fast'?profile.bias:info.spec.bias, count=tier==='fast'?info.groups:info.spec.slots;
      head.bind([decodeWeights(enc).subarray(0,kernel.v[3].length),decodeWeights(dec).subarray(0,kernel.v[4].length)],
        decodeWeights(bias).subarray(0,count));
      kernel.v[0].fill(.5);
    }
    const choices=new Set();
    for(const value of [-2,0,2]){
      kernel.v[1].fill(0);kernel.v[1][0]=value;kernel.run();choices.add(Number(kernel.out[0]));
    }
    assert(choices.size>1,tier+' forward must read its live weights');
  }
  const n=69, groups=new Uint8Array(n), packed=Uint8Array.from({length:n*40},(_,i)=>(37*i+13)%255);
  const frame={id:1,width:115,height:8,groups,packed};begin(frame);
  const seeds=Float64Array.from(state.weights[0],(_,i)=>(i%19-9)/10);
  for(const weights of state.weights)weights.set(seeds);
  state.activity.fill(.375);state.settled.fill(1);
  begin({...frame,id:2});
  for(const weights of state.weights)assert.deepEqual(weights,seeds.map(x=>.995*x));
  assert(state.activity.every(a=>a===.375));
  for(const percent of [0,50,100]){
    for(const weights of state.weights)weights.set(seeds);
    await self.onmessage({data:{type:'decayRate',percent}});
    decay();
    for(const weights of state.weights)assert.deepEqual(weights,seeds.map(x=>(1-percent*.01)*x));
    assert(state.activity.every(a=>a===.375));
  }
  await self.onmessage({data:{type:'decayRate',percent:.5}});
  const local=models.tier_correction;
  assert.equal(local.v.length,4); // target, actual glyph, connection mask, output
  local.v[0].fill(.75);local.v[1].fill(.25);local.v[2].fill(1);local.run();
  assert(local.out.every(d=>d===.25));

  // Force service order with prior service counts. A plastic correction must
  // reach the other tiers in the same step, even when neither had a direct visit.
  for(let selected=0;selected<3;selected++){
    for(const weights of state.weights)weights.fill(0);
    state.service.fill(1e12);state.service[selected]=0;
    state.target.set([.2,-.4,.6,.1,-.3,.9,.7,-.8],0);
    state.targetValid[0]=1;plasticForward([0],banks[groups[0]]);
    const before=state.visits.slice(), glyph=[banks[groups[0]].ids[0],state.refined[0],state.best[0]][selected];
    assert(train([0])); assert.equal(state.visits[selected],before[selected]+1);
    const direct=state.weights[selected].subarray(0,8);
    assert(direct.some(x=>x!==0));
    for(let k=0;k<8;k++){
      if(selected!==2||direct[k]!==0)assert.equal(direct[k],.5*(state.target[k]-centers[glyph*8+k]));
      let delta=direct[k];
      for(let parent=selected-1;parent>=0;parent--){delta*=.1;assert.equal(state.weights[parent][k],delta);}
      for(let child=selected+1;child<3;child++)assert.equal(state.weights[child][k],0);
    }
  }
  const choose=models.tier_choose, visits=[0,0,0];
  choose.v[0].set([1,2,4]);
  for(let i=0;i<70;i++){
    choose.v[1].set(visits);choose.run();visits[Number(choose.out[0])]++;
  }
  assert.deepEqual(visits,[10,20,40]);
  state.settled.fill(0);begin({...frame,id:3});
  const before=state.visits.slice();
  work(3,performance.timeOrigin+performance.now()-1);assert.deepEqual(state.visits,before);
  for(let i=0;i<100&&!completed;i++)work(3,Infinity);
  assert(completed);
  return {heads:tiers,visits,feedback:[1,.1,.1*.1],trained:state.visits};
})()`);
console.log(await exercise(assert,profile,{postMessage(){}}));
