import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const source=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.js',import.meta.url),'utf8');
const start=source.indexOf('let photoSceneCacheKey='),end=source.indexOf('\nlet responseSourcesRequested',start);
assert(start>=0&&end>start);
const calls=[];
const context=vm.createContext({
  studioMarbleInWorld:()=>true,
  studioBuilderOptions:(channel,saved)=>({lighting:{channel},subject:{saved},geometrySubject:{},
    materials:{pbr:{data:[]}},importedScene:null}),
  shopEmissionProfiles:{records:[]},lightField:null,studioSceneRevision:1,
  studioLighting:{strengths:{getSolo:channel=>channel}},
  buildStudioPhotoFixtures:options=>{calls.push(options);return {channel:options.lighting.channel};},
  opticalControls:null,OBJECT_CENTER:[0,0,0],
});
vm.runInContext(source.slice(start,end).replace('export function','function'),context);
assert.equal(vm.runInContext("sceneForPhoto(true,{channel:'studio'}).channel",context),'studio');
assert.equal(calls[0].includeOpticsReceiverCandidates,true);
assert.equal(calls[0].solo,'studio');
assert.equal(vm.runInContext("sceneForPhoto(true,{channel:'exposure'}).channel",context),'exposure');
assert.equal(calls.length,2,'Room B and Exposure A have distinct fixture caches');
console.log('Live rays select the displayed Studio profile and its laser receiver identities PASS');
