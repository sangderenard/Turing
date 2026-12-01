import assert from 'node:assert/strict';
import {createPhongCapture} from '../examples/meowdoku/web/marble_phong_capture.js';

// A blocked encoder must hold the real capture frame promise; stopping must
// wait for that frame before finalizing. This catches silent frame loss/races.
const canvas={width:64,height:64},events=[];
let release,artifact;
const capture=createPhongCapture({canvas,Recorder:null,
  makeCanvas:()=>({width:64,height:64,getContext:()=>({drawImage(){}})}),
  frameEncoder:async()=>({
    async add(index){events.push(['add',index]);await new Promise(resolve=>release=resolve);events.push(['encoded',index]);},
    async finish(){events.push(['finish']);return {blob:new Blob(['video'],{type:'video/webm'}),
      encodedFrames:1,encodedFrameCountVerified:true,captureMode:'webcodecs-explicit-frames'};},
    async cancel(){events.push(['cancel']);},
  }),onArtifact:value=>artifact=value});
const done=capture.start({fps:24,lockstep:true});
let completed=false;
const frame=capture.frame({step:12,modelSeconds:1/60}).then(()=>completed=true);
await new Promise(resolve=>setImmediate(resolve));
assert.equal(completed,false);
const stopping=capture.stop();
await new Promise(resolve=>setImmediate(resolve));
assert.deepEqual(events,[['add',0]]);
release();await frame;await stopping;await done;
assert.deepEqual(events,[['add',0],['encoded',0],['finish']]);
assert.equal(artifact.encodedFrameCountVerified,true);
assert.equal(artifact.encodedFrames,artifact.frames);
assert.equal(artifact.frameLog[0].step,12);
assert.equal(artifact.nominalPlaybackSeconds,1/24);
capture.dispose();
console.log('Studio frame encoder backpressure and stop ordering passed');
