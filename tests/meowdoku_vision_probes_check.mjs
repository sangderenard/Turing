// Gradient-probe calibration: frozen tumbling-E probes on a synthetic render (CPU only).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {studioEyeChartArtwork,validateStudioArtwork} from '../examples/meowdoku/web/marble_studio_grid.js';
import {studioEyeChartGobo} from '../examples/meowdoku/web/marble_studio_gobos.js';
import {qrCardToImage} from '../examples/meowdoku/web/marble_calibration_map.js';
import {readEyeChart,lumaReader,classifyOptotype,displayReshader,displayGradients,PROBE_TEMPLATES,encodeDisplay} from '../examples/meowdoku/web/marble_vision_probes.js';

const {artwork,reference}=studioEyeChartArtwork();
validateStudioArtwork(artwork,['black_matte_paint']);
assert.equal(reference.optotypes.length,40);
assert.equal(studioEyeChartGobo().artwork.rectangles.length,artwork.rectangles.length);
// The four templates are distinct, zero-mean, unit-norm matched filters.
for(const t of PROBE_TEMPLATES)assert(Math.abs(t.reduce((s,v)=>s+v,0))<1e-9);
for(const t of PROBE_TEMPLATES)assert(Math.abs(Math.hypot(...t)-Math.hypot(...PROBE_TEMPLATES[0]))<1e-9,"equal template energy");
assert.deepEqual(classifyOptotype(new Float64Array(64).fill(.5)),[.25,.25,.25,.25],'a flat patch is illegible');

// Render the card: card point (u,v) in [-.5,.5] -> pixel by a mild perspective, ink .025, paper .9.
const W=900,H=900,toPixel=(u,v)=>{const d=1+.08*u;return {x:W/2+(u*820)/d,y:H/2-(v*820)/d};};
const fromPixel=(x,y)=>{ // invert the map above
  const X=(x-W/2)/820,Y=-(y-H/2)/820,u=X/(1-.08*X);return [u,Y*(1+.08*u)];};
function render(exposure=1,blur=0){
  const lum=new Float64Array(W*H);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const [u,v]=fromPixel(x+.5,y+.5);let l=.3;
    if(Math.abs(u)<=.5&&Math.abs(v)<=.5){l=.9;for(const r of artwork.rectangles)if(Math.abs(u-r.x)<=r.width/2&&Math.abs(v-r.y)<=r.height/2){l=.025;break;}}
    lum[y*W+x]=l*exposure;
  }
  let img=lum;
  for(let pass=0;pass<blur;pass++){const out=new Float64Array(W*H);
    for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){let s=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)s+=img[(y+dy)*W+x+dx];out[y*W+x]=s/9;}img=out;}
  const data=new Uint8ClampedArray(W*H*4);
  for(let i=0;i<W*H;i++){const e=encodeDisplay(img[i]);data[4*i]=data[4*i+1]=data[4*i+2]=e;data[4*i+3]=255;}
  return {data,width:W,height:H};
}
const [l,b,r,t]=reference.qr.bounds,corners=[toPixel(l,t),toPixel(r,t),toPixel(r,b),toPixel(l,b)];
// The registration map reproduces the render's own card-to-pixel map.
const map=qrCardToImage(corners,reference.qr.bounds);
for(const [u,v] of [[0,0],[.3,-.4],[-.45,.1]]){const p=map(u,v),q=toPixel(u,v);assert(Math.hypot(p.x-q.x,p.y-q.y)<1e-6,'QR card map');}

const sharp=render(1,0),read=readEyeChart(lumaReader(sharp),corners,{quietZone:true});
assert.equal(read.readRows,8,`sharp chart reads every row (${read.legibility.map(v=>v.toFixed(2))})`);
assert(read.tone.errorStops<.3,`tone matches the authored ink/paper contrast (${read.tone.measuredStops.toFixed(2)} vs ${read.tone.authoredStops.toFixed(2)})`);
const soft=readEyeChart(lumaReader(render(1,30)),corners,{quietZone:true});
assert(soft.acuity<read.acuity&&soft.legibility[7]<read.legibility[7]&&soft.legibility[0]>=read.legibility[0]-1e-9,`defocus costs the smallest rows first (${soft.legibility.map(v=>v.toFixed(2))})`);
// The ideal observer reads every row across ordinary exposures; tone carries the exposure signal.
const crushed=readEyeChart(lumaReader(render(.0005,0)),corners,{quietZone:true});
assert(crushed.tone.errorStops>4,`crushed ink loses the authored contrast (${crushed.tone.measuredStops.toFixed(2)} stops)`);

// Reshading with unchanged parameters is the identity; a darker gain darkens.
const same=displayReshader({gainStops:0,weights:[0,0,0]},{gainStops:0,weights:[0,0,0]})(.2,.3,.4);
assert(same.every((v,i)=>Math.abs(v-[.2,.3,.4][i])<1e-9));
const darker=displayReshader({gainStops:0,weights:[0,0,0]},{gainStops:-1,weights:[0,0,0]})(.2,.3,.4);
assert(darker.every((v,i)=>Math.abs(v-[.1,.15,.2][i])<1e-6),'one stop down halves linear light');

// Display gradients. Studio's eye acts on the already-encoded frame, so on a crushed frame no
// display-side parameter can recover the ink: every arrow is zero (the fix is scene exposure).
// On a clipping frame the eye-gain arrow points down. Measuring changes nothing.
const eye={gainStops:0,weights:[0,0,0]};
assert(displayGradients(render(.0005,0),corners,eye,.25,{quietZone:true}).every(g=>Math.abs(g.gradient)<1e-3),'nothing display-side recovers crushed ink');
const grads=displayGradients(render(1.6,0),corners,eye,.25,{quietZone:true});
assert.equal(grads.length,4);
assert(grads[0].name==='eye gain'&&grads[0].gradient<0,`gain arrow points down on a clipping frame (${grads[0].gradient})`);
assert.deepEqual(eye,{gainStops:0,weights:[0,0,0]},'the probe tool only reads');
const exported=fs.readFileSync(new URL('../examples/meowdoku/web_export.py',import.meta.url),'utf8');
assert.match(exported,/"marble_vision_probes\.js"/,'published with the Studio');
console.log(`PASS vision probes: sharp chart reads ${read.readRows}/8 rows, defocus acuity ${soft.acuity.toFixed(2)}, crushed tone ${crushed.tone.measuredStops.toFixed(2)} stops; tone ${read.tone.measuredStops.toFixed(2)} stops; gain arrow ${grads[0].gradient.toFixed(2)} on a clipping frame`);
// The same chart registered from the symbol corners (BarcodeDetector's convention) reads the same.
{const [sl,sb,sr,st]=reference.qr.symbolBounds,symbol=[toPixel(sl,st),toPixel(sr,st),toPixel(sr,sb),toPixel(sl,sb)];
 const bySymbol=readEyeChart(lumaReader(sharp),symbol);
 assert(Math.abs(bySymbol.acuity-read.acuity)<1e-6,'symbol-corner registration matches quiet-zone registration');}
// Panel wiring: the controls it nudges exist, the page mounts it, both modules are published.
{const {SCENE_PROBE_CONTROLS}=await import('../examples/meowdoku/web/marble_vision_probe_panel.js');
 const html=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.html',import.meta.url),'utf8');
 for(const c of SCENE_PROBE_CONTROLS)assert.equal(html.split(`id="${c.id}"`).length,2,c.id);
 assert.equal(html.split('id="vision-probe-panel"').length,2);
 const studio=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.js',import.meta.url),'utf8');
 assert.match(studio,/mountVisionProbePanel\(document,\$\("vision-probe-panel"\),\{canvas,viewerEye,eyeCurve\}\)/);
 const exported=fs.readFileSync(new URL('../examples/meowdoku/web_export.py',import.meta.url),'utf8');
 assert.match(exported,/"marble_vision_probe_panel\.js"/);
 const gobos=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio_gobos.js',import.meta.url),'utf8');
 assert.match(gobos,/studio-gobo-add-eye-chart/);}
