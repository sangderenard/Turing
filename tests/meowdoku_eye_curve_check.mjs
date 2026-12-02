// The viewer eye's normal (log-average) and the curve it learns (2026-12-02). CPU only.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {meterImage,eyeError,createEyeCurve,eyeCurveStops,EYE_MIDDLE_GREY,EYE_CURVE_TARGETS,EYE_CURVE_LIMIT,EYE_CURVE_CENTRES} from '../examples/meowdoku/web/viewer_eye.js';

const encode=l=>Math.round(255*Math.min(1,l<=.0031308?12.92*l:1.055*l**(1/2.4)-.055));
const image=(w,h,fn)=>{const a=new Uint8ClampedArray(w*h*4);for(let y=0;y<h;y++)for(let x=0;x<w;x++){const v=encode(fn(x,y)),i=(y*w+x)*4;a[i]=a[i+1]=a[i+2]=v;a[i+3]=255;}return a;};

// Eye normal: half the frame at grey/4, half at 4*grey. The arithmetic mean is dragged up by the
// bright half (~2.1 x grey); the log-average sits at grey, where the eye should be.
const split=meterImage(image(64,48,x=>x<32?EYE_MIDDLE_GREY/4:EYE_MIDDLE_GREY*4),64,48);
assert(split.centre>2*EYE_MIDDLE_GREY,'arithmetic mean is pulled up by the highlights');
assert(Math.abs(Math.log2(split.logAverage/EYE_MIDDLE_GREY))<.1,`log-average at grey (${split.logAverage})`);
assert(Math.abs(eyeError({...split,highlight:.5,clipped:0}))<.1,'the eye holds a balanced scene');
assert(Math.abs(eyeError({centre:EYE_MIDDLE_GREY/4,highlight:.2,clipped:0})-2)<1e-12,'meters without a log-average keep the old normal');

// The curve never inverts and stays within its bounds.
for(const w of [[1,1,1],[-1,-1,-1],[1,-1,1],[-1,1,-1]])
  for(let x=-10;x<6;x+=.01)assert(eyeCurveStops(x+.01,w)>eyeCurveStops(x,w),`monotone at ${x} for ${w}`);

// Closed loop: a scene whose deep shadows sit 6 stops under grey and highlights clip at white.
// The displayed image is the scene through the current curve; the curve learns from it.
const sceneStops=[...Array(48*32)].map((_,i)=>i%3===0?-6:i%3===1?0:2.7);
const curve=createEyeCurve();
for(let t=0;t<600;t++){
  const shown=meterImage(image(48,32,(x,y)=>{const s=sceneStops[y*48+x];return EYE_MIDDLE_GREY*2**eyeCurveStops(s,curve.weights);}),48,32);
  curve.learn(shown,.5);
}
const [darks,mids,highs]=curve.weights;
assert(darks>.3,`shadows lifted (${darks})`);
assert(highs<0,`highlights pulled under white (${highs})`);
assert(Math.abs(mids)<.2,`mids stay near grey (${mids})`);
assert(curve.weights.every(w=>Math.abs(w)<=EYE_CURVE_LIMIT),'bounded');
assert(eyeCurveStops(-6,curve.weights)>-6,'deep shadows are now brighter');
// Learning is slow: one second moves a unit only a small part of its way.
const fresh=createEyeCurve(),one=fresh.learn(meterImage(image(48,32,(x,y)=>EYE_MIDDLE_GREY*2**sceneStops[y*48+x]),48,32),1);
assert(Math.abs(one[0])<.2,`slow (${one[0]})`);
fresh.learning=false;assert.deepEqual(fresh.learn(split,1),[0,0,0],'a held curve does not learn');
fresh.reset();assert.deepEqual(fresh.weights,[0,0,0]);
assert.deepEqual(EYE_CURVE_CENTRES,[-4,0,2]);assert.equal(EYE_CURVE_TARGETS.length,3);

// Wiring: the page control, the shader curve and the Studio setter.
const html=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.html',import.meta.url),'utf8');
assert.equal(html.split('id="viewer-eye-curve"').length,2);
const dof=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio_dof.js',import.meta.url),'utf8');
assert.equal(dof.split('displayColor(eyeCurve(').length-1,4,'both lens shaders apply the curve on both paths');
const studio=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.js',import.meta.url),'utf8');
assert.match(studio,/studioDof\.eyeCurve\(eyeCurve\.learning\?eyeCurve\.weights:\[0,0,0\]\)/);
console.log(`PASS eye normal is the log-average; curve monotone, bounded, slow, and learned darks ${darks.toFixed(2)} mids ${mids.toFixed(2)} highs ${highs.toFixed(2)} on a high-contrast scene`);
