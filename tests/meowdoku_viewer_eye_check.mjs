// Film light from a tripod camera and the viewer's eye that adapts to it (CPU only).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createViewerEye,meterImage,eyeError,EYE_MIDDLE_GREY,EYE_HIGHLIGHT_PERCENTILE,EYE_CLOSE_SECONDS,EYE_OPEN_SECONDS,EYE_DISPLAY_ADAPTATION_STOPS} from '../examples/meowdoku/web/viewer_eye.js';
import {dofParameters,filmIrradianceRatio} from '../examples/meowdoku/web/marble_studio_dof.js';
import {cameraWithLens} from '../examples/meowdoku/web/marble_lens_controls.js';
const close=(a,b,what,tol=1e-12)=>assert(Math.abs(a-b)<=tol*Math.max(1,Math.abs(b)),`${what}: ${a} != ${b}`);
const base={eye_m:[0,0,.07],target_m:[0,0,.18],focus_distance_m:.11,fov_degrees:18,aperture_radius_m:.002};

// Film light: pi a^2 / v^2. A 50 mm f/4 lens focused at 60 mm stands 300 mm from the film.
const lens=cameraWithLens(base,{key:'custom',focusMm:60,focalMm:50,fNumber:4});
close(filmIrradianceRatio(lens),Math.PI*.00625**2/.3**2,'film light at its own focus');
close(lens.film_irradiance_ratio,filmIrradianceRatio(lens),'resolver and Phong agree');
// Refocusing moves the lens: at 10 m it stands 50.25 mm out and the film gets (300/50.25)^2 more light.
close(filmIrradianceRatio(lens,10)/filmIrradianceRatio(lens),(.3/(.05*10/9.95))**2,'refocus brightens',1e-12);
assert.equal(filmIrradianceRatio({...lens,aperture_radius_m:0}),0,'no pupil, no light');
// Stopping down one stop halves the light.
const stopped=cameraWithLens(base,{key:'custom',focusMm:60,focalMm:50,fNumber:4*Math.SQRT2});
close(filmIrradianceRatio(stopped)/filmIrradianceRatio(lens),.5,'one stop');

// The Phong blur follows the lens too: refocusing scales the image by v'/v.
const p60=dofParameters(lens,{unitM:1,near:.001,far:100,height:1000});
const p10=dofParameters({...lens,focus_distance_m:10},{unitM:1,near:.001,far:100,height:1000});
close(p10.pixelScale/p60.pixelScale,(.05*10/9.95)/.3,'image scale follows v');
assert.throws(()=>dofParameters({...lens,focus_distance_m:.04},{unitM:1,near:.001,far:100,height:1000}),/cannot focus/);

// Metering: uniform mid-grey, a lit centre, clipping.
const image=(w,h,fn)=>{const a=new Uint8ClampedArray(w*h*4);for(let y=0;y<h;y++)for(let x=0;x<w;x++){const v=fn(x,y),i=(y*w+x)*4;a[i]=a[i+1]=a[i+2]=v;a[i+3]=255;}return a;};
const grey=meterImage(image(40,30,()=>118),40,30);
close(grey.centre,((118/255+.055)/1.055)**2.4,'sRGB 118 decodes to linear',1e-12);
assert.equal(grey.clipped,0);
const white=meterImage(image(40,30,()=>255),40,30);
assert.equal(white.clipped,1);assert.equal(white.highlight,1);
assert.throws(()=>meterImage(new Uint8ClampedArray(4),2,2),/Invalid image/);
// Too dark: open toward middle grey. Too bright and clipped: close, by more than the grey target asks.
close(eyeError({centre:EYE_MIDDLE_GREY/4,highlight:.2,clipped:0}),2,'two stops dark');
close(eyeError({centre:EYE_MIDDLE_GREY/4,highlight:.5,clipped:0}),1,'opening stops where highlights reach white');
close(eyeError({centre:EYE_MIDDLE_GREY,highlight:1,clipped:.1}),-Math.log2(.1/(1-EYE_HIGHLIGHT_PERCENTILE)),'clipping closes');
close(eyeError({centre:EYE_MIDDLE_GREY,highlight:.8,clipped:.1},0,20),0,'a 20 percent hot allowance keeps the room exposure');
close(eyeError({centre:EYE_MIDDLE_GREY,highlight:.8,clipped:.1},0,1),-Math.log2(10),'one percent hot allowance closes on the same flash');
const spots=image(10,10,(x,y)=>x===0?255:118);
assert.equal(meterImage(spots,10,10,1).highlight,1,'one percent hot quantile sees flash pixels');
assert.ok(meterImage(spots,10,10,20).highlight<1,'twenty percent hot quantile meters the room');
close(eyeError({centre:EYE_MIDDLE_GREY,highlight:.5,clipped:0},1),Math.min(1,1),'preference shifts the target');

// The eye starts adapted to the light it first receives, then moves at its own speed.
const eye=createViewerEye();
close(eye.gain(1e-4)*1e-4,1,'adapted start');
const dark={centre:EYE_MIDDLE_GREY/4,highlight:.1,clipped:0};
const opened=eye.adapt(dark,1);
close(opened,2*(1-Math.exp(-1/EYE_OPEN_SECONDS)),'opens slowly');
const before=eye.stops,closing=eye.adapt({centre:EYE_MIDDLE_GREY*4,highlight:.9,clipped:0},1);
close(closing,-2*(1-Math.exp(-1/EYE_CLOSE_SECONDS)),'closes quickly');
close(eye.stops,before+closing,'stops accumulate');
eye.adapting=false;assert.equal(eye.adapt(dark,1),0,'a held eye does not move');
// Settles at middle grey: repeated metering of a scene that responds to the gain.
const settle=createViewerEye(),radiance=.03;settle.gain(1);
for(let i=0;i<400;i++){const shown=radiance*2**settle.stops;settle.adapt({centre:shown,highlight:shown*2,clipped:0},.1);}
close(radiance*2**settle.stops,EYE_MIDDLE_GREY,'settles on middle grey within 40 s (ten opening time constants)',1e-4);
// A nearly black displayed frame cannot justify unbounded gain; the 8-bit meter
// cannot see below its first code value. The eye must still close when light returns.
const stranded=createViewerEye(),filmScale=2**-10.83;
stranded.gain(filmScale);
for(let i=0;i<40;i++){stranded.adapt({centre:1e-8,highlight:0,clipped:0},1);stranded.gain(filmScale);}
close(stranded.stops,10.83+EYE_DISPLAY_ADAPTATION_STOPS,'dark preview bounded');
assert.ok(Number.isFinite(stranded.gain(filmScale)),'display gain remains finite');
assert.ok(stranded.adapt({centre:.72,highlight:.9,clipped:0},1)<0,'eye closes when a lit view returns');

// Live rays: the eye presents W = 1/(film g), in eighth stops. Stopping down one stop doubles W (half the light).
const {eyeDisplayWhite}=await import('../examples/meowdoku/web/marble_live.js');
close(eyeDisplayWhite(1e-4,-Math.log2(1e-4*2)),2,'adapted white');
close(eyeDisplayWhite(.5e-4,-Math.log2(1e-4*2))/eyeDisplayWhite(1e-4,-Math.log2(1e-4*2)),2,'one stop less light, twice the white');
close(Math.log2(eyeDisplayWhite(1e-4,3.3))*8%1,0,'eighth-stop steps',1e-9);
assert.equal(eyeDisplayWhite(0,1),null);assert.equal(eyeDisplayWhite(1e-4,NaN),null);assert.equal(eyeDisplayWhite(1e-30,0),null);
assert.match(fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.html',import.meta.url),'utf8'),/<option value="eye" selected>Viewer's eye/);

// Studio carries the controls and runs the lens pass for light even with blur off.
const html=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.html',import.meta.url),'utf8');
for(const id of ['viewer-eye-adapting','viewer-eye-preference','viewer-eye-low-light','viewer-eye-hot-percent','viewer-eye-status','photo-extension-mm'])assert.equal(html.split(`id="${id}"`).length,2,id);
const studio=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.js',import.meta.url),'utf8');
assert.match(studio,/if\(!tableSetupPreview&&P&&interior&&studioDof\)try\{studioDof\.begin/);
assert.match(studio,/studioDof\.finish\(dofCamera,\{unitM:subject\.unitM,near:viewNear,far:viewFar,blur,gain:film\*eyeGain,/);
assert.match(studio,/studioDof\.lowLightRange\(viewerEyeHeld\?0:/);
const dof=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio_dof.js',import.meta.url),'utf8');
assert.equal(dof.split('return displayColor(lowLightRange(eyeCurve(c)));').length,3,'rectilinear and cube displays both compress low light');
const exported=fs.readFileSync(new URL('../examples/meowdoku/web_export.py',import.meta.url),'utf8');
assert.match(exported,/"viewer_eye\.js"/);
console.log('PASS film light pi a^2/v^2 at every focus, Phong refocus scale, eye metering, adaptation speeds, hold and middle-grey settling');
