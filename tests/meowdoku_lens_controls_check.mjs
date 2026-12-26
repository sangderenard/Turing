import assert from 'node:assert/strict';
import fs from 'node:fs';
import {cameraWithLens,cameraFocusDiagnostic,createStudioLensControls,fovFromFocal,focalFromFov,focusStepMm} from '../examples/meowdoku/web/marble_lens_controls.js';
import {validatePhotoFocus,packMarblePhoto} from '../examples/meowdoku/web/marble_photo.js';
import {cameraBack,cameraWithBack} from '../examples/meowdoku/web/marble_camera_back.js';
const all=JSON.parse(fs.readFileSync(new URL('../examples/meowdoku/lens_contract_catalog.json',import.meta.url)));
const profiles=all.contracts.filter(c=>c.kind==='authored-thin-profile');
const references=all.contracts.filter(c=>c.kind!=='authored-thin-profile');
const catalog={schema:'studio-lens-catalog-v1',profiles,references};
const base={eye_m:[0,0,.07],target_m:[0,0,.18],focus_distance_m:.11,fov_degrees:18,aperture_radius_m:.002};
// Tripod camera: a thin lens focuses only beyond its focal length, and the field follows v = f u/(u - f).
const custom={key:'custom',focusMm:60,focalMm:50,fNumber:4};
const derived=cameraWithLens(base,custom,profiles);
assert.equal(derived.focus_distance_m,.06);assert.equal(derived.aperture_radius_m,.00625);
assert(Math.abs(derived.image_distance_m-.3)<1e-15);
assert(Math.abs(Math.tan(derived.fov_degrees*Math.PI/360)-.024/(2*.3))<1e-15);
assert(Math.abs(derived.working_f_number-24)<1e-12,'At magnification 5 the working aperture is f/4 x 6 = f/24');
assert.deepEqual(derived.eye_m,base.eye_m);assert.deepEqual(derived.target_m,base.target_m);
for(const mm of [50.001,60,190])assert.doesNotThrow(()=>validatePhotoFocus(cameraWithLens(base,{...custom,focusMm:mm},profiles)));
for(const mm of [1,5,49.9,50])assert.throws(()=>cameraWithLens(base,{...custom,focusMm:mm},profiles),/cannot focus at/);
for(const change of [{focusMm:.9},{focusMm:NaN},{focalMm:300},{fNumber:.9},{key:'gullstrand_eye'}])
  assert.throws(()=>cameraWithLens(base,{...custom,...change},profiles));
const macro=profiles.find(p=>p.key.toLowerCase().includes('macro'));
assert.throws(()=>cameraWithLens(base,{...custom,key:macro.key},profiles),/Profile focus/);
const valid=cameraWithLens(base,{...custom,key:macro.key,focusMm:230},profiles);
assert.equal(valid.lens_selection.source_sha256,macro.source_sha256);
assert(Math.abs(focalFromFov(fovFromFocal(.05))-.05)<1e-14);
const bytes=packMarblePhoto({interior:[],glass:[]},'a'.repeat(64),{camera:valid});
const view=new DataView(bytes),wire=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,16,view.getUint32(4,true))));
assert.deepEqual(wire.camera.lens_selection,valid.lens_selection);
// Extension tubes or bellows add lens-to-film distance: v runs from f+e (the lens at infinity) to its
// own close limit plus e. The focus range moves closer and far focus is lost.
{const extended={...custom,extensionMm:25};
 const near=cameraWithLens(base,{...extended,focusMm:100},profiles);
 assert.equal(near.lens_extension_m,.025);assert(Math.abs(near.image_distance_m-.1)<1e-15);
 assert.throws(()=>cameraWithLens(base,{...extended,focusMm:200},profiles),/cannot focus farther than 150\.00 mm/);
 assert.throws(()=>cameraWithLens(base,{...custom,extensionMm:-1},profiles),/extension/);
 // The macro profile's own travel ends at 230 mm (v = 63.9 mm); 25 mm of tubes reach v = 88.9 mm, focus 112.6 mm.
 const vMax=.05*.23/(.23-.05)+.025,nearestM=.05*vMax/(vMax-.05);
 const close=cameraWithLens(base,{...extended,key:macro.key,focusMm:nearestM*1000},profiles);
 assert(Math.abs(close.image_distance_m-vMax)<1e-12);
 assert.throws(()=>cameraWithLens(base,{...extended,key:macro.key,focusMm:nearestM*1000-1},profiles),/Focus with this extension/);
 assert.throws(()=>cameraWithLens(base,{...extended,key:macro.key,focusMm:230},profiles),/Focus with this extension/);
 // Zero extension and rectilinear are stated, never left out: a live update changes only the fields it names.
 const plain=cameraWithLens(base,custom,profiles);
 assert.equal(plain.lens_extension_m,0,'No extension is sent as zero');assert.equal(plain.lens_projection,'rectilinear');
 assert.equal(plain.projection_fields,undefined);
 // An equidistant fisheye keeps the film slope as fov_degrees and reports its own fields at v.
 const fish=cameraWithLens(base,{...custom,focalMm:15,focusMm:500,projection:'equidistant',back:cameraBack('film_6x6')},profiles,1);
 const v=.015*.5/(.5-.015);
 assert(Math.abs(Math.tan(fish.fov_degrees*Math.PI/360)-.028/v)<1e-12);
 assert(Math.abs(fish.projection_fields.vertical_degrees-2*(.028/v)*180/Math.PI)<1e-9);
 assert.equal(fish.projection_fields.image_circle_radius_m,Math.PI*v);
 const ortho=cameraWithLens(base,{...custom,focalMm:15,focusMm:500,projection:'orthographic',back:cameraBack('film_6x6')},profiles,1);
 assert.equal(ortho.projection_fields.vertical_degrees,null,'6 x 6 film reaches past the orthographic image circle');
 assert.throws(()=>cameraWithLens(base,{...custom,projection:'pinhole'},profiles),/Unknown lens projection/);
 assert.throws(()=>cameraWithBack({...fish,lens_tilt:[.1,0]},cameraBack('film_6x6')),/sphere about its pupil/);}

class Element{
 constructor(value=''){this.value=value;this.children=[];this.dataset={};this.listeners={};}
 addEventListener(name,fn){this.listeners[name]=fn;} fire(name){this.listeners[name]?.();}
 append(child){this.children.push(child);}
}
function harness(fetcher){
 const values={'photo-lens':'unchanged','photo-focus-mm':'110','photo-focal-mm':'75.76501818','photo-f-number':'18.94125455',
  'photo-camera-estimator':'native-t5'};
 const elements=new Map(),events=[];
 for(const name of ['photo-lens-controls','photo-lens','photo-optical-mode','photo-compound-glass','photo-lens-status','photo-focus-mm','photo-focal-mm','photo-f-number',
  'photo-focus-slider','photo-focal-slider','photo-aperture-slider','photo-lens-inventory','photo-focus-diagnostic',
  'photo-camera-estimator'])elements.set(name,new Element(values[name]));
 const doc={getElementById:id=>elements.get(id),createElement:()=>new Element(),defaultView:{Event},dispatchEvent:e=>events.push(e.type)};
 const controls=createStudioLensControls(doc,{fetcher});
 return {controls,$:id=>elements.get(id),events};
}
const h=harness(async()=>({ok:true,json:async()=>catalog}));await h.controls.ready;
assert.equal(h.$('photo-lens').children.length,20);
assert.equal(h.$('photo-lens').children.filter(c=>c.disabled).length,13);
assert(h.$('photo-focus-mm').disabled);
h.$('photo-lens').value='custom';h.$('photo-lens').fire('change');
assert(!h.$('photo-focal-slider').disabled);
h.$('photo-focus-mm').value='80';h.$('photo-focus-mm').fire('input');
assert.equal(h.controls.applyCamera(base).focus_distance_m,.08);
assert(Math.abs(h.controls.minimumFocus()-.07576501818)<1e-9,'A custom lens focuses just beyond its focal length');
assert.match(h.$('photo-lens-status').textContent,/Lens \d+\.\d+ mm from the film .*working aperture f\/\d+\.\d+, \d+\.\d+ stops less light/);
assert.throws(()=>h.controls.focusAt(.012),/Axial focus/);
h.controls.focusAt(.09);assert.equal(h.controls.applyCamera(base).focus_distance_m,.09);
const last=h.controls.fov(18);
assert(Math.abs(h.controls.focalLength(18)-.07576501818)<1e-9,'Framing uses the lens at infinity focus');
h.$('photo-focus-mm').value='';h.$('photo-focus-mm').fire('input');
assert.throws(()=>h.controls.applyCamera(base));assert.equal(h.controls.fov(18),last);
h.$('photo-lens').value=macro.key;h.$('photo-lens').fire('change');
assert.equal(h.$('photo-focus-mm').value,'230');assert(h.$('photo-focal-slider').disabled);
assert.equal(h.controls.applyCamera(base).lens_selection.key,macro.key);
assert.equal(h.controls.minimumFocus(),.23);
assert.throws(()=>h.controls.focusAt(.01),/Axial focus/);
const macroCamera=h.controls.applyCamera({...base,eye_m:[0,0,.20312604158822956]});
const diagnostic=cameraFocusDiagnostic(macroCamera);
assert(diagnostic.warning);assert(diagnostic.blurFraction>0);
assert.equal(h.$('photo-focus-diagnostic').dataset.warning,'true');
assert.match(h.$('photo-focus-diagnostic').textContent,/23.13 mm away; axial focus 230.00 mm/);
assert.throws(()=>h.controls.focusAt(.023,{custom:true}),/actual camera/);
assert.equal(h.$('photo-lens').value,macro.key,'Failed custom conversion is transactional');
// The target is 23 mm away and the lens is 50 mm: no thin lens of that focal length can focus there.
assert.throws(()=>h.controls.focusAt(diagnostic.distanceM,{camera:macroCamera,custom:true}),/cannot focus at 23/);
assert.equal(h.$('photo-lens').value,macro.key,'A refused conversion changes nothing');
h.controls.focusAt(.06,{camera:macroCamera,custom:true});
const focused=h.controls.applyCamera(macroCamera);
assert.equal(focused.lens_selection.key,null,'Explicit custom mode clears physical profile provenance');
assert.equal(focused.focus_distance_m,.06);
assert(focused.fov_degrees<macroCamera.fov_degrees,'Focusing closer moves the lens out and tightens the field');
assert(Math.abs(focused.aperture_radius_m-macroCamera.aperture_radius_m)<1e-12);
assert(focused.film_irradiance_ratio<macroCamera.film_irradiance_ratio,'and puts less light on the film');
h.$('photo-lens').value='unchanged';h.$('photo-lens').fire('change');
assert(Math.abs(h.controls.fov(18)-18)<1e-12);assert.equal(h.controls.applyCamera(base).lens_selection,null);
const failed=harness(async()=>{throw Error('offline');});await failed.controls.ready;
failed.$('photo-lens').value='custom';failed.$('photo-lens').fire('change');
failed.$('photo-focus-mm').value='200';failed.$('photo-focus-mm').fire('input');
assert.doesNotThrow(()=>failed.controls.applyCamera(base));assert.match(failed.$('photo-lens-status').textContent,/offline/);
console.log('PASS lens controls: source identities, prime limits, millimetres, aperture, focus beyond the focal length, extension range, invalid edits, failed load, mode reset and wire provenance');

const mirror = profiles.find(p=>p.key==='mirror_500mm_f8');
const mirrorSettings={key:mirror.key,focusMm:5000,focalMm:500,fNumber:8};
const mirrorCam=cameraWithLens(base,mirrorSettings,profiles);
assert.equal(mirrorCam.aperture_radius_m,.03125);
assert.doesNotThrow(()=>packMarblePhoto({interior:[],glass:[]},'a'.repeat(64),{camera:mirrorCam}));
for(const change of [{focalMm:499},{focalMm:501},{fNumber:7.9},{fNumber:8.1}])assert.throws(()=>cameraWithLens(base,{...mirrorSettings,...change},profiles));
h.$('photo-lens').value=mirror.key;h.$('photo-lens').fire('change');
assert(+h.$('photo-focus-mm').value>500,'Mounting a 500 mm lens moves the focus beyond 500 mm');
assert.equal(h.controls.applyCamera(base).lens_selection.f_number,8);
assert(h.$('photo-focal-slider').disabled);assert(h.$('photo-aperture-slider').disabled);
assert.equal(h.$('photo-f-number').max,'8');
h.$('photo-lens').value='custom';h.$('photo-lens').fire('change');
assert.equal(h.$('photo-focal-slider').max,'500');assert(!h.$('photo-aperture-slider').disabled);
assert.equal(h.$('photo-f-number').max,'64');
console.log('PASS mirror nominal specs, fixed f/8, 500mm bounds and mode recovery');
// The 500 mm mirror left the focus beyond 500 mm; the compound mode keeps at least its 230 mm minimum.
const priorFocusM=+h.$('photo-focus-mm').value/1000;
h.$('photo-optical-mode').value='compound-four-group';h.$('photo-optical-mode').fire('change');
assert.equal(h.$('photo-camera-estimator').value,'gpu-caustic');
assert(h.$('photo-camera-estimator').disabled);
const compound=h.controls.applyCamera({...base,lens_selection:mirrorCam.lens_selection,camera_back:{key:'reference'}});
assert.equal(compound.optical_mode,'compound-four-group');
assert.equal(compound.lens_selection,null);
assert.equal(compound.camera_back,null);
assert.equal(compound.focus_distance_m,Math.max(.23,priorFocusM));
assert(Math.abs(compound.aperture_radius_m-.0493781064/(2*4.94))<1e-12);
assert.equal(h.controls.minimumFocus(),.1);
assert(h.$('photo-lens').disabled);
assert(!h.$('photo-focal-mm').disabled);
h.$('photo-focal-mm').value='85';h.$('photo-focal-mm').fire('input');
const longLens=h.controls.applyCamera(base);
assert.equal(longLens.compound_focal_length_m,.085);
assert(Math.abs(longLens.aperture_radius_m-.085/(2*4.94))<1e-12);
assert(longLens.fov_degrees<compound.fov_degrees);
assert.throws(()=>{h.$('photo-focal-mm').value='90';h.controls.applyCamera(base)},/Scaled four-group effective focal length/);
console.log('PASS exact compound lens mode controls physical focal scale, film focus and stop');
h.$('photo-optical-mode').value='compound-manifest-four-group';h.$('photo-optical-mode').fire('change');
assert.equal(h.$('photo-focal-mm').value,'82.5');
h.$('photo-compound-glass').value='SiO2';h.$('photo-compound-glass').fire('change');
h.$('photo-focal-mm').value='110';h.$('photo-focal-mm').fire('input');
const original=h.controls.applyCamera(base);
assert.equal(original.optical_mode,'compound-manifest-four-group');
assert.equal(original.compound_zoom,1);
assert.equal(original.compound_glass,'SiO2');
assert.equal(original.compound_focal_length_m,.11);
assert.equal(original.aperture_radius_m,.11/(2*4.94));
assert.throws(()=>packMarblePhoto({interior:[],glass:[]},'a'.repeat(64),{
 camera:original,transport:'fixed:3',cameraEstimator:'native-t5'}),/compound camera uses the Studio GPU photo path/i);
h.$('photo-optical-mode').value='analytical';h.$('photo-optical-mode').fire('change');
assert(!h.$('photo-camera-estimator').disabled);
console.log('PASS original Spectral four-group zoom and glass reach the camera contract');

// Advanced lens configuration: one nested section holds the thin/thick lens choice, shift, tilt and extension.
const html=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.html',import.meta.url),'utf8');
const lensStart=html.indexOf('<details id="photo-lens-controls"'),advancedStart=html.indexOf('<details id="photo-lens-advanced"');
const advancedEnd=html.indexOf('</details>',advancedStart),lensEnd=html.indexOf('</details>',advancedEnd+1);
assert(lensStart>=0&&advancedStart>lensStart&&advancedEnd>advancedStart&&lensEnd>advancedEnd);
const advanced=html.slice(advancedStart,advancedEnd);
assert(!advanced.slice(1).includes('<details'));
for(const id of ['photo-optical-mode','photo-optical-control-info','photo-compound-glass','photo-shift-x','photo-shift-y','photo-tilt-x','photo-tilt-y','photo-extension-mm','photo-lens-advanced-state']){
  assert.equal(html.split(`id="${id}"`).length,2,`${id} appears once`);
  assert(advanced.includes(`id="${id}"`),`${id} sits in the advanced lens configuration`);
}
for(const id of ['photo-lens','photo-camera-back','photo-focus-mm','photo-focal-mm','photo-f-number'])assert(!advanced.includes(`id="${id}"`));
// The request keeps its fields: optical_mode, tilt_shift (sensor half-size) and lens_tilt (radians).
function advancedHarness(){
  const values={'photo-lens':'custom','photo-focus-mm':'110','photo-focal-mm':'10.07','photo-f-number':'8','photo-optical-mode':'analytical',
    'photo-shift-x':'0','photo-shift-y':'0','photo-tilt-x':'0','photo-tilt-y':'0','photo-extension-mm':'0'};
  const elements=new Map();
  for(const name of [...Object.keys(values),'photo-lens-controls','photo-compound-glass','photo-lens-status','photo-focus-slider','photo-focal-slider',
    'photo-aperture-slider','photo-lens-inventory','photo-focus-diagnostic','photo-lens-advanced-state'])elements.set(name,new Element(values[name]));
  const doc={getElementById:id=>elements.get(id),createElement:()=>new Element(),defaultView:{Event},dispatchEvent(){}};
  return {controls:createStudioLensControls(doc,{fetcher:async()=>({ok:true,json:async()=>catalog})}),$:id=>elements.get(id)};
}
const a=advancedHarness();await a.controls.ready;
assert.equal(a.$('photo-lens-advanced-state').textContent,'thin lens, no shift or tilt');
a.$('photo-shift-x').value='0.2';a.$('photo-tilt-y').value='5';a.$('photo-shift-x').fire('input');
assert.equal(a.$('photo-lens-advanced-state').textContent,'thin lens, shift 0.2 × 0, tilt 0° × 5°');
const movedCamera=a.controls.applyCamera(base);
assert.deepEqual(movedCamera.tilt_shift,[.2,0]);assert.deepEqual(movedCamera.lens_tilt,[0,5*Math.PI/180]);assert.equal(movedCamera.optical_mode,'analytical');
// 10.07 mm lens focused at 110 mm stands 11.08 mm from the film: 1 mm of tubes still reaches it, 5 mm does not.
a.$('photo-extension-mm').value='1';a.$('photo-extension-mm').fire('input');
assert.equal(a.$('photo-lens-advanced-state').textContent,'thin lens, 1 mm extension, shift 0.2 × 0, tilt 0° × 5°');
assert.equal(a.controls.applyCamera(base).lens_extension_m,.001);
a.$('photo-extension-mm').value='5';a.$('photo-extension-mm').fire('input');
assert.throws(()=>a.controls.applyCamera(base),/cannot focus farther than 30\.\d+ mm/);
a.$('photo-extension-mm').value='0';a.$('photo-extension-mm').fire('input');
a.$('photo-optical-mode').value='compound-manifest-four-group';a.$('photo-optical-mode').fire('change');
assert.equal(a.$('photo-lens-advanced-state').textContent,'thick lens, shift 0.2 × 0');
assert.equal(a.controls.applyCamera(base).optical_mode,'compound-manifest-four-group');assert(a.$('photo-tilt-y').disabled);
// Focus steps are a hundredth of the distance's decade; typed values pass through unrounded.
assert.deepEqual([1,5,9.99,10,23.126,99.9,100,230,999,1000,10000].map(focusStepMm),[.01,.01,.01,.1,.1,.1,1,1,1,10,10]);
a.$('photo-optical-mode').value='analytical';a.$('photo-optical-mode').fire('change');
a.$('photo-lens').value='custom';a.$('photo-lens').fire('change');
a.$('photo-focal-mm').value='10.07';a.$('photo-focal-mm').fire('input');
for(const [value,step] of [['1','0.01'],['5.123456','0.01'],['23.126041588','0.1'],['110','1'],['2500','10']]){
  a.$('photo-focus-mm').value=value;a.$('photo-focus-mm').fire('input');
  assert.equal(a.$('photo-focus-mm').step,step);assert.equal(a.$('photo-focus-mm').value,value);
  if(+value>10.07)assert.equal(a.controls.applyCamera(base).focus_distance_m,+value/1000);
  else assert.throws(()=>a.controls.applyCamera(base),/cannot focus at/);
}
assert.match(html,/id="photo-focus-mm" type="number" min="1" max="10000" step="1" aria-describedby="photo-focus-step-help"/);
console.log('PASS advanced lens configuration holds thin/thick, shift, tilt and extension with unchanged request fields; focus steps by decade');
