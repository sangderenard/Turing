import assert from 'node:assert/strict';
import fs from 'node:fs';
import {cameraWithLens,cameraFocusDiagnostic,createStudioLensControls,fovFromFocal,focalFromFov,focusStepMm} from '../examples/meowdoku/web/marble_lens_controls.js';
import {validatePhotoFocus,packMarblePhoto} from '../examples/meowdoku/web/marble_photo.js';
const all=JSON.parse(fs.readFileSync(new URL('../examples/meowdoku/lens_contract_catalog.json',import.meta.url)));
const profiles=all.contracts.filter(c=>c.kind==='authored-thin-profile');
const references=all.contracts.filter(c=>c.kind!=='authored-thin-profile');
const catalog={schema:'studio-lens-catalog-v1',profiles,references};
const base={eye_m:[0,0,.07],target_m:[0,0,.18],focus_distance_m:.11,fov_degrees:18,aperture_radius_m:.002};
const custom={key:'custom',focusMm:5,focalMm:50,fNumber:4};
const derived=cameraWithLens(base,custom,profiles);
assert.equal(derived.focus_distance_m,.005);assert.equal(derived.aperture_radius_m,.00625);
assert(Math.abs(derived.fov_degrees-26.99146656)<1e-8);
assert.deepEqual(derived.eye_m,base.eye_m);assert.deepEqual(derived.target_m,base.target_m);
for(const mm of [1,5,19])assert.doesNotThrow(()=>validatePhotoFocus(cameraWithLens(base,{...custom,focusMm:mm},profiles)));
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

class Element{
 constructor(value=''){this.value=value;this.children=[];this.dataset={};this.listeners={};}
 addEventListener(name,fn){this.listeners[name]=fn;} fire(name){this.listeners[name]?.();}
 append(child){this.children.push(child);}
}
function harness(fetcher){
 const values={'photo-lens':'unchanged','photo-focus-mm':'110','photo-focal-mm':'75.76501818','photo-f-number':'18.94125455'};
 const elements=new Map(),events=[];
 for(const name of ['photo-lens-controls','photo-lens','photo-optical-mode','photo-compound-glass','photo-lens-status','photo-focus-mm','photo-focal-mm','photo-f-number',
  'photo-focus-slider','photo-focal-slider','photo-aperture-slider','photo-lens-inventory','photo-focus-diagnostic'])elements.set(name,new Element(values[name]));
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
h.$('photo-focus-mm').value='5';h.$('photo-focus-mm').fire('input');
assert.equal(h.controls.applyCamera(base).focus_distance_m,.005);
assert.equal(h.controls.minimumFocus(),.001);
h.controls.focusAt(.012);assert.equal(h.controls.applyCamera(base).focus_distance_m,.012);
const last=h.controls.fov(18);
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
h.controls.focusAt(diagnostic.distanceM,{camera:macroCamera,custom:true});
const focused=h.controls.applyCamera(macroCamera);
assert.equal(focused.lens_selection.key,null,'Explicit custom mode clears physical profile provenance');
assert.equal(focused.focus_distance_m,diagnostic.distanceM);
assert(Math.abs(focused.fov_degrees-macroCamera.fov_degrees)<1e-12);
assert(Math.abs(focused.aperture_radius_m-macroCamera.aperture_radius_m)<1e-12);
assert.equal(cameraFocusDiagnostic(focused).warning,false);
h.$('photo-lens').value='unchanged';h.$('photo-lens').fire('change');
assert.equal(h.controls.fov(18),18);assert.equal(h.controls.applyCamera(base).lens_selection,null);
const failed=harness(async()=>{throw Error('offline');});await failed.controls.ready;
failed.$('photo-lens').value='custom';failed.$('photo-lens').fire('change');
assert.doesNotThrow(()=>failed.controls.applyCamera(base));assert.match(failed.$('photo-lens-status').textContent,/offline/);
console.log('PASS lens controls: source identities, prime limits, millimetres, aperture, sub-2cm custom focus, invalid edits, failed load, mode reset and wire provenance');

const mirror = profiles.find(p=>p.key==='mirror_500mm_f8');
const mirrorSettings={key:mirror.key,focusMm:5000,focalMm:500,fNumber:8};
const mirrorCam=cameraWithLens(base,mirrorSettings,profiles);
assert.equal(mirrorCam.aperture_radius_m,.03125);
assert.doesNotThrow(()=>packMarblePhoto({interior:[],glass:[]},'a'.repeat(64),{camera:mirrorCam}));
for(const change of [{focalMm:499},{focalMm:501},{fNumber:7.9},{fNumber:8.1}])assert.throws(()=>cameraWithLens(base,{...mirrorSettings,...change},profiles));
h.$('photo-lens').value=mirror.key;h.$('photo-lens').fire('change');
assert.equal(h.controls.applyCamera(base).lens_selection.f_number,8);
assert(h.$('photo-focal-slider').disabled);assert(h.$('photo-aperture-slider').disabled);
assert.equal(h.$('photo-f-number').max,'8');
h.$('photo-lens').value='custom';h.$('photo-lens').fire('change');
assert.equal(h.$('photo-focal-slider').max,'500');assert(!h.$('photo-aperture-slider').disabled);
assert.equal(h.$('photo-f-number').max,'64');
console.log('PASS mirror nominal specs, fixed f/8, 500mm bounds and mode recovery');
h.$('photo-optical-mode').value='compound-four-group';h.$('photo-optical-mode').fire('change');
const compound=h.controls.applyCamera({...base,lens_selection:mirrorCam.lens_selection,camera_back:{key:'reference'}});
assert.equal(compound.optical_mode,'compound-four-group');
assert.equal(compound.lens_selection,null);
assert.equal(compound.camera_back,null);
assert.equal(compound.focus_distance_m,.23);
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
console.log('PASS original Spectral four-group zoom and glass reach the camera contract');

// Advanced lens configuration: one nested section holds the thin/thick lens choice, shift and tilt.
const html=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio.html',import.meta.url),'utf8');
const lensStart=html.indexOf('<details id="photo-lens-controls"'),advancedStart=html.indexOf('<details id="photo-lens-advanced"');
const advancedEnd=html.indexOf('</details>',advancedStart),lensEnd=html.indexOf('</details>',advancedEnd+1);
assert(lensStart>=0&&advancedStart>lensStart&&advancedEnd>advancedStart&&lensEnd>advancedEnd);
const advanced=html.slice(advancedStart,advancedEnd);
assert(!advanced.slice(1).includes('<details'));
for(const id of ['photo-optical-mode','photo-optical-control-info','photo-compound-glass','photo-shift-x','photo-shift-y','photo-tilt-x','photo-tilt-y','photo-lens-advanced-state']){
  assert.equal(html.split(`id="${id}"`).length,2,`${id} appears once`);
  assert(advanced.includes(`id="${id}"`),`${id} sits in the advanced lens configuration`);
}
for(const id of ['photo-lens','photo-camera-back','photo-focus-mm','photo-focal-mm','photo-f-number'])assert(!advanced.includes(`id="${id}"`));
// The request keeps its fields: optical_mode, tilt_shift (sensor half-size) and lens_tilt (radians).
function advancedHarness(){
  const values={'photo-lens':'custom','photo-focus-mm':'110','photo-focal-mm':'50','photo-f-number':'8','photo-optical-mode':'analytical',
    'photo-shift-x':'0','photo-shift-y':'0','photo-tilt-x':'0','photo-tilt-y':'0'};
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
a.$('photo-optical-mode').value='compound-manifest-four-group';a.$('photo-optical-mode').fire('change');
assert.equal(a.$('photo-lens-advanced-state').textContent,'thick lens, shift 0.2 × 0');
assert.equal(a.controls.applyCamera(base).optical_mode,'compound-manifest-four-group');assert(a.$('photo-tilt-y').disabled);
// Focus steps are a hundredth of the distance's decade; typed values pass through unrounded.
assert.deepEqual([1,5,9.99,10,23.126,99.9,100,230,999,1000,10000].map(focusStepMm),[.01,.01,.01,.1,.1,.1,1,1,1,10,10]);
a.$('photo-optical-mode').value='analytical';a.$('photo-optical-mode').fire('change');
a.$('photo-lens').value='custom';a.$('photo-lens').fire('change');
for(const [value,step] of [['1','0.01'],['5.123456','0.01'],['23.126041588','0.1'],['110','1'],['2500','10']]){
  a.$('photo-focus-mm').value=value;a.$('photo-focus-mm').fire('input');
  assert.equal(a.$('photo-focus-mm').step,step);assert.equal(a.$('photo-focus-mm').value,value);
  assert.equal(a.controls.applyCamera(base).focus_distance_m,+value/1000);
}
assert.match(html,/id="photo-focus-mm" type="number" min="1" max="10000" step="1" aria-describedby="photo-focus-step-help"/);
console.log('PASS advanced lens configuration holds thin/thick, shift and tilt with unchanged request fields; focus steps by decade');
