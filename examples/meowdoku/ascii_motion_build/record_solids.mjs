import {launch} from '../../../tests/meowdoku_cdp.mjs';
import {mkdtempSync,rmSync,writeFileSync,readFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

// Run against a served Studio checkout with its normal asset catalogue.
const recipe=process.argv[3]??'studio-phong-solids';
const scene=JSON.parse(readFileSync(new URL('recordings/'+recipe+'.json',import.meta.url),'utf8'));
async function record(scene){
  const el=id=>document.getElementById(id),sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  for(let i=0;i<240&&el('phong-capture-start')?.disabled!==false;i++)await sleep(100);
  if(el('phong-capture-start')?.disabled!==false)throw Error(el('phong-capture-status')?.textContent||'Studio recording controls unavailable at '+location.href);
  const set=(id,value,event='change')=>{
    const node=el(id);node.value=value;node.dispatchEvent(new Event(event,{bubbles:true}));
  };
  set('bubble-count',0);set('kind','clear');set('dice-detail',scene.diceDetail??24);set('base-shape','d20');
  const materials=[...document.querySelectorAll('select')].filter(x=>[...x.options].some(o=>o.value===scene.material)).map(x=>x.id);
  const materialsById={'studio-table-material':scene.tableMaterial,'shell':scene.body?.material,'mark-material':scene.numerals?.material};
  const materialFor=id=>materialsById[id]??scene.material;
  for(const id of materials)if(el(id).value!==materialFor(id))set(id,materialFor(id));
  set('marking-mode',scene.numerals?.style??'recessed');
  if(scene.numerals){
    set('die-shell-preset','custom');
    set('mark-scale',scene.numerals.scale);set('relief-depth',scene.numerals.depth);
    // These are the live Phong material buffers edited by Studio's surface panel.
    set('optical-mode','legacy');
    for(const [layer,surface] of [['glass',scene.body],['mark',scene.numerals]]){
      set('layer',layer);
      for(const [property,value] of Object.entries(surface.finish)){
        if(el(property).disabled)throw Error('Studio locked the '+layer+' '+property+' control.');
        set(property,value,'input');
        if(el(property).value!==String(value))throw Error('Studio rejected '+layer+' '+property);
      }
    }
  }
  set('lighting-rack-shop-dimmer',scene.shopDimmer,'input');
  set('lighting-rack-house-dimmer',scene.stageDimmer,'input');
  for(const [role,level] of Object.entries(scene.lightLevels))set(role+'-studio-strength',level,'input');
  set('phong-exposure',scene.exposureEV,'input');
  if(Number(el('lighting-rack-shop-dimmer-out').value)!==scene.shopDimmer||
     Number(el('lighting-rack-house-dimmer-out').value)!==scene.stageDimmer||
     el('studio-table-material').value!==scene.tableMaterial||Number(el('phong-exposure').value)!==scene.exposureEV||
     Object.entries(scene.lightLevels).some(([role,level])=>Number(el(role+'-studio-strength').value)!==level)||
     materials.some(id=>el(id)&&el(id).value!==materialFor(id))||el('message').textContent.includes('retained'))
    throw Error('Studio rejected the scene settings: '+el('message').textContent);
  set('table-left-arc',-30,'input');set('table-left-elevation',50,'input');
  set('table-right-arc',40,'input');set('table-right-elevation',25,'input');
  el('frame-marble').click();await sleep(500);
  const {startStudioPhongRecording,captureCurrentStudioScene}=await import('./marble_studio.js');
  const {STUDIO_LIGHTS}=await import('./marble_light_strengths.js');
  const lighting=captureCurrentStudioScene().state.authoring.lighting;
  if(!lighting.table.enabled||lighting.table.material!==scene.tableMaterial||
     lighting.shopLights.fixtures.some(f=>f.dimmer!==scene.shopDimmer))
    throw Error('Displayed table or shop rig differs from the recording recipe.');
  for(const {id,strengthId} of STUDIO_LIGHTS){
    if(id in scene.lightLevels&&Number(lighting.controls[strengthId])/10!==scene.lightLevels[id]*scene.stageDimmer)
      throw Error('Displayed light differs from the recording recipe: '+id);
  }
  const {focusLensOnPoint}=await import('./marble_studio_dof.js');
  const samples=new Map();
  let surfacePoint=null;
  function lensForFrame({frameIndex,camera,view,subjectGeometry,subjectPointM}){
    if(!surfacePoint){
      // Pick one real triangle closest to the lens at the start of the shot.
      let nearest=Infinity;
      for(const [a,b,c] of subjectGeometry.glass){
        const local=a.map((v,i)=>(v+b[i]+c[i])/3),world=subjectPointM(local);
        const distance=Math.hypot(...world.map((v,i)=>v-camera.eye_m[i]));
        if(distance<nearest){nearest=distance;surfacePoint=local;}
      }
    }
    const target=subjectPointM(surfacePoint);
    const lens=focusLensOnPoint(camera,view,target,scene.apertureRadiusM);
    samples.set(frameIndex,lens.focus_distance_m);
    return lens;
  }
  const result=startStudioPhongRecording({fps:24,lensForFrame});
  result.catch(()=>{});
  for(let i=0;i<150&&!samples.size;i++){await Promise.race([sleep(100),result]);}
  if(!samples.size)throw Error('No recording frame requested a lens.');
  const canvas=el('view'),rect=canvas.getBoundingClientRect(),x=rect.left+rect.width*.8,y=rect.top+rect.height*.22;
  function pointer(kind,dx,dy){
    canvas.dispatchEvent(new PointerEvent(kind,{pointerId:3,pointerType:'mouse',button:0,
      buttons:kind==='pointerup'?0:1,clientX:x+dx,clientY:y+dy,bubbles:true}));
  }
  pointer('pointerdown',0,0);
  let zoom=0;
  for(let k=0;k<=48;k++){
    const angle=2*Math.PI*k/48,travel=(1-Math.cos(angle))/2;
    pointer('pointermove',130*travel,16*Math.sin(angle));
    canvas.dispatchEvent(new WheelEvent('wheel',{deltaY:280*travel-zoom,cancelable:true}));
    zoom=280*travel;
    if(k%4===0)set('table-left-arc',(-30+40*Math.sin(angle)).toFixed(1),'input');
    const prior=samples.size;
    for(let i=0;i<100&&samples.size===prior;i++)await Promise.race([sleep(50),result]);
    if(samples.size===prior)throw Error('Studio stopped producing focused frames.');
  }
  pointer('pointerup',0,0);
  el('phong-capture-stop').click();
  const {blob,frames}=await result,distances=[...samples.values()];
  if(samples.size!==frames)throw Error('Recording lens count differs from submitted frame count.');
  if(samples.size<12||Math.max(...distances)-Math.min(...distances)<.001)throw Error('Shot did not travel through focus.');
  const base64=await new Promise(resolve=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.readAsDataURL(blob);});
  return {base64,frames:samples.size,min:Math.min(...distances),max:Math.max(...distances)};
}
const b=await launch({port:9383,width:1040,height:660});
const scratch=mkdtempSync(join(tmpdir(),'studio-ascii-shot-'));
try{
  await b.goto(process.argv[2]);
  const shot=await b.eval('('+record.toString()+')('+JSON.stringify(scene)+')');
  const source=join(scratch,'recording.webm');
  writeFileSync(source,Buffer.from(shot.base64,'base64'));
  const dest=fileURLToPath(new URL('recordings/'+scene.file,import.meta.url));
  execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-i',source,'-vf','scale=480:-2:flags=lanczos',
    '-fps_mode','vfr','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',dest]);
  console.log('Recorded lens samples',shot.frames,'axial focus range (m)',shot.min,shot.max);
}catch(error){
  console.error(await b.eval("['message','studio-dof-status','phong-capture-status'].map(id=>document.getElementById(id)?.textContent)"),b.logs.slice(-4));
  throw error;
}finally{b.close();rmSync(scratch,{recursive:true,force:true});}
