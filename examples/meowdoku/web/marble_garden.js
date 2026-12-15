import {createIrrigationMeter,createSoilWheelbarrow} from './marble_property_services.js';

// One removable controller per bed. The bed holds the water when its card moves.
const FIELD_CAPACITY_MM=12, DRAIN_MM_S=.018, MIN_PRESSURE_KPA=50;
const BLOCK_HEIGHT=.15, MAX_LAYERS=3, PERIOD_SECONDS=90, RUN_SECONDS=40;
const STEPS_PER_SECOND=4;
const metrics={
  flow:{label:'Flow',unit:'L/min',max:4},
  pressure:{label:'Pressure',unit:'kPa',max:150},
  applied:{label:'Applied water',unit:'L',max:5},
  moisture:{label:'Soil moisture',unit:'%',max:100},
  surface:{label:'Standing water',unit:'mm',max:10},
  runoff:{label:'Runoff',unit:'L',max:5},
};
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
const direction=({eye,target})=>{
  const delta=target.map((v,i)=>v-eye[i]), length=Math.hypot(...delta)||1;
  return delta.map(v=>v/length);
};
const pointAt=(eye,forward,t)=>eye.map((v,i)=>v+forward[i]*t);
const intersects=(box,eye,forward,reach)=>{
  let start=0,end=reach;
  for(let axis=0;axis<3;axis++){
    const delta=forward[axis],origin=eye[axis],lo=box.minimum[axis],hi=box.maximum[axis];
    if(Math.abs(delta)<1e-8){
      if(origin<lo||origin>hi)return Infinity;
      continue;
    }
    const a=(lo-origin)/delta,b=(hi-origin)/delta;
    start=Math.max(start,Math.min(a,b));
    end=Math.min(end,Math.max(a,b));
    if(start>end)return Infinity;
  }
  return start;
};
const boxAt=(p,half)=>({minimum:p.map((v,i)=>v-half[i]),maximum:p.map((v,i)=>v+half[i])});
const natural=(n,max)=>Number.isInteger(n)&&n>=0&&n<=max;

export function aimPropertyTarget(navigation,pose,targets,reach=2){
  const forward=direction(pose);
  const hits=targets.map(target=>({target,distance:intersects(boxAt(target.position,target.half),pose.eye,forward,reach)}))
    .filter(hit=>hit.distance<Infinity).sort((a,b)=>a.distance-b.distance);
  const hit=hits[0];
  if(!hit)return null;
  return navigation.colliders.some(box=>!hit.target.ignore?.includes(box.identity)&&
    intersects(box,pose.eye,forward,hit.distance)<hit.distance-.03)?null:hit.target.id;
}

export function createGardenGame(spec,navigation,saved,{rain=()=>0}={}){
  const regions=spec.regions??Object.fromEntries(Array.from({length:21},(_,i)=>[
    i+1,{identity:`garden/bed/${i+1}`,nozzle_l_s_at_100_kpa:.044+.004*(i%5)},
  ]));
  const zones=Object.entries(regions).map(([number,region])=>({
    id:Number(number),region:region.identity,area:0,tiles:[],soil:0,surface:0,applied:0,runoff:0,flow:0,pressure:0,
    supply:95+5*((Number(number)-1)%8),nozzle:region.nozzle_l_s_at_100_kpa,phase:0,
  }));
  const zoneByNumber=new Map(zones.map(zone=>[zone.id,zone]));
  const meter=spec.water_meter?createIrrigationMeter(spec.water_meter,saved?.meter):null;
  const wheelbarrow=spec.wheelbarrow?createSoilWheelbarrow(spec.wheelbarrow,navigation,saved?.wheelbarrow):null;
  const tiles=new Map();
  for(const [part,{surface}] of navigation.terrain){
    const polygon=surface.polygon_m;
    const minimum=[0,2].map(i=>Math.min(...polygon.map(p=>p[i])));
    const maximum=[0,2].map(i=>Math.max(...polygon.map(p=>p[i])));
    const area=(maximum[0]-minimum[0])*(maximum[1]-minimum[1]);
    const zone=zoneByNumber.get(spec.terrain[part]),tile={part,minimum,maximum,area,layers:0};
    zone.area+=area;
    zone.tiles.push(tile);
    tiles.set(part,tile);
  }
  const slotCount=spec.slots.length;
  let cards=spec.slots.map(slot=>slot.installed?slot.number:null),clock=0,remainder=0;
  if(saved?.version===1){
    if(Array.isArray(saved.cards)&&saved.cards.length===slotCount&&
      saved.cards.every(card=>card===null||zoneByNumber.has(card))&&
      new Set(saved.cards.filter(card=>card!==null)).size===saved.cards.filter(card=>card!==null).length)
      cards=[...saved.cards];
    if(Number.isFinite(saved.clock)&&saved.clock>=0)clock=saved.clock;
    zones.forEach((zone,i)=>{
      for(const name of ['soil','surface','applied','runoff','phase']){
        const value=saved.zones?.[i]?.[name];
        if(Number.isFinite(value)&&value>=0)zone[name]=value;
      }
    });
    for(const [part,layers] of Object.entries(saved.blocks??{})){
      if(tiles.has(part)&&Number.isInteger(layers)&&Math.abs(layers)<=MAX_LAYERS){
        tiles.get(part).layers=layers;
        navigation.setTerrainHeight(part,layers*BLOCK_HEIGHT);
      }
    }
  }
  function applyCards(){
    spec.slots.forEach((slot,i)=>{
      const mover=navigation.owners.get(slot.part),visible=cards[i]!==null;
      if(mover.visible!==visible){mover.visible=visible;navigation.revision++;}
    });
  }
  applyCards();
  function exchange(slot,card){
    if(!natural(slot,slotCount-1)||card!==null&&!zoneByNumber.has(card)||cards[slot]===card)
      return false;
    const other=cards.indexOf(card);
    if(card!==null&&other>=0)cards[other]=cards[slot];
    if(card!==null&&other<0)zoneByNumber.get(card).phase=clock;
    cards[slot]=card;
    applyCards();
    return true;
  }
  // A low block retains water up to the original spill edge of the bed.
  function capacity(zone){
    // Each 2×2 bed drains independently at its original rim height.
    return zone.tiles.reduce((sum,tile)=>
      sum+tile.area*(2+1000*BLOCK_HEIGHT*Math.max(0,-tile.layers)),0);
  }
  function step(seconds){
    remainder+=Math.min(1,Math.max(0,seconds));
    const interval=1/STEPS_PER_SECOND;
    while(remainder>=interval){
      clock+=interval;
      remainder-=interval;
      const scheduled=zone=>cards.includes(zone.id)&&(clock-zone.phase)%PERIOD_SECONDS<RUN_SECONDS;
      const streams=meter?.deliver(zones.filter(scheduled).map(zone=>({region:zone.region,coefficient:zone.nozzle/10})),
        interval,clock);
      for(const zone of zones){
        const open=scheduled(zone);
        zone.waiting=open&&meter?.state.open&&!streams?.has(zone.region);
        zone.pressure=streams?(streams.has(zone.region)?meter.state.pressure:0):open?zone.supply:0;
        zone.flow=streams?(streams.get(zone.region)??0):
          zone.pressure>=MIN_PRESSURE_KPA?zone.nozzle*Math.sqrt(zone.pressure/100):0;
        const delivered=zone.flow*interval;
        zone.applied+=delivered;
        zone.surface+=delivered+zone.area*rain()*interval/3600;
        const profile=wheelbarrow?.profile(zone.region);
        const fieldCapacity=profile?.capacity_mm??FIELD_CAPACITY_MM;
        const absorbed=Math.min(zone.surface,zone.area*(profile?.infiltration_mm_s??.036)*interval,
          Math.max(0,zone.area*fieldCapacity-zone.soil));
        const drainedFraction=Math.min(1,(profile?.drain_mm_s??DRAIN_MM_S)*interval/fieldCapacity);
        zone.soil=(zone.soil+absorbed)*(1-drainedFraction);
        zone.surface-=absorbed;
        const overflow=Math.max(0,zone.surface-capacity(zone));
        zone.surface-=overflow;
        zone.runoff+=overflow;
      }
    }
  }
  function measure(zone,name){
    switch(name){
      case 'flow': return zone.flow*60;
      case 'pressure': return zone.pressure;
      case 'moisture': return zone.area?Math.min(100,100*zone.soil/
        (zone.area*(wheelbarrow?.profile(zone.region).capacity_mm??FIELD_CAPACITY_MM))):0;
      case 'surface': return zone.area?zone.surface/zone.area:0;
      default: return zone[name];
    }
  }
  function run(slot){
    const card=cards[slot];
    if(!card)return false;
    zoneByNumber.get(card).phase=clock;
    return true;
  }
  function obstruction(pose,forward,reach,ignored=[]){
    let distance=reach;
    for(const box of navigation.colliders){
      if(ignored.includes(box.identity))continue;
      distance=Math.min(distance,intersects(box,pose.eye,forward,distance));
    }
    return distance;
  }
  function aim(pose,shovelPlaced){
    const targets=[{id:'programmer',position:spec.programmer,half:[.20,.21,.10]}];
    if(shovelPlaced)targets.push({id:'shovel',position:spec.shovel.position,half:[.22,.56,.22],ignore:spec.shovel.members});
    if(meter)targets.push({id:'water-meter',position:spec.water_meter.position,half:[.22,.22,.14]});
    if(wheelbarrow)targets.push({id:'wheelbarrow',position:spec.wheelbarrow.position,half:[.46,.46,.60],ignore:[spec.wheelbarrow.part]});
    return aimPropertyTarget(navigation,pose,targets);
  }
  function edit(pose,delta){
    if(delta!==-1&&delta!==1)return 'Move one soil layer at a time.';
    const forward=direction(pose);
    if(forward[1]>=-.025)return 'Aim down at a soil block in the watering beds.';
    let hit=null,reach=2.7;
    for(const {part,minimum,maximum} of tiles.values()){
      const height=navigation.terrain.get(part).surface.polygon_m[0][1];
      const t=(height-pose.eye[1])/forward[1];
      if(t<=0||t>reach)continue;
      const [x,,z]=pointAt(pose.eye,forward,t);
      if(x>=minimum[0]&&x<=maximum[0]&&z>=minimum[1]&&z<=maximum[1]){
        reach=t;
        hit=tiles.get(part);
      }
    }
    if(!hit||obstruction(pose,forward,reach,[hit.part,...spec.shovel.members])+1e-4<reach)
      return 'Aim down at a soil block in the watering beds.';
    const next=hit.layers+delta;
    if(Math.abs(next)>MAX_LAYERS)return 'This block is at its digging limit.';
    const [x,,z]=pose.eye,radius=pose.body.radius;
    if(delta>0&&x+radius>hit.minimum[0]&&x-radius<hit.maximum[0]&&
      z+radius>hit.minimum[1]&&z-radius<hit.maximum[1])
      return 'Step off the block before filling it.';
    const soilVolume=hit.area*BLOCK_HEIGHT*1000;
    if(wheelbarrow&&!wheelbarrow.exchange(-delta*soilVolume))
      return delta>0?'The wheelbarrow is out of soil.':'The wheelbarrow is full.';
    if(!navigation.setTerrainHeight(hit.part,next*BLOCK_HEIGHT)){
      wheelbarrow?.exchange(delta*soilVolume);
      return 'This block cannot be moved.';
    }
    hit.layers=next;
    return delta>0?'Filled one soil layer.':'Dug one soil layer.';
  }
  function snapshot(){
    return {version:1,cards:[...cards],clock,zones:zones.map(({soil,surface,applied,runoff,phase})=>
      ({soil,surface,applied,runoff,phase})),blocks:Object.fromEntries(
      [...tiles.values()].filter(tile=>tile.layers).map(tile=>[tile.part,tile.layers])),
      ...(meter?{meter:meter.snapshot()}:{}),...(wheelbarrow?{wheelbarrow:wheelbarrow.snapshot()}:{})};
  }
  return {cards,zones,tiles,zone:number=>zoneByNumber.get(number),meter,wheelbarrow,exchange,step,measure,run,aim,edit,snapshot};
}

export function createGardenPanel(game,onEdit){
  const dialog=document.createElement('dialog');
  dialog.id='garden-programmer';
  dialog.setAttribute('aria-labelledby','garden-programmer-title');
  dialog.innerHTML=`
    <header><h2 id="garden-programmer-title">Sprinkler programmer</h2><button type="button" aria-label="Close">×</button></header>
    <div class="garden-fields">
      <label>Slot <select id="garden-slot"></select></label>
      <label>Metric <select id="garden-metric"></select></label>
      <label>Card <select id="garden-card"></select></label>
    </div>
    <div class="garden-actions"><button type="button" id="garden-seat">Install card</button>
      <button type="button" id="garden-eject">Eject</button>
      <button type="button" id="garden-run">Water now</button></div>
    <output id="garden-reading"></output>
    <div class="garden-map" aria-label="Watering bed map"></div>
    <div id="garden-bed-reading"></div>`;
  document.body.append(dialog);
  const find=id=>dialog.querySelector('#garden-'+id);
  const slot=find('slot'),metric=find('metric'),card=find('card'),seat=find('seat'),eject=find('eject'),run=find('run');
  const reading=find('reading'),bedReading=find('bed-reading'),map=dialog.querySelector('.garden-map');
  game.cards.forEach((_,i)=>slot.add(new Option('',String(i))));
  Object.entries(metrics).forEach(([value,{label}])=>metric.add(new Option(label,value)));
  const beds=game.zones.map(zone=>{
    const button=document.createElement('button');
    button.type='button';
    button.textContent=zone.id;
    button.addEventListener('click',()=>{selectedBed=zone.id;render();});
    map.append(button);
    return button;
  });
  let selectedBed=null,lastRender=0;
  function render(){
    const seated=game.cards[Number(slot.value)];
    const name=metric.value,selected=metrics[name];
    const formatted=zone=>game.measure(zone,name).toFixed(name==='pressure'||name==='moisture'?0:2)+' '+selected.unit;
    const zone=game.zone(seated);
    const summary=zone?`Bed ${zone.id} · ${zone.flow?'Watering':zone.waiting?'Waiting for supply':'Waiting'} · ${formatted(zone)}`:'Slot empty';
    if(reading.textContent!==summary)reading.textContent=summary;
    beds.forEach((button,i)=>{
      const zone=game.zones[i], value=game.measure(zone,name);
      button.style.setProperty('--garden-level',String(clamp(value/selected.max,0,1)));
      button.setAttribute('aria-pressed',String(zone.id===(selectedBed??seated)));
      button.title=`Bed ${zone.id} · ${formatted(zone)}`;
    });
    const bed=game.zone(selectedBed??seated);
    if(bed){
      const index=game.cards.indexOf(bed.id);
      const text=`Bed ${bed.id} · ${selected.label} ${formatted(bed)} · ${index>=0?'Slot '+(index+1):'Card in tray'}`;
      if(bedReading.textContent!==text)bedReading.textContent=text;
    }else bedReading.textContent='Select a bed to inspect it.';
  }
  function refreshControls(){
    const index=Number(slot.value),seated=game.cards[index],before=Number(card.value);
    game.cards.forEach((value,i)=>{slot.options[i].textContent=`Slot ${i+1} · ${value?'Card '+value:'Empty'}`;});
    card.replaceChildren(...game.zones.filter(zone=>zone.id!==seated).map(zone=>{
      const other=game.cards.indexOf(zone.id);
      return new Option(`Card ${zone.id} · ${other>=0?'slot '+(other+1):'tray'}`,String(zone.id));
    }));
    if([...card.options].some(option=>Number(option.value)===before))card.value=String(before);
    else card.value=String(game.zones.find(zone=>!game.cards.includes(zone.id)).id);
    eject.disabled=!seated;
    run.disabled=!seated;
    seat.textContent=seated?'Swap card':'Install card';
    render();
  }
  slot.addEventListener('change',()=>{selectedBed=null;refreshControls();});
  metric.addEventListener('change',render);
  seat.addEventListener('click',()=>{game.exchange(Number(slot.value),Number(card.value));selectedBed=null;refreshControls();onEdit();});
  eject.addEventListener('click',()=>{game.exchange(Number(slot.value),null);selectedBed=null;refreshControls();onEdit();});
  run.addEventListener('click',()=>{game.run(Number(slot.value));onEdit();});
  dialog.querySelector('header button').addEventListener('click',()=>dialog.close());
  return {
    dialog,
    open(){refreshControls();if(!dialog.open)dialog.showModal();},
    refresh(now){if(dialog.open&&now-lastRender>=250){lastRender=now;render();}},
  };
}
