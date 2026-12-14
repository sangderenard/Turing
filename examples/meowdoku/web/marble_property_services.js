// The property export binds hardware, circuit ratings and card addresses to the installed parts.
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(v,hi));
const number=(v,fallback,hi)=>Number.isFinite(v)?clamp(v,0,hi):fallback;
const slotNumber=(slot,slots)=>Number.isInteger(slot)&&slot>=0&&slot<slots;

export function createIrrigationMeter(spec,saved){
  const state={open:saved?.open!==false,total:number(saved?.total,0,Infinity),flow:0,pressure:0,waiting:0};
  const canFeed=(coefficient)=>{
    const ratio=coefficient/spec.flow_coefficient;
    const linePressure=spec.regulated_kpa/(1+ratio*ratio);
    return Math.min(linePressure,(spec.rated_l_s/coefficient)**2);
  };
  function deliver(requests,dt,clock){
    state.flow=state.pressure=state.waiting=0;
    if(!state.open||!requests.length)return new Map();
    const admitted=[];
    const seen=new Set();
    let demand=0;
    // Rotate first service every four seconds when the header cannot hold every valve open.
    const first=Math.floor(clock/4)%requests.length;
    for(let i=0;i<requests.length;i++){
      const request=requests[(i+first)%requests.length];
      if(!spec.regions.includes(request.region)||seen.has(request.region)||
         !Number.isFinite(request.coefficient)||request.coefficient<=0)continue;
      seen.add(request.region);
      const next=demand+request.coefficient;
      if(canFeed(next)<spec.min_kpa){state.waiting++;continue;}
      admitted.push(request);
      demand=next;
    }
    if(!admitted.length)return new Map();
    state.pressure=canFeed(demand);
    const streams=new Map(admitted.map(request=>[request.region,request.coefficient*Math.sqrt(state.pressure)]));
    for(const flow of streams.values())state.flow+=flow;
    state.total+=state.flow*dt;
    return streams;
  }
  return {state,deliver,toggle(){state.open=!state.open;},snapshot:()=>({open:state.open,total:state.total})};
}

export function createSoilWheelbarrow(spec,navigation,saved){
  const slots=Array(spec.slots).fill(null);
  let dirt=number(saved?.dirt,spec.initial_l,spec.capacity_l);
  const mover=navigation.owners.get(spec.load);
  function updatePile(){
    if(!mover)return;
    const scale=dirt/spec.capacity_l;
    mover.visible=scale>0;
    mover.matrix[5]=scale;
    mover.matrix[13]=spec.load_base_y*(1-scale);
    navigation.revision++;
  }
  function assign(slot,card){
    if(!slotNumber(slot,slots.length))return false;
    if(card){
      if(!spec.regions.includes(card.region)||!Object.hasOwn(spec.profiles,card.profile))return false;
      if(slots.some((row,i)=>i!==slot&&row?.region===card.region))return false;
    }
    slots[slot]=card?{region:card.region,profile:card.profile}:null;
    return true;
  }
  slots.forEach((_,i)=>assign(i,saved?.slots?.[i]??null));
  updatePile();
  return {
    slots,get dirt(){return dirt;},assign,
    profile(region){return spec.profiles[slots.find(row=>row?.region===region)?.profile??'loam'];},
    exchange(litres){
      const next=dirt+litres;
      if(!Number.isFinite(next)||next<-.00001||next>spec.capacity_l+.00001)return false;
      dirt=clamp(next,0,spec.capacity_l);
      updatePile();
      return true;
    },
    snapshot:()=>({dirt,slots}),
  };
}

const skyChannels=['cloud','sun','season','moon'];
const angles=({elevation_deg,azimuth_deg})=>{
  const elevation=elevation_deg*Math.PI/180,azimuth=azimuth_deg*Math.PI/180;
  return [-Math.cos(elevation)*Math.sin(azimuth),-Math.sin(elevation),-Math.cos(elevation)*Math.cos(azimuth)];
};

export function createWeatherStation(spec,sun,saved){
  const cards={};
  function assign(channel,id){
    if(!skyChannels.slice(0,spec.slots).includes(channel))return false;
    if(id!==null&&(!Object.hasOwn(spec.cards,id)||spec.cards[id].channel!==channel))return false;
    cards[channel]=id;
    return true;
  }
  for(const channel of skyChannels)assign(channel,saved?.[channel]??null);
  const active=channel=>spec.cards[cards[channel]];
  const base=()=>{
    const length=Math.hypot(...sun.direction);
    return {elevation_deg:Math.asin(-sun.direction[1]/length)*180/Math.PI,
      azimuth_deg:Math.atan2(-sun.direction[0],-sun.direction[2])*180/Math.PI};
  };
  function sky(){
    const season=active('season')?.value,cloud=active('cloud')?.value??0,moon=active('moon')?.value;
    const solar=active('sun')?.value??base();
    const elevation=clamp(solar.elevation_deg+(season?.elevation_offset_deg??0),5,85);
    const night=Boolean(moon);
    const direction=moon?angles(moon):!active('sun')&&!season?[...sun.direction]:angles({...solar,elevation_deg:elevation});
    const daylight=(season?.daylight??1)*(1-.73*cloud);
    const color=night?[.50,.63,1].map(v=>v*moon.relative_light*(1-.60*cloud)):
      sun.color_linear.map((v,i)=>v*daylight*(elevation<20?[1,.80,.59][i]:1));
    return {direction,color,rain:active('cloud')?.rain_mm_h??0};
  }
  return {cards,assign,sky,snapshot:()=>({...cards})};
}

export function createPropertyServicePanel(title,build){
  const dialog=document.createElement('dialog');
  dialog.className='property-service-panel';
  dialog.setAttribute('aria-label',title);
  const header=document.createElement('header'),heading=document.createElement('h2'),close=document.createElement('button');
  heading.textContent=title;
  close.type='button';
  close.textContent='Close';
  close.addEventListener('click',()=>dialog.close());
  header.append(heading,close);
  dialog.append(header);
  const fields=document.createElement('div');
  dialog.append(fields);
  document.body.append(dialog);
  let render=()=>{};
  return {
    dialog,
    open(){fields.replaceChildren();render=build(fields)??(()=>{});render();if(!dialog.open)dialog.showModal();},
    refresh(){if(dialog.open)render();},
  };
}

export function serviceSelect(text,options){
  const label=document.createElement('label'),select=document.createElement('select');
  select.setAttribute('aria-label',text);
  label.append(text,select);
  for(const [value,name] of options)select.add(new Option(name,value));
  return {label,select};
}

export function createWaterMeterPanel(meter,spec,save){
  return createPropertyServicePanel('Irrigation water meter',fields=>{
    const summary=document.createElement('output'),valve=document.createElement('button');
    valve.type='button';
    valve.addEventListener('click',()=>{meter.toggle();save();render();});
    fields.append(summary,valve);
    function render(){
      const {flow,total,pressure,waiting,open}=meter.state;
      summary.textContent=`${(flow*60).toFixed(1)} L/min · ${pressure.toFixed(0)} kPa · ${total.toFixed(2)} L metered
        · ${(spec.rated_l_s*60).toFixed(1)} L/min rated${waiting?' · '+waiting+' waiting':''}`;
      valve.textContent=open?'Close supply':'Open supply';
    }
    return render;
  });
}

export function createWheelbarrowPanel(barrow,spec,zones,save){
  return createPropertyServicePanel('Soil wheelbarrow',fields=>{
    const stock=document.createElement('output'),message=document.createElement('output');
    const slot=serviceSelect('Slot',barrow.slots.map((_,i)=>[i,`Slot ${i+1}`]));
    const region=serviceSelect('Bed',[['','Choose a bed'],...zones.map(zone=>[zone.region,`Bed ${zone.id}`])]);
    const profile=serviceSelect('Soil profile',Object.entries(spec.profiles).map(([id,row])=>[id,row.label]));
    const install=document.createElement('button'),eject=document.createElement('button');
    for(const [button,label] of [[install,'Seat soil card'],[eject,'Eject card']]){
      button.type='button';button.textContent=label;
    }
    fields.append(stock,slot.label,region.label,profile.label,install,eject,message);
    function controls(){
      const seated=barrow.slots[Number(slot.select.value)];
      region.select.value=seated?.region??'';
      profile.select.value=seated?.profile??'loam';
      eject.disabled=!seated;
      barrow.slots.forEach((row,i)=>{
        const bed=zones.find(zone=>zone.region===row?.region);
        slot.select.options[i].textContent=`Slot ${i+1} · ${bed?'Bed '+bed.id:'Empty'}`;
      });
    }
    slot.select.addEventListener('change',()=>{message.textContent='';controls();});
    install.addEventListener('click',()=>{
      if(!region.select.value){message.textContent='Choose a bed for this card.';return;}
      if(!barrow.assign(Number(slot.select.value),{region:region.select.value,profile:profile.select.value})){
        message.textContent='That bed already has a soil card in another slot.';return;
      }
      save();controls();message.textContent='Soil card seated.';
    });
    eject.addEventListener('click',()=>{
      barrow.assign(Number(slot.select.value),null);save();controls();message.textContent='Soil card ejected.';
    });
    controls();
    return ()=>{stock.textContent=`${barrow.dirt.toFixed(1)} / ${spec.capacity_l.toFixed(0)} L of soil`;};
  });
}

export function createWeatherPanel(station,spec,apply){
  return createPropertyServicePanel('PV weather station',fields=>{
    const channels={cloud:'Weather',sun:'Sun',season:'Season',moon:'Moon'};
    for(const [channel,label] of Object.entries(channels).slice(0,spec.slots)){
      const rows=Object.entries(spec.cards).filter(([,row])=>row.channel===channel);
      const {label:field,select}=serviceSelect(label,[['','Slot empty'],...rows.map(([id,row])=>[id,row.label])]);
      select.value=station.cards[channel]??'';
      select.addEventListener('change',()=>{if(station.assign(channel,select.value||null))apply();});
      fields.append(field);
    }
  });
}

export function createGeneratorPanel(generator,spec,save){
  return createPropertyServicePanel('Standby generator',fields=>{
    const {label,select}=serviceSelect('Start switch',spec.modes.map(({label},i)=>[i,label]));
    const rpm=document.createElement('output');
    select.value=String(generator.mode);
    select.addEventListener('change',()=>{generator.mode=Number(select.value);save();render();});
    fields.append(label,rpm);
    function render(){
      const mode=spec.modes[generator.mode];
      rpm.textContent=mode.running?`Running · ${spec.running_rpm.toLocaleString()} rpm`:
        mode.label==='AUTO'?'Auto · awaiting start request':'Stopped · 0 rpm';
    }
    return render;
  });
}
