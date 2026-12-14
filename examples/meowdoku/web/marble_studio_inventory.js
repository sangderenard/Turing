// Studio's mutable view of the Living Map EntityInventory, Hotbar and
// PlacementPolicy records exported by web_export.py. The player owns inventory;
// a scene object keeps its identity and semantic owner through custody changes.
const copy = value => structuredClone(value);

export function createStudioInventory(player, objects) {
  if (player?.inventory?.schema !== 'abstract-ui-tools-v0' ||
      player?.hotbar?.schema !== 'abstract-ui-hotbar-v0' ||
      player?.placement?.schema !== 'abstract-ui-placement-v0' ||
      player.hotbar.inventory !== player.inventory.identity ||
      player.inventory.owner !== player.control_policy?.actor)
    throw Error('Studio needs the Living Map player inventory, hotbar and placement records');
  const inventory=copy(player.inventory),hotbar=copy(player.hotbar),placement=copy(player.placement);
  const world=new Map(objects.map(object=>[object.identity,copy(object)]));
  if(world.size!==objects.length)throw Error('Studio scene identities must be unique');
  const itemFor=identity=>inventory.items.find(item=>item.entity===identity);
  const objectFor=identity=>{
    const object=world.get(identity);
    if(!object)throw Error(`Studio has no scene object ${identity}`);
    return object;
  };
  function syncObjects(objects,allowedIds=null){
    for(const source of objects){
      const current=world.get(source.identity);
      if(!current){world.set(source.identity,copy(source));continue;}
      current.label=source.label;
      if(current.placement.custody==='placed'){
        current.center=copy(source.center);
        current.source_container=source.source_container;
      }
    }
    if(allowedIds){
      const allowed=new Set(allowedIds);
      for(const identity of world.keys())if(!allowed.has(identity)){
        world.delete(identity);
        const item=itemFor(identity);
        if(item){inventory.items.splice(inventory.items.indexOf(item),1);
          for(const slot of hotbar.slots)if(slot.item===item.identity)slot.item=null;}
      }
    }
  }
  function take(identity,preferredSlot=null){
    const object=objectFor(identity);
    if(object.placement.custody!=='placed')return false;
    if(inventory.items.some(item=>item.entity===identity&&item.quantity>0))return false;
    const free=hotbar.slots.filter(slot=>!slot.item||
      inventory.items.find(item=>item.identity===slot.item)?.quantity===0);
    const available=free.find(slot=>slot.number===preferredSlot)??free[0];
    if(!available)return false;
    const item=itemFor(identity)??{
      identity:`${inventory.identity}/held:${identity}`,entity:identity,name:object.label,
      is_tool:false,slot:available.number,quantity:0,maximum_stack:1,stack_key:null,
      properties:{operation:'place-preserved-object',tool:placement.identity.replace('/placement','/tools/placement')},
    };
    if(!itemFor(identity))inventory.items.push(item);
    for(const slot of hotbar.slots)if(slot.item===item.identity)slot.item=null;
    item.quantity=1;item.slot=available.number;available.item=item.identity;
    object.placement={...object.placement,custody:'inventory',
      original_center:copy(object.center),semantic_owner:object.semantic_owner,
      source_container:object.source_container};
    hotbar.active_slot=available.number;
    return true;
  }
  function selectSlot(number){
    const slot=hotbar.slots.find(candidate=>candidate.number===number);
    if(!slot)return false;
    hotbar.active_slot=number;
    return true;
  }
  function selected(){
    const slot=hotbar.slots.find(candidate=>candidate.number===hotbar.active_slot);
    const item=inventory.items.find(candidate=>candidate.identity===slot?.item);
    return item?.quantity>0?item:null;
  }
  function place(identity,center,sourceContainer){
    const object=objectFor(identity),item=itemFor(identity);
    if(object.placement.custody!=='inventory'||!item||item.quantity!==1||
       !Array.isArray(center)||center.length!==3||!center.every(Number.isFinite))return false;
    object.center=copy(center);
    object.source_container=sourceContainer;
    object.placement={...object.placement,custody:'placed',source_container:sourceContainer};
    item.quantity=0;
    return true;
  }
  function snapshot(exclude=null){
    const saved={inventory:copy(inventory),hotbar:copy(hotbar),objects:[...world.values()].map(copy)};
    if(exclude){
      const item=saved.inventory.items.find(row=>row.entity===exclude);
      saved.objects=saved.objects.filter(object=>object.identity!==exclude);
      saved.inventory.items=saved.inventory.items.filter(row=>row.entity!==exclude);
      for(const slot of saved.hotbar.slots)if(slot.item===item?.identity)slot.item=null;
    }
    return saved;
  }
  function restore(saved,allowedIds){
    const allowed=new Set(allowedIds),held=new Set();
    if(!saved||saved.inventory?.schema!==inventory.schema||
       saved.inventory.identity!==inventory.identity||saved.inventory.owner!==inventory.owner||
       saved.hotbar?.schema!==hotbar.schema||saved.hotbar.identity!==hotbar.identity||
       saved.hotbar.inventory!==inventory.identity||!Array.isArray(saved.inventory.items)||
       !Array.isArray(saved.hotbar.slots)||saved.hotbar.slots.length!==hotbar.slots.length||
       !Array.isArray(saved.objects))throw Error('The saved Living Map inventory does not belong to this Studio player');
    const restored=new Map();
    for(const object of saved.objects){
      if(!allowed.has(object.identity)||restored.has(object.identity)||object.semantic_owner!=='studio'||
         !Array.isArray(object.center)||object.center.length!==3||!object.center.every(Number.isFinite)||
         !['placed','inventory'].includes(object.placement?.custody))
        throw Error('The saved Studio scene has an invalid object identity or custody');
      const source=world.get(object.identity);
      if(!source&&object.placement.custody!=='inventory')
        throw Error('A saved placed object is absent from the current Studio scene');
      restored.set(object.identity,object.placement.custody==='inventory'?copy(object):copy(source));
      if(object.placement.custody==='inventory')held.add(object.identity);
    }
    for(const [identity,source] of world)if(!restored.has(identity))restored.set(identity,copy(source));
    const items=new Map();
    for(const item of saved.inventory.items){
      if(typeof item.identity!=='string'||items.has(item.identity)||!allowed.has(item.entity)||
         ![0,1].includes(item.quantity)||!Number.isInteger(item.slot)||item.slot<1||item.slot>10)
        throw Error('The saved Living Map item is invalid');
      items.set(item.identity,copy(item));
    }
    for(const slot of saved.hotbar.slots){
      const current=hotbar.slots.find(candidate=>candidate.number===slot.number);
      if(!current||slot.key!==current.key||slot.item!==null&&items.get(slot.item)?.slot!==slot.number)
        throw Error('The saved Living Map hotbar does not match its inventory');
    }
    if(saved.hotbar.active_slot!==null&&!hotbar.slots.some(slot=>slot.number===saved.hotbar.active_slot))
      throw Error('The saved Living Map active slot is invalid');
    for(const identity of held)if(![...items.values()].some(item=>item.entity===identity&&item.quantity===1))
      throw Error('A held Studio object has no inventory item');
    for(const item of items.values())if(item.quantity===1&&!held.has(item.entity))
      throw Error('An inventory item has no held Studio object');
    inventory.items.splice(0,inventory.items.length,...items.values());
    hotbar.slots.splice(0,hotbar.slots.length,...saved.hotbar.slots.map(copy));
    hotbar.active_slot=saved.hotbar.active_slot;
    world.clear();for(const [identity,object] of restored)world.set(identity,object);
  }
  return Object.freeze({inventory,hotbar,placement,world,objectFor,syncObjects,take,selectSlot,selected,place,snapshot,restore});
}

// The Living Map's edit-persistence contract uses a world-scoped cookie and
// local-storage fallback. Studio stores its actual EntityInventory/Hotbar rows
// together with the optics station that supplies their world identities.
export function studioAssemblyPersistence(player,{doc=globalThis.document,storage}={}){
  const contract=player?.persistence;
  if(contract?.schema!=='abstract-ui-edit-persistence-v0'||contract.scope!=='studio'||
     contract.primary!=='cookie'||contract.fallback!=='local-storage'||
     contract.contents!=='inventory-and-optics-station'||contract.version!==1)
    throw Error('Studio needs the Living Map edit-persistence contract');
  const scope=contract.scope,hash=[...scope].reduce((n,ch)=>((n*31+ch.charCodeAt(0))>>>0),2166136261).toString(16);
  const cookieName=`abstractui_edits_${hash}`,storageKey=`abstractui:edits:${scope}`;
  if(storage===undefined)try{storage=globalThis.localStorage;}catch{storage=null;}
  let sequence=0;
  const payload=()=>{
    let cookieValue=null,storedValue=null;
    try{const cookie=doc.cookie.split('; ').find(value=>value.startsWith(`${cookieName}=`));
      if(cookie)cookieValue=JSON.parse(decodeURIComponent(cookie.slice(cookie.indexOf('=')+1)));}catch{}
    try{const stored=storage?.getItem(storageKey);if(stored)storedValue=JSON.parse(stored);}catch{}
    sequence=Math.max(sequence,cookieValue?.revision??0,storedValue?.revision??0);
    return (storedValue?.revision??-1)>=(cookieValue?.revision??-1)?storedValue:cookieValue;
  };
  return Object.freeze({
    load(){const value=payload();return value?.version===contract.version?value:null;},
    save(station,inventory,exclude){const value=JSON.stringify({version:contract.version,revision:++sequence,
      station,player:inventory.snapshot(exclude)});
      let cookieStored=false;
      try{doc.cookie=`${cookieName}=${encodeURIComponent(value)}; max-age=31536000; SameSite=Lax; path=/`;
        cookieStored=doc.cookie.split('; ').some(entry=>entry===`${cookieName}=${encodeURIComponent(value)}`);}catch{}
      try{storage?.setItem(storageKey,value);}catch{if(!cookieStored)throw Error('Studio scene storage is unavailable');}
      return cookieStored?'cookie+local-storage':'local-storage';},
  });
}
