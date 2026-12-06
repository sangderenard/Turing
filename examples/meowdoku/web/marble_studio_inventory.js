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
  function syncObjects(objects){
    for(const source of objects){
      const current=world.get(source.identity);
      if(!current){world.set(source.identity,copy(source));continue;}
      current.label=source.label;
      if(current.placement.custody==='placed'){
        current.center=copy(source.center);
        current.source_container=source.source_container;
      }
    }
  }
  function take(identity){
    const object=objectFor(identity);
    if(object.placement.custody!=='placed')return false;
    if(inventory.items.some(item=>item.entity===identity&&item.quantity>0))return false;
    const available=hotbar.slots.find(slot=>!slot.item||
      inventory.items.find(item=>item.identity===slot.item)?.quantity===0);
    if(!available)return false;
    const item=itemFor(identity)??{
      identity:`${inventory.identity}/held:${identity}`,entity:identity,name:object.label,
      is_tool:false,slot:available.number,quantity:0,maximum_stack:1,stack_key:null,
      properties:{operation:'place-preserved-object',tool:placement.identity.replace('/placement','/tools/placement')},
    };
    if(!itemFor(identity))inventory.items.push(item);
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
  return Object.freeze({inventory,hotbar,placement,world,objectFor,syncObjects,take,selectSlot,selected,place});
}
