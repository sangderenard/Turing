import assert from 'node:assert/strict';
import {createStudioInventory,studioAssemblyPersistence} from '../examples/meowdoku/web/marble_studio_inventory.js';

const player={
  control_policy:{actor:'studio/player'},
  inventory:{schema:'abstract-ui-tools-v0',identity:'studio/player/inventory',owner:'studio/player',items:[],active_tool:null},
  hotbar:{schema:'abstract-ui-hotbar-v0',identity:'studio/player/inventory/hotbar',inventory:'studio/player/inventory',
    active_slot:null,slots:Array.from({length:10},(_,index)=>({number:index+1,key:`Digit${(index+1)%10}`,item:null}))},
  placement:{schema:'abstract-ui-placement-v0',identity:'studio/placement'},
  persistence:{schema:'abstract-ui-edit-persistence-v0',scope:'studio',primary:'cookie',fallback:'local-storage',
    contents:'inventory-and-optics-station',version:1},
};
const marble={identity:'studio/subject',label:'Marble',center:[0,1,0],semantic_owner:'studio',
  source_container:'studio/optics/subject-gimbal',placement:{custody:'placed'}};
const laser={identity:'studio/optics/p1',label:'Laser',center:[.2,1,.3],semantic_owner:'studio',
  source_container:'studio/table',placement:{custody:'placed'}};
const station=enabled=>({version:1,bench:false,parts:[{id:'p1',part:'laser-module',enabled,
  support:'table',mount:null,x:.2,z:.3,yaw:0,level:1}]});
const stored=new Map(),storage={getItem:key=>stored.get(key)??null,setItem:(key,value)=>stored.set(key,value)};
const doc={value:'',get cookie(){return this.value;},set cookie(value){this.value=value.split(';')[0];}};
const persist=studioAssemblyPersistence(player,{doc,storage});
const first=createStudioInventory(player,[marble,laser]);
assert.equal(first.take(laser.identity),true);
assert.equal(first.hotbar.active_slot,1);
persist.save(station(false),first);
const oldCookie=doc.cookie;
const second=createStudioInventory(player,[marble]);
const held=persist.load();
second.restore(held.player,['studio/subject','studio/optics/p1']);
assert.equal(held.station.parts[0].enabled,false);
assert.equal(second.world.get(laser.identity).placement.custody,'inventory');
assert.equal(second.selected().entity,laser.identity);
second.syncObjects([marble],['studio/subject','studio/optics/p1']);
assert.equal(second.selected().entity,laser.identity);
assert.equal(second.place(laser.identity,[.4,1,.6],'studio/table'),true);
second.syncObjects([marble,{...laser,center:[.4,1,.6]}],['studio/subject','studio/optics/p1']);
persist.save(station(true),second);
doc.value=oldCookie; // local storage holds the newer edit after a stale cookie.
const third=createStudioInventory(player,[marble,{...laser,center:[.4,1,.6]}]);
const placed=studioAssemblyPersistence(player,{doc,storage}).load();
third.restore(placed.player,['studio/subject','studio/optics/p1']);
assert.equal(placed.station.parts[0].enabled,true);
assert.equal(third.world.get(laser.identity).placement.custody,'placed');
assert.deepEqual(third.world.get(laser.identity).center,[.4,1,.6]);
assert.equal(third.selected(),null);
third.syncObjects([marble],['studio/subject']);
assert.equal(third.world.has(laser.identity),false);
assert.equal(third.inventory.items.some(item=>item.entity===laser.identity),false);
console.log('Studio Living Map inventory and Machine placement survive reload and remove stale scene objects');
