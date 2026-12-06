import assert from 'node:assert/strict';
import {createStudioInventory} from '../examples/meowdoku/web/marble_studio_inventory.js';

const player={
  control_policy:{actor:'studio/player'},
  inventory:{schema:'abstract-ui-tools-v0',identity:'studio/player/inventory',owner:'studio/player',items:[]},
  hotbar:{schema:'abstract-ui-hotbar-v0',identity:'studio/player/hotbar',inventory:'studio/player/inventory',active_slot:1,
    slots:Array.from({length:10},(_,i)=>({number:i+1,item:null}))},
  placement:{schema:'abstract-ui-placement-v0',identity:'studio/placement'},
};
const object={identity:'studio/optics/laser-a',label:'Laser A',center:[0,0,0],
  semantic_owner:'studio',source_container:'studio/bench',placement:{custody:'placed'}};
const state=createStudioInventory(player,[object]);
assert.equal(state.take(object.identity),true);
assert.equal(state.selected().entity,object.identity);
assert.equal(state.objectFor(object.identity).placement.semantic_owner,'studio');
assert.equal(state.objectFor(object.identity).placement.source_container,'studio/bench');
state.syncObjects([{...object,center:[5,0,5]}]);
assert.deepEqual(state.objectFor(object.identity).center,[0,0,0],
  'a Studio redraw cannot relocate an object while the player holds it');
assert.equal(state.place(object.identity,[1,2,3],'studio/table'),true);
assert.equal(state.selected(),null);
state.syncObjects([{...object,center:[1,2,3],source_container:'studio/table'},
  {...object,identity:'studio/optics/laser-b',label:'Laser B'}]);
assert.equal(state.objectFor(object.identity).semantic_owner,'studio');
assert.equal(state.objectFor('studio/optics/laser-b').identity,'studio/optics/laser-b');
console.log('Studio Living Map inventory identity and custody check passed');
