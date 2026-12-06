import assert from 'node:assert/strict';
import {snapOpticsFootprint,opticsPlacementCenter,opticsPlacementRadius} from '../examples/meowdoku/web/marble_optics_station.js';
import {snapToGrid} from '../examples/meowdoku/web/marble_table_setup_view.js';

const table={width:2,length:2},unitMm=1000,pitchMm=100;
const entry={vertices:Float64Array.from([
  -.03,0,-.02,.03,0,-.02,.03,0,.02,-.03,0,.02,
])};
const context={table,unitMm,pitchMm};
assert.deepEqual(snapOpticsFootprint(.23,.17,entry,0,{...context,mode:'center'}),
  snapToGrid(.23,.17,context));
const [x,z]=snapOpticsFootprint(.23,.17,entry,0,{...context,mode:'edge'});
assert.ok(Math.abs((x+.03)/.1-Math.round((x+.03)/.1))<1e-9 ||
  Math.abs((x-.03)/.1-Math.round((x-.03)/.1))<1e-9);
assert.ok(Math.abs((z+.02)/.1-Math.round((z+.02)/.1))<1e-9 ||
  Math.abs((z-.02)/.1-Math.round((z-.02)/.1))<1e-9);
assert.ok(x-.03>=-1&&x+.03<=1&&z-.02>=-1&&z+.02<=1);
assert.throws(()=>snapOpticsFootprint(0,0,{vertices:Float64Array.from([-2,0,0,2,0,0])},0,context),
  /exceeds the table/);
const placed={entry,origin:[.4,1,.6],unitM:1,rotation:[[1,0,0],[0,1,0],[0,0,1]]};
assert.deepEqual(opticsPlacementCenter(placed),[.4,1,.6]);
assert.ok(Math.abs(opticsPlacementRadius(placed)-Math.hypot(.03,.02))<1e-12);
console.log('Studio Machine center and edge snapping check passed');
