import assert from 'node:assert/strict';
import {materialFeatures,materialLabel,registerMaterialFeatures} from '../examples/meowdoku/web/marble_material_labels.js';

// Material lists name what a material does to light, read from its own PBR row, so a glowing
// calibration emitter is not picked for a table by accident.
const row=(o)=>{const r=new Array(16).fill(0);r[7]=1;for(const [k,v] of Object.entries(o))r[k]=v;return r;};
const rows={0:row({8:0,9:30,10:30}),1:row({5:1,6:1.5,7:0}),2:row({5:.6,7:.8}),3:row({4:1}),4:row({})};
registerMaterialFeatures({calibration_cyan:0,marble_clear_glass:1,marble_milk_glass:2,metal_gold:3,black_felt:4,unused:null},id=>rows[id]);
assert.equal(materialLabel('calibration_cyan'),'calibration cyan · glows (0, 30, 30)');
assert.equal(materialLabel('marble_clear_glass'),'marble clear glass · clear');
assert.equal(materialLabel('marble_milk_glass'),'marble milk glass · translucent');
assert.equal(materialLabel('metal_gold'),'metal gold · metal');
assert.equal(materialLabel('black_felt'),'black felt','a plain material keeps its plain name');
assert.equal(materialLabel('not_registered'),'not registered');
assert.deepEqual(materialFeatures(row({8:1,4:1})),['glows (1, 0, 0)','metal']);
console.log('PASS material labels: glowing, clear, translucent and metal materials say so in their lists');
