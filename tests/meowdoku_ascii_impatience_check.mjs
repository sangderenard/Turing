import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';

const source=readFileSync(new URL('../examples/meowdoku/ascii_site_pipeline.js',import.meta.url),'utf8');
const context={};
runInNewContext(source,context);
const allowance=context.trainingAllowance;
const now=10000,lateFrame=9990;
const normal=allowance(now,lateFrame,2,4,5,20,2000,9900,0);
assert(Math.abs(normal.ms-1000/30*.05)<1e-9);
assert.equal(normal.forced,false);
const starved=allowance(now,lateFrame,2,4,5,20,2000,7000,7000);
assert(Math.abs(starved.ms-1000/30*.2)<1e-9);
assert.equal(starved.forced,true);
assert.equal(allowance(now,lateFrame,2,4,5,20,2000,7000,9500).forced,false);
assert.equal(allowance(now,Infinity,2,4,5,20,2000,7000,7000).ms,4);
assert.equal(allowance(now,lateFrame,2,4,0,0,2000,7000,7000).ms,0);
console.log({normal:normal.ms,catchup:starved.ms});
