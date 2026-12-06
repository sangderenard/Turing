import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createLivingMapPhysicsStepper,instantiateLivingMapPhysics} from
  '../examples/meowdoku/web/living_map_world_physics.js';

const source=readFileSync(new URL('../src/compiler/abstract_ui_div_map.py',import.meta.url),'utf8').replaceAll('\r\n','\n');
const bridge=readFileSync(new URL('../examples/meowdoku/web/living_map_world_physics.js',import.meta.url),'utf8').replaceAll('\r\n','\n');
for(const name of ['selectWallContact','runCompiledPhysicsState']){
  const extract=text=>{
    const start=text.indexOf(`function ${name}(`);
    assert.ok(start>=0,name);
    return text.slice(start).match(/^[\s\S]*?^\}/m)?.[0];
  };
  assert.equal(extract(bridge),extract(source),`${name} must remain the Living Map function`);
}
const physicsRuntime={instance:null,plugin:null,parameters:new Map()},shaderViewer={colliders:[]};
const step=createLivingMapPhysicsStepper({physicsRuntime,shaderViewer});
assert.equal(step([0,1,0],[0,0,0],.25,.01),null,'no stand-in step before the real compiled product');
await assert.rejects(()=>instantiateLivingMapPhysics({}),/missing/);
console.log('Studio compiled Living Map physics source parity check passed');
