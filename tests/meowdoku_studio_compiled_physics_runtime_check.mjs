import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createLivingMapPhysicsStepper,instantiateLivingMapPhysics} from
  '../examples/meowdoku/web/living_map_world_physics.js';

if(!process.argv[2])throw Error('Pass an exported Studio assets.json with the Living Map physics product');
const player=JSON.parse(readFileSync(process.argv[2],'utf8')).studioPlayer;
const plugin=player.physics.plugin,instance=await instantiateLivingMapPhysics(plugin);
const parameters=new Map(player.physics.program.parameters.map(parameter=>[parameter.name,parameter.default]));
Object.entries({gravity_y:-9.81,minimum_x:-2,maximum_x:2,minimum_y:1.4,
  maximum_y:4,minimum_z:-2,maximum_z:2,radius:.25}).forEach(([name,value])=>parameters.set(name,value));
const runtime={instance,plugin,parameters};
const step=createLivingMapPhysicsStepper({physicsRuntime:runtime,shaderViewer:{colliders:[]}});
const result=step([0,1.75,0],[0,0,0],.25,.01);
assert.ok(result.position_y_next<1.75&&result.velocity_y_next<0,
  'the original compiled gravity law advances the Studio walking body');
assert.ok(Object.values(result).filter(value=>typeof value==='number').every(Number.isFinite));
console.log('Studio compiled Living Map physics runtime check passed');
