import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createStudioWalk} from '../examples/meowdoku/web/marble_studio_walk.js';

if(!process.argv[2])throw Error('Pass an exported Studio assets.json');
const player=JSON.parse(readFileSync(process.argv[2],'utf8')).studioPlayer;
class Target {
  listeners=new Map();classList={toggle(){}};pointerLockElement=null;hidden=false;
  addEventListener(name,callback){if(!this.listeners.has(name))this.listeners.set(name,new Set());this.listeners.get(name).add(callback);}
  removeEventListener(name,callback){this.listeners.get(name)?.delete(callback);}
  emit(name,fields={}){const event={type:name,preventDefault(){},...fields};for(const callback of this.listeners.get(name)??[])callback(event);}
  focus(){}requestPointerLock(){globalThis.document.pointerLockElement=this;}
}
globalThis.document=new Target();globalThis.window=new Target();
const canvas=new Target();canvas.canvas=canvas;
const scene=()=>({player,objects:[],unitM:.1,parts:[],table:{enabled:true,width:4,length:4},
  bounds:{leftX:-10,rightX:10,backZ:-10,frontZ:10,floorY:-1,ceilingY:50}});
const walker=createStudioWalk({canvas,scene});
await walker.ready;
walker.enable();
const before=walker.pose().eye;
walker.step(.025);
assert.ok(walker.pose().eye[1]>=before[1]-.001,'the displayed floor supports the body');
document.emit('keydown',{code:'Space',key:' ',repeat:false,target:canvas});
walker.step(.025);
assert.ok(walker.pose().eye[1]>before[1], 'the Living Map compiled law advances a jump in Studio');
walker.dispose();
console.log('Studio walking body compiled physics and floor contact check passed');
