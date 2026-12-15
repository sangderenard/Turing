import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createGardenGame} from '../examples/meowdoku/web/marble_garden.js';
import {createPropertyNavigation} from '../examples/meowdoku/web/marble_property.js';
import {createWeatherStation} from '../examples/meowdoku/web/marble_property_services.js';

const {walk,garden_play:spec,property_services:services,sun,placements}=
  JSON.parse(readFileSync(process.argv[2],'utf8'));
const nav=createPropertyNavigation(walk,spec,services);
const weather=createWeatherStation(services.weather,sun);
const game=createGardenGame(spec,nav,null,{rain:()=>weather.sky().rain});

for(let i=0;i<game.cards.length;i++)game.exchange(i,i+1);
game.step(1);
assert(game.meter.state.waiting>0,'the installed meter must limit simultaneous sprinkler demand');
assert(game.meter.state.flow<=spec.water_meter.rated_l_s+1e-10);
assert(game.zones.filter(zone=>zone.flow).every(zone=>zone.pressure>=spec.water_meter.min_kpa));
assert(Math.abs(game.meter.state.total-game.zones.reduce((sum,zone)=>sum+zone.applied,0))<1e-8);
game.meter.toggle();
game.step(1);
assert.equal(game.meter.state.flow,0);
assert(game.zones.every(zone=>zone.flow===0));

const [first,second]=game.zones;
const barrow=game.wheelbarrow;
assert(barrow.assign(0,{region:first.region,profile:'sand'}));
assert.equal(barrow.assign(1,{region:first.region,profile:'clay'}),false);
assert.equal(barrow.assign(1,{region:'property/sky',profile:'clay'}),false);
assert.equal(barrow.assign(1,{region:second.region,profile:'rubber'}),false);
assert.equal(barrow.profile(first.region).label,'Sand');
assert.equal(barrow.profile(second.region).label,'Loam');
assert.equal(barrow.exchange(-barrow.dirt-1),false);
assert.equal(barrow.exchange(spec.wheelbarrow.capacity_l),false);

const block=first.tiles[0];
const x=(block.minimum[0]+block.maximum[0])/2,z=(block.minimum[1]+block.maximum[1])/2;
const height=nav.terrain.get(block.part).base;
const eye=[x+.65,height+1.65,z];
const digging={eye,target:[x,height,z],body:{radius:.25}};
const before=barrow.dirt;
assert.equal(game.edit(digging,-1),'Dug one soil layer.');
assert(Math.abs(barrow.dirt-before-37.5)<1e-8);
assert.equal(game.edit({...digging,target:[x,height-.15,z]},1),'Filled one soil layer.');
assert(Math.abs(barrow.dirt-before)<1e-8);

assert.equal(weather.assign('sun','rain'),false);
assert(weather.assign('cloud','rain'));
assert(weather.assign('season','winter'));
assert(weather.assign('moon','moon'));
assert(weather.sky().rain>0);
assert(weather.sky().color[0]<sun.color_linear[0]);
const unwatered=game.zones.at(-1);
assert.equal(unwatered.applied,0);
game.step(1);
assert(unwatered.soil>0);
assert.equal(unwatered.applied,0);
assert.equal(game.meter.state.flow,0);
const restored=createGardenGame(spec,createPropertyNavigation(walk,spec,services),game.snapshot());
assert.deepEqual(restored.snapshot(),game.snapshot());
assert.deepEqual(createWeatherStation(services.weather,sun,weather.snapshot()).sky(),weather.sky());

const deck=walk.terrain_surfaces.find(surface=>surface.part.endsWith('roof-weather-station.landing'));
assert(deck,'the ladder must lead to a registered roof landing surface');
const [rx,ry,rz]=services.weather.access.to;
const support=nav.sampleContactSurface(rx,rz,ry-1.60,ry-1.75,-1);
assert.equal(support.identity,deck.part);
assert.equal(services.generator.modes.find(mode=>mode.label==='RUN').running,true);
assert(placements.some(row=>row[3]===services.generator.flywheel),'the Studio export must include the installed engine flywheel');
console.log('Property services preserve circuit and terrain volumes, enforce card addresses and restore state.');
