import assert from 'node:assert/strict';
import fs from 'node:fs';
import {phongProjectionWarp,projectionAngle,PHONG_PROJECTION_CODES,PHONG_WARP_MAX_HALF_DEGREES} from '../examples/meowdoku/web/marble_studio_dof.js';
import {imageRadius} from '../examples/meowdoku/web/marble_projection.js';

// The lens pass resamples a wider rectilinear Phong draw into each projection family.
const names=Object.keys(PHONG_PROJECTION_CODES);
assert.deepEqual(names,['rectilinear','equidistant','equisolid','stereographic','orthographic']);
assert.equal(phongProjectionWarp({fov_degrees:40},1.5),null,'rectilinear is drawn directly');
assert.throws(()=>phongProjectionWarp({fov_degrees:40,lens_projection:'pinhole'}),/Unknown lens projection/);

// The shader's laws are the JS laws: read the GLSL text and evaluate it.
const source=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio_dof.js',import.meta.url),'utf8');
const glsl=source.split('float projectionAngle(int code,float r){')[1].split('return -1.0;')[0];
const laws=Object.fromEntries([...glsl.matchAll(/code==(\d)\)\{(?:if\(([^)]*)\))?return ([^;]+);/g)]
  .map(([,code,condition,expression])=>[code,{condition,expression}]));
assert.deepEqual(Object.keys(laws),['1','2','3','4']);
const glslAngle=(code,r)=>{const {condition,expression}=laws[code];
  const ev=e=>Function('r','asin','atan',`return ${e.replace(/3\.14159265359/g,'Math.PI')};`)(r,Math.asin,Math.atan);
  return condition&&!ev(condition)?-1:ev(expression);};

const mod=(x,n)=>((x%n)+n)%n;
for(const [projection,code] of Object.entries(PHONG_PROJECTION_CODES).slice(1)){
  for(const r of [0,1e-6,.3,.99,1,1.7,2,3,Math.PI,4,30]){
    const a=projectionAngle(code,r),g=glslAngle(code,r);
    assert(Math.abs(a-g)<1e-6||(a===-1&&g===-1),`${projection} GLSL law at ${r}`);
    if(a>=0)assert(Math.abs(imageRadius(projection,a,1)-r)<1e-12,`${projection} inverts its forward law at ${r}`);
  }
  for(const [fov,aspect,shift] of [[40,1,[0,0]],[110,1.5,[.1,-.05]],[160,1,[0,0]]]){
    const camera={fov_degrees:fov,lens_projection:projection,tilt_shift:shift},warp=phongProjectionWarp(camera,aspect);
    assert.equal(warp.code,code);assert(warp.sourceFovDegrees<180&&warp.sourceFovDegrees>0);
    // Every screen pixel within the source's reach maps inside the source, back to the same film point.
    let inside=0;
    for(let i=0;i<41;i++)for(let j=0;j<41;j++){
      const uv=[i/40,j/40],film=[(2*uv[0]-1+shift[0])*warp.film[0],(2*uv[1]-1+shift[1])*warp.film[1]];
      const r=Math.hypot(...film),theta=projectionAngle(code,r);
      if(theta<0||theta>warp.maxTheta){assert(warp.beyond,'dark only where the source cannot reach');continue;}
      const slope=r>0?film.map(x=>x/r*Math.tan(theta)):[0,0];
      const src=slope.map((s,k)=>s/warp.source[k]*.5+.5);
      assert(src.every(x=>x>=-1e-12&&x<=1+1e-12),`${projection} ${fov} source inside`);inside++;
      // Back from the source direction to the film by the family's forward law.
      const back=Math.atan(Math.hypot(...slope));assert(Math.abs(imageRadius(projection,back,1)-r)<1e-9);
      if(r>1e-9)assert(Math.abs(mod(Math.atan2(slope[1],slope[0])-Math.atan2(film[1],film[0])+Math.PI,2*Math.PI)-Math.PI)<1e-9);
    }
    assert(inside>0);
  }
}
// Wide fisheye on 6 x 6 at 15 mm: the source stops at the 80 degree cap and says so.
const wide=phongProjectionWarp({fov_degrees:2*Math.atan(.028/.0155)*180/Math.PI,lens_projection:'equidistant'},1);
assert.equal(wide.beyond,true);assert(Math.abs(wide.sourceFovDegrees-2*PHONG_WARP_MAX_HALF_DEGREES)<1e-9);
console.log('PASS Phong projection warp: GLSL laws match, every reachable pixel resamples inside the source and back to its film point, dark only beyond the 80 degree source');
