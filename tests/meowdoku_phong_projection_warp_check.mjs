import assert from 'node:assert/strict';
import fs from 'node:fs';
import {phongCubeLayout,projectionAngle,projectionScales,projectionDirection,cubeFaceOf,PHONG_CUBE_FACES,
  PHONG_PROJECTION_CODES,PHONG_CUBE_MAX_FACE} from '../examples/meowdoku/web/marble_studio_dof.js';
import {imageRadius} from '../examples/meowdoku/web/marble_projection.js';

// Phong draws a projection family as cube faces about the pupil; the lens pass looks each screen
// pixel up by direction. Every direction on the sphere has a face.
assert.deepEqual(Object.keys(PHONG_PROJECTION_CODES),['rectilinear','equidistant','equisolid','stereographic','orthographic']);
assert.equal(phongCubeLayout({fov_degrees:40},1.5,900),null,'rectilinear is drawn directly');
assert.throws(()=>phongCubeLayout({fov_degrees:40,lens_projection:'pinhole'},1,900),/Unknown lens projection/);

// The shader's laws are the JS laws: read the cube lens program and evaluate its functions.
const source=fs.readFileSync(new URL('../examples/meowdoku/web/marble_studio_dof.js',import.meta.url),'utf8');
const cube=source.split('const CUBE_FRAGMENT=`')[1].split('`;')[0];
const glslFunction=(signature,body)=>Function(...signature,'const vec2=(a,b)=>[a,b];'+body.replace(/\bfloat\s+/g,'let ')
  .replace(/\b(sin|cos|tan|asin|atan)\(/g,'Math.$1(').replace(/3\.14159265359/g,'Math.PI'));
const angleBody=cube.split('float projectionAngle(int code,float r){')[1].split('\n}')[0];
const glslAngle=glslFunction(['code','r'],angleBody.replace(/else if/g,'else if')+'\n');
const scalesBody=cube.split('vec2 projectionScales(int code,float th){')[1].split('\n}')[0];
const glslScales=glslFunction(['code','th'],scalesBody);
for(const code of [1,2,3,4]){
  for(const r of [0,1e-6,.3,.99,1,1.7,2,3,Math.PI,4,30]){
    const a=projectionAngle(code,r),g=glslAngle(code,r);
    assert(Math.abs(a-g)<1e-12,`GLSL law ${code} at ${r}`);
    if(a>=0){
      assert(Math.abs(imageRadius(Object.keys(PHONG_PROJECTION_CODES)[code],a,1)-r)<1e-12);
      const s=projectionScales(code,a),gs=glslScales(code,a);
      assert(Math.abs(s.radial-gs[0])<1e-9&&Math.abs(s.tangential-gs[1])<1e-9,`GLSL scales ${code} at ${r}`);
      // The radial scale is the derivative of the forward law.
      if(a>1e-3&&a<(code===4?Math.PI/2:Math.PI)-1e-3){const h=1e-6,name=Object.keys(PHONG_PROJECTION_CODES)[code];
        const numeric=(imageRadius(name,a+h,1)-imageRadius(name,a-h,1))/(2*h);
        if(Number.isFinite(numeric))assert(Math.abs(numeric-s.radial)<1e-5*Math.max(1,s.radial),`radial scale ${code} at ${a}`);}
    }
  }
}
assert(/int faceOf\(vec3 d\)\{vec3 a=abs\(d\);\s*if\(a\.x>=a\.y&&a\.x>=a\.z\)return d\.x>0\.0\?0:1;\s*if\(a\.y>=a\.z\)return d\.y>0\.0\?2:3;\s*return d\.z>0\.0\?4:5;\}/.test(cube),
  'the shader picks faces as cubeFaceOf does');

// Each face is a rotation taking its axis to the face camera's -Z.
const apply=(rows,d)=>rows.map(r=>r[0]*d[0]+r[1]*d[1]+r[2]*d[2]);
for(const face of PHONG_CUBE_FACES){
  const R=face.rows,det=R[0][0]*(R[1][1]*R[2][2]-R[1][2]*R[2][1])-R[0][1]*(R[1][0]*R[2][2]-R[1][2]*R[2][0])+R[0][2]*(R[1][0]*R[2][1]-R[1][1]*R[2][0]);
  assert.equal(det,1);assert.deepEqual(apply(R,face.axis),[0,0,-1]);
  for(let i=0;i<3;i++)for(let j=0;j<3;j++)assert.equal(face.matrix[j*4+i],R[i][j]),assert.equal(face.matrix3[j*3+i],R[i][j]);
}
// Every direction lands inside its face's 90 degree square.
let rng=7;const random=()=>((rng=(rng*1103515245+12345)%2147483648)/2147483648);
for(let n=0;n<20000;n++){
  const z=2*random()-1,phi=2*Math.PI*random(),s=Math.sqrt(1-z*z),d=[s*Math.cos(phi),s*Math.sin(phi),z];
  const p=apply(PHONG_CUBE_FACES[cubeFaceOf(d)].rows,d);
  assert(-p[2]>0&&Math.abs(p[0])<=-p[2]+1e-12&&Math.abs(p[1])<=-p[2]+1e-12,'direction inside its face');
}

// Screen -> direction follows the family's law and the film azimuth, past 90 degrees.
const fisheye={fov_degrees:2*Math.atan(.028/.0155)*180/Math.PI,lens_projection:'equidistant',tilt_shift:[.05,-.02]};
const layout=phongCubeLayout(fisheye,1,900);
let widest=0;
for(let i=0;i<=60;i++)for(let j=0;j<=60;j++){
  const point=projectionDirection(layout,[i/60,j/60]);if(!point)continue;
  const d=point.direction,theta=Math.acos(-d[2]);widest=Math.max(widest,theta);
  assert(Math.abs(Math.hypot(...d)-1)<1e-12);
  assert(Math.abs(theta-Math.hypot(...point.film))<1e-9,'equidistant: angle equals film radius');
  if(theta>1e-6)assert(Math.abs(Math.atan2(d[1],d[0])-Math.atan2(point.film[1],point.film[0]))<1e-9);
  assert(layout.faces[cubeFaceOf(d)].needed,'every reached direction has its face drawn');
}
assert(widest>Math.PI*150/180,'the preview reaches past 150 degrees from the axis');
assert.equal(layout.faceSize,PHONG_CUBE_MAX_FACE);
// A narrow stereographic view needs only the forward face.
const narrow=phongCubeLayout({fov_degrees:30,lens_projection:'stereographic'},1.5,900);
assert.deepEqual(narrow.faces.map(f=>f.needed),[false,false,false,false,false,true]);
// The texture limit bounds the atlas.
assert.equal(phongCubeLayout(fisheye,1,900,{maxTexture:1536}).faceSize,512);
// The rectilinear lens program is untouched by any of this.
assert(!source.split('const FRAGMENT=`')[1].split('`;')[0].includes('uProjection'));
console.log('PASS Phong cube projection: GLSL laws and face choice match, faces are rotations, every direction lands in its face, screen directions follow the law past 150 degrees, drawn faces cover the frame');
