import assert from 'node:assert/strict';
import {tableGridRects,tableSetupView,tableGrid,snapToGrid,gridPitchUnits,panByPixels,tableSetupPointAt,zoomByWheel,
  clampTableSetupZoom,TABLE_SETUP_ZOOM_LIMITS,orthographic} from '../examples/meowdoku/web/marble_table_setup_view.js';
import {defaultStudioTable,TABLE_TOP_Y} from '../examples/meowdoku/web/marble_studio_table.js';
const near=(a,b,e=1e-6)=>assert(Math.abs(a-b)<e,`${a} != ${b}`);
const table=defaultStudioTable();
const project=(m,[x,y,z])=>{const w=m[3]*x+m[7]*y+m[11]*z+m[15];return [(m[0]*x+m[4]*y+m[8]*z+m[12])/w,(m[1]*x+m[5]*y+m[9]*z+m[13])/w,(m[2]*x+m[6]*y+m[10]*z+m[14])/w];};
const viewPoint=(m,[x,y,z])=>[m[0]*x+m[4]*y+m[8]*z+m[12],m[1]*x+m[5]*y+m[9]*z+m[13],m[2]*x+m[6]*y+m[10]*z+m[14]];
// Straight down at the table centre.
const v=tableSetupView({table,aspect:16/9,topY:TABLE_TOP_Y});
assert.deepEqual(v.target,[0,TABLE_TOP_Y,0]);near(v.eye[0],0);near(v.eye[2],0);assert(v.eye[1]>TABLE_TOP_Y);
const c=viewPoint(v.viewMatrix,v.target);near(c[0],0);near(c[1],0);assert(c[2]<0);near(c[2],-(v.eye[1]-TABLE_TOP_Y));
const down=viewPoint(v.viewMatrix,[0,TABLE_TOP_Y-1,0]);assert(down[2]<c[2]);// below the top is farther
// +X is screen right, -Z (back) is screen up.
assert(viewPoint(v.viewMatrix,[1,TABLE_TOP_Y,0])[0]>0);assert(viewPoint(v.viewMatrix,[0,TABLE_TOP_Y,-1])[1]>0);
// The whole tabletop is inside the ortho frame at zoom 1, wide and tall aspects, and the frame is tight on one axis.
for(const aspect of [4,16/9,1,.5,.2])for(const t of [table,{width:2,length:20},{width:20,length:2}]) {
  const w=tableSetupView({table:t,aspect}),ps=[];
  for(const x of [-t.width/2,t.width/2])for(const z of [-t.length/2,t.length/2])ps.push(project(multiplyOrtho(w),[x,TABLE_TOP_Y,z]));
  for(const [x,y,z] of ps){assert(Math.abs(x)<=1+1e-6&&Math.abs(y)<=1+1e-6,`aspect ${aspect}`);assert(z>-1&&z<1);}
  assert(Math.max(...ps.map(p=>Math.max(Math.abs(p[0]),Math.abs(p[1]))))>.9);
}
function multiplyOrtho(w){const a=w.projection,b=w.viewMatrix,o=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+r]*b[c*4+k];o[c*4+r]=s;}return o;}
// Orthographic: no perspective division, matrix last row is 0,0,0,1.
assert.deepEqual([v.projection[3],v.projection[7],v.projection[11],v.projection[15]],[0,0,0,1]);
assert.throws(()=>orthographic(1,1,0,1,0,1));
// Grid pitch in Studio units.
near(gridPitchUnits(304.8),25.4/304.8);near(gridPitchUnits(1000),.0254);near(gridPitchUnits(1000,25),.025);
for(const [unitMm,pitchMm] of [[304.8,25.4],[1000,25.4],[304.8,25],[1000,25]]) {
  const g=tableGrid({table,unitMm,pitchMm}),p=pitchMm/unitMm;
  near(g.pitch,p);assert.equal(g.xs.length,2*Math.floor(table.width/2/p+1e-9)+1);assert.equal(g.zs.length,2*Math.floor(table.length/2/p+1e-9)+1);
  g.xs.forEach((x,i)=>{near(x,(i-(g.xs.length-1)/2)*p);assert(Math.abs(x)<=table.width/2+1e-9);});
  g.zs.forEach(z=>assert(Math.abs(z)<=table.length/2+1e-9));
  assert(g.xs.includes(0)||g.xs.some(x=>Math.abs(x)<1e-12));
  assert.equal(g.segments.length,g.xs.length+g.zs.length);
  for(const [x0,z0,x1,z1] of g.segments)assert(x0===x1?(z0===-table.length/2&&z1===table.length/2):(x0===-table.width/2&&x1===table.width/2&&z0===z1));
}
// Exact count at the stated pitch: 4 Studio units of half-width / (25.4/304.8) = 48 lines each side.
assert.equal(tableGrid({table,unitMm:304.8}).xs.length,97);
assert.throws(()=>tableGrid({table:{width:20,length:20},unitMm:1000,pitchMm:1}),RangeError);
// Snapping.
const s={table,unitMm:304.8},p=25.4/304.8;
let r=snapToGrid(.01,-.01,s);near(r[0],0);near(r[1],0);
r=snapToGrid(p*3.4,-p*2.6,s);near(r[0],3*p);near(r[1],-3*p);
r=snapToGrid(100,-100,s);near(r[0],48*p);near(r[1],-24*p);assert(Math.abs(r[0])<=table.width/2&&Math.abs(r[1])<=table.length/2);
near(snapToGrid(.0127*1.01,0,{table,unitMm:1000})[0],.0254);assert.throws(()=>snapToGrid(NaN,0,s));
// Pan and zoom limits.
assert.equal(clampTableSetupZoom(1e9),TABLE_SETUP_ZOOM_LIMITS.max);assert.equal(clampTableSetupZoom(0),TABLE_SETUP_ZOOM_LIMITS.min);
assert.throws(()=>clampTableSetupZoom(NaN));
const far=tableSetupView({table,aspect:2,pan:[100,-100],zoom:1e9});
assert.deepEqual(far.pan,[table.width/2,-table.length/2]);assert.equal(far.zoom,TABLE_SETUP_ZOOM_LIMITS.max);
near(far.halfHeight,tableSetupView({table,aspect:2}).halfHeight/TABLE_SETUP_ZOOM_LIMITS.max);
assert.deepEqual(far.target,[table.width/2,TABLE_TOP_Y,-table.length/2]);
const z2=tableSetupView({table,aspect:2,zoom:2});near(z2.halfHeight*2,tableSetupView({table,aspect:2}).halfHeight);
assert(zoomByWheel(1,-100)>1&&zoomByWheel(1,100)<1);assert.equal(zoomByWheel(1,1e6),TABLE_SETUP_ZOOM_LIMITS.min);
// Dragging right by n pixels moves the table right: the pan point moves left, and the point under the cursor is held.
const base=tableSetupView({table,aspect:2}),np=panByPixels(base,{table,dxPx:50,dyPx:0,canvasHeightPx:500});
near(np[0],-50*base.unitsPerPixel(500));near(np[1],0);
assert.deepEqual(panByPixels(base,{table,dxPx:1e9,dyPx:-1e9,canvasHeightPx:500}),[-table.width/2,table.length/2]);
// Two pointer moves before one draw: the view (pixel scale) is stale, the pan state is not; both deltas count.
let held=[0,0];
for(let i=0;i<2;i++)held=panByPixels(base,{table,pan:held,dxPx:10,dyPx:0,canvasHeightPx:500});
near(held[0],-20*base.unitsPerPixel(500));near(held[1],0);
const [px,pz]=tableSetupPointAt(base,.5,.5);near(px,0);near(pz,0);
const [cx,cz]=tableSetupPointAt(base,1,0);near(cx,base.halfWidth);near(cz,-base.halfHeight);
assert.throws(()=>tableSetupView({table:{width:0,length:4},aspect:1}),RangeError);
assert.throws(()=>tableSetupView({table,aspect:0}),RangeError);
// Rectangles: one per line, clipped to the tabletop, of the requested width.
const rects=tableGridRects({table,unitMm:304.8,lineWidth:.01}),g0=tableGrid({table,unitMm:304.8});
assert.equal(rects.length,g0.segments.length);
for(const [x0,z0,x1,z1] of rects){assert(x0>=-table.width/2&&x1<=table.width/2&&z0>=-table.length/2&&z1<=table.length/2);assert(x1>x0&&z1>z0);}
near(rects[48][2]-rects[48][0],.01);near(rects[0][2]-rects[0][0],.005);
assert.throws(()=>tableGridRects({table,unitMm:304.8,lineWidth:0}),RangeError);
console.log('meowdoku table setup view check passed');
