import {defaultStudioTable,studioTableFaces} from '../examples/meowdoku/web/marble_studio_table.js';
import assert from "node:assert/strict";
import {isOpaquePreviewMaterial,triangleCentres,transparentTriangleOrder,transparentDepthCategories} from "../examples/meowdoku/web/marble_glass_preview.js";
assert(isOpaquePreviewMaterial(0,1),"opaque materials retain opaque pass");
assert(!isOpaquePreviewMaterial(1,0),"dielectric glass uses transparent pass");
assert(!isOpaquePreviewMaterial(0,.5),"ordinary alpha material retains transparency");
const centres=triangleCentres([
  [[-1,0,-1],[1,0,-1],[0,0,-1]],
  [[-1,0,-3],[1,0,-3],[0,0,-3]],
  [[-1,0,-2],[1,0,-2],[0,0,-2]],
]);
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
assert.deepEqual([...transparentTriangleOrder(centres,identity)],[3,4,5,6,7,8,0,1,2]);
const reverse=[...identity];reverse[10]=-1;
assert.deepEqual([...transparentTriangleOrder(centres,reverse)],[0,1,2,6,7,8,3,4,5]);
assert.equal(transparentTriangleOrder([],identity).length,0);
// A large glass tabletop can have a centroid closer to the eye than a marble
// whose projection it covers. The two disjoint objects still have a known
// order from which side of the tabletop the eye occupies.
const crossingCentres=[[0,-1,1],[0,-.5,0]];
const depthCategories=transparentDepthCategories([
  Object.assign([], {sceneCategory:'stage',previewDepthCategory:'table'}),
  Object.assign([], {sceneCategory:'subject'}),
]);
assert.deepEqual(depthCategories,['table','subject']);
const above=[...identity];above[13]=-1;above[14]=-2;
assert.deepEqual([...transparentTriangleOrder(crossingCentres,above,null,depthCategories)],
  [0,1,2,3,4,5]);
const below=[...identity];below[13]=2;below[14]=-2;
assert.deepEqual([...transparentTriangleOrder(crossingCentres,below,null,depthCategories)],
  [3,4,5,0,1,2]);
// Live pitched Studio view: the eye is above Y=-1, although row 1 dot t
// incorrectly reports it below.  The tabletop must blend before the marble.
const pitched=[0.87758255,-0.09524715,0.46986896,0,
  0,0.9800666,0.19866933,0,
  -0.47942555,-0.17434874,0.86008936,0,
  0,0.94759059,-3.25791383,1];
assert.ok(-(pitched[4]*pitched[12]+pitched[5]*pitched[13]+pitched[6]*pitched[14])>-1);
assert.deepEqual([...transparentTriangleOrder(crossingCentres,pitched,null,depthCategories)],
  [0,1,2,3,4,5]);
// Keep both sides of the slab and blend its exits first, also when the
// camera crosses the tabletop without rotating. Other meshes keep their slots.
const slabNormals=new Map();
const table=studioTableFaces(defaultStudioTable(),{marble_milk_glass:0,black_felt:1},-5,part=>{
  if(part.id==='slab')part.faces.forEach((face,i)=>slabNormals.set(i,face[4][0]));
});
const tableCentres=triangleCentres(table);
const order=transparentTriangleOrder(tableCentres,identity);
for(const eye of [[2,1,2],[2,-2,2],[0,-1.06,0]]) {
  const view=identity.slice();
  for(let k=0;k<3;k++)view[12+k]=-eye[k];
  const sorted=transparentTriangleOrder(tableCentres,view,slabNormals);
  const slab=[];
  for(let k=0;k<sorted.length;k+=3) {
    const id=sorted[k]/3;
    if(!slabNormals.has(id))assert.equal(sorted[k],order[k]);
    else slab.push(id);
    assert.equal(sorted[k+1],sorted[k]+1);
    assert.equal(sorted[k+2],sorted[k]+2);
  }
  assert.equal(new Set(slab).size,12);
  const facing=slab.map(id=>Number(slabNormals.get(id).reduce((sum,n,k)=>sum+n*(eye[k]-tableCentres[id][k]),0)>0));
  assert.deepEqual(facing,[...facing].sort());
}
console.log("PASS preview transparency: opaque/transparent partition and camera-dependent back-to-front triangles");
