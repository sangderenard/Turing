// The asset is the exact geometry parsed by the incumbent Spectral OBJ/MTL
// importer. Its normalization preserves every OBJ group's relative placement.
// Placement changes only the one world transform shared by all triangles.
import {studioRoomBounds} from './marble_room.js';
import {tableFloorDrop,TABLE_TOP_Y} from './marble_studio_table.js';

// "place" rests the scene on the product table when the table is up, else on
// the floor; "replace" stands it on the floor of an otherwise empty room.
export function importedSceneSupportY({placement,table,roomScale}){
  if(!['place','replace'].includes(placement))throw new Error('Scene placement must be place or replace');
  return placement==='place'&&table.enabled?TABLE_TOP_Y:studioRoomBounds(roomScale,tableFloorDrop(table)).floorY;
}

// An engine_toy machine's OBJ names its materials by Studio catalogue name.
// Each asset material then takes that catalogue row, not an MTL-derived row.
export function catalogueMaterialRows(asset,index){
  const names=asset?.geometry?.material_names;
  if(!Array.isArray(names)||!names.length)throw new Error('Imported scene names no materials');
  return names.map(name=>{
    if(!Object.hasOwn(index,name)||!Number.isInteger(index[name]))
      throw new Error(`OBJ material ${name} is not a Studio catalogue material`);
    return index[name];
  });
}

// A shot's frame: the states of one machine photographed to compose together
// (a cabinet door closed and open) share one placement and one picture frame.
// frame.obj_bounds_m is this OBJ's own box and frame.bounds_m the shot's box
// (every state's box together), both in OBJ metres. The geometry is a uniform
// rescale of the OBJ, so the two boxes carry the shot's box into geometry
// coordinates exactly; placement then centres, rests and scales by it.
export function validateSceneFrame(frame){
  if(frame===undefined)return null;
  const box=b=>b&&[b.min,b.max].every(v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite))&&b.min.every((v,i)=>b.max[i]>v);
  if(!frame||typeof frame!=='object'||!box(frame.obj_bounds_m)||!box(frame.bounds_m))
    throw new Error('Scene frame is {obj_bounds_m, bounds_m}, two OBJ-metre boxes {min, max}');
  if(!frame.obj_bounds_m.min.every((v,i)=>v>=frame.bounds_m.min[i]-1e-9&&frame.obj_bounds_m.max[i]<=frame.bounds_m.max[i]+1e-9))
    throw new Error('A scene frame contains this OBJ\'s own box');
  return {obj_bounds_m:frame.obj_bounds_m,bounds_m:frame.bounds_m};
}

// materialBase: the asset's own MTL rows start there (the page writes them).
// materialRows: one existing Studio row per asset material, used as given.
export function importedSceneFaces(asset,{width,supportY,materialBase=null,materialRows=null,frame=null}){
  const geometry=asset?.geometry,vertices=geometry?.vertices,materials=geometry?.material_ids;
  const pbr=geometry?.pbr;
  if(!Array.isArray(vertices)||!vertices.length||vertices.length%9||
      !Array.isArray(materials)||materials.length!==vertices.length/9||
      !Array.isArray(pbr)||pbr.length%16||!pbr.length||
      !Number.isFinite(width)||width<=0||!Number.isFinite(supportY)||
      (materialRows===null?!Number.isInteger(materialBase)||materialBase<0:
        materialBase!==null||!Array.isArray(materialRows)||materialRows.length!==pbr.length/16||
        !materialRows.every(row=>Number.isInteger(row)&&row>=0)))
    throw new Error('Invalid imported scene geometry or material layout');
  const row=materialRows===null?id=>materialBase+id:id=>materialRows[id];
  // declared light groups (obj_assets: `g light:<name>`), one per triangle or absent
  const lightGroups=geometry.light_groups;
  if(lightGroups!==undefined&&(!Array.isArray(lightGroups)||lightGroups.length!==materials.length||
      !lightGroups.every(g=>Number.isInteger(g)&&g>=-1)))
    throw new Error('Imported scene light groups do not match its triangles');
  if(!vertices.every(Number.isFinite)||!pbr.every(Number.isFinite)||
      !materials.every(id=>Number.isInteger(id)&&id>=0&&id<pbr.length/16))
    throw new Error('Imported scene contains invalid coordinates or materials');
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity,minZ=Infinity,maxZ=-Infinity;
  for(let i=0;i<vertices.length;i+=3){
    minX=Math.min(minX,vertices[i]);maxX=Math.max(maxX,vertices[i]);
    minY=Math.min(minY,vertices[i+1]);maxY=Math.max(maxY,vertices[i+1]);
    minZ=Math.min(minZ,vertices[i+2]);maxZ=Math.max(maxZ,vertices[i+2]);
  }
  if(!(maxX>minX))throw new Error('Imported scene has no horizontal extent');
  const geometryBounds={min:[minX,minY,minZ],max:[maxX,maxY,maxZ]};
  // The box placement works from: this geometry's own, or the shot's frame
  // carried into geometry coordinates by the two OBJ boxes.
  let box=geometryBounds;
  if(frame){
    const o=frame.obj_bounds_m,k=(maxX-minX)/(o.max[0]-o.min[0]);
    const toGeometry=p=>p.map((v,i)=>geometryBounds.min[i]+(v-o.min[i])*k);
    box={min:toGeometry(frame.bounds_m.min),max:toGeometry(frame.bounds_m.max)};
  }
  [minX,minY,minZ]=box.min;[maxX,maxY,maxZ]=box.max;
  const scale=width/(maxX-minX),cx=(minX+maxX)/2,cz=(minZ+maxZ)/2;
  const point=i=>[(vertices[i]-cx)*scale,supportY+(vertices[i+1]-minY)*scale,(vertices[i+2]-cz)*scale];
  const faces=[];
  for(let i=0;i<materials.length;i++){
    const a=point(i*9),b=point(i*9+3),c=point(i*9+6);
    const u=b.map((v,k)=>v-a[k]),v=c.map((x,k)=>x-a[k]);
    const cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const length=Math.hypot(...cross);
    if(!(length>0))throw new Error('Imported scene contains a degenerate triangle');
    const normal=cross.map(x=>x/length);
    const face=[a,b,c,row(materials[i]),[normal,normal,normal]];
    // the triangle's declared light group (studioPhongEmissiveMeshLights), a
    // named property: a face's slots stay the 5 or 6 every consumer expects
    if(lightGroups&&lightGroups[i]>=0)face.lightGroup=lightGroups[i];
    faces.push(face);
  }
  const height=(maxY-minY)*scale,depth=(maxZ-minZ)*scale;
  // place: a point in the asset geometry's coordinates, carried by the same placement;
  // geometryBounds: that geometry's box, before placement.
  const place=p=>[(p[0]-cx)*scale,supportY+(p[1]-minY)*scale,(p[2]-cz)*scale];
  // framePoints: with a shot frame, the frame box's corners in Studio units,
  // which the machine page fits and crops to (the same for every state).
  const framePoints=frame?[0,1,2,3,4,5,6,7].map(n=>place([n&1?maxX:minX,n&2?maxY:minY,n&4?maxZ:minZ])):null;
  return {faces,rows:pbr.length/16,pbr,scale,place,geometryBounds,bounds:{width,height,depth},framePoints,
    frame:{center:[0,supportY+height/2,0],radius:Math.hypot(width,height,depth)/2}};
}
