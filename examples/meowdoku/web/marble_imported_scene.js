// The asset is the exact geometry parsed by the incumbent Spectral OBJ/MTL
// importer. Its normalization preserves every OBJ group's relative placement.
// Placement changes only the one world transform shared by all triangles.
export function importedSceneFaces(asset,{width,supportY,materialBase}){
  const geometry=asset?.geometry,vertices=geometry?.vertices,materials=geometry?.material_ids;
  const pbr=geometry?.pbr;
  if(!Array.isArray(vertices)||!vertices.length||vertices.length%9||
      !Array.isArray(materials)||materials.length!==vertices.length/9||
      !Array.isArray(pbr)||pbr.length%16||!pbr.length||
      !Number.isFinite(width)||width<=0||!Number.isFinite(supportY)||!Number.isInteger(materialBase)||materialBase<0)
    throw new Error('Invalid imported scene geometry or material layout');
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
    faces.push([a,b,c,materialBase+materials[i],[normal,normal,normal]]);
  }
  const height=(maxY-minY)*scale,depth=(maxZ-minZ)*scale;
  return {faces,rows:pbr.length/16,pbr,scale,bounds:{width,height,depth},
    frame:{center:[0,supportY+height/2,0],radius:Math.hypot(width,height,depth)/2}};
}
