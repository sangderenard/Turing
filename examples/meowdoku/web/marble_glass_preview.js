// Raster-only draw planning. Saved geometry and ray material tables are untouched.
export function isOpaquePreviewMaterial(transmission, opacity) {
  // Conservative at grazing angles: only fully non-transmissive surfaces
  // write depth. A partially reflective glass surface stays in sorted draws.
  return opacity >= 0.999 && transmission <= 0;
}

export function triangleCentres(faces) {
  return faces.map(([a,b,c])=>a.map((x,k)=>(x+b[k]+c[k])/3));
}

export function transparentDepthCategories(faces) {
  // Light-field ownership calls the tabletop "stage". Depth ordering needs
  // the physical surface identity, without changing that receiver contract.
  return faces.map(face=>face.previewDepthCategory??
    (face.sceneCategory==='subject'?'subject':null));
}

export function transparentTriangleOrder(centres, modelView, slabFaces, categories, tableTopY = -1) {
  // OpenGL view space looks down -Z: more negative is farther away.
  // A centroid sort improves crossing shells, but is not order-independent
  // transparency for intersecting triangles and cannot reproduce refraction.
  const depths=centres.map(([x,y,z])=>modelView[2]*x+modelView[6]*y+modelView[10]*z);
  const triangles=Array.from({length:centres.length},(_,i)=>i)
    .sort((a,b)=>depths[a]-depths[b]||a-b);
  if(slabFaces?.size) {
    // A ray through a convex slab always sees the outward-facing entrance
    // in front of its exit. Sorting its two large triangles per side by
    // centroid alone can reverse their blend across an entire diagonal.
    // Furniture and subject are in world space, so the rigid view puts
    // the eye at -transpose(R)*t. Preserve every other triangle's slot.
    const eye=[0,4,8].map(i=>-(modelView[i]*modelView[12]+modelView[i+1]*modelView[13]+modelView[i+2]*modelView[14]));
    const far=[],near=[],slots=[];
    triangles.forEach((id,k)=>{
      const n=slabFaces.get(id);
      if(!n)return;
      const p=centres[id];
      const facing=n.reduce((sum,x,i)=>sum+x*(eye[i]-p[i]),0);
      (facing>0?near:far).push(id);
      slots.push(k);
    });
    const ordered=far.concat(near);
    slots.forEach((k,i)=>{triangles[k]=ordered[i];});
  }
  // The marble is tangent to or above the table plane. A slab triangle's
  // centroid can be nearer than the marble while the pixels they share are
  // farther away, especially for a wide glass tabletop. Their plane-side
  // relationship gives an exact order for those two disjoint objects.
  if(categories?.length===centres.length&&categories.includes('table')&&categories.includes('subject')) {
    // Column-major view matrix: the world-space eye is -R^T t.  The Y
    // component uses column 1, not row 1; a pitched orbit otherwise flips
    // the table/subject order as the camera distance changes.
    const eyeY=-(modelView[4]*modelView[12]+modelView[5]*modelView[13]+modelView[6]*modelView[14]);
    const slots=[],table=[],subject=[];
    triangles.forEach((id,k)=>{
      if(categories[id]==='table'){slots.push(k);table.push(id);}
      else if(categories[id]==='subject'){slots.push(k);subject.push(id);}
    });
    const order=eyeY>=tableTopY?table.concat(subject):subject.concat(table);
    slots.forEach((k,i)=>{triangles[k]=order[i];});
  }
  const indices=new Uint32Array(triangles.length*3);
  triangles.forEach((i,k)=>indices.set([3*i,3*i+1,3*i+2],3*k));
  return indices;
}
