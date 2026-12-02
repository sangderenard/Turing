// A sampled heightfield remains an open, opaque stage surface. Both renderers
// consume the same triangles and the same material rows.
export const RELIEF_ROWS=16;
let lastPacket,lastDecoded;
function bytes(s,length){
  if(typeof s!=='string'||s.length!==4*Math.ceil(length/3))throw Error('Invalid relief buffer length.');
  const raw=atob(s);
  if(raw.length!==length)throw Error('Truncated relief buffer.');
  return Uint8Array.from(raw,c=>c.charCodeAt(0));
}
function encode(array){return btoa(Array.from(array,x=>String.fromCharCode(x)).join(''));}
export function readRelief(packet){
  if(packet===lastPacket&&lastDecoded)return lastDecoded;
  if(typeof packet!=='string'||packet.length>170000)throw Error('Invalid relief packet.');
  const value=JSON.parse(packet),{columns,rows,aspect,materials}=value;
  if(value.version!==1||![columns,rows].every(n=>Number.isInteger(n)&&n>=2&&n<=96)||
     !Number.isFinite(aspect)||aspect<=0||aspect>32||!Array.isArray(materials)||!materials.length||materials.length>RELIEF_ROWS)
    throw Error('Invalid relief dimensions or material count.');
  for(const row of materials){
    if(!Array.isArray(row)||row.length!==16||!row.every(v=>Number.isFinite(Math.fround(v)))||
       row[5]!==0||row[7]!==1)throw Error('An open relief needs opaque PBR surface materials.');
  }
  const packed=bytes(value.heights,2*columns*rows),view=new DataView(packed.buffer);
  const heights=Float32Array.from({length:columns*rows},(_,i)=>view.getUint16(i*2,true)/65535);
  const slots=bytes(value.slots,2*(columns-1)*(rows-1));
  if(slots.some(i=>i>=materials.length))throw Error('Relief face references an absent material.');
  lastDecoded={columns,rows,aspect,materials,heights,slots};lastPacket=packet;return lastDecoded;
}
export function validateRelief(value){
  if(!value||!['table','floor'].includes(value.mount)||!Number.isFinite(value.width)||value.width<=0||value.width>20||
     !Number.isFinite(value.height)||value.height<0||value.height>2)throw Error('Invalid relief placement.');
  readRelief(value.packet);
  return {mount:value.mount,width:value.width,height:value.height,packet:value.packet};
}
export function reliefFaces(relief,y,firstRow,onPart){
  const {columns,rows,aspect,heights,slots}=readRelief(relief.packet),points=[],faces=[];
  for(let j=0;j<rows;j++)for(let i=0;i<columns;i++){
    points.push([(i/(columns-1)-.5)*relief.width,y+.001+heights[j*columns+i]*relief.height,(j/(rows-1)-.5)*relief.width/aspect]);
  }
  function triangle(i,j,k){
    const a=points[i],b=points[j],c=points[k],u=b.map((v,n)=>v-a[n]),v=c.map((x,n)=>x-a[n]);
    const cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const length=Math.hypot(...cross),n=cross.map(x=>x/length);
    faces.push([a,b,c,firstRow+slots[faces.length],[n,n,n]]);
  }
  for(let j=0;j<rows-1;j++)for(let i=0;i<columns-1;i++){
    const a=j*columns+i;triangle(a,a+columns,a+1);triangle(a+1,a+columns,a+columns+1);
  }
  onPart?.({id:'relief',bodyId:'relief',construction:'heightfield',closed:false,convex:false,faces});
  return faces;
}
export function writeReliefRows(pbr,firstRow,relief){
  if(!relief)return;
  readRelief(relief.packet).materials.forEach((row,i)=>pbr.data.set(row,(firstRow+i)*pbr.stride));
}
export function reliefCenterHeight(r){
  if(r?.mount!=='table')return 0;
  const {columns,rows,heights}=readRelief(r.packet),x=(columns-1)/2,y=(rows-1)/2;
  const a=Math.floor(y)*columns+Math.floor(x),u=x%1,v=y%1;
  return .001+r.height*((1-u-v)*heights[a]+u*heights[a+1]+v*heights[a+columns]);
}
export async function depthImagePacket(file,material){
  const image=await createImageBitmap(file);
  try{
    const aspect=image.width/image.height,scale=Math.min(1,96/Math.max(image.width,image.height));
    const c=document.createElement('canvas');c.width=Math.max(2,Math.round(image.width*scale));c.height=Math.max(2,Math.round(image.height*scale));
    const ctx=c.getContext('2d');ctx.drawImage(image,0,0,c.width,c.height);
    const rgba=ctx.getImageData(0,0,c.width,c.height).data,packed=new Uint8Array(c.width*c.height*2),v=new DataView(packed.buffer);
    for(let i=0;i<packed.length/2;i++)v.setUint16(i*2,257*rgba[4*i],true);
    return JSON.stringify({version:1,columns:c.width,rows:c.height,aspect,materials:[material],
      heights:encode(packed),slots:encode(new Uint8Array(2*(c.width-1)*(c.height-1)))});
  }finally{image.close();}
}

// Spectral's OBJ loader has already triangulated, normalized and assigned MTL
// rows. Sample that surface on a bounded grid for the shared Studio/transport
// geometry budget. Reject missing cells, folds and arbitrary subject meshes.
export function packetFromObj(geometry){
  const {vertices,material_ids,pbr}=geometry,xs=new Set(),ys=new Set();
  let low=Infinity,high=-Infinity;
  for(let i=0;i<vertices.length;i+=3){
    xs.add(vertices[i]);ys.add(vertices[i+1]);low=Math.min(low,vertices[i+2]);high=Math.max(high,vertices[i+2]);
  }
  const x=[...xs].sort((a,b)=>a-b),y=[...ys].sort((a,b)=>b-a),nx=x.length,ny=y.length;
  if(nx<2||ny<2||2*(nx-1)*(ny-1)!==material_ids.length)throw Error('Choose a rectangular XY heightfield OBJ.');
  const xi=new Map(x.map((v,i)=>[v,i])),yi=new Map(y.map((v,i)=>[v,i]));
  const z=new Float32Array(nx*ny).fill(NaN),cells=new Array((nx-1)*(ny-1));
  for(let f=0;f<material_ids.length;f++){
    const a=[],b=[];
    for(let k=0;k<3;k++){
      const n=9*f+3*k,i=xi.get(vertices[n]),j=yi.get(vertices[n+1]),h=vertices[n+2],idx=j*nx+i;
      if(Number.isFinite(z[idx])&&z[idx]!==h)throw Error('Folded surfaces cannot be mounted as heightfields.');
      z[idx]=h;a.push(i);b.push(j);
    }
    const left=Math.min(...a),top=Math.min(...b);
    if(Math.max(...a)!==left+1||Math.max(...b)!==top+1)throw Error('OBJ triangles do not follow a rectangular grid.');
    (cells[top*(nx-1)+left]??=[]).push({a,b,slot:material_ids[f]});
  }
  if(z.some(v=>!Number.isFinite(v))||Array.from(cells).some(c=>c?.length!==2))throw Error('Incomplete heightfield.');
  const aspect=(x[nx-1]-x[0])/(y[0]-y[ny-1]),scale=Math.min(1,96/Math.max(nx,ny));
  function gridCoordinate(axis,fraction){
    const target=axis[0]+fraction*(axis.at(-1)-axis[0]),up=axis.at(-1)>axis[0];
    let lo=0,hi=axis.length-1;
    while(hi-lo>1){const m=(lo+hi)>>1;if(up?axis[m]<target:axis[m]>target)lo=m;else hi=m;}
    return lo+(target-axis[lo])/(axis[hi]-axis[lo]);
  }
  function sample(u,v){
    const px=gridCoordinate(x,u),py=gridCoordinate(y,v);
    const cell=cells[Math.min(ny-2,Math.floor(py))*(nx-1)+Math.min(nx-2,Math.floor(px))];
    for(const {a,b,slot} of cell){
      const det=(b[1]-b[2])*(a[0]-a[2])+(a[2]-a[1])*(b[0]-b[2]);
      const w0=((b[1]-b[2])*(px-a[2])+(a[2]-a[1])*(py-b[2]))/det;
      const w1=((b[2]-b[0])*(px-a[2])+(a[0]-a[2])*(py-b[2]))/det,w2=1-w0-w1;
      if(Math.min(w0,w1,w2)>=-Number.EPSILON*4)
        return {slot,h:w0*z[b[0]*nx+a[0]]+w1*z[b[1]*nx+a[1]]+w2*z[b[2]*nx+a[2]]};
    }
    throw Error('Hole in the supplied heightfield.');
  }
  const columns=Math.max(2,Math.round(nx*scale)),rows=Math.max(2,Math.round(ny*scale));
  const packed=new Uint8Array(columns*rows*2),view=new DataView(packed.buffer);
  for(let j=0;j<rows;j++)for(let i=0;i<columns;i++)
    view.setUint16(2*(j*columns+i),Math.round(65535*(sample(i/(columns-1),j/(rows-1)).h-low)/(high-low||1)),true);
  const slots=[],materials=[],used=new Map();
  for(let j=0;j<rows-1;j++)for(let i=0;i<columns-1;i++)for(const t of [1/3,2/3]){
    const u=(i+t)/(columns-1),v=(j+t)/(rows-1),{slot}=sample(u,v);
    if(!used.has(slot)){
      used.set(slot,materials.length);
      materials.push(pbr.slice(16*slot,16*slot+16));
    }
    slots.push(used.get(slot));
  }
  const packet=JSON.stringify({version:1,columns,rows,aspect,materials,heights:encode(packed),slots:encode(slots)});
  readRelief(packet);return packet;
}
