// Supplied subjects retain the server asset as their immutable geometry source.
// No repair, decimation, invented volume or procedural fallback is performed.
const assets=new Map();
function immutable(value) {
  if(value&&typeof value==='object') {
    if(Array.isArray(value)){for(let i=0;i<value.length;i++)if(value[i]&&typeof value[i]==='object')immutable(value[i]);}
    else for(const child of Object.values(value))if(child&&typeof child==='object')immutable(child);
    Object.freeze(value);
  }
  return value;
}
const digestPattern=/^[0-9a-f]{64}$/;
export function importedMechanics() {
  return {massKg:null,massExact:false,validForRoll:false,centerM:null,inertiaKgM2:null,
    components:[],principalMoments:[],mechanicsNote:'Imported mesh mechanics have not been certified'};
}
export function registerObjAsset(asset) {
  if(!digestPattern.test(asset?.digest))throw new Error('Invalid OBJ asset identity');
  const g=asset.geometry,v=g?.vertices,ids=g?.material_ids;
  if(!Array.isArray(v)||!v.length||v.length%9||!v.every(Number.isFinite)||
    !Array.isArray(ids)||ids.length!==v.length/9||!ids.every(x=>Number.isInteger(x)&&x>=0))
    throw new Error('Invalid supplied OBJ geometry');
  const saved=immutable(asset);
  assets.set(asset.digest,saved);return saved;
}
export async function ensureObjAsset(digest,{fetcher=globalThis.fetch}={}) {
  if(!digestPattern.test(digest))throw new Error('Invalid OBJ asset identity');
  if(assets.has(digest))return assets.get(digest);
  const response=await fetcher(`/api/obj_assets/${digest}`,{cache:'no-store'});
  if(!response.ok)throw new Error(`OBJ asset unavailable (${response.status})`);
  let asset;try{asset=await response.json();}catch{throw new Error('OBJ asset answer was not JSON');}
  if(!asset||typeof asset!=='object'||Array.isArray(asset))throw new Error('OBJ asset answer was empty');
  if(asset.digest!==digest)throw new Error('OBJ asset identity mismatch');
  return registerObjAsset(asset);
}
// Two material modes. studio-shell: one Studio material over every face.
// studio-catalogue: every OBJ material name is a Studio catalogue material
// (an engine_toy machine's exported Studio materials), and each face takes
// that catalogue row, so no MTL value is reinterpreted.
export function importedObjectGeometry(design,shell,catalogue=null) {
  const asset=assets.get(design.source_asset);
  if(!asset)throw new Error('Load the supplied OBJ asset before building its subject');
  let material;
  if(design.material_mode==='studio-shell') {
    if(!Number.isInteger(shell)||shell<0)throw new Error('Invalid subject material');
    material=()=>shell;
  } else if(design.material_mode==='studio-catalogue') {
    const names=asset.geometry.material_names,ids=asset.geometry.material_ids;
    if(!catalogue||!Array.isArray(names))throw new Error('Studio catalogue materials need the catalogue index and the OBJ material names');
    const rows=names.map(name=>{
      if(!Object.hasOwn(catalogue,name)||!Number.isInteger(catalogue[name]))
        throw new Error(`OBJ material ${name} is not a Studio catalogue material`);
      return catalogue[name];
    });
    material=face=>rows[ids[face]];
  } else throw new Error('Choose the Studio shell override or Studio catalogue materials');
  const v=asset.geometry.vertices,glass=[];
  for(let i=0;i<v.length;i+=9) {
    const a=v.slice(i,i+3),b=v.slice(i+3,i+6),c=v.slice(i+6,i+9);
    const u=b.map((x,k)=>x-a[k]),w=c.map((x,k)=>x-a[k]);
    const n=[u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]],length=Math.hypot(...n);
    if(!(length>0))throw new Error('Supplied OBJ contains a degenerate triangle');
    const normal=n.map(x=>x/length);
    glass.push([a,b,c,material(i/9),[normal.slice(),normal.slice(),normal.slice()]]);
  }
  return {interior:[],glass,triangleCount:glass.length,ribbons:[],tubes:[],confetti:[],bubbles:[],
    imported:true,sourceAsset:design.source_asset,mechanicsResolved:false,
    mechanicsNote:importedMechanics().mechanicsNote,topology:structuredClone(asset.topology||{})};
}
