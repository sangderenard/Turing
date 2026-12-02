import {readZipTextMembers} from './npz.js';

// An archive may offer alternate complete scenes. Each OBJ retains its own
// groups, face order and MTL assignments; selecting a variant never combines
// mutually exclusive Cornell Box editions into one geometry source.
export async function readObjSceneArchive(buffer){
  const members=await readZipTextMembers(buffer,name=>/\.(obj|mtl)$/i.test(name));
  const variants=[];
  for(const [path,obj] of members){
    if(!/\.obj$/i.test(path))continue;
    const directory=path.slice(0,Math.max(path.lastIndexOf('/'),path.lastIndexOf('\\'))+1);
    const libraries=[...obj.matchAll(/^\s*mtllib\s+([^#\r\n]+)$/gmi)]
      .flatMap(match=>match[1].trim().split(/\s+/));
    const mtlPaths=libraries.length?libraries.map(name=>directory+name):[path.replace(/\.obj$/i,'.mtl')];
    const materialSources=mtlPaths.map(name=>{
      const source=members.get(name);
      if(libraries.length&&source===undefined)throw new Error(`${path} references missing ${name}`);
      return source;
    }).filter(source=>source!==undefined);
    variants.push({name:path.slice(directory.length,-4),path,obj,
      mtl:materialSources.length?materialSources.join('\n'):null});
  }
  if(!variants.length)throw new Error('ZIP contains no OBJ scene');
  return variants.sort((a,b)=>a.name.localeCompare(b.name));
}
