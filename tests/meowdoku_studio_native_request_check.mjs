import assert from 'node:assert/strict';
import {requestStudioCompiledProduct} from '../examples/meowdoku/web/marble_studio_native.js';

const id='a'.repeat(32),base=`/api/compute/requests/${id}`;
const product={schema:'turing.studio-scene-physics-product.v1',
  receipt:{manifest:'studio.manifest.json'},manifestUrl:`${base}/files/studio.manifest.json`};
const calls=[];
const fetcher=async(url,options)=>{
  calls.push([url,options.method??'GET']);
  if(url==='/api/compute/requests'){
    const request=JSON.parse(options.body);
    assert.equal(request.operation,'studio.scene-physics');
    assert.deepEqual(request.arguments.capture,{revision:3,state:{}});
    return Response.json({compute_id:id,operation:request.operation,state:'queued'});
  }
  if(url===base)return Response.json({compute_id:id,operation:'studio.scene-physics',state:'committed',
    result:{product_url:`${base}/product`}});
  if(url===`${base}/product`)return Response.json(product);
  throw Error(`unexpected URL ${url}`);
};
assert.deepEqual(await requestStudioCompiledProduct({revision:3,state:{}},null,{fetcher,pollMs:1}),product);
assert.deepEqual(calls.map(([url])=>url),['/api/compute/requests',base,`${base}/product`]);
console.log('Studio native request: owned Nodus request, committed product and manifest URL passed');
