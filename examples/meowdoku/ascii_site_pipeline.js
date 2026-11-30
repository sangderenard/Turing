// Main-thread presentation for the progressive mode of the ASCII monitor.
function createSitePipeline(profile,fastKernels,onFailure,onAvailable){
  const workerText=[
    'const decodeAscii='+decodeAscii.toString()+';',
    'const decodeWeights='+decodeWeights.toString()+';',
    bindSiteKernel.toString(),bindSiteHead.toString(),decayBank.toString(),
    bindAsciiClassifier.toString(),bindAsciiRefiner.toString(),siteWorkerSource
  ].join('\n');
  const url=URL.createObjectURL(new Blob([workerText],{type:'text/javascript'}));
  let worker;
  try{worker=new Worker(url);}finally{URL.revokeObjectURL(url);}
  const masks=decodeAscii(profile.refiner.atlas);
  let ready=false,busy=false,latest=null,sent=-1,pending=null,advanced=null;
  const fast={head:fastKernels.head,weights:null,centers:null,project:fastKernels.project,accept:fastKernels.accept};
  let paintCost=2,stage='Fast',trained=0,lastShown=0,grantPending=false;
  let delay=0,shownAt=0,step=0,budgetMs=4;
  const sequence=[];
  const stats={frames:0,fastOnly:0,refined:0,plastic:0,stale:0,settled:0,submitted:0,visits:[0,0,0]};
  function dispatch(){
    if(!worker||!ready||busy||!latest||sent===latest.revision)return;
    const {revision,width,height,ids}=latest;
    // The fast pass reuses its buffers. Transfer only the newest requested snapshot.
    const packed=latest.packed.slice(0,ids.length*profile.refiner.pixels),groups=ids.slice();
    sent=revision;busy=true;stats.submitted++;
    worker.postMessage({type:'frame',id:revision,width,height,packed,groups,paced:delay>0},[packed.buffer,groups.buffer]);
  }
  function close(){worker?.terminate();worker=null;latest=null;pending=null;advanced=null;}
  function fail(message){if(worker){close();onFailure(message);}}
  worker.onerror=e=>fail(e.message||'Site worker stopped');
  worker.onmessage=({data})=>{
    if(!worker)return;
    if(data.type==='error'){fail(data.message);return;}
    if(data.type==='ready'){fast.centers=data.coarseCenters;ready=true;dispatch();return;}
    if(data.type==='budgetDone'){grantPending=false;return;}
    if(data.type==='decay'){
      if(fast.weights){fastKernels.decay.v[1].fill(data.percent);decayBank(fastKernels.decay,fast.weights);}
      return;
    }
    if(data.type==='weights'){
      if(!fast.weights)fast.weights=new Float64Array(data.sites*8);
      for(let i=0;i<data.indices.length;i++){
        fast.weights.set(data.weights.subarray(i*8,i*8+8),data.indices[i]*8);
        if(data.id===latest?.revision)latest.ids[data.indices[i]]=data.winners[i];
      }
      return;
    }
    if(data.type==='refined'){busy=false;dispatch();}
    if(data.id!==latest?.revision){stats.stale++;return;}
    if(data.visits)stats.visits=data.visits;
    if(data.type==='settled'){stats.settled=data.id;return;}
    if(data.type==='refinedUpdate')data.type='refined';
    if(delay)sequence.push(data);else pending=data;
    onAvailable();
  };
  worker.postMessage({type:'init',groups:profile.ramp.length,spec:profile.refiner,normalized:profile.normalizedBytes});
  return {
    stats,close,fast,
    setDecay(percent){worker?.postMessage({type:'decayRate',percent});},
    setBudget(ms){budgetMs=Math.max(1,Math.min(4,ms));},
    setDelay(ms){
      delay=ms;
      if(!ms&&sequence.length){pending=sequence.at(-1);sequence.length=0;}
      else if(ms&&pending){sequence.push(pending);pending=null;}
    },
    grant(nextFrame){
      if(!worker||!ready||grantPending||!latest||stats.settled===latest.revision)return;
      const now=performance.now(),deadline=Math.min(now+budgetMs,nextFrame-paintCost-1);
      if(delay&&(busy||sequence.length||now-shownAt<delay))return;
      if(deadline<=now)return;
      grantPending=true;worker.postMessage({type:'budget',id:latest.revision,deadline:performance.timeOrigin+deadline,paced:delay>0});
    },
    push(snapshot){
      if(latest?.revision===snapshot.revision)return false;
      if(latest&&stage==='Fast')stats.fastOnly++;
      latest=snapshot;stage='Fast';trained=0;pending=null;sequence.length=0;step=0;shownAt=performance.now();stats.frames++;
      dispatch();return true;
    },
    present(now,nextFast){
      const next=delay?sequence[0]:pending;
      if(!next||next.id!==latest?.revision||nextFast-now<paintCost+1||(delay&&now-shownAt<delay))return false;
      if(delay)sequence.shift();else pending=null;
      const {id,ids,type,learned}=next;step=next.step??0;
      const start=performance.now();
      if(advanced?.width!==latest.width||advanced?.height!==latest.height)advanced=new ImageData(latest.width,latest.height);
      rasterDevice().paintFrame(profile,ids,masks,advanced);
      displayRaster(advanced,ids);shownAt=performance.now();
      paintCost=.75*paintCost+.25*(performance.now()-start);
      stage=type==='plastic'?'Plastic':'Refined';trained=learned;lastShown=id;stats[type]++;
      return true;
    },
    get display(){return stage;},get learned(){return trained;},get displayedRevision(){return lastShown;},
    get revision(){return latest?.revision;},
    get step(){return step;},
    get finished(){return !!latest&&stats.settled===latest.revision&&!pending&&!sequence.length;}
  };
}
