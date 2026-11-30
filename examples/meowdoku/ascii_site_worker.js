// The monitor embeds this worker alongside the same WASM bindings as its fast pass.
// Typed-array copies gather independent sites into a 64-row graph batch.
'use strict';
let refiner, spec, normalized, models, centers, banks, masks;
let fastHead, state, current, lists, sweep, learned, groupCursor=0, lastRows;
let remaining=0, completed=false,step=0,decayPercent=0.5;
let cold=false,coldTeacher,coldEncoder,coldDecoder,coldBias;
const tiers=['fast','refined','plastic'];

async function initialize(message){
  spec=message.spec;cold=!!message.cold;normalized=new Float32Array(decodeAscii(message.normalized).buffer);
  const kernels={...spec.plastic.kernels,...(cold?spec.cold.kernels:{})};
  models=Object.fromEntries(await Promise.all(Object.entries(kernels).filter(([key])=>key!=='teacher').map(async ([key,k])=>[key,await bindSiteKernel(k)])));
  const synthesis=decodeWeights(spec.plastic.synthesis);
  if(!cold)refiner=await bindAsciiRefiner(spec,spec.pixels,message.groups,bindSiteHead(models.refined,models.refined_encoder,synthesis));
  const {project,mask_bias,site_accept}=models;
  project.v[1].set(decodeWeights(spec.plastic.axes));
  mask_bias.v[1].fill(-.5);
  // A positive current-frame squared-error reduction votes for the challenger.
  for(let k=0;k<8;k++)site_accept.v[3][k*2+1]=1;
  masks=decodeAscii(spec.atlas);
  const count=masks.length/spec.pixels, intercept=new Float64Array(count);
  centers=new Float64Array(count*8);
  for(let start=0;start<count;start+=64){
    const n=Math.min(64,count-start);
    for(let i=0;i<n*spec.pixels;i++)project.v[0][i]=normalized[masks[start*spec.pixels+i]];
    project.run();mask_bias.v[0].set(project.out);mask_bias.run();
    centers.set(project.out.subarray(0,n*8),start*8);
    intercept.set(mask_bias.out.subarray(0,n),start);
  }
  const codes=decodeAscii(spec.bins), slots=spec.slots;
  banks=Array.from({length:message.groups},(_,g)=>{
    const ids=codes.subarray(g*slots,(g+1)*slots),decoder=new Float64Array(8*slots),bias=new Float64Array(64*slots);
    for(let i=0;i<slots;i++){
      for(let k=0;k<8;k++)decoder[k*slots+i]=centers[ids[i]*8+k];
      for(let r=0;r<64;r++)bias[r*slots+i]=intercept[ids[i]];
    }
    return {ids,decoder,bias};
  });
  const seed=cold?spec.cold:spec.fast;
  const encoder=decodeWeights(seed.encoder),decoder=decodeWeights(seed.decoder);
  fastHead=bindSiteHead(models.fast,models.fast_encoder,synthesis);
  fastHead.bind([encoder,decoder],decodeWeights(seed.bias));
  if(cold){
    coldEncoder=encoder;coldDecoder=decoder;coldBias=decodeWeights(seed.bias);
    const teacher=spec.cold.kernels.teacher;
    coldTeacher=await bindAsciiClassifier(teacher.wasm,teacher.entry,teacher.reserved,8,[8*message.groups],message.groups);
    coldTeacher.bind([decodeWeights(spec.cold.teacherWeights)],decodeWeights(spec.cold.teacherBias));
  }
  models.tier_loss.v[2].fill(1);
  lastRows=new Int32Array(banks.length).fill(-1);
  const coarseCenters=new Float64Array(banks.length*8);
  for(let g=0;g<banks.length;g++){
    const at=banks[g].ids[0]*8;coarseCenters.set(centers.subarray(at,at+8),g*8);
  }
  self.postMessage({type:'ready',coarseCenters},[coarseCenters.buffer]);
}

function createState(n){
  return {
    weights:tiers.map(()=>new Float64Array(n*8)),service:new Float64Array(n*3),
    activity:new Float64Array(n*8),target:new Float64Array(n*8),targetValid:new Uint8Array(n),refined:new Uint8Array(n),
    best:new Uint8Array(n),trained:new Uint8Array(n),settled:new Uint8Array(n),stalls:new Uint8Array(n*3),
    visits:[0,0,0],bytes:null,
  };
}

function sendImage(type,ids){
  const copy=ids.slice();
  self.postMessage({type,id:current.id,ids:copy,learned,sweep,step,visits:state.visits.slice()},[copy.buffer]);
}

function gather(view,array,rows,width){
  for(let i=0;i<rows.length;i++){
    const at=rows[i]*width;
    view.set(array.subarray(at,at+width),i*width);
  }
}

function scatter(array,view,rows,width){
  for(let i=0;i<rows.length;i++)
    array.set(view.subarray(i*width,(i+1)*width),rows[i]*width);
}

function glyphBatch(view,rows,id){
  for(let i=0;i<rows.length;i++){
    const at=id(rows[i])*8;
    view.set(centers.subarray(at,at+8),i*8);
  }
}

function pixels(view,rows){
  for(let i=0;i<rows.length;i++)for(let j=0;j<spec.pixels;j++)
    view[i*spec.pixels+j]=normalized[current.packed[rows[i]*spec.pixels+j]];
}

function projectTargets(rows){
  const dirty=rows.filter(row=>!state.targetValid[row]);
  if(!dirty.length)return;
  const p=models.project;pixels(p.v[0],dirty);p.run();scatter(state.target,p.out,dirty,8);
  for(const row of dirty)state.targetValid[row]=1;
}

function improved(rows,oldIds,newIds){
  const accept=models.site_accept;
  gather(accept.v[0],state.target,rows,8);
  for(let i=0;i<rows.length;i++){
    const old=8*oldIds[i],next=8*newIds[i];
    accept.v[1].set(centers.subarray(old,old+8),i*8);
    accept.v[2].set(centers.subarray(next,next+8),i*8);
  }
  accept.run();return accept.out;
}

function plasticForward(rows,bank){
  const select=models.plastic;
  glyphBatch(select.v[0],rows,r=>state.refined[r]);
  gather(select.v[1],state.weights[2],rows,8);
  select.v[2].set(bank.decoder);select.v[3].set(bank.bias);select.run();
  const proposed=rows.map((_,i)=>bank.ids[Number(select.out[i])]);
  const incumbent=rows.map(r=>state.best[r]),refined=rows.map(r=>state.refined[r]);
  let keep=improved(rows,incumbent,refined);
  for(let i=0;i<rows.length;i++)if(keep[i]===1n)incumbent[i]=refined[i];
  keep=improved(rows,incumbent,proposed);
  for(let i=0;i<rows.length;i++)state.best[rows[i]]=keep[i]===1n?proposed[i]:incumbent[i];
}

function coldRefinedForward(rows,bank){
  const select=models.plastic;
  select.v[2].set(bank.decoder);select.v[3].set(bank.bias);
  for(let start=0;start<rows.length;start+=64){
    const batch=rows.slice(start,start+64);
    glyphBatch(select.v[0],batch,r=>bank.ids[0]);
    gather(select.v[1],state.weights[1],batch,8);select.run();
    for(let i=0;i<batch.length;i++)state.refined[batch[i]]=bank.ids[Number(select.out[i])];
  }
}

function rerender(rows){
  pixels(fastHead.patches,rows);
  fastHead.run(state.weights[0],rows,0,rows.length);
  const previous=rows.map(r=>state.refined[r]),routes=rows.map((r,i)=>Number(fastHead.winners[i]));
  const better=improved(rows,rows.map(r=>banks[current.groups[r]].ids[0]),routes.map(g=>banks[g].ids[0]));
  const routed=new Map();if(!cold)refiner.reset();
  for(let i=0;i<rows.length;i++){
    const row=rows[i],group=better[i]===1n?routes[i]:current.groups[row];
    current.groups[row]=group;if(!cold)refiner.queue(group,row);
    if(!routed.has(group))routed.set(group,[]);
    routed.get(group).push(row);
  }
  if(cold){for(const [group,members] of routed)coldRefinedForward(members,banks[group]);}
  else refiner.apply(current.packed,normalized,state.refined,state.weights[1]);
  const keep=improved(rows,previous,rows.map(r=>state.refined[r]));
  for(let i=0;i<rows.length;i++)if(keep[i]===0n)state.refined[rows[i]]=previous[i];
  for(const [group,members] of routed)plasticForward(members,banks[group]);
}

function begin(frame){
  if(!state||current.width!==frame.width||current.height!==frame.height)state=createState(frame.groups.length);
  current=frame;sweep=0;step=0;learned=0;completed=false;
  const all=banks.map(()=>[]);if(!cold)refiner.reset();
  for(let row=0;row<frame.groups.length;row++){
    const group=frame.groups[row];all[group].push(row);if(!cold)refiner.queue(group,row);
    let changed=!state.bytes;
    for(let j=row*spec.pixels;!changed&&j<(row+1)*spec.pixels;j++)changed=frame.packed[j]!==state.bytes[j];
    if(changed){
      state.trained[row]=state.settled[row]=state.targetValid[row]=0;
      state.stalls.fill(0,row*3,row*3+3);
    }else if(state.trained[row])learned++;
  }
  state.bytes=frame.packed;
  if(cold){for(let group=0;group<all.length;group++)if(all[group].length)coldRefinedForward(all[group],banks[group]);}
  else refiner.apply(frame.packed,normalized,state.refined,state.weights[1]);
  sendImage('refined',state.refined);
  for(let row=0;row<frame.groups.length;row++)if(!state.targetValid[row])state.best[row]=state.refined[row];
  lists=all.map(rows=>rows.filter(row=>!state.settled[row]));
  if(learned&&!frame.paced)sendImage('plastic',state.best);
  startSweep();
}

function startSweep(){
  remaining=0;
  for(let g=0;g<lists.length;g++){
    const rows=lists[g];let lo=0,hi=rows.length;
    while(lo<hi){const mid=(lo+hi)>>>1;if(rows[mid]<=lastRows[g])lo=mid+1;else hi=mid;}
    rows.next=lo===rows.length?0:lo;rows.left=rows.length;remaining+=rows.length;
  }
  if(!remaining){
    completed=true;self.postMessage({type:'settled',id:current.id,learned,visits:state.visits.slice()});
  }
}

function train(rows){
  const {tier_loss:loss,tier_choose:choose,tier_visits:visits,
    tier_correction:correction,tier_direct:direct,tier_feedback:feedback,tier_add:update,
    site_activity:activity,site_edge:edge}=models;
  const n=rows.length,glyphs=[r=>banks[current.groups[r]].ids[0],r=>state.refined[r],r=>state.best[r]];
  projectTargets(rows);
  if(cold){
    const fit=models.fit,n=rows.length,groups=banks.length;
    fit.v[0].fill(0);gather(fit.v[0],state.target,rows,8);
    fit.v[1].fill(0);
    for(let i=0;i<n;i++)for(let k=0;k<8;k++)fit.v[1][k*64+i]=fit.v[0][i*8+k];
    coldTeacher.patches.set(fit.v[0]);coldTeacher.run();
    fit.v[2].set(coldDecoder);fit.v[3].fill(0);
    for(let i=0;i<n;i++)fit.v[3][i*groups+Number(coldTeacher.winners[i])]=1;
    fit.v[4][0]=0.4/64;fit.run();coldDecoder.set(fit.out);
    fastHead.bind([coldEncoder,coldDecoder],coldBias);
    const updated=coldDecoder.slice();
    self.postMessage({type:'coldDecoder',decoder:updated},[updated.buffer]);
  }
  const routes=new Map();
  for(const row of rows){
    const group=current.groups[row];
    if(!routes.has(group))routes.set(group,[]);
    routes.get(group).push(row);
  }
  for(const [group,members] of routes)plasticForward(members,banks[group]);
  gather(loss.v[0],state.target,rows,8);
  for(let t=0;t<3;t++){
    glyphBatch(loss.v[1],rows,glyphs[t]);loss.run();
    for(let i=0;i<n;i++)choose.v[0][3*i+t]=state.stalls[3*rows[i]+t]<4?loss.out[i]:0;
  }
  gather(choose.v[1],state.service,rows,3);choose.run();
  visits.v[0].set(choose.v[1]);visits.v[1].fill(0);
  const selected=new Int8Array(n).fill(-1);
  for(let i=0;i<n;i++){
    const t=Number(choose.out[i]),row=rows[i];
    if(choose.v[0][i*3+t]===0){state.settled[row]=1;continue;}
    selected[i]=t;visits.v[1][i*3+t]=1;state.visits[t]++;
    if(!state.trained[row])learned++;
    state.trained[row]=1;
  }
  visits.run();scatter(state.service,visits.out,rows,3);
  if(!selected.some(t=>t>=0))return false;

  // Plastic retains its three-edge graph. Each tier's own gradient has coefficient one.
  correction.v[0].set(loss.v[0]);correction.v[2].fill(1);
  if(selected.includes(2)){
    activity.v[0].set(loss.v[0]);glyphBatch(activity.v[1],rows,glyphs[2]);
    gather(activity.v[2],state.activity,rows,8);activity.run();
    edge.v[0].set(activity.out);edge.v[1].fill(0);
    for(let i=0;i<n;i++)if(selected[i]===2){
      correction.v[2].fill(0,i*8,i*8+8);
      state.activity.set(activity.out.subarray(i*8,i*8+8),rows[i]*8);
    }
    for(let link=0;link<3;link++){
      edge.run();
      for(let i=0;i<n;i++)if(selected[i]===2){
        const pos=i*8+Number(edge.out[i]);edge.v[1][pos]=-64;correction.v[2][pos]=1;
      }
    }
  }
  for(let i=0;i<n;i++){
    const t=selected[i],row=rows[i];
    if(t<0){correction.v[2].fill(0,i*8,i*8+8);continue;}
    const at=glyphs[t](row)*8;
    correction.v[1].set(centers.subarray(at,at+8),i*8);
  }
  correction.run();
  let previous;
  for(let t=2;t>=0;t--){
    const kernel=t===2?direct:feedback;
    kernel.v[0].set(correction.out);
    for(let i=0;i<n;i++)kernel.v[1].fill(Number(selected[i]===t),i*8,i*8+8);
    if(previous)kernel.v[2].set(previous);
    kernel.run();previous=kernel.out;
    gather(update.v[0],state.weights[t],rows,8);update.v[1].set(previous);update.run();
    if(t===2){
      const decay=models.decay_site_weights;
      decay.v[0].set(update.out);decay.v[1].fill(decayPercent);decay.run();
      scatter(state.weights[t],decay.out,rows,8);
    }else scatter(state.weights[t],update.out,rows,8);
  }
  return selected;
}

function work(id,allowanceMs,paced=false,catchup=false){
  const started=performance.now();let batches=0,updates=0;
  try{
    const deadline=started+Math.max(0,Math.min(12,allowanceMs));
    while(current?.id===id&&!completed&&performance.now()<deadline){
      batches++;
      while(!lists[groupCursor].left)groupCursor=(groupCursor+1)%lists.length;
      const group=groupCursor,queue=lists[group];
      groupCursor=(groupCursor+1)%lists.length;
      const n=Math.min(64,queue.left,queue.length-queue.next);
      const rows=queue.slice(queue.next,queue.next+n);
      const selected=train(rows);
      if(selected){
        updates++;
        step++;
        const trained=rows.filter((_,i)=>selected[i]>=0);
        const before=rows.map(row=>[current.groups[row],state.refined[row],state.best[row]]);
        rerender(trained);
        for(let i=0;i<n;i++){
          if(selected[i]<0)continue;
          const row=rows[i],after=[current.groups[row],state.refined[row],state.best[row]];
          for(let t=0;t<3;t++){
            if(after[t]!==before[i][t])state.stalls[row*3+t]=0;
            else if(selected[i]===t)state.stalls[row*3+t]++;
          }
        }
        const indices=Uint32Array.from(trained),weights=new Float64Array(trained.length*8),winners=Uint8Array.from(trained,r=>current.groups[r]);
        gather(weights,state.weights[0],trained,8);
        self.postMessage({type:'weights',id,sites:state.trained.length,indices,weights,winners},[indices.buffer,weights.buffer,winners.buffer]);
      }
      lastRows[group]=rows[n-1];queue.next=(queue.next+n)%queue.length;queue.left-=n;remaining-=n;
      if(!remaining){
        sweep++;
        if(!paced){sendImage('refinedUpdate',state.refined);sendImage('plastic',state.best);}
        lists=lists.map(batch=>batch.filter(row=>!state.settled[row]));startSweep();
      }
      if(paced&&(selected||completed)){
        sendImage('plastic',state.best);break;
      }
    }
  }finally{self.postMessage({type:'budgetDone',id,currentId:current?.id,completed,catchup,batches,updates,elapsedMs:performance.now()-started});}
}

self.onmessage=async ({data})=>{
  try{
    if(data.type==='init')await initialize(data);
    else if(data.type==='decayRate')decayPercent=Math.max(0.1,Math.min(100,data.percent));
    else if(data.type==='frame')begin(data);
    else if(data.type==='budget')work(data.id,data.allowanceMs,data.paced,data.catchup);
  }catch(error){self.postMessage({type:'error',message:error.message});}
};
