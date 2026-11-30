// The monitor embeds this worker alongside the same WASM bindings as its fast pass.
// Typed-array copies gather independent sites into a 64-row graph batch.
'use strict';
let refiner, spec, normalized, models, centers, banks, masks;
let fastHead, state, current, lists, sweep, learned, groupCursor=0, lastRows;
let remaining=0, completed=false;
const tiers=['fast','refined','plastic'];

async function initialize(message){
  spec=message.spec;normalized=new Float32Array(decodeAscii(message.normalized).buffer);
  models=Object.fromEntries(await Promise.all(Object.entries(spec.plastic.kernels).map(async ([key,k])=>[key,await bindSiteKernel(k)])));
  const synthesis=decodeWeights(spec.plastic.synthesis);
  refiner=await bindAsciiRefiner(spec,40,message.groups,bindSiteHead(models.refined,synthesis));
  const {project,mask_bias,site_accept}=models;
  project.v[1].set(decodeWeights(spec.plastic.axes));
  mask_bias.v[1].fill(-.5);
  // A positive current-frame squared-error reduction votes for the challenger.
  for(let k=0;k<8;k++)site_accept.v[3][k*2+1]=1;
  masks=decodeAscii(spec.atlas);
  const count=masks.length/40, intercept=new Float64Array(count);
  centers=new Float64Array(count*8);
  for(let start=0;start<count;start+=64){
    const n=Math.min(64,count-start);
    for(let i=0;i<n*40;i++)project.v[0][i]=normalized[masks[start*40+i]];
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
  const seed=message.fast;
  const encoder=decodeWeights(seed.encoder),decoder=decodeWeights(seed.decoder);
  fastHead=bindSiteHead(models.fast,synthesis);
  fastHead.bind([encoder,decoder],decodeWeights(seed.bias));
  models.tier_loss.v[2].fill(1);
  lastRows=new Int32Array(banks.length).fill(-1);
  self.postMessage({type:'ready'});
}

function createState(n){
  return {
    weights:tiers.map(()=>new Float64Array(n*8)),service:new Float64Array(n*3),
    activity:new Float64Array(n*8),target:new Float64Array(n*8),refined:new Uint8Array(n),
    best:new Uint8Array(n),steps:new Uint8Array(n),visits:[0,0,0],bytes:null,
  };
}

function sendImage(type,ids){
  const copy=ids.slice();
  self.postMessage({type,id:current.id,ids:copy,learned,sweep,visits:state.visits.slice()},[copy.buffer]);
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
  for(let i=0;i<rows.length;i++)for(let j=0;j<40;j++)
    view[i*40+j]=normalized[current.packed[rows[i]*40+j]];
}

function decay(){
  for(const bank of state.weights)decayBank(models.decay_site_weights,bank);
  self.postMessage({type:'decay'});
}

function projectTargets(){
  const p=models.project;
  for(let start=0;start<current.groups.length;start+=64){
    const n=Math.min(64,current.groups.length-start);
    for(let j=0;j<n*40;j++)p.v[0][j]=normalized[current.packed[start*40+j]];
    p.run();state.target.set(p.out.subarray(0,n*8),start*8);
  }
}

function plasticForward(rows,bank){
  const {plastic:select,site_accept:accept}=models;
  glyphBatch(select.v[0],rows,r=>state.refined[r]);
  gather(select.v[1],state.weights[2],rows,8);
  select.v[2].set(bank.decoder);select.v[3].set(bank.bias);select.run();
  const proposed=rows.map((_,i)=>bank.ids[Number(select.out[i])]);
  gather(accept.v[0],state.target,rows,8);accept.v[1].set(select.v[0]);
  for(let i=0;i<rows.length;i++)accept.v[2].set(centers.subarray(proposed[i]*8,proposed[i]*8+8),i*8);
  accept.run();
  for(let i=0;i<rows.length;i++)state.best[rows[i]]=accept.out[i]===1n?proposed[i]:state.refined[rows[i]];
}

function rerender(rows){
  pixels(fastHead.patches,rows);
  fastHead.run(state.weights[0],rows,0,rows.length);
  const routed=new Map();refiner.reset();
  for(let i=0;i<rows.length;i++){
    const row=rows[i],group=Number(fastHead.winners[i]);
    current.groups[row]=group;refiner.queue(group,row);
    if(!routed.has(group))routed.set(group,[]);
    routed.get(group).push(row);
  }
  refiner.apply(current.packed,normalized,state.refined,state.weights[1]);
  for(const [group,members] of routed)plasticForward(members,banks[group]);
}

function begin(frame){
  if(!state||current.width!==frame.width||current.height!==frame.height)state=createState(frame.groups.length);
  current=frame;sweep=0;learned=0;completed=false;
  decay();projectTargets();
  const all=banks.map(()=>[]);refiner.reset();
  for(let row=0;row<frame.groups.length;row++){
    const group=frame.groups[row];all[group].push(row);refiner.queue(group,row);
    let changed=!state.bytes;
    for(let j=row*40;!changed&&j<(row+1)*40;j++)changed=frame.packed[j]!==state.bytes[j];
    if(changed)state.steps[row]=0;
    else if(state.steps[row]>0&&state.steps[row]<=4)learned++;
  }
  state.bytes=frame.packed;
  refiner.apply(frame.packed,normalized,state.refined,state.weights[1]);
  sendImage('refined',state.refined);
  for(let group=0;group<all.length;group++){
    const members=all[group];
    for(let start=0;start<members.length;start+=64)plasticForward(members.slice(start,start+64),banks[group]);
  }
  lists=all.map(rows=>rows.filter(row=>state.steps[row]<4));
  if(learned)sendImage('plastic',state.best);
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
  }else if(sweep)decay();
}

function train(rows){
  const {tier_loss:loss,tier_choose:choose,tier_visits:visits,
    tier_correction:correction,tier_direct:direct,tier_feedback:feedback,tier_add:update,
    site_activity:activity,site_edge:edge}=models;
  const n=rows.length,glyphs=[r=>banks[current.groups[r]].ids[0],r=>state.refined[r],r=>state.best[r]];
  gather(loss.v[0],state.target,rows,8);
  for(let t=0;t<3;t++){
    glyphBatch(loss.v[1],rows,glyphs[t]);loss.run();
    for(let i=0;i<n;i++)choose.v[0][3*i+t]=loss.out[i];
  }
  gather(choose.v[1],state.service,rows,3);choose.run();
  visits.v[0].set(choose.v[1]);visits.v[1].fill(0);
  const selected=new Int8Array(n).fill(-1);
  for(let i=0;i<n;i++){
    const t=Number(choose.out[i]),row=rows[i];
    if(choose.v[0][i*3+t]===0){state.steps[row]=255;continue;}
    selected[i]=t;visits.v[1][i*3+t]=1;state.visits[t]++;
    if(state.steps[row]===0)learned++;
    state.steps[row]++;
  }
  visits.run();scatter(state.service,visits.out,rows,3);
  if(!selected.some(t=>t>=0))return false;

  // Plastic retains its three-edge graph. Each tier's own gradient has coefficient one.
  correction.v[0].set(loss.v[0]);correction.v[3].fill(1);
  if(selected.includes(2)){
    activity.v[0].set(loss.v[0]);glyphBatch(activity.v[1],rows,glyphs[2]);
    gather(activity.v[2],state.activity,rows,8);activity.run();
    edge.v[0].set(activity.out);edge.v[1].fill(0);
    for(let i=0;i<n;i++)if(selected[i]===2){
      correction.v[3].fill(0,i*8,i*8+8);
      state.activity.set(activity.out.subarray(i*8,i*8+8),rows[i]*8);
    }
    for(let link=0;link<3;link++){
      edge.run();
      for(let i=0;i<n;i++)if(selected[i]===2){
        const pos=i*8+Number(edge.out[i]);edge.v[1][pos]=-64;correction.v[3][pos]=1;
      }
    }
  }
  for(let i=0;i<n;i++){
    const t=selected[i],row=rows[i];
    if(t<0){correction.v[3].fill(0,i*8,i*8+8);continue;}
    const at=glyphs[t](row)*8;
    correction.v[1].set(centers.subarray(at,at+8),i*8);
    correction.v[2].set(state.weights[t].subarray(row*8,row*8+8),i*8);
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
    scatter(state.weights[t],update.out,rows,8);
  }
  return true;
}

function work(id,deadline){
  try{
    while(current?.id===id&&!completed&&performance.timeOrigin+performance.now()<deadline){
      while(!lists[groupCursor].left)groupCursor=(groupCursor+1)%lists.length;
      const group=groupCursor,queue=lists[group];
      groupCursor=(groupCursor+1)%lists.length;
      const n=Math.min(64,queue.left,queue.length-queue.next);
      const rows=queue.slice(queue.next,queue.next+n);
      if(train(rows)){
        rerender(rows);
        const indices=Uint32Array.from(rows),weights=new Float64Array(n*8);
        gather(weights,state.weights[0],rows,8);
        self.postMessage({type:'weights',sites:state.steps.length,indices,weights},[indices.buffer,weights.buffer]);
      }
      lastRows[group]=rows[n-1];queue.next=(queue.next+n)%queue.length;queue.left-=n;remaining-=n;
      if(!remaining){
        sweep++;sendImage('refinedUpdate',state.refined);sendImage('plastic',state.best);
        lists=lists.map(batch=>batch.filter(row=>state.steps[row]<4));startSweep();
      }
    }
  }finally{self.postMessage({type:'budgetDone'});}
}

self.onmessage=async ({data})=>{
  try{
    if(data.type==='init')await initialize(data);
    else if(data.type==='frame')begin(data);
    else if(data.type==='budget')work(data.id,data.deadline);
  }catch(error){self.postMessage({type:'error',message:error.message});}
};
