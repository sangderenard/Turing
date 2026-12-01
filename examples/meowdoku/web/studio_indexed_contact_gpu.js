// Executes the Turing-compiled Studio contact pass before each fountain step.
// This module moves state between compiled kernels; it contains no contact law.

const bytesOf=(encoded)=>{
  const raw=atob(encoded),bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  return bytes;
};

export class StudioIndexedContactGpu {
  async init(device,record,physics,fetchComputeText) {
    this.device=device;this.record=record;this.physics=physics;
    const abi=record.abi,pad=record.pad,spb=abi.slots_per_binding;
    if(!Number.isSafeInteger(record.rounds)||record.rounds<1||
       !Number.isSafeInteger(pad)||pad<physics.pad||!Number.isSafeInteger(abi.bindings)||abi.bindings<1||
       !Number.isSafeInteger(spb)||spb<1||!Array.isArray(abi.entries)||!abi.entries.length)
      throw new Error("Invalid compiled Studio contact ABI");
    this.laneOf=slot=>Math.floor(slot/spb);
    this.byteAt=slot=>(slot%spb)*pad*4;
    const usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST;
    this.lanes=Array.from({length:abi.bindings},(_,i)=>device.createBuffer({
      size:(i===abi.bindings-1?abi.slots-spb*i:spb)*pad*4,usage}));
    this.head=device.createBuffer({size:Math.max(16,Math.ceil((abi.uniform_index.radius+1)/4)*16),usage});
    this.seed=device.createBuffer({size:pad*4,usage});
    device.queue.writeBuffer(this.seed,0,new Float32Array(pad).fill(1e30));
    device.queue.writeBuffer(this.head,abi.uniform_index.radius*4,new Float32Array([record.radius]));
    for(const [name,encoded] of Object.entries(record.static_f32)) {
      const slot=abi.feed_slots[name],bytes=bytesOf(encoded);
      if(slot===undefined||bytes.length!==pad*4)throw new Error(`Invalid compiled contact feed ${name}`);
      device.queue.writeBuffer(this.lanes[this.laneOf(slot)],this.byteAt(slot),bytes);
    }
    const module=device.createShaderModule({code:await fetchComputeText(record.wgsl,record.wgsl_sha256)});
    const errors=(await module.getCompilationInfo()).messages.filter(message=>message.type==="error");
    if(errors.length)throw new Error("Turing contact shader rejected: "+errors.map(e=>e.message).join(" | "));
    const entries=Array.from({length:abi.bindings+1},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}));
    const layout=device.createBindGroupLayout({entries});
    const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    this.pipelines=await Promise.all(abi.entries.map(entryPoint=>device.createComputePipelineAsync({
      layout:pipelineLayout,compute:{module,entryPoint}})));
    const lanes=Array.from({length:abi.bindings},(_,i)=>
      `@group(0) @binding(${i}) var<storage, read_write> lane${i}: array<f32>;`).join("\n");
    const ref=slot=>`lane${this.laneOf(slot)}[${(slot%spb)*pad}u + i]`;
    const names=["cursor","distance","normal_x","normal_y","normal_z","source"];
    for(const name of names)if(abi.feed_slots[name]===undefined||abi.output_slots[name]===undefined)
      throw new Error(`Compiled contact continuation lacks ${name}`);
    const commits=names.map(name=>`  ${ref(abi.feed_slots[name])} = ${ref(abi.output_slots[name])};`).join("\n");
    const commitModule=device.createShaderModule({code:`${lanes}
@group(0) @binding(${abi.bindings}) var<storage, read_write> head: array<f32>;
@compute @workgroup_size(64) fn commit(@builtin(global_invocation_id) g: vec3<u32>,
                                        @builtin(num_workgroups) grid: vec3<u32>) {
  let i=g.x+g.y*grid.x*64u;
  if(i>=${pad}u){return;}
${commits}
}`});
    const commitErrors=(await commitModule.getCompilationInfo()).messages.filter(message=>message.type==="error");
    if(commitErrors.length)throw new Error("Contact continuation rejected: "+commitErrors.map(e=>e.message).join(" | "));
    this.commit=device.createComputePipeline({layout:pipelineLayout,compute:{module:commitModule,entryPoint:"commit"}});
    this.group=device.createBindGroup({layout,entries:[...this.lanes.map((buffer,binding)=>({binding,resource:{buffer}})),
      {binding:abi.bindings,resource:{buffer:this.head}}]});
    // This shader only schedules another compiled contact pass. Contact
    // distance, normals and source selection remain entirely Turing products.
    this.indirect=device.createBuffer({size:12,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST});
    this.fullDispatch=device.createBuffer({size:12,usage:GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(this.fullDispatch,0,new Uint32Array([abi.groups[0],abi.groups[1],1]));
    const cursorSlot=abi.feed_slots.cursor,cursorLane=this.laneOf(cursorSlot);
    const schedulerModule=device.createShaderModule({code:`
@group(0) @binding(0) var<storage, read> cursorLane: array<f32>;
@group(0) @binding(1) var<storage, read_write> indirect: array<u32>;
var<workgroup> minima: array<f32,64>;
@compute @workgroup_size(64) fn schedule(@builtin(local_invocation_id) local: vec3<u32>) {
  let i=local.x;var minimum=1.0e30;
  for(var j=i;j<${pad}u;j=j+64u){minimum=min(minimum,cursorLane[${(cursorSlot%spb)*pad}u+j]);}
  minima[i]=minimum;workgroupBarrier();
  var stride=32u;
  loop {if(stride==0u){break;}
    if(i<stride){minima[i]=min(minima[i],minima[i+stride]);}
    workgroupBarrier();stride=stride/2u;
  }
  if(i==0u){let keepGoing=minima[0]<${record.node_count}.0;
    indirect[0]=select(0u,${abi.groups[0]}u,keepGoing);}
}`});
    const schedulerErrors=(await schedulerModule.getCompilationInfo()).messages.filter(message=>message.type==="error");
    if(schedulerErrors.length)throw new Error("Contact scheduler rejected: "+schedulerErrors.map(e=>e.message).join(" | "));
    const schedulerLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
      {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});
    this.scheduler=device.createComputePipeline({layout:device.createPipelineLayout({bindGroupLayouts:[schedulerLayout]}),
      compute:{module:schedulerModule,entryPoint:"schedule"}});
    this.schedulerGroup=device.createBindGroup({layout:schedulerLayout,entries:[
      {binding:0,resource:{buffer:this.lanes[cursorLane]}},
      {binding:1,resource:{buffer:this.indirect}}]});
  }

  encode(encoder) {
    const {abi,pad,rounds}=this.record,main=this.physics,mainAbi=main.abi;
    const contact=(name)=>({buffer:this.lanes[this.laneOf(abi.feed_slots[name])],
                            offset:this.byteAt(abi.feed_slots[name])});
    const physics=(name)=>({buffer:main.lanes[main.laneOf(mainAbi.feed_slots[name])],
                            offset:main.byteAt(mainAbi.feed_slots[name])});
    for(const axis of "xyz") {
      const from=physics(axis),to=contact(`point_${axis}`);
      encoder.copyBufferToBuffer(from.buffer,from.offset,to.buffer,to.offset,main.pad*4);
    }
    for(const name of ["cursor","normal_x","normal_y","normal_z"]) {
      const to=contact(name);encoder.clearBuffer(to.buffer,to.offset,pad*4);
    }
    for(const name of ["distance","source"]) {
      const to=contact(name);encoder.copyBufferToBuffer(this.seed,0,to.buffer,to.offset,pad*4);
    }
    encoder.copyBufferToBuffer(this.fullDispatch,0,this.indirect,0,12);
    for(let round=0;round<rounds;round++) {
      const pass=encoder.beginComputePass();pass.setBindGroup(0,this.group);
      for(const pipeline of this.pipelines) {
        pass.setPipeline(pipeline);pass.dispatchWorkgroupsIndirect(this.indirect,0);
      }
      pass.end();
      const commit=encoder.beginComputePass();commit.setBindGroup(0,this.group);
      commit.setPipeline(this.commit);commit.dispatchWorkgroupsIndirect(this.indirect,0);commit.end();
      const schedule=encoder.beginComputePass();schedule.setBindGroup(0,this.schedulerGroup);
      schedule.setPipeline(this.scheduler);schedule.dispatchWorkgroups(1);schedule.end();
    }
    for(const [source,target] of [["distance","scene_contact_distance"],
                                  ["normal_x","scene_contact_nx"],["normal_y","scene_contact_ny"],
                                  ["normal_z","scene_contact_nz"]]) {
      const from=contact(source),to=physics(target);
      if(!to.buffer)throw new Error(`Physics law lacks ${target}`);
      encoder.copyBufferToBuffer(from.buffer,from.offset,to.buffer,to.offset,main.pad*4);
    }
  }

  destroy(){for(const buffer of [...(this.lanes||[]),this.head,this.seed,this.indirect,this.fullDispatch])buffer?.destroy();}
}
