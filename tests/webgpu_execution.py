import numpy as np
import pytest

def execute_tensor_product(product,feeds,outputs,values,*,steps=1,feedback=(),uniforms=None,separate_modules=False):
    wgpu=pytest.importorskip('wgpu')
    adapter=wgpu.gpu.request_adapter_sync(power_preference='high-performance')
    device=adapter.request_device_sync()
    module=None if separate_modules else device.create_shader_module(code=product.source)
    layout=device.create_bind_group_layout(entries=[{'binding':i,'visibility':wgpu.ShaderStage.COMPUTE,
        'buffer':{'type':'storage'}} for i in range(product.bindings+1)])
    pipelines=[device.create_compute_pipeline(layout=device.create_pipeline_layout(bind_group_layouts=[layout]),
        compute={'module':device.create_shader_module(code=product.entry_sources[i]) if separate_modules else module,
                 'entry_point':entry}) for i,entry in enumerate(product.entries)]
    usage=wgpu.BufferUsage.STORAGE|wgpu.BufferUsage.COPY_SRC|wgpu.BufferUsage.COPY_DST
    arrays=[np.zeros(min(product.slots_per_binding,product.slots-b*product.slots_per_binding)*product.count,np.float32)
            for b in range(product.bindings)]
    for ident,values_ in zip(feeds,values):
        slot=product.feed_slots[ident]
        b,at=divmod(slot,product.slots_per_binding)
        arrays[b][at*product.count:at*product.count+product.count]=values_
    buffers=[device.create_buffer_with_data(data=a,usage=usage) for a in arrays]
    head=np.zeros(max(4,len(getattr(product,'uniform_index',{}))),np.float32)
    for name,value in (uniforms or {}).items():
        if name in product.uniform_index:head[product.uniform_index[name]]=value
    buffers.append(device.create_buffer_with_data(data=head,usage=usage))
    group=device.create_bind_group(layout=layout,entries=[
        {'binding':i,'resource':{'buffer':b,'offset':0,'size':b.size}} for i,b in enumerate(buffers)])
    feedback=tuple(feedback)
    scratch=device.create_buffer(size=max(4,len(feedback)*product.count*4),usage=usage)
    for first in range(0,steps,24):
        encoder=device.create_command_encoder()
        for _ in range(first,min(first+24,steps)):
            compute=encoder.begin_compute_pass();compute.set_bind_group(0,group)
            for pipeline in pipelines:
                compute.set_pipeline(pipeline);compute.dispatch_workgroups(*product.groups)
            compute.end()
            for i,(output,feed) in enumerate(feedback):
                b,at=divmod(product.output_slots[output],product.slots_per_binding)
                encoder.copy_buffer_to_buffer(buffers[b],at*product.count*4,scratch,i*product.count*4,product.count*4)
            for i,(output,feed) in enumerate(feedback):
                b,at=divmod(product.feed_slots[feed],product.slots_per_binding)
                encoder.copy_buffer_to_buffer(scratch,i*product.count*4,buffers[b],at*product.count*4,product.count*4)
        device.queue.submit([encoder.finish()])
    result=[]
    for ident in outputs:
        b,at=divmod(product.output_slots[ident],product.slots_per_binding)
        result.append(np.frombuffer(device.queue.read_buffer(buffers[b],at*product.count*4,product.count*4),np.float32).copy())
    device.destroy()
    return result
