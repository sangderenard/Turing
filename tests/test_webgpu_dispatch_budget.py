"""Driver-sized dispatches preserve live lanes, uniforms and gather barriers."""
import numpy as np
import pytest

from src.common.tensors import AbstractTensor as T
from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
from src.compiler import ssa_webgpu_backend as webgpu
from src.compiler.work_contract import PRESETS, scoped_work_contract
from tests.webgpu_execution import execute_tensor_product


@pytest.mark.parametrize('budget',[1,7,32,None])
@pytest.mark.parametrize('separate_modules',[False,True])
def test_dispatch_budget_preserves_cross_cut_values_and_gather(budget,separate_modules):
    with scoped_work_contract(PRESETS['fast']):
        program=SSATensorProgram('budget')
        x=SSATensorOperations.input(program,(8,))
        index=SSATensorOperations.input(program,(8,))
        scale=SSATensorOperations.input(program,())
        with program.activate():
            value=x
            saved=x*scale
            for i in range(48):
                value=T.where(value<16,value+.125,value-.25)
            result=value.index_select(0,index)+saved
            output=[result.data.value,value.data.value]
        product=webgpu.emit_tensor_program_passes(program.module,'budget',output,count=8,
            max_dispatch_instructions=budget,emit_entry_modules=True)
    assert product.complete,product.shortfalls
    if budget is not None:assert len(product.entries)>2
    feeds=[x.data.value.id,index.data.value.id]
    a=np.arange(8,dtype=np.float32)*2
    ids=np.arange(7,-1,-1,dtype=np.float32)
    observed=execute_tensor_product(product,feeds,[v.id for v in output],[a,ids],
        uniforms={scale.data.value.id:2.0},separate_modules=separate_modules)
    value=a.copy()
    for i in range(48):value=np.where(value<16,value+.125,value-.25)
    np.testing.assert_array_equal(observed[0],value[::-1]+a*2)
    np.testing.assert_array_equal(observed[1],value)


@pytest.mark.parametrize('budget',[0,-1,True,1.5])
def test_invalid_dispatch_budget_is_rejected(budget):
    with pytest.raises(ValueError,match='positive integer'):
        webgpu.emit_tensor_program_passes(None,'unused',(),count=1,max_dispatch_instructions=budget)
