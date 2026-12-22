"""Independent runtime mask and selection arms use two checked extent relations."""
from pathlib import Path
import numpy as np
import pytest
from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler.concordance_declarations import TENSOR_RUNTIME_BROADCAST_EXTENSION
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable, identity_book
from src.compiler.native_faults import NativeValueError
from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm, compile_artifact, prepare_artifact_execution


@pytest.mark.parametrize('ranks',((1,1,1),(1,2,1)))
def test_three_runtime_where_span_geometries_use_checked_extent_composition(tmp_path,ranks):
    contract = ExtractionContract(Path(__file__).resolve().parents[1] / 'extraction_contracts/program_extraction.yaml').with_program_abi({
        'values': [{'function': 'root', 'parameter': name, 'storage': 'span', 'dtype': 'float64',
                    'rank': rank, 'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
                   for name,rank in zip(('mask','left','right'),ranks)], 'records': {}, 'bindings': [],
    })
    module, _, exports = lower_ast_source_to_ssa(
        'def root(mask: AbstractTensor, left: AbstractTensor, right: AbstractTensor):\n'
        '    selected = AbstractTensor.where(mask > 0.0, left, right)\n'
        '    return selected.sum().item()\n',
        'root', name='three_runtime_selection_spans', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert CorrelationTable.build(module).findings(module) == []
    book=identity_book(module)
    page=book.page(TENSOR_RUNTIME_BROADCAST_EXTENSION)
    row,=page.rows()
    extension=page.latest(row)
    function=module.functions[row[1]]
    second=next(op for block in function.blocks.values() for op in block.instrs
                if op.res is not None and int(op.res.id)==extension[6])
    original=list(second.args)
    try:
        second.args=list(reversed(second.args))
        assert CorrelationTable._tensor_runtime_broadcast_validity_findings(module)
    finally:
        second.args=original
    artifact=emit_ssa_function_to_llvm(module,exports[0])
    assert artifact.complete,artifact.shortfalls
    native=compile_artifact(artifact,directory=tmp_path/'three_runtime_selection')
    root=module.functions[exports[0]]
    names=dict(root.metadata['parameter_names'])
    output,=(arg.id for block in root.blocks.values() for op in block.instrs if op.op=='Ret' for arg in op.args)
    def run(mask,left,right):
        args={names[k]:np.asarray(v,dtype=np.float64) for k,v in zip(('mask','left','right'),(mask,left,right))}
        return np.asarray(prepare_artifact_execution(native,args).run().buffers[output]).item()
    cases=((([1,-1,1]),[2],[3,4,5]),([1],[2,3],[4,5]),([-1,1],[2,3],[4]),([], [1], [2]))
    if ranks[1]==2:
        cases=(([1,-1,1],[[1,2,3],[4,5,6]],[7]),([1],[[2],[3]],[4,5]),
               ([-1,1],[[2,3],[4,5]],[4,6]),([],np.empty((2,1)),[2]))
    for data in cases:
        assert run(*data)==np.where(np.asarray(data[0])>0,np.asarray(data[1]),np.asarray(data[2])).sum()
    with pytest.raises(NativeValueError,match='incompatible broadcast shapes'):
        run([1,1],[2,3] if ranks[1]==1 else [[2,3]],[4,5,6])
