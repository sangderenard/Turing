import pickle
import subprocess
import sys

import pytest

from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_c_backend import emit_ssa_to_c


def test_nested_native_call_reads_current_loop_carried_value(tmp_path):
    policy = ExtractionContract('extraction_contracts/program_extraction.yaml').with_execution_file(
        'extraction_contracts/vehicle_full_native_execution.yaml')
    source = '''
def next_cap(value):
    return value * 2.0

def root(dt):
    cap = AbstractTensor.tensor(dt * 0.25)
    total = AbstractTensor.tensor(0.0)
    while total < dt:
        used = cap
        proposal = next_cap(cap)
        total = total + used
        cap = proposal
    return total
'''
    module, _, exports = lower_ast_source_to_ssa(
        source, 'root', name='carried_call', extraction_contract=policy,
        root_calls=[{'dt': float}],
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference())
    root = module.functions[exports[0]]
    parameter = dict(root.metadata['parameter_names'])['dt']
    output = next(i.args[0].id for b in root.blocks.values() for i in b.instrs if i.op == 'Ret')
    (tmp_path / 'repository-ssa.pkl').write_bytes(pickle.dumps((module, {}, exports)))
    artifact = emit_ssa_to_c(module, exports[0], watch=(output,))
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / 'native')
    saved = tmp_path / 'artifact.pkl'
    saved.write_bytes(pickle.dumps((artifact, parameter, output)))
    result = subprocess.run([sys.executable, '-c', '''
import pickle, sys
import numpy as np
artifact, parameter, output = pickle.load(open(sys.argv[1], 'rb'))
for dt in (0.5, 1.0, 2.0):
    execution = artifact.prepare_execution({parameter: np.array([dt])}).run()
    # Three steps use dt/4, dt/2, dt. Reusing the initial call argument
    # instead produces dt/4, dt/2, dt/2, which sums to the wrong total.
    assert execution.buffers[output].item() == dt * 1.75, execution.buffers[output]
''', str(saved)], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr


def test_terminal_arm_call_keeps_seed_binding_before_later_carried_update():
    policy = ExtractionContract('extraction_contracts/program_extraction.yaml').with_execution_file(
        'extraction_contracts/vehicle_full_native_execution.yaml')
    source = '''
def next_cap(value):
    return value * 2.0

def root(dt, fast):
    cap = AbstractTensor.tensor(dt * 0.25)
    while True:
        if fast:
            return next_cap(cap)
        cap = next_cap(cap)
'''
    module, _, exports = lower_ast_source_to_ssa(
        source, 'root', name='terminal_arm_carried_call',
        extraction_contract=policy, root_calls=[{'dt': float, 'fast': bool}],
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference())
    assert exports[0] in module.functions
    assert any(
        instruction.op == 'Call'
        and 'next_cap__specialized' in instruction.attributes.get('callee', '')
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_return_in_arm_of_unconditional_loop_runs_natively(tmp_path):
    # Issue 817d8e33e2bb479e898f5a7d10efe217: the only return sits in an arm
    # of ``while True:``.  The return is a return control to function_exit;
    # no loop exit to while_exit may be authored beside it.
    policy = ExtractionContract('extraction_contracts/program_extraction.yaml').with_execution_file(
        'extraction_contracts/vehicle_full_native_execution.yaml')
    source = '''
def next_cap(value):
    return value * 2.0

def root(dt, limit):
    cap = AbstractTensor.tensor(dt * 0.25)
    while True:
        if cap > limit:
            return next_cap(cap)
        cap = next_cap(cap)
'''
    module, _, exports = lower_ast_source_to_ssa(
        source, 'root', name='terminal_arm_exec', extraction_contract=policy,
        root_calls=[{'dt': float, 'limit': float}],
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference())
    root = module.functions[exports[0]]
    assert 'while_exit' not in root.blocks
    parameters = dict(root.metadata['parameter_names'])
    output = next(i.args[0].id for b in root.blocks.values() for i in b.instrs if i.op == 'Ret')
    artifact = emit_ssa_to_c(module, exports[0], watch=(output,))
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / 'native')
    saved = tmp_path / 'artifact.pkl'
    saved.write_bytes(pickle.dumps((artifact, parameters['dt'], parameters['limit'], output)))
    result = subprocess.run([sys.executable, '-c', '''
import pickle, sys
import numpy as np
artifact, dt_id, limit_id, output = pickle.load(open(sys.argv[1], 'rb'))
for dt, limit, expected in ((1.0, 0.6, 2.0), (1.0, 0.1, 0.5), (2.0, 5.0, 16.0)):
    execution = artifact.prepare_execution(
        {dt_id: np.array([dt]), limit_id: np.array([limit])}).run()
    assert execution.buffers[output].item() == expected, (dt, limit, execution.buffers[output])
''', str(saved)], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
