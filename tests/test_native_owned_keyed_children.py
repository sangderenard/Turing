from pathlib import Path

import numpy as np
import pytest

from src.compiler.concordance_declarations import SOURCE_OWNED_KEYED_CHILD_LAYOUT
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.native_faults import NativeIndexError, NativeKeyError
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


@pytest.mark.parametrize("string_keys", [False, True])
@pytest.mark.parametrize("backend", ["llvm", "c", "fortran"])
def test_positional_row_borrow_then_keyed_read_preserves_child_storage(tmp_path, string_keys, backend):
    if string_keys:
        source = '''\
def root(left: float, right: float, row_index: int, key: int) -> float:
    rows = [{"common": left, "extra": right}, {"common": left + 50.0}]
    row = rows[row_index]
    if key == 1:
        return row["extra"]
    return row["common"]
'''
    else:
        source = '''\
def root(left: float, right: float, row_index: int, key: int) -> float:
    rows = [{1: left, 2: right}, {1: left + 50.0, 2: right + 100.0}]
    return rows[row_index][key]
'''
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    module, outputs, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="owned_keyed_children", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    table = module.sequence_tables[symbol].sequences
    (parent,) = [descriptor for descriptor in table.values() if descriptor.child_table_pool is not None]
    pool = parent.child_table_pool
    assert pool.column_dtypes == ("int64", "float64")
    assert pool.key_columns == (0,)
    book = module.metadata["identity_book"]
    page = book.page(SOURCE_OWNED_KEYED_CHILD_LAYOUT)
    (row,) = tuple(page.rows())
    (births, _, stride) = page.latest(row)
    assert len(births) == 2 and stride == 2
    for birth in births:
        child = table[birth.row[-1]]
        assert child.key_columns == pool.key_columns
        assert child.heap_owner_value_id is None

    if backend == "llvm":
        artifact = emit_ssa_function_to_llvm(module, symbol)
        assert artifact.complete, artifact.shortfalls
        compiled = compile_artifact(artifact, directory=tmp_path)

        def prepare(feeds):
            return prepare_artifact_execution(compiled, feeds)
    elif backend == "c":
        from src.compiler.ssa_c_backend import emit_ssa_to_c

        artifact = emit_ssa_to_c(module, symbol)
        assert artifact.complete, artifact.shortfalls
        artifact.compile(tmp_path / "native")
        prepare = artifact.prepare_execution
    else:
        from src.compiler.fortran_c_shell import compile_fortran_module_c_shell
        from src.compiler.ssa_fortran_backend import FortranCoreNative, emit_module, fortran_compiler

        if fortran_compiler() is None:
            pytest.skip("Fortran compiler unavailable")
        artifact = emit_module(module, name="owned_keyed_children", outputs=outputs,
                               extra_roots=(symbol,), progress=lambda _: None)
        assert artifact.complete, artifact.shortfalls
        built = compile_fortran_module_c_shell(artifact, {}, tmp_path / "native", entrypoint=symbol, library=True)
        runner = FortranCoreNative(built.executable_path, artifact.api.entry_point(symbol), artifact.api)
        prepare = runner.prepare_execution
    arguments = dict(module.functions[symbol].metadata["parameter_names"])
    namespace = {}
    exec(source, namespace)
    (result,) = outputs[symbol]
    for row_index in (-3, -2, -1, 0, 1, 2):
        for key in (0, 1, 2, 9):
            try:
                expected = namespace["root"](12.125, -3.5, row_index, key)
            except IndexError:
                fault = NativeIndexError
            except KeyError:
                fault = NativeKeyError
            else:
                fault = None
            if backend == "fortran" and fault is not None:
                # The Fortran library reports these faults with ERROR STOP.
                # The C and LLVM calls let the test assert the fault in-process.
                continue
            execution = prepare({
                arguments["left"]: np.array([12.125]), arguments["right"]: np.array([-3.5]),
                arguments["row_index"]: np.array([row_index], dtype=np.int64),
                arguments["key"]: np.array([key], dtype=np.int64),
            })
            if fault is not None:
                with pytest.raises(fault):
                    execution.run()
            else:
                execution.run()
                assert execution.buffers[result.id].item() == expected
