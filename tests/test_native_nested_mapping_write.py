from pathlib import Path

import numpy as np

from src.compiler.concordance_declarations import SOURCE_SEQUENCE_MUTATION
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import IdentityBook
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


def test_nested_mapping_write_reaches_the_callers_float_column(tmp_path):
    source = """\
from dataclasses import dataclass, field

@dataclass
class Drive:
    ready: bool = False
    omega: dict[str, float] = field(default_factory=dict)

@dataclass
class Engine:
    ready: bool

    def __post_init__(self):
        self._drivetrain = self.build()

    def build(self) -> Drive:
        return Drive()

    def stop(self):
        for shaft in getattr(getattr(self, "_drivetrain", None), "omega", ()):
            self._drivetrain.omega[shaft] = 0.0

def root(unit, enabled: bool):
    if enabled:
        unit.stop()
"""
    contract_path = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    contract = ExtractionContract(contract_path).with_program_abi({
        "records": {
            name: {"identity": name, "fields": {"ready": {"storage": "scalar", "dtype": "bool"}}}
            for name in ("Engine", "Drive")
        },
        "bindings": [{"function": "root", "parameter": "unit", "record": "Engine"}],
        "values": [],
    })
    book = IdentityBook()
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="nested_mapping_write", extraction_contract=contract,
        identity_book=book, runtime_closure_only=True, progress=lambda _: None, progress_bars=False,
    )
    effects = book.page(SOURCE_SEQUENCE_MUTATION)
    assert any(
        row[0][-1] == "Engine.stop" and effects.latest(row)[1:3] == ("setitem", "unique")
        for row in effects.rows()
    )
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    root = module.functions[symbol]
    parts = {
        arg.accounting["program_abi_keyed_part"]: arg.id for arg in root.args
        if (arg.accounting or {}).get("program_abi_keyed_owner") == "_drivetrain.omega"
    }
    assert set(parts) == {"keys", "values", "length"}
    assert dict(zip(artifact.buffer_order, artifact.buffer_roles))[parts["values"]] == "inout"
    enabled = dict(root.metadata["parameter_names"])["enabled"]
    for active, length in ((True, 2), (False, 2), (True, 0), (True, 1)):
        keys = np.array([19, 23, 29], dtype=np.int64)
        values = np.array([17.75, -3.25, 61.5], dtype=np.float64)
        bound_length = np.array([length], dtype=np.int64)
        inputs = {
            enabled: np.array([active], dtype=np.bool_),
            parts["keys"]: keys,
            parts["values"]: values,
            parts["length"]: bound_length,
        }
        expected = values.copy()
        if active:
            expected[:length] = 0.0
        result = prepare_artifact_execution(native, inputs).run()
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(result.buffers[parts["values"]], expected)
        np.testing.assert_array_equal(keys, [19, 23, 29])
        assert bound_length.item() == length
