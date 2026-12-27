from pathlib import Path

import numpy as np

from src.compiler.concordance_declarations import SOURCE_RECORD_VIEW_SCHEMA
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import IdentityBook
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"


def test_guarded_write_carries_the_inferred_incoming_field_type(tmp_path):
    source = """\
class Absorber:
    def __init__(self, incoming: float):
        sizing = {"inertia": incoming}
        self.inertia = sizing["inertia"]
        self.saved: float | None = None

    def save(self, value: float):
        self.saved = value

    def restore(self):
        if self.saved is not None:
            self.inertia = self.saved
            self.saved = None

def root(incoming: float, replacement: float, has_saved: bool):
    unit = Absorber(incoming)
    if has_saved:
        unit.save(replacement)
    unit.restore()
    return unit.inertia
"""
    book = IdentityBook()
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="inferred_guarded_receiver", extraction_contract=ExtractionContract(CONTRACT),
        identity_book=book, runtime_closure_only=True,
        progress=lambda _: None, progress_bars=False,
    )
    schemas = book.page(SOURCE_RECORD_VIEW_SCHEMA)
    schema, = [schemas.latest(row) for row in schemas.rows() if row[-1] == "Absorber"]
    assert dict(dict(schema[1])["inertia"])["dtype"] == "float64"
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    arguments = dict(module.functions[symbol].metadata["parameter_names"])
    has_saved = np.array([False], dtype=np.bool_)
    execution = prepare_artifact_execution(native, {
        arguments["incoming"]: np.array([17.5], dtype=np.float64),
        arguments["replacement"]: np.array([0.0], dtype=np.float64),
        arguments["has_saved"]: has_saved,
    })
    output, = [slot for slot, role in zip(artifact.buffer_order, artifact.buffer_roles) if role == "output"]
    for present, expected in ((False, 17.5), (True, 0.0), (False, 17.5)):
        has_saved[0] = present
        result = execution.run().buffers[output]
        assert result.dtype == np.float64
        assert result.item() == expected


def test_optional_guard_stores_to_the_original_receiver_slot(tmp_path):
    source = """\
class Absorber:
    def restore(self) -> None:
        if self.saved is not None:
            self.inertia = self.saved
            self.saved = None

def root(unit) -> float:
    unit.restore()
    return unit.inertia
"""
    contract = ExtractionContract(CONTRACT).with_program_abi({
        "records": {"Absorber": {"identity": "Absorber", "fields": {
            "inertia": {"storage": "scalar", "dtype": "float64", "mutable": True},
            "saved": {"storage": "scalar", "dtype": "float64", "mutable": True, "optional": True},
        }}},
        "bindings": [{"function": "root", "parameter": "unit", "record": "Absorber"}],
        "values": [],
    })
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="guarded_receiver_write", extraction_contract=contract,
        identity_book=IdentityBook(), runtime_closure_only=True,
        progress=lambda _: None, progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)

    arguments = module.functions[symbol].args
    inertia, = [arg.id for arg in arguments if arg.accounting.get("program_abi_field") == "inertia"]
    payload, = [arg.id for arg in arguments if arg.accounting.get("program_abi_optional_payload")]
    presence, = [arg.id for arg in arguments if arg.accounting.get("program_abi_optional_presence")]
    assert dict(zip(artifact.buffer_order, artifact.buffer_roles))[inertia] == "inout"
    for present, replacement, expected in ((False, 99.0, 17.5), (True, 0.0, 0.0), (True, -2.25, -2.25)):
        buffers = {
            inertia: np.array([17.5], dtype=np.float64),
            payload: np.array([replacement], dtype=np.float64),
            presence: np.array([present], dtype=np.bool_),
        }
        result = prepare_artifact_execution(native, buffers).run().buffers
        assert result[inertia].item() == expected
        assert buffers[inertia].item() == expected
        assert not buffers[presence].item()
        if not present:
            assert buffers[payload].item() == replacement
