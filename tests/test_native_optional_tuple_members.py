from pathlib import Path

import numpy as np
import pytest

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.concordance_declarations import CLASS_FIELD_DECLARATION
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.identity_concordance import IdentityBook
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"

FIELD_SOURCE = """\
class Snapshot:
    def __init__(self):
        self.values: tuple[float, float, float, int] | None = None

    def set_values(self, first: float, second: float, third: float, gear: int):
        self.values = (first, second, third, gear)

    def read(self):
        values = self.values
        if values is None:
            return 0.0, 0.0, 0.0, 0
        first, second, third, gear = values
        return first, second, third, gear

def root(first: float, second: float, third: float, gear: int, saved: bool):
    record = Snapshot()
    if saved:
        record.set_values(first, second, third, gear)
    first, second, third, gear = record.read()
    return first, second, third, gear
"""

OR_SOURCE = """\
def root(first: float, second: float, third: float, gear: int, saved: bool):
    values: tuple[float, float, float, int] | None = None
    if saved:
        values = (first, second, third, gear)
    first, second, third, gear = values or (0.0, 0.0, 0.0, 0)
    return first, second, third, gear
"""


COMBINED_SOURCE = FIELD_SOURCE.replace(
    "        values = self.values\n"
    "        if values is None:\n"
    "            return 0.0, 0.0, 0.0, 0\n"
    "        first, second, third, gear = values\n",
    "        first, second, third, gear = self.values or (0.0, 0.0, 0.0, 0)\n",
)
CONSTRUCTOR_SOURCE = FIELD_SOURCE.replace(
    "    def __init__(self):\n",
    "    def __init__(self, first: float, second: float, third: float, gear: int, saved: bool):\n",
).replace(
    "    def set_values(self, first: float, second: float, third: float, gear: int):\n"
    "        self.values = (first, second, third, gear)\n",
    "        if saved:\n            self.values = (first, second, third, gear)\n",
).replace(
    "    record = Snapshot()\n    if saved:\n        record.set_values(first, second, third, gear)",
    "    record = Snapshot(first, second, third, gear, saved)",
)
RETAINED_SOURCE = COMBINED_SOURCE.replace(
    "class Snapshot:\n    def __init__(self):\n",
    "from dataclasses import dataclass\n\n@dataclass\nclass Snapshot:\n"
    "    marker: int\n\n    def __post_init__(self):\n",
).replace("    record = Snapshot()", "    record = Snapshot(0)")


@pytest.mark.parametrize(
    "source, imported",
    [(FIELD_SOURCE, False), (OR_SOURCE, False), (COMBINED_SOURCE, True),
     (CONSTRUCTOR_SOURCE, False), (RETAINED_SOURCE, True)],
    ids=["field-read", "or", "imported-field-or", "guarded-constructor", "retained-post-init"],
)
def test_optional_tuple_members_reach_llvm(source, imported, tmp_path, monkeypatch):
    contract = ExtractionContract(CONTRACT)
    if imported:
        definition, entry = source.split("\ndef root", 1)
        module_name = "snapshot_post_init" if source == RETAINED_SOURCE else "snapshot_explicit_init"
        dependency = tmp_path / f"{module_name}.py"
        dependency.write_text(definition, encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        contract = contract.with_sources([(module_name, dependency)])
        source = f"from {module_name} import Snapshot\n\ndef root" + entry
        if definition.startswith("from dataclasses import dataclass"):
            contract = contract.with_program_abi({
                "records": {"Snapshot": {"identity": f"{module_name}.Snapshot", "fields": {
                    "marker": {"storage": "scalar", "dtype": "int64"},
                }}},
                "bindings": [], "values": [],
            })
    book = IdentityBook()
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="optional_tuple_members", extraction_contract=contract, identity_book=book,
        runtime_closure_only=True, progress=lambda _: None, progress_bars=False,
    )
    if source != OR_SOURCE:
        fields = book.page(CLASS_FIELD_DECLARATION)
        logical, = [row for row in fields.rows() if row[-2:] == ("Snapshot", "values")]
        declaration = book.latest_ref(CLASS_FIELD_DECLARATION, logical)
        physical = [book.latest_ref(CLASS_FIELD_DECLARATION, row) for row in fields.rows()
                    if row[:2] == logical[:2] and row[-1].startswith("_turing_tuple_values_")]
        assert len(physical) == 5
        assert all(declaration in {cell for cell, _stage in book.edges_into(slot)} for slot in physical)
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    formals = dict(module.functions[symbol].metadata["parameter_names"])
    saved = np.array([True], dtype=np.bool_)
    members = (0.0, -2.5, 6.25, 2**60 + 17)
    execution = prepare_artifact_execution(native, {
        formals["first"]: np.array([members[0]], dtype=np.float64),
        formals["second"]: np.array([members[1]], dtype=np.float64),
        formals["third"]: np.array([members[2]], dtype=np.float64),
        formals["gear"]: np.array([members[3]], dtype=np.int64),
        formals["saved"]: saved,
    })
    outputs = [slot for slot, role in zip(artifact.buffer_order, artifact.buffer_roles) if role == "output"]
    for present, expected in ((True, members), (False, (0.0, 0.0, 0.0, 0))):
        saved[0] = present
        buffers = execution.run().buffers
        assert [buffers[slot].dtype for slot in outputs] == [np.float64, np.float64, np.float64, np.int64]
        assert tuple(buffers[slot].item() for slot in outputs) == expected
