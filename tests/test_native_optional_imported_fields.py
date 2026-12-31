from pathlib import Path

import numpy as np

from src.compiler.concordance_declarations import SOURCE_FIELD_ANNOTATION_CLASS
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import IdentityBook
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


def test_presence_and_payload_of_imported_record_fields_cross_native_calls(tmp_path, monkeypatch):
    payload = tmp_path / "fixture_presence_payload.py"
    payload.write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\nclass Payload:\n    reading: float = 0.0\n",
        encoding="utf-8",
    )
    owner = tmp_path / "fixture_presence_receiver.py"
    owner.write_text("""\
from __future__ import annotations
from typing import Optional
from fixture_presence_payload import Payload as Component
import fixture_presence_payload as shapes

class Receiver:
    def __init__(self):
        self.baseline: float = 5.0
        self.child: Component | None = None
        self.calibration: Optional[shapes.Payload] = None

    def measure(self) -> float:
        total = self.baseline
        if self.child is not None:
            total = total + self.child.reading
        if self.calibration is None:
            total = total + 1.0
        return total
""", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    contract_path = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    contract = ExtractionContract(contract_path).with_sources([
        (owner.stem, owner), (payload.stem, payload),
    ]).with_program_abi({
        "records": {"Receiver": {"identity": f"{owner.stem}.Receiver", "fields": {
            "baseline": {"storage": "scalar", "dtype": "float64"},
        }}},
        "bindings": [{"function": "root", "parameter": "unit", "record": "Receiver"}],
        "values": [],
    })
    book = IdentityBook()
    module, _, (symbol,) = lower_ast_source_to_ssa(
        "from fixture_presence_receiver import Receiver\n\n"
        "def root(unit: Receiver) -> float:\n    return unit.measure()\n",
        "root", name="imported_field_presence", extraction_contract=contract,
        identity_book=book, runtime_closure_only=True, progress=lambda _: None, progress_bars=False,
    )
    annotations = book.page(SOURCE_FIELD_ANNOTATION_CLASS)
    for field, spelling in (("child", "Component"), ("calibration", "shapes.Payload")):
        assert annotations.latest((owner.stem, "Receiver", field, spelling)) == (payload.stem, "Payload")
    arguments = module.functions[symbol].args
    fields = {arg.accounting["program_abi_field"]: arg.id for arg in arguments}
    assert set(fields) == {"baseline", "child.reading", "child", "calibration"}
    assert {arg.id for arg in arguments if arg.accounting.get("program_abi_optional_presence")} == {
        fields["child"], fields["calibration"],
    }

    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    output, = [slot for slot, role in zip(artifact.buffer_order, artifact.buffer_roles) if role == "output"]
    for child, calibration, reading, expected in (
        (False, False, 101.5, 6.0), (False, True, 101.5, 5.0),
        (True, False, -2.5, 3.5), (True, True, 0.0, 5.0),
    ):
        result = prepare_artifact_execution(native, {
            fields["baseline"]: np.array([5.0], dtype=np.float64),
            fields["child.reading"]: np.array([reading], dtype=np.float64),
            fields["child"]: np.array([child], dtype=np.bool_),
            fields["calibration"]: np.array([calibration], dtype=np.bool_),
        }).run()
        assert result.buffers[output].item() == expected
