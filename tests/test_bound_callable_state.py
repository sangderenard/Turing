"""A callable supplied as a source method retains its bound instance."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable

import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


class _Counter:
    def __init__(self, start: int):
        self.value = start

    def step(self, n: int) -> int:
        self.value = self.value + n
        return self.value


@dataclass
class _Reader:
    read_fn: Callable[[int], int]

    def read(self, n: int) -> int:
        return self.read_fn(n)


def _make(start: int) -> _Reader:
    counter = _Counter(start)
    return _Reader(counter.step)


class _Mode(Enum):
    STEP = auto()
    OTHER = auto()


def _make_by_mode(start: int, mode: _Mode) -> _Reader:
    match mode:
        case _Mode.STEP:
            counter = _Counter(start)
            return _Reader(counter.step)
        case _:
            counter = _Counter(0)
            return _Reader(counter.step)


def test_bound_receiver_is_native_state(tmp_path):
    _check_reader(tmp_path, "make(x)", {"make": _make})


def test_selected_arm_alone_supplies_receiver(tmp_path):
    _check_reader(tmp_path, "make(x, Mode.STEP)", {"make": _make_by_mode, "Mode": _Mode})


def _check_reader(tmp_path, construction, bindings):
    module, outputs, exports = lower_ast_source_to_ssa(
        f"def root(x: int):\n    reader = {construction}\n    return reader.read(3) + reader.read(4)\n",
        "root", name="bound_method_slot", python_bindings=bindings,
        extraction_contract=ExtractionContract("extraction_contracts/program_extraction.yaml"),
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    entry, = exports
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "bound")
    param = dict(module.functions[entry].metadata["parameter_names"])["x"]
    result, = outputs[entry]
    for x in (4, -3):
        run = prepare_artifact_execution(native, {param: np.array([x], dtype=np.int64)})
        assert run.run().buffers[result.id].item() == 2*x + 10
