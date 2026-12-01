"""A free function that writes a field of its record parameter lowers and runs.

Issue 8a534b868e2b4d179d36118b2527eafe (cause 2b), case
8ff71a32bbd24e9d931b9b80b46c50ca.  ``use(s: S, hi)`` writes ``s.check``; its
specialized frame carried ``s.check`` as a field formal next to the unused
opaque ``reference`` view of ``s``.  The caller bound its int64 record value to
that dead handle and lowering refused with "incompatible physical call inputs".
Once lowered, the callee's ``return s.check`` published the field formal's
address over the written value in C.
"""

from pathlib import Path

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

CONTRACT = Path("extraction_contracts/program_extraction.yaml")

SOURCE = '''
class S:
    def __init__(self):
        self.check = 0

def use(s: S, hi: int):
    s.check = (s.check * 31 + hi) % 1000003
    return s.check

def root(n: int):
    s = S()
    return use(s, n)
'''

TWO_FIELDS = '''
class S:
    def __init__(self):
        self.check = 0
        self.other = 5

def use(s: S, hi: int):
    s.check = (s.check * 31 + hi) % 1000003
    return s.check

def root(n: int):
    s = S()
    first = use(s, n)
    return first * 10 + s.other
'''


def _lower(source, name):
    return lower_ast_source_to_ssa(
        source, "root", name=name,
        extraction_contract=ExtractionContract(CONTRACT),
        progress=lambda *_a, **_k: None, progress_bars=False,
    )


def _use_formals(module):
    return [
        function for symbol, function in module.functions.items()
        if "__use__" in symbol and "planned_region" not in symbol
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            SOURCE, lambda n: n % 1000003,
            marks=pytest.mark.xfail(
                strict=True, raises=KeyError,
                reason=(
                    "cause 2c: root returns its hidden record slot formal "
                    "(Ret [2]) instead of the call result, so no public "
                    "buffer carries the answer"
                ),
            ),
        ),
        (TWO_FIELDS, lambda n: (n % 1000003) * 10 + 5),
    ],
    ids=["one_field", "two_fields"],
)
def test_free_function_field_write_runs_in_c(source, expected, tmp_path):
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    module, _outputs, exports = _lower(source, "free_field_write")
    # The dead opaque view of ``s`` is not part of the physical frame.
    for function in _use_formals(module):
        assert not any(
            formal.dtype == "opaque_ref" for formal in function.args
        ), [(formal.id, formal.dtype) for formal in function.args]
    root = module.functions[exports[0]]
    parameter = dict(root.metadata["parameter_names"])["n"]
    result = next(
        instruction.args[0].id
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret"
    )
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path)
    for value in (0, 31, 1000005):
        actual = artifact.prepare_execution(
            {parameter: np.array([value], dtype=np.int64)}
        ).run().buffers[result]
        assert int(np.asarray(actual).reshape(-1)[0]) == expected(value)
