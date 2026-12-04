"""A call's native output is typed in the callee's id space (issue 0312db00).

Case 5262da27e12e4a38b4b00afd6707c07d. In corpus c795, ``preflighted`` owns a
value 20 that is physical float64 (the operand of its U64 guard raise), and
the callee ``intern`` owns an unrelated int64 output that is also id 20. The
call-result read at the output-destination branch of ``emit_ssa_module_to_c``
must cast the destination with the callee's type. Typed through the caller it
read the int64 result as ``double`` and returned 0 instead of 1811730.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_c_backend import emit_ssa_to_c

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "extraction_contracts" / "program_extraction.yaml"
C795 = (
    ROOT / "tests" / "native_semantics_corpus"
    / "c795_guarded_actual_into_u64_member.py"
)


def _emitted_c(path: Path) -> str:
    module, _outputs, exports = lower_ast_source_to_ssa(
        path.read_text(encoding="utf-8"), "root", name="m",
        extraction_contract=str(CONTRACT), progress=lambda message: None,
    )
    return str(emit_ssa_to_c(module, exports[0]).source)


def test_output_destination_result_is_read_with_the_callee_type():
    source = _emitted_c(C795)
    # The int64 result of intern, stored through a caller output destination.
    reads = re.findall(
        r"\*\(\(int64_t \*\)\((out\d+)\)\) = \(int64_t\)\(\(\*\(\((\w+) \*\)\(\1\)\)\)\);",
        source,
    )
    assert reads, "no int64 output-destination call result in c795"
    assert all(held == "int64_t" for _name, held in reads), reads
