"""Whole-source lowering of a module that only defines functions (issue 61d6e3a2).

The module root then holds only FunctionDef bodies (and the glyph formatters
the lowering installs) as catalogue nodes.  Deployment must not plan that root
as one more executable body: its catalogue Calls have no lexical read scope,
and ``_call_projection_scope`` refused them.
"""

from pathlib import Path


def test_function_only_module_lowers_whole_source():
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, _outputs, _exports = lower_ast_source_to_ssa(
        "def f(a: float) -> float:\n    return a * 2.0\n",
        name="catalogue_root_only",
        extraction_contract=(
            Path(__file__).resolve().parents[1]
            / "extraction_contracts" / "program_extraction.yaml"
        ),
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _message: None,
    )
    assert module is not None
