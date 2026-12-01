"""A class reached after one of its methods holds that method's definition.

Program: the bootstrap pursued ``OctetCodebook.train`` (the call names the
method), then the class (``cls(...)`` inside it).  Two ``FunctionDef``s
carried the identity ``OctetCodebook.train``; the class copy's
destructuring receipt (``_header_part, commands, literals = _split(...)``)
named a statement in no body of the owner the reader found, and ingestion
refused: "assignment projection statement is in no body of its owner".
Rule: one identity, one definition.
"""
from __future__ import annotations

import ast
import gc
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"

SOURCE = '''
from src.common.tensors.compression.octet_codec import OctetCodebook

def root(n: int) -> int:
    codebook = OctetCodebook.train(b"abcabcabd" * n)
    return len(codebook.dictionary)
'''

IDENTITY = ("src.common.tensors.compression.octet_codec", "OctetCodebook.train")


def test_method_discovered_first_is_the_classes_one_definition():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    graphs = []
    lower_ast_source_to_ssa(
        SOURCE, "root", name="method_before_class", source_module="method_before_class",
        python_package="src.compiler",
        extraction_contract=str(CONTRACT), progress=lambda _message: None,
        resolved_process_graph_sink=graphs.append,
        compilation_unit_plan_sink=lambda _plan: None,
        stop_after_compilation_unit_plan=True,
    )
    assert graphs
    definitions = [node for node in gc.get_objects()
                   if isinstance(node, ast.FunctionDef)
                   and getattr(node, "_python_source_identity", None) == IDENTITY]
    assert len(definitions) == 1, [node.lineno for node in definitions]
    classes = [node for node in gc.get_objects()
               if isinstance(node, ast.ClassDef)
               and getattr(node, "_python_source_identity", None)
               == (IDENTITY[0], "OctetCodebook")]
    assert any(member is definitions[0] for cls in classes for member in cls.body)
