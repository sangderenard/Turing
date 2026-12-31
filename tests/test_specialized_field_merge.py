"""A selected scalar field value keeps the identity its later read observes."""

from pathlib import Path

import numpy as np

from src.compiler.concordance_declarations import (
    PROVEN_LITERAL, REDUCER_FIELD_STATE, FieldStateKind,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"


def test_selected_field_and_read_share_the_merged_state(tmp_path):
    # YoungMan configure_geometry. The constructor's value differs from the
    # method's argument so an entry-field literal cannot justify the result.
    source = '''
class Layout:
    def __init__(self, mode):
        self.mode = mode

    def update(self, mode=None):
        if mode is not None:
            self.mode = mode
        if self.mode == 1:
            pairs = 19
        else:
            pairs = 7
        return pairs

def root():
    layout = Layout(1)
    return layout.update(3)
'''
    module, outputs, (entry,) = lower_ast_source_to_ssa(
        source, "root", extraction_contract=CONTRACT, progress=lambda _: None,
    )
    # Both the field Phi and its subsequent read must cite the very same
    # merged version. A literal on the argument alone cannot prove the read.
    book = module.metadata["identity_book"]
    literals = book.page(PROVEN_LITERAL)
    states = book.page(REDUCER_FIELD_STATE)
    proofs = {}
    for row in literals.rows():
        if literals.latest(row) != 3:
            continue
        literal = book.latest_ref(PROVEN_LITERAL, row)
        for cell, _ in book.edges_into(literal):
            if cell.page != REDUCER_FIELD_STATE or cell.row[-1] != "mode":
                continue
            if states.cell(cell.row, cell.column).kind is FieldStateKind.MERGED:
                proofs.setdefault(cell, set()).add(literal)
    assert any(len(group) == 2 for group in proofs.values()), proofs
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    built = compile_artifact(artifact, directory=tmp_path)
    run = prepare_artifact_execution(built, {}).run()
    result, = outputs[entry]
    assert np.asarray(run.buffers[result.id]).item() == 7
