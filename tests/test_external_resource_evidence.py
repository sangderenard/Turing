"""External resource calls must keep their extraction and control proofs."""
from pathlib import Path

import pytest

from src.compiler.concordance_declarations import (
    NATIVE_EXCEPTION_CONTROL_GAP, SOURCE_EXTRACTION_IDENTITY,
    SOURCE_RESOURCE_ADMISSION_DEMAND,
)
from src.compiler.exception_graph import MissingResourceControlTopology
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import begin_identity_book, end_identity_book


def test_external_context_factory_keeps_identity_without_fabricating_a_receiver(tmp_path, monkeypatch):
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    monkeypatch.chdir(tmp_path)
    book, token = begin_identity_book()
    try:
        with pytest.raises(MissingResourceControlTopology):
            lower_ast_source_to_ssa(
                "import tempfile as files\n"
                "def root():\n"
                "    with files.NamedTemporaryFile(delete=True) as stream:\n"
                "        return 1\n",
                "root", extraction_contract=contract, identity_book=book,
                stop_after_compilation_unit_plan=True, progress_bars=False,
                progress=lambda _: None,
            )
        demands = book.page(SOURCE_RESOURCE_ADMISSION_DEMAND)
        (row,) = demands.rows()
        source, _activity, ((call, receiver, inputs),) = demands.latest(row)
        assert receiver is None
        assert tuple(role for role, _cell in inputs) == ("kw:delete",)
        extracted = book.latest_ref(SOURCE_EXTRACTION_IDENTITY, (call,))
        assert extracted is not None
        assert book.page(extracted.page).cell(extracted.row, extracted.column) == "tempfile.NamedTemporaryFile"
        gap = book.latest_ref(NATIVE_EXCEPTION_CONTROL_GAP, (source,))
        assert book.page(gap.page).cell(gap.row, gap.column) == (
            "With", ("resource_enter", "resource_exit", "cleanup"),
        )
        assert extracted in {parent for parent, _stage in book.edges_into(gap)}
    finally:
        end_identity_book(token)
