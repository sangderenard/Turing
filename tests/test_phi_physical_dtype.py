"""A merged Phi's ``physical_dtype`` is read from its operands' rows.

Issue 4ac175fb835a4df183981126fd806e40 (review 5e015c4b): the latch Phi a
``continue`` makes (corpus c11_break_continue) posted storage/rank but no
``physical_dtype``, so ``require_physical_layout`` refused it with
``missing_physical_dtype`` though both operands posted ``int64``.  Rule
(``_ControlSSABuilder._phi_physical``): operands that agree on one
``physical_dtype`` give it to the Phi; operands that disagree give none, and
the row stays unproven, never guessed.
"""
from pathlib import Path
from types import SimpleNamespace

from src.compiler.concordance_declarations import SSA_VALUE, SSAValueFact
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import identity_book
from src.compiler.precompile_to_ssa import _ControlSSABuilder
from src.compiler.source_evidence_resolver import (
    PhysicalLayoutEvidence, UnresolvedSourceDemand, require_physical_layout,
)
from src.compiler.ssa_record_return_state import function_scope_of

CONTRACT = Path("extraction_contracts/program_extraction.yaml")
C11 = Path(__file__).with_name("native_semantics_corpus") / "c11_break_continue.py"


def test_c11_latch_phi_rows_carry_int64_physical_dtype():
    module, _, _ = lower_ast_source_to_ssa(
        C11.read_text(), "root", extraction_contract=ExtractionContract(CONTRACT),
        progress=lambda message: None, progress_bars=False,
    )
    book = identity_book(module)
    # Every Phi of this fixed fixture is checked; none is skipped.  The
    # latch Phi (the one a ``continue`` makes, the row issue 4ac175fb was
    # about) is identified by its control-flow role: the ``while_latch``
    # block of ``root__root``.
    roles = []
    for function in module.functions.values():
        scope = function_scope_of(function)
        for block_name, block in function.blocks.items():
            for instruction in block.instrs:
                if str(instruction.op) != "Phi" or instruction.res is None:
                    continue
                value_id = int(instruction.res.id)
                where = (function.name, block_name, value_id)
                ref = book.latest_ref(SSA_VALUE, (scope, value_id))
                assert ref is not None, where
                fact = book.pages[SSA_VALUE.name].cells.get((ref.row, ref.column))
                assert isinstance(fact, SSAValueFact), (where, fact)
                assert fact.storage == "scalar" and fact.rank == 0, (where, fact)
                assert fact.physical_dtype == "int64", (where, fact)
                layout = require_physical_layout(scope, value_id, book=book)
                assert isinstance(layout, PhysicalLayoutEvidence), (where, layout)
                roles.append((function.name, block_name))
    assert sorted(roles) == [
        ("root__root", "while_exit"),
        ("root__root", "while_header"),
        ("root__root", "while_header"),
        ("root__root", "while_latch"),
    ], roles


class _Book:
    """The two reads ``_phi_physical`` and ``require_physical_layout`` make
    before their dtype decision: ``latest_ref`` and ``page(..).cell``."""

    def __init__(self, scope, facts):
        self.facts = {(scope, value_id): fact for value_id, fact in facts.items()}

    def latest_ref(self, page, row):
        assert page is SSA_VALUE
        return SimpleNamespace(row=row, column="fact") if row in self.facts else None

    def page(self, page):
        assert page is SSA_VALUE
        return SimpleNamespace(cell=lambda row, column: self.facts[row])


def _phi(facts):
    scope = ("control", "test")
    book = _Book(scope, facts)
    builder = SimpleNamespace(_book=lambda: book, _scope=lambda: scope)
    operands = [SimpleNamespace(id=value_id) for value_id in facts]
    return scope, book, _ControlSSABuilder._phi_physical(builder, *operands)


def _fact(physical_dtype):
    return SSAValueFact(
        "int", (), None, physical_dtype=physical_dtype, storage="scalar", rank=0,
    )


def test_agreeing_operand_dtypes_give_the_phi_that_dtype():
    _scope, _book, physical = _phi({1: _fact("int64"), 2: _fact("int64")})
    assert physical == {"storage": "scalar", "rank": 0, "physical_dtype": "int64"}


def test_operand_without_dtype_is_no_evidence():
    _scope, _book, physical = _phi({1: _fact("int64"), 2: _fact(None)})
    assert physical == {"storage": "scalar", "rank": 0, "physical_dtype": "int64"}


def test_conflicting_operand_dtypes_leave_the_phi_unproven():
    scope, book, physical = _phi({1: _fact("int64"), 2: _fact("int32")})
    # Storage and rank agree, so this is the dtype branch, not the
    # different-storage refusal.
    assert physical["storage"] == "scalar" and physical["rank"] == 0
    assert "physical_dtype" not in physical
    phi_id = 3
    book.facts[(scope, phi_id)] = SSAValueFact("int", (), None, **physical)
    demand = require_physical_layout(scope, phi_id, book=book)
    assert isinstance(demand, UnresolvedSourceDemand), demand
    assert "missing_physical_dtype" in repr(demand)
