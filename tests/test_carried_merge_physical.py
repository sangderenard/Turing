"""Controls for the carried-merge physical dtype rule (issue fdcf45db,
review 7bd7d58e): ``_carried_merge_physical`` posts the dtype every arm
agrees on, posts none when the arms disagree, and never overwrites a dtype
the merge row already declares (the revision keeps it)."""

from types import SimpleNamespace

from src.compiler.concordance_declarations import (
    KEEP_PHYSICAL,
    SSAValueFact,
    SSAValueOrigin,
    rebuilt_ssa_value_fact,
)
from src.compiler.precompile_to_ssa import _ControlSSABuilder

MERGED, TRUE_ARM, FALSE_ARM = 30, 31, 32


def _fact(physical_dtype=None, storage='scalar', rank=0):
    return SSAValueFact('float', (), SSAValueOrigin.MINTED,
                        physical_dtype=physical_dtype, storage=storage, rank=rank)


def _builder(facts):
    """A builder whose book holds ``facts`` keyed by value id."""

    page = SimpleNamespace(cell=lambda row, column: facts[row])
    book = SimpleNamespace(
        latest_ref=lambda kind, key: (
            SimpleNamespace(row=key[1], column=0) if key[1] in facts else None),
        page=lambda kind: page,
    )
    builder = SimpleNamespace(_book=lambda: book, _scope=lambda: 'scope')
    builder._phi_physical = (
        lambda *operands: _ControlSSABuilder._phi_physical(builder, *operands))
    return builder


def _merge_physical(facts):
    value = lambda value_id: SimpleNamespace(id=value_id)
    return _ControlSSABuilder._carried_merge_physical(
        _builder(facts), value(MERGED), value(TRUE_ARM), value(FALSE_ARM))


def test_agreeing_arms_post_their_dtype():
    physical = _merge_physical({
        MERGED: _fact(), TRUE_ARM: _fact('float64'), FALSE_ARM: _fact('float64'),
    })
    assert physical == {'storage': 'scalar', 'rank': 0, 'physical_dtype': 'float64'}


def test_disagreeing_arms_post_no_dtype():
    facts = {
        MERGED: _fact(), TRUE_ARM: _fact('float64'), FALSE_ARM: _fact('int64'),
    }
    physical = _merge_physical(facts)
    assert physical is KEEP_PHYSICAL
    revised = rebuilt_ssa_value_fact(
        facts[MERGED], 'float', (), SSAValueOrigin.MINTED, physical)
    assert revised.physical_dtype is None


def test_existing_dtype_survives_the_revision():
    facts = {
        MERGED: _fact('float32'), TRUE_ARM: _fact('float64'), FALSE_ARM: _fact('float64'),
    }
    physical = _merge_physical(facts)
    assert physical is KEEP_PHYSICAL
    revised = rebuilt_ssa_value_fact(
        facts[MERGED], 'float', (), SSAValueOrigin.MINTED, physical)
    assert revised.physical_dtype == 'float32'


def test_merge_row_of_another_storage_keeps_its_fields():
    facts = {
        MERGED: _fact(storage='span', rank=1),
        TRUE_ARM: _fact('float64'), FALSE_ARM: _fact('float64'),
    }
    assert _merge_physical(facts) is KEEP_PHYSICAL
