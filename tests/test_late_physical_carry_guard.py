"""Late physical carriage reports its progress to the settlement guard.

Program: tests/native_semantics_corpus/c777_bit_xor_then_mod_tuple_return.py.
Wrong record (review 005d7a18, comment 1605): the late Phi / callee-formal
physical carriage in ``settle_call_result_types`` set ``changed`` but did not
move the state handed to ``settle_guard.round``.  ``BoundedFixedPoint`` refuses
a changed round whose state it has already seen, so a round whose only
progress was a carry would refuse with period 1.  Rule: every carry is a
named change (``changed_ids``) and a new entry of the guarded state.
"""
from __future__ import annotations

import pathlib

import src.compiler.bounded_fixed_point as bounded_fixed_point
from src.compiler.called_inventory import class_spelling
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

PROGRAM = pathlib.Path(
    "tests/native_semantics_corpus/c777_bit_xor_then_mod_tuple_return.py"
)
GUARD = "call-result-type-settlement"


def test_late_physical_carry_is_progress_the_guard_can_see(monkeypatch):
    rounds = []
    original = bounded_fixed_point.BoundedFixedPoint.round

    def spy(self, changed, *, changed_ids=(), state=None):
        if self.name == GUARD:
            ids = tuple(changed_ids)
            rounds.append((id(self), bool(changed), ids, repr(state)))
            changed_ids = ids
        return original(self, changed, changed_ids=changed_ids, state=state)

    monkeypatch.setattr(bounded_fixed_point.BoundedFixedPoint, "round", spy)
    feeds = {"domain": 1, "n": 3}
    lower_ast_source_to_ssa(
        PROGRAM.read_text(), "root", name="corpus_c777_carry_guard",
        extraction_contract="extraction_contracts/program_extraction.yaml",
        progress=lambda _message: None, root_calls=[feeds],
        root_signature={k: class_spelling(v) for k, v in feeds.items()},
    )

    carried = [
        identity for _guard, _changed, ids, _state in rounds for identity in ids
        if isinstance(identity, tuple) and identity[1:2] == ("physical-carry",)
    ]
    # c777's loop-header Phis and the specialized callee formals are carried.
    assert carried, rounds
    assert len(carried) == len(set(carried))
    for guard in {entry[0] for entry in rounds}:
        seen = {repr(())}
        for owner, changed, ids, state in rounds:
            if owner != guard:
                continue
            if changed:
                assert state not in seen, (ids, state)
            seen.add(state)
    for identity in carried:
        assert any(repr(identity) in state for *_rest, state in rounds)
