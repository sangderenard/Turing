"""A record schema that replaces a parameter's view keeps the fields the
function's own source writes mutable (issue 8a534b868e2b4d179d36118b2527eafe).

``def use(s: S, hi): s.check = ...`` has an authored view with ``check``
mutable; the typed ProgramABI receipt for ``S`` declares ``check`` not
mutable.  The control handoff skips writes to non-mutable fields, so the
store was lost.
"""

from src.compiler.fortran_c_shell import _retain_authored_field_writes


def _record(**mutable):
    return {
        "identity": "S",
        "fields": {
            name: {"storage": "scalar", "dtype": "int64", "mutable": flag}
            for name, flag in mutable.items()
        },
    }


def test_schema_keeps_a_field_the_function_writes_mutable():
    selected = {"s": _record(check=False, other=False)}
    authored = {"s": _record(check=True)}
    retained = _retain_authored_field_writes(selected, authored)
    fields = retained["s"]["fields"]
    assert fields["check"]["mutable"] is True
    assert fields["other"]["mutable"] is False
    assert fields["check"]["dtype"] == "int64"
    # The input view is not changed in place.
    assert selected["s"]["fields"]["check"]["mutable"] is False


def test_schema_never_lowers_or_invents_mutability():
    selected = {"s": _record(check=True)}
    authored = {"s": _record(check=False, ghost=True)}
    retained = _retain_authored_field_writes(selected, authored)
    assert retained["s"] is selected["s"]
    assert "ghost" not in retained["s"]["fields"]


def test_parameter_without_authored_view_is_untouched():
    selected = {"t": _record(check=False)}
    retained = _retain_authored_field_writes(selected, {"s": _record(check=True)})
    assert retained["t"] is selected["t"]


def test_method_receiver_is_left_as_selected():
    # A receiver's writes go through the class field-slot arena, not the
    # parameter-record write handoff; widening it changed constructor
    # lowering (test_authored_add_method_is_not_dead_tensor_metadata).
    selected = {"self": _record(check=False), "s": _record(check=False)}
    authored = {"self": _record(check=True), "s": _record(check=True)}
    retained = _retain_authored_field_writes(
        selected, authored, receiver="self",
    )
    assert retained["self"] is selected["self"]
    assert retained["s"]["fields"]["check"]["mutable"] is True
