"""A specialized None subject binds its union tag only on a recorded None.

Issue cf3ca9ed: the frame-binding walk binds a None-specialized union
formal's type tag to the callee's NoneType ordinal.  The proof must be an
explicit ``attributes["value"] is None`` on a Constant node; a node with
no payload must not count as None.
"""

from src.compiler.fortran_c_shell import _graph_node_records_constant_none


def test_constant_with_recorded_none_is_none():
    node = {"type": "Constant", "op": "const", "constant": None,
            "attributes": {"value": None, "structural_specialization": True}}
    assert _graph_node_records_constant_none(node) is True


def test_constant_without_value_payload_is_not_none():
    assert _graph_node_records_constant_none(
        {"type": "Constant", "attributes": {}}) is False
    assert _graph_node_records_constant_none({"type": "Constant"}) is False
    assert _graph_node_records_constant_none(
        {"type": "Constant", "constant": None, "attributes": {}}) is False


def test_constant_with_other_value_is_not_none():
    assert _graph_node_records_constant_none(
        {"type": "Constant", "attributes": {"value": 0}}) is False


def test_non_constant_recording_none_is_not_none():
    assert _graph_node_records_constant_none(
        {"type": "Input", "constant": None, "attributes": {"value": None}}
    ) is False
    assert _graph_node_records_constant_none(None) is False
