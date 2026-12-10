"""AbstractUI row declarations sent to the native Nodus table ABI."""

import pytest

from src.compiler.abstract_ui_nodus_rows import (
    compile_table_rows, table_control, table_row, table_text,
)


def test_nested_controls_retain_identity_destination_and_cell_order():
    row = table_row(
        "post/height", "axis", "Post height",
        table_text("post/readback", "12.0 mm"),
        table_control("post/command", "axis", destination="post/height", value=.5,
                      label="Travel"),
    )
    (compiled,) = compile_table_rows((row,))
    assert compiled.identity == "post/height"
    assert [cell.identity for cell in compiled.cells] == ["post/readback", "post/command"]
    assert compiled.cells[1].destination == "post/height"
    assert compiled.cells[1].interaction == "change"
    assert compiled.cells[1].value == .5


def test_nonfinite_axis_and_duplicate_cells_are_rejected_before_native_call():
    with pytest.raises(ValueError, match="finite"):
        compile_table_rows((table_row("r", "axis", "Height",
                        table_control("a", "axis", destination="height", value=float("nan"))),))
    with pytest.raises(ValueError, match="duplicate"):
        compile_table_rows((table_row("r", "note", "Readback",
                        table_text("same", "one"), table_text("same", "two")),))
