"""AbstractUI row contracts for Nodus's existing table cell ABI.

This module describes rows. Rendering and hit testing remain with Nodus.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from .abstract_ui_primitives import UIPrimitive, div, input_

ROW_KINDS = {"header": 0, "device": 1, "axis": 2, "button": 3, "note": 4}
CELL_KINDS = {"text": 0, "led": 1, "axis": 2, "counter": 8, "button": 0}


@dataclass(frozen=True, slots=True)
class TableCellContract:
    identity: str
    kind: str
    text: str
    value: float
    flags: int
    interaction: str | None
    destination: str | None


@dataclass(frozen=True, slots=True)
class TableRowContract:
    identity: str
    kind: str
    label: str
    cells: tuple[TableCellContract, ...]


def table_row(identity: str, kind: str, label: str, *elements: UIPrimitive) -> UIPrimitive:
    """Author a Nodus row from normal AbstractUI child elements."""
    if kind not in ROW_KINDS:
        raise ValueError(f"Nodus has no table row kind {kind!r}")
    if not identity or not label or len(elements) > 8:
        raise ValueError("table row needs an identity, label, and at most eight cells")
    return div(identity, *elements, nodus_row_kind=kind, label=label)


def table_text(identity: str, text: str) -> UIPrimitive:
    return div(identity, text=str(text))


def table_control(identity: str, kind: str, *, destination: str,
                  value: Any = None, label: str = "") -> UIPrimitive:
    if kind not in CELL_KINDS or kind == "text":
        raise ValueError(f"Nodus has no interactive cell kind {kind!r}")
    control = input_(identity, interaction="change" if kind != "button" else "activate",
                     destination=destination, value=value, input_kind=kind)
    return control.with_(table_text(f"{identity}/label", label)) if label else control


def compile_table_rows(rows: Iterable[UIPrimitive]) -> tuple[TableRowContract, ...]:
    """Validate AbstractUI nodes against the finite Nodus row/cell vocabulary."""
    result = []
    identities = set()
    for row in rows:
        props = dict(row.properties)
        kind, label = props.get("nodus_row_kind"), props.get("label")
        if row.archetype != "div" or kind not in ROW_KINDS or not isinstance(label, str) or not label:
            raise ValueError(f"{row.identity}: expected an AbstractUI Nodus table row")
        if not row.identity or row.identity in identities or len(row.children) > 8:
            raise ValueError(f"{row.identity}: duplicate identity or too many table cells")
        identities.add(row.identity)
        cells = []
        for element in row.children:
            if not element.identity or element.identity in identities:
                raise ValueError(f"{element.identity}: duplicate table element identity")
            identities.add(element.identity)
            p = dict(element.properties)
            if element.archetype == "div":
                if element.children or not isinstance(p.get("text"), str):
                    raise ValueError(f"{element.identity}: text cell needs plain text")
                cells.append(TableCellContract(element.identity, "text", p["text"], 0., 0, None, None))
                continue
            if element.archetype != "input" or p.get("input_kind") not in CELL_KINDS:
                raise ValueError(f"{element.identity}: unsupported Nodus table input")
            cell_kind = p["input_kind"]
            if cell_kind == "text":
                raise ValueError("A passive text cell must be an AbstractUI div")
            value = p.get("value")
            if cell_kind in ("axis", "counter"):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{element.identity}: numeric table input needs a number")
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(f"{element.identity}: table value must be finite")
            else:
                number = 0.
            if cell_kind == "axis" and not 0. <= number <= 1.:
                raise ValueError(f"{element.identity}: axis fraction must be 0..1")
            label_children = element.children
            if len(label_children) > 1 or any(child.archetype != "div" for child in label_children):
                raise ValueError(f"{element.identity}: table input has invalid label")
            text = dict(label_children[0].properties).get("text", "") if label_children else ""
            cells.append(TableCellContract(element.identity, cell_kind, str(text), number,
                                           int(bool(value)) if cell_kind == "led" else 0,
                                           p["interaction"], p["destination"]))
        result.append(TableRowContract(row.identity, kind, label, tuple(cells)))
    if not result:
        raise ValueError("Nodus table needs at least one AbstractUI row")
    return tuple(result)


__all__ = ["CELL_KINDS", "ROW_KINDS", "TableCellContract", "TableRowContract",
           "table_control", "table_row", "table_text", "compile_table_rows"]
