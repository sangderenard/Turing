"""The book's ordinary pages as planned-size ctypes records.

Program: every compile.  Measured on corpus c973's book after the packed
edge store (``packed_edges``): the ordinary pages held 20,277 cells on
18,050 rows, and their six dictionaries cost 6.85 MB of bookkeeping, 338
bytes per cell, besides the facts (4.99 MB) and the row tuples (1.81 MB)
they record.  Each cell paid a ``(row, column)`` key tuple, a 28-byte int
for its stamp, entries in ``cells`` and ``stamps``, a ``[column]`` list per
row in ``row_columns`` and a dict entry per row in ``scopes``.

Rule: a cell is ONE ``CellRecord`` (24 bytes: row id, column, the row's
next cell in column order, stamp) and its fact is one slot of the fact
list (the fact is the authored object; it stays one).  A row is one
``RowRecord`` (12 bytes: first and last cell, cell count), interned once
by value (``row_ids``), as the dictionary pages' keys were.  A scope is a
``u32`` array of its row ids in first-recorded order.  Columns and their
positions are the page's own short list, as before.

Order is the dictionary page's: cells in first-write order (an overwrite
keeps its place), rows in first-cell order, a row's columns in column
position order, scopes and their rows in first-recorded order.

``packed_pages.install_views`` puts read-only ``cells``, ``stamps``,
``row_columns``, ``scopes``, ``columns`` and ``column_positions`` views on
the page's instance dict, so every direct reader reads the same tables;
the page's own readers (``latest``, ``history``, ...) read the records.
"""
from __future__ import annotations

import ctypes
from array import array
from typing import Any, Iterator

from .packed_edges import NONE, _Chunks, _ReadOnly


class CellRecord(ctypes.Structure):
    """One cell: its row id, its column, the next cell of the same row in
    column-position order, and the clock reading it was written at."""

    _fields_ = [
        ("row", ctypes.c_uint32),
        ("column", ctypes.c_uint32),
        ("next", ctypes.c_uint32),
        ("stamp", ctypes.c_int64),
    ]


class RowRecord(ctypes.Structure):
    """One row: its first and last cell in column-position order and how
    many cells it holds."""

    _fields_ = [
        ("first", ctypes.c_uint32),
        ("last", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
    ]


def _hashable_get(table: dict, key: Any) -> Any:
    try:
        return table.get(key)
    except TypeError:  # an unhashable probe names no row
        return None


class CellStore:
    """Every cell of one page."""

    def __init__(self) -> None:
        #: row id -> the row as authored; ``row_ids`` is the inverse.
        self.rows: list[Any] = []
        self.row_ids: dict[Any, int] = {}
        #: cell id -> its fact.
        self.facts: list[Any] = []
        self.cells = _Chunks(CellRecord)
        self.row_records = _Chunks(RowRecord)
        #: The page's columns in first-recorded order, and their positions.
        self.columns: list[int] = []
        self.positions: dict[int, int] = {}
        #: scope -> the ids of its rows, in first-recorded order.
        self.scopes: dict[Any, array] = {}

    # ----------------------------------------------------------------- rows
    def row_id(self, row: Any) -> int | None:
        return _hashable_get(self.row_ids, row)

    def chain(self, row_id: int) -> Iterator[int]:
        """The row's cell ids in column-position order."""
        cells = self.cells
        cell = self.row_records[row_id].first
        while cell != NONE:
            yield cell
            cell = cells[cell].next

    def find(self, row: Any, column: Any) -> int | None:
        """The cell id of ``(row, column)``, or None."""
        row_id = self.row_id(row)
        if row_id is None:
            return None
        cells = self.cells
        cell = self.row_records[row_id].first
        while cell != NONE:
            record = cells[cell]
            if record.column == column:
                return cell
            cell = record.next
        return None

    def columns_of(self, row: Any) -> list[int] | None:
        row_id = self.row_id(row)
        if row_id is None:
            return None
        cells = self.cells
        return [cells[cell].column for cell in self.chain(row_id)]

    def last_cell(self, row: Any) -> int | None:
        row_id = self.row_id(row)
        if row_id is None:
            return None
        return self.row_records[row_id].last

    def has_row(self, row: Any) -> bool:
        return self.row_id(row) is not None

    def scope_rows(self, scope: Any) -> tuple:
        ids = _hashable_get(self.scopes, scope)
        if not ids:
            return ()
        rows = self.rows
        return tuple(rows[row_id] for row_id in ids)

    def scope_len(self, scope: Any) -> int:
        ids = _hashable_get(self.scopes, scope)
        return 0 if ids is None else len(ids)

    # ---------------------------------------------------------------- write
    def write(self, row: Any, column: int, fact: Any, stamp: int) -> int:
        """Write cell ``(row, column)`` at ``stamp``: a new cell in its
        row's column order, or an overwrite in place (same position)."""
        positions = self.positions
        position = positions.get(column)
        if position is None:
            position = positions[column] = len(self.columns)
            self.columns.append(column)
        row_id = self.row_ids.get(row)
        new_row = row_id is None
        cells = self.cells
        if new_row:
            row_id, row_record = self.row_records.append()
            row_record.first = row_record.last = NONE
            row_record.count = 0
            self.rows.append(row)
            self.row_ids[row] = row_id
        else:
            row_record = self.row_records[row_id]
            cell = row_record.first
            while cell != NONE:
                record = cells[cell]
                if record.column == column:
                    self.facts[cell] = fact
                    record.stamp = stamp
                    return cell
                cell = record.next
        cell, record = cells.append()
        record.row = row_id
        record.column = column
        record.stamp = stamp
        record.next = NONE
        self.facts.append(fact)
        if row_record.count == 0:
            row_record.first = row_record.last = cell
        elif positions[cells[row_record.last].column] <= position:
            cells[row_record.last].next = cell
            row_record.last = cell
        else:
            # Out of column order: link it before the first later column.
            previous, current = NONE, row_record.first
            while current != NONE and positions[cells[current].column] <= position:
                previous, current = current, cells[current].next
            record.next = current
            if previous == NONE:
                row_record.first = cell
            else:
                cells[previous].next = cell
        row_record.count += 1
        if new_row and type(row) is tuple and row:
            ids = self.scopes.get(row[0])
            if ids is None:
                ids = self.scopes[row[0]] = array("I")
            ids.append(row_id)
        return cell

    # ----------------------------------------------------------------- size
    def __len__(self) -> int:
        return self.cells.count

    def resident_bytes(self) -> int:
        """The record storage itself; facts and rows are the authored
        objects the page records."""
        return (self.cells.nbytes() + self.row_records.nbytes()
                + sum(ids.itemsize * len(ids) for ids in self.scopes.values()))

    # ------------------------------------------------------------- pickling
    def __getstate__(self) -> dict:
        # The records cross as their bytes and counts (handle and region);
        # rows, facts, columns and scope keys as values.
        return {
            "rows": self.rows, "facts": self.facts,
            "cell_count": self.cells.count, "cells": self.cells.to_bytes(),
            "row_count": self.row_records.count,
            "row_records": self.row_records.to_bytes(),
            "columns": self.columns,
            "scopes": [(scope, ids.tobytes()) for scope, ids in self.scopes.items()],
        }

    def __setstate__(self, state: dict) -> None:
        self.rows = list(state["rows"])
        self.row_ids = {row: index for index, row in enumerate(self.rows)}
        self.facts = list(state["facts"])
        self.cells = _Chunks.from_bytes(CellRecord, state["cells"], state["cell_count"])
        self.row_records = _Chunks.from_bytes(
            RowRecord, state["row_records"], state["row_count"])
        self.columns = list(state["columns"])
        self.positions = {column: index for index, column in enumerate(self.columns)}
        self.scopes = {}
        for scope, data in state["scopes"]:
            ids = array("I")
            ids.frombytes(data)
            self.scopes[scope] = ids
        if (len(self.rows) != self.row_records.count
                or len(self.facts) != self.cells.count):
            raise ValueError("packed cell store: values disagree with records")


# ----------------------------------------------------------- fact interning
# Program: corpus c973's book.  11,590 of its 20,277 ordinary-page facts
# equalled an earlier fact by value; each was its own object (4.82 MB of
# facts).  Rule: a fact that is EXACTLY an earlier one is that earlier
# object.  "Exactly" is stronger than ``==``: the same type at every level,
# floats by their bit pattern (``-0.0`` is not ``0.0``; NaN never matches),
# ``True`` is not ``1``.  Only deeply immutable facts are shared: tuples of
# exact scalars, strings, bytes, None, ``Ref`` cells and the registry's own
# declared objects.  Anything else (a list, a dict, a mutable record) keeps
# its own object.

def _registry_types() -> tuple[type, ...]:
    from .identity_concordance import Page, Reason, Stage, Transform

    return (Page, Stage, Transform, Reason)


_SCALARS = (int, str, bytes, type(None))


def _exact(a: Any, b: Any, registry: tuple[type, ...]) -> bool:
    """Whether ``b`` may stand for ``a``: same types and values at every
    level (see above); False for anything not deeply immutable."""
    kind = type(a)
    if kind is not type(b):
        return False
    if kind is bool or kind in _SCALARS:
        return a == b
    if kind is float:
        return a == a and a.hex() == b.hex()  # bit pattern; NaN never
    if kind is tuple:
        return len(a) == len(b) and all(
            _exact(x, y, registry) for x, y in zip(a, b))
    if kind in registry:
        return a is b
    from .identity_concordance import Ref

    if kind is Ref:
        return (a.page is b.page and a.column == b.column
                and _exact(a.row, b.row, registry))
    return False


def intern_fact(table: dict, fact: Any) -> Any:
    """The fact to store: an exactly equal earlier one, else ``fact``
    itself (recorded for later writes when it is deeply immutable)."""
    try:
        found = table.get(fact)
    except TypeError:  # unhashable: never shared
        return fact
    registry = _registry_types()
    if found is None:
        if _exact(fact, fact, registry):
            table[fact] = fact
        return fact
    return found if _exact(found, fact, registry) else fact


# --------------------------------------------------------------------- views
class _StoreView(_ReadOnly):
    __slots__ = ("store",)

    def __init__(self, store: CellStore) -> None:
        self.store = store


class CellsView(_StoreView):
    """``cells`` (facts) or ``stamps`` of a packed page, keyed
    ``(row, column)`` in first-write order."""

    __slots__ = ("stamps",)

    def __init__(self, store: CellStore, *, stamps: bool) -> None:
        super().__init__(store)
        self.stamps = stamps

    def _find_key(self, key: Any) -> int | None:
        if type(key) is not tuple or len(key) != 2:
            return None
        return self.store.find(key[0], key[1])

    def _value(self, cell: int) -> Any:
        store = self.store
        return int(store.cells[cell].stamp) if self.stamps else store.facts[cell]

    def __len__(self) -> int:
        return len(self.store)

    def __bool__(self) -> bool:
        return len(self.store) > 0

    def __contains__(self, key: Any) -> bool:
        return self._find_key(key) is not None

    def __getitem__(self, key: Any) -> Any:
        cell = self._find_key(key)
        if cell is None:
            raise KeyError(key)
        return self._value(cell)

    def get(self, key: Any, default: Any = None) -> Any:
        cell = self._find_key(key)
        return default if cell is None else self._value(cell)

    def _keys(self) -> Iterator[tuple]:
        store = self.store
        rows, cells = store.rows, store.cells
        for cell in range(cells.count):
            record = cells[cell]
            yield (rows[record.row], record.column)

    def __iter__(self) -> Iterator[tuple]:
        return self._keys()

    keys = __iter__

    def values(self) -> Iterator[Any]:
        for cell in range(len(self.store)):
            yield self._value(cell)

    def items(self) -> Iterator[tuple[tuple, Any]]:
        value = self._value
        for cell, key in enumerate(self._keys()):
            yield key, value(cell)

    def __eq__(self, other: Any) -> bool:
        try:
            return dict(self.items()) == dict(other.items())
        except AttributeError:
            return NotImplemented

    __hash__ = None


class RowColumnsView(_StoreView):
    """``row_columns``: row -> its columns in column-position order."""

    __slots__ = ()

    def __len__(self) -> int:
        return len(self.store.rows)

    def __bool__(self) -> bool:
        return bool(self.store.rows)

    def __contains__(self, row: Any) -> bool:
        return self.store.has_row(row)

    def get(self, row: Any, default: Any = None) -> Any:
        columns = self.store.columns_of(row)
        return default if columns is None else columns

    def __getitem__(self, row: Any) -> list[int]:
        columns = self.store.columns_of(row)
        if columns is None:
            raise KeyError(row)
        return columns

    def __iter__(self) -> Iterator[Any]:
        return iter(tuple(self.store.rows))

    keys = __iter__

    def items(self) -> Iterator[tuple[Any, list[int]]]:
        for row in tuple(self.store.rows):
            yield row, self.store.columns_of(row)

    def values(self) -> Iterator[list[int]]:
        for _row, columns in self.items():
            yield columns


class ScopesView(_StoreView):
    """``scopes``: scope -> its rows in first-recorded order."""

    __slots__ = ()

    def get(self, scope: Any, default: Any = None) -> Any:
        rows = self.store.scope_rows(scope)
        return rows if rows else default

    def __getitem__(self, scope: Any) -> tuple:
        rows = self.store.scope_rows(scope)
        if not rows:
            raise KeyError(scope)
        return rows

    def __contains__(self, scope: Any) -> bool:
        return self.store.scope_len(scope) > 0

    def __iter__(self) -> Iterator[Any]:
        return iter(tuple(self.store.scopes))

    keys = __iter__

    def __len__(self) -> int:
        return len(self.store.scopes)

    def __bool__(self) -> bool:
        return bool(self.store.scopes)

    def items(self) -> Iterator[tuple[Any, dict]]:
        for scope in tuple(self.store.scopes):
            yield scope, dict.fromkeys(self.store.scope_rows(scope))

    def values(self) -> Iterator[dict]:
        for _scope, rows in self.items():
            yield rows


class ColumnsView(_StoreView):
    """``columns``: the page's columns in first-recorded order."""

    __slots__ = ()

    def __len__(self) -> int:
        return len(self.store.columns)

    def __iter__(self) -> Iterator[int]:
        return iter(tuple(self.store.columns))

    def __getitem__(self, index: Any) -> Any:
        return self.store.columns[index]

    def __contains__(self, column: Any) -> bool:
        return column in self.store.positions

    def __eq__(self, other: Any) -> bool:
        try:
            return list(self) == list(other)
        except TypeError:
            return NotImplemented

    __hash__ = None


class ColumnPositionsView(_StoreView):
    """``column_positions``: column -> its position in ``columns``."""

    __slots__ = ()

    def __len__(self) -> int:
        return len(self.store.positions)

    def __contains__(self, column: Any) -> bool:
        return column in self.store.positions

    def get(self, column: Any, default: Any = None) -> Any:
        return self.store.positions.get(column, default)

    def __getitem__(self, column: Any) -> int:
        return self.store.positions[column]

    def __iter__(self) -> Iterator[int]:
        return iter(tuple(self.store.positions))

    def items(self) -> Iterator[tuple[int, int]]:
        return iter(tuple(self.store.positions.items()))


#: The instance attributes a packed cell page keeps (spill deletes them).
PACKED_PAGE_ATTRS = ("store", "cells", "stamps", "row_columns", "scopes",
                     "columns", "column_positions")


def install_views(page: Any, store: CellStore) -> None:
    """Put the store and the six table views on the page's instance dict,
    where the residency machinery and direct readers look for them."""
    state = page.__dict__
    state["store"] = store
    state["cells"] = CellsView(store, stamps=False)
    state["stamps"] = CellsView(store, stamps=True)
    state["row_columns"] = RowColumnsView(store)
    state["scopes"] = ScopesView(store)
    state["columns"] = ColumnsView(store)
    state["column_positions"] = ColumnPositionsView(store)
