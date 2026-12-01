"""The book's provenance edges as planned-size ctypes records.

Program: every compile.  Measured on corpus c973's book (main f354cf33):
103,011 cells on 310 pages, of which ``concordance_edge`` and
``concordance_dependents`` held 41,270 cells EACH (80% of the book), at
about 590 and 620 bytes per cell in their six dictionaries.  One
provenance edge was two rows, two key tuples, a ``True`` fact per row and
twelve table entries: about 1.2 KB.

Rule: an edge is ONE record.  Each cell an edge names is interned once as
a u32 cell id (one value-equality dict keyed by the ``Ref.key`` coordinate,
so an equal coordinate built fresh finds the same cell, as the book's
semantics require).  The edges of one post share their target, stage and
stamp, so those are one ``PostRecord`` (24 bytes) and each edge is one
``SlotRecord`` (12 bytes: source id, post id, the next edge out of the same
source).  The dependents page is the same records read from the source
end: no second copy.  Insertion order, which the book's readers
depend on (``edges_into`` / ``edges_out_of`` / ``rows()`` / the log), is
the record order and each list's link order.

The two pages stay ``IdentityPage`` objects in ``book.pages``
(``PackedEdgePage``): their ``cells``, ``stamps``, ``row_columns``,
``scopes``, ``columns`` and ``column_positions`` are read-only views over
the records, so every inherited reader, the log, the audit and the tools
read the same rows, in the same order, as before.  ``_stamp`` is the one
writer, as before.  Anything that assigns or mutates those tables raises:
the residency machinery (spill partitions, RAM compression, live tiles)
skips a packed page, whose records are already the compact form.
"""
from __future__ import annotations

import ctypes
from typing import Any, Iterator

#: "No record": the end of a list.
NONE = 0xFFFFFFFF
#: Records per chunk.  Chunks are allocated whole and never moved, so a
#: record's address is stable for the store's life.
CHUNK_BITS = 10
CHUNK = 1 << CHUNK_BITS
_MASK = CHUNK - 1
#: A target whose incoming list grows past this many edges gets a
#: ``(source, stage) -> edge`` index, so the duplicate check of a post stays
#: O(1) for a wide merge instead of scanning the list.
WIDE = 32


class PostRecord(ctypes.Structure):
    """The edges of one post: target cell, stage and stamp, stored once.

    Its edges are the source slots ``first .. next post's first - 1``: a
    new slot always joins the newest post (``PackedEdgeStore.add``), so the
    run length needs no field.  ``next_post`` chains the posts into one
    target cell (a cell posted once has one)."""

    _fields_ = [
        ("target", ctypes.c_uint32),
        ("stage", ctypes.c_uint32),
        ("first", ctypes.c_uint32),
        ("next_post", ctypes.c_uint32),
        ("stamp", ctypes.c_int64),
    ]


class SlotRecord(ctypes.Structure):
    """One edge: its source cell, its post, and the next edge out of the
    same source.  The slot index is the edge id, in insertion order."""

    _fields_ = [
        ("source", ctypes.c_uint32),
        ("post", ctypes.c_uint32),
        ("next_out", ctypes.c_uint32),
    ]


#: The record size of one edge, as stored: its slot (the post record is
#: shared by every edge of its post).
EdgeRecord = SlotRecord


class CellRecord(ctypes.Structure):
    """One cell an edge names: its first and last incoming post, its first
    and last outgoing edge, and its incoming and outgoing edge counts."""

    _fields_ = [
        ("in_head", ctypes.c_uint32),
        ("in_tail", ctypes.c_uint32),
        ("out_head", ctypes.c_uint32),
        ("out_tail", ctypes.c_uint32),
        ("in_count", ctypes.c_uint32),
        ("out_count", ctypes.c_uint32),
    ]


#: The first chunk holds ``1 << FIRST_BITS`` records and each next one twice
#: as many, up to ``CHUNK``; then every chunk holds ``CHUNK``.  Program: the
#: c973 book's 310 pages, 276 of them under 100 cells: fixed 1,024-record
#: chunks allocated 7.4 MB for 3.3 MB of records.
FIRST_BITS = 4
_LEVELS = CHUNK_BITS - FIRST_BITS
#: Records held by the growing chunks together (16 + 32 + ... + CHUNK / 2).
_SMALL = CHUNK - (1 << FIRST_BITS)


def _chunk_size(chunk: int) -> int:
    return (1 << (FIRST_BITS + chunk)) if chunk < _LEVELS else CHUNK


def _locate(index: int) -> tuple[int, int]:
    """(chunk, offset) of record ``index``."""
    if index >= _SMALL:
        rest = index - _SMALL
        return _LEVELS + (rest >> CHUNK_BITS), rest & _MASK
    biased = index + (1 << FIRST_BITS)
    chunk = biased.bit_length() - 1 - FIRST_BITS
    return chunk, biased - (1 << (FIRST_BITS + chunk))


class _Chunks:
    """A growable array of one record type, in chunks that are never moved."""

    __slots__ = ("record", "chunks", "count")

    def __init__(self, record: type) -> None:
        self.record = record
        self.chunks: list[Any] = []
        self.count = 0

    def append(self) -> tuple[int, Any]:
        index = self.count
        chunk, offset = _locate(index)
        if chunk == len(self.chunks):
            self.chunks.append((self.record * _chunk_size(chunk))())
        self.count = index + 1
        return index, self.chunks[chunk][offset]

    def __getitem__(self, index: int) -> Any:
        if not 0 <= index < self.count:
            raise IndexError(index)
        if index >= _SMALL:
            rest = index - _SMALL
            return self.chunks[_LEVELS + (rest >> CHUNK_BITS)][rest & _MASK]
        chunk, offset = _locate(index)
        return self.chunks[chunk][offset]

    def nbytes(self) -> int:
        return sum(ctypes.sizeof(chunk) for chunk in self.chunks)

    def used_bytes(self) -> int:
        return self.count * ctypes.sizeof(self.record)

    def to_bytes(self) -> bytes:
        size = ctypes.sizeof(self.record)
        parts = []
        remaining = self.count
        for number, chunk in enumerate(self.chunks):
            used = min(_chunk_size(number), remaining)
            parts.append(ctypes.string_at(ctypes.addressof(chunk), used * size))
            remaining -= used
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, record: type, data: bytes, count: int) -> "_Chunks":
        made = cls(record)
        size = ctypes.sizeof(record)
        if len(data) != count * size:
            raise ValueError("packed store: record bytes disagree with count")
        offset = 0
        while offset < len(data):
            capacity = _chunk_size(len(made.chunks))
            chunk = (record * capacity)()
            piece = data[offset:offset + capacity * size]
            ctypes.memmove(ctypes.addressof(chunk), piece, len(piece))
            made.chunks.append(chunk)
            offset += len(piece)
        made.count = count
        return made


class PackedEdgeStore:
    """Every provenance edge of one book, read from either end."""

    def __init__(self) -> None:
        #: cell id -> the cell's coordinate, ``Ref.key``: (page, row, column).
        self.keys: list[tuple] = []
        #: coordinate -> cell id (value equality).
        self.cell_ids: dict[tuple, int] = {}
        self.stage_names: list[str] = []
        self.stage_ids: dict[str, int] = {}
        self.posts = _Chunks(PostRecord)
        self.slots = _Chunks(SlotRecord)
        self.cells = _Chunks(CellRecord)
        #: target cell id -> {(source id, stage id): edge id}, for targets
        #: wider than ``WIDE``.
        self.wide: dict[int, dict[tuple[int, int], int]] = {}
        #: edge id -> its own stamp, for an edge re-stamped after its post
        #: (an existing edge row written again: rare, kept sparse).
        self.restamped: dict[int, int] = {}

    # -------------------------------------------------------------- interning
    def _cell(self, key: tuple) -> int:
        found = self.cell_ids.get(key)
        if found is not None:
            return found
        index, record = self.cells.append()
        record.in_head = record.in_tail = NONE
        record.out_head = record.out_tail = NONE
        self.keys.append(key)
        self.cell_ids[key] = index
        return index

    def _stage(self, name: str) -> int:
        found = self.stage_ids.get(name)
        if found is None:
            found = self.stage_ids[name] = len(self.stage_names)
            self.stage_names.append(name)
        return found

    # ------------------------------------------------------------ the records
    def _post_end(self, post: int) -> int:
        """One past the post's last slot."""
        if post + 1 < self.posts.count:
            return self.posts[post + 1].first
        return self.slots.count

    def _in(self, cell: int) -> Iterator[int]:
        """The edge ids into ``cell``, in insertion order."""
        posts = self.posts
        post = self.cells[cell].in_head
        while post != NONE:
            yield from range(posts[post].first, self._post_end(post))
            post = posts[post].next_post

    def _out(self, cell: int) -> Iterator[int]:
        slots = self.slots
        edge = self.cells[cell].out_head
        while edge != NONE:
            yield edge
            edge = slots[edge].next_out

    def target_of(self, edge: int) -> int:
        return self.posts[self.slots[edge].post].target

    def source_of(self, edge: int) -> int:
        return self.slots[edge].source

    def find_ids(self, target: int, source: int, stage: int) -> int | None:
        wide = self.wide.get(target)
        if wide is not None:
            return wide.get((source, stage))
        slots, posts = self.slots, self.posts
        post = self.cells[target].in_head
        while post != NONE:
            record = posts[post]
            if record.stage == stage:
                for edge in range(record.first, self._post_end(post)):
                    if slots[edge].source == source:
                        return edge
            post = record.next_post
        return None

    def find(self, target_key: Any, source_key: Any, stage_name: Any) -> int | None:
        """The edge id of ``(target_key, source_key, stage_name)``, or None."""
        try:
            target = self.cell_ids.get(target_key)
            source = self.cell_ids.get(source_key)
            stage = self.stage_ids.get(stage_name)
        except TypeError:  # an unhashable probe names no edge
            return None
        if target is None or source is None or stage is None:
            return None
        return self.find_ids(target, source, stage)

    def add(self, target_key: tuple, source_key: tuple, stage_name: str,
            stamp: int) -> int:
        """Record the edge, or re-stamp it when it exists (an in-place
        overwrite of its row, as the dictionary page did: same position).

        A post's edges arrive one after another with one target, stage and
        stamp: each joins the newest post when it has those three, else a
        new post opens."""
        target = self._cell(target_key)
        source = self._cell(source_key)
        stage = self._stage(stage_name)
        existing = self.find_ids(target, source, stage)
        if existing is not None:
            if self.stamp(existing) != stamp:
                self.restamped[existing] = stamp
            return existing
        posts = self.posts
        newest = posts.count - 1
        if newest >= 0 and (
            (record := posts[newest]).target == target
            and record.stage == stage and record.stamp == stamp
        ):
            post = newest
        else:
            post, record = posts.append()
            record.target = target
            record.stage = stage
            record.stamp = stamp
            record.first = self.slots.count
            record.next_post = NONE
            target_cell = self.cells[target]
            if target_cell.in_tail == NONE:
                target_cell.in_head = post
            else:
                posts[target_cell.in_tail].next_post = post
            target_cell.in_tail = post
        index, slot = self.slots.append()
        slot.source = source
        slot.post = post
        slot.next_out = NONE
        target_cell = self.cells[target]
        target_cell.in_count += 1
        source_cell = self.cells[source]
        if source_cell.out_tail == NONE:
            source_cell.out_head = index
        else:
            self.slots[source_cell.out_tail].next_out = index
        source_cell.out_tail = index
        source_cell.out_count += 1
        wide = self.wide.get(target)
        if wide is not None:
            wide[(source, stage)] = index
        elif target_cell.in_count > WIDE:
            self.wide[target] = {
                (self.slots[edge].source, self.posts[self.slots[edge].post].stage): edge
                for edge in self._in(target)
            }
        return index

    def edges_into(self, target_key: Any) -> Iterator[int]:
        try:
            cell = self.cell_ids.get(target_key)
        except TypeError:
            return iter(())
        return iter(()) if cell is None else self._in(cell)

    def edges_out_of(self, source_key: Any) -> Iterator[int]:
        try:
            cell = self.cell_ids.get(source_key)
        except TypeError:
            return iter(())
        return iter(()) if cell is None else self._out(cell)

    def into_pairs(self, target_key: Any) -> Iterator[tuple[tuple, str]]:
        """``(source_key, stage_name)`` of every edge into the cell, read
        post by post: no row tuple is spelled."""
        try:
            cell = self.cell_ids.get(target_key)
        except TypeError:
            return
        if cell is None:
            return
        keys, names, slots, posts = self.keys, self.stage_names, self.slots, self.posts
        post = self.cells[cell].in_head
        while post != NONE:
            record = posts[post]
            name = names[record.stage]
            for edge in range(record.first, self._post_end(post)):
                yield keys[slots[edge].source], name
            post = record.next_post

    def out_pairs(self, source_key: Any) -> Iterator[tuple[tuple, str]]:
        """``(target_key, stage_name)`` of every edge out of the cell."""
        try:
            cell = self.cell_ids.get(source_key)
        except TypeError:
            return
        if cell is None:
            return
        keys, names, slots, posts = self.keys, self.stage_names, self.slots, self.posts
        edge = self.cells[cell].out_head
        while edge != NONE:
            slot = slots[edge]
            record = posts[slot.post]
            yield keys[record.target], names[record.stage]
            edge = slot.next_out

    def edge_row(self, edge: int) -> tuple:
        """The edge as the edge page spells its row:
        ``(target_key, source_key, stage_name)``."""
        slot = self.slots[edge]
        record = self.posts[slot.post]
        keys = self.keys
        return (keys[record.target], keys[slot.source],
                self.stage_names[record.stage])

    def source_key(self, edge: int) -> tuple:
        return self.keys[self.slots[edge].source]

    def stamp(self, edge: int) -> int:
        restamped = self.restamped.get(edge)
        if restamped is not None:
            return restamped
        return int(self.posts[self.slots[edge].post].stamp)

    def set_stamp(self, edge: int, stamp: int) -> None:
        if self.stamp(edge) != stamp:
            self.restamped[edge] = stamp

    def __len__(self) -> int:
        return self.slots.count

    def resident_bytes(self) -> int:
        """The record storage itself (the chunked arrays); the interned
        coordinates are Python objects shared with the rest of the book."""
        return self.posts.nbytes() + self.slots.nbytes() + self.cells.nbytes()

    # --------------------------------------------------------------- pickling
    def __getstate__(self) -> dict:
        # A tensor is a handle and a region: the records cross as their
        # bytes and count, the coordinates and stage names as values.
        return {
            "keys": self.keys, "stage_names": self.stage_names,
            "post_count": self.posts.count, "posts": self.posts.to_bytes(),
            "slot_count": self.slots.count, "slots": self.slots.to_bytes(),
            "cell_count": self.cells.count, "cells": self.cells.to_bytes(),
            "restamped": self.restamped,
        }

    def __setstate__(self, state: dict) -> None:
        self.keys = list(state["keys"])
        self.cell_ids = {key: index for index, key in enumerate(self.keys)}
        self.stage_names = list(state["stage_names"])
        self.stage_ids = {name: index for index, name in enumerate(self.stage_names)}
        self.posts = _Chunks.from_bytes(PostRecord, state["posts"], state["post_count"])
        self.slots = _Chunks.from_bytes(SlotRecord, state["slots"], state["slot_count"])
        self.cells = _Chunks.from_bytes(CellRecord, state["cells"], state["cell_count"])
        self.restamped = dict(state["restamped"])
        if len(self.keys) != self.cells.count:
            raise ValueError("packed edge store: coordinates disagree with cell records")
        self.wide = {}
        for cell in range(self.cells.count):
            if self.cells[cell].in_count > WIDE:
                self.wide[cell] = {
                    (self.slots[edge].source, self.posts[self.slots[edge].post].stage): edge
                    for edge in self._in(cell)
                }


EDGE = "edge"
DEPENDENTS = "dependents"


class _ReadOnly:
    __slots__ = ()

    def _refuse(self, *_args: Any, **_kwargs: Any):
        raise TypeError(
            f"{type(self).__name__} is a read-only view of the packed edge "
            "store; edges are written by IdentityPage._stamp only"
        )

    __setitem__ = __delitem__ = clear = update = pop = setdefault = _refuse
    append = extend = sort = _refuse


class _Rows(_ReadOnly):
    """Row spelling shared by the views of one page."""

    __slots__ = ("store", "kind")

    def __init__(self, store: PackedEdgeStore, kind: str) -> None:
        self.store = store
        self.kind = kind

    def row(self, edge: int) -> tuple:
        edge_row = self.store.edge_row(edge)
        if self.kind == EDGE:
            return edge_row
        return (edge_row[1], edge_row)

    def find_row(self, row: Any) -> int | None:
        if type(row) is not tuple:
            return None
        if self.kind == EDGE:
            if len(row) != 3:
                return None
            return self.store.find(*row)
        if len(row) != 2 or type(row[1]) is not tuple or len(row[1]) != 3:
            return None
        if row[0] != row[1][1]:
            return None
        return self.store.find(*row[1])

    def find_key(self, key: Any) -> int | None:
        if type(key) is not tuple or len(key) != 2 or key[1] != 0:
            return None
        return self.find_row(key[0])


class CellsView(_Rows):
    """``cells`` (fact ``True``) or ``stamps`` of a packed edge page."""

    __slots__ = ("stamps",)

    def __init__(self, store: PackedEdgeStore, kind: str, *, stamps: bool) -> None:
        super().__init__(store, kind)
        self.stamps = stamps

    def _value(self, edge: int) -> Any:
        return self.store.stamp(edge) if self.stamps else True

    def __len__(self) -> int:
        return len(self.store)

    def __bool__(self) -> bool:
        return len(self.store) > 0

    def __contains__(self, key: Any) -> bool:
        return self.find_key(key) is not None

    def __getitem__(self, key: Any) -> Any:
        edge = self.find_key(key)
        if edge is None:
            raise KeyError(key)
        return self._value(edge)

    def get(self, key: Any, default: Any = None) -> Any:
        edge = self.find_key(key)
        return default if edge is None else self._value(edge)

    def __iter__(self) -> Iterator[tuple]:
        for edge in range(len(self.store)):
            yield (self.row(edge), 0)

    keys = __iter__

    def values(self) -> Iterator[Any]:
        for edge in range(len(self.store)):
            yield self._value(edge)

    def items(self) -> Iterator[tuple[tuple, Any]]:
        for edge in range(len(self.store)):
            yield (self.row(edge), 0), self._value(edge)

    def __eq__(self, other: Any) -> bool:
        try:
            return dict(self.items()) == dict(other.items())
        except AttributeError:
            return NotImplemented

    __hash__ = None


class RowColumnsView(_Rows):
    """``row_columns``: every edge row is one cell at column 0."""

    __slots__ = ()

    def __len__(self) -> int:
        return len(self.store)

    def __bool__(self) -> bool:
        return len(self.store) > 0

    def __contains__(self, row: Any) -> bool:
        return self.find_row(row) is not None

    def get(self, row: Any, default: Any = None) -> Any:
        return [0] if self.find_row(row) is not None else default

    def __getitem__(self, row: Any) -> list[int]:
        if self.find_row(row) is None:
            raise KeyError(row)
        return [0]

    def __iter__(self) -> Iterator[tuple]:
        for edge in range(len(self.store)):
            yield self.row(edge)

    keys = __iter__

    def items(self) -> Iterator[tuple[tuple, list[int]]]:
        for row in self:
            yield row, [0]

    def values(self) -> Iterator[list[int]]:
        for _row in self:
            yield [0]


class ScopesView(_Rows):
    """``scopes``: an edge page's scope is the target cell, a dependents
    page's the source cell; its rows are that cell's list, in order."""

    __slots__ = ()

    def _edges(self, scope: Any) -> Iterator[int]:
        if self.kind == EDGE:
            return self.store.edges_into(scope)
        return self.store.edges_out_of(scope)

    def get(self, scope: Any, default: Any = None) -> Any:
        rows = tuple(self.row(edge) for edge in self._edges(scope))
        return rows if rows else default

    def __getitem__(self, scope: Any) -> tuple:
        rows = self.get(scope)
        if rows is None:
            raise KeyError(scope)
        return rows

    def __contains__(self, scope: Any) -> bool:
        return next(iter(self._edges(scope)), None) is not None

    def _scope_order(self) -> list[tuple]:
        # A scope first appears with its first edge (dict.setdefault order).
        store = self.store
        seen: dict[int, None] = {}
        cell_of = store.target_of if self.kind == EDGE else store.source_of
        for edge in range(len(store)):
            seen.setdefault(cell_of(edge), None)
        return [store.keys[cell] for cell in seen]

    def __iter__(self) -> Iterator[tuple]:
        return iter(self._scope_order())

    keys = __iter__

    def __len__(self) -> int:
        return len(self._scope_order())

    def __bool__(self) -> bool:
        return len(self.store) > 0

    def items(self) -> Iterator[tuple[tuple, dict]]:
        for scope in self._scope_order():
            yield scope, dict.fromkeys(self.get(scope, ()))

    def values(self) -> Iterator[dict]:
        for _scope, rows in self.items():
            yield rows


class ColumnsView(_ReadOnly):
    """``columns``: ``[0]`` once the page holds an edge."""

    __slots__ = ("store",)

    def __init__(self, store: PackedEdgeStore) -> None:
        self.store = store

    def _list(self) -> list[int]:
        return [0] if len(self.store) else []

    def __len__(self) -> int:
        return 1 if len(self.store) else 0

    def __iter__(self) -> Iterator[int]:
        return iter(self._list())

    def __getitem__(self, index: Any) -> Any:
        return self._list()[index]

    def __contains__(self, column: Any) -> bool:
        return column == 0 and len(self.store) > 0


class ColumnPositionsView(_ReadOnly):
    """``column_positions``: ``{0: 0}`` once the page holds an edge."""

    __slots__ = ("store",)

    def __init__(self, store: PackedEdgeStore) -> None:
        self.store = store

    def __len__(self) -> int:
        return 1 if len(self.store) else 0

    def __contains__(self, column: Any) -> bool:
        return column == 0 and len(self.store) > 0

    def get(self, column: Any, default: Any = None) -> Any:
        return 0 if column == 0 and len(self.store) else default

    def __getitem__(self, column: Any) -> int:
        if column == 0 and len(self.store):
            return 0
        raise KeyError(column)

    def __iter__(self) -> Iterator[int]:
        return iter([0] if len(self.store) else [])

    def items(self) -> Iterator[tuple[int, int]]:
        return iter([(0, 0)] if len(self.store) else [])


def install_views(page: Any, store: PackedEdgeStore, kind: str) -> None:
    """Put the six table views on a packed page's instance dict, where the
    residency machinery and the inherited readers look for its tables."""
    state = page.__dict__
    state["cells"] = CellsView(store, kind, stamps=False)
    state["stamps"] = CellsView(store, kind, stamps=True)
    state["row_columns"] = RowColumnsView(store, kind)
    state["scopes"] = ScopesView(store, kind)
    state["columns"] = ColumnsView(store)
    state["column_positions"] = ColumnPositionsView(store)
