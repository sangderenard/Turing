"""Resident compressed tables with a stronger-compression disk tile tier.

The index is two packed uint64 arrays (hash, insertion ordinal). Hashes locate
candidates; equality against the decoded key is ALWAYS authoritative, including
collisions. Iteration retains at most one decoded tile internally. Callers can
of course retain the values they request. A tile contains at most ``tile_rows``
entries; a single large fact is indivisible, so this is not a byte/RSS cap.

Tables are read-only snapshots. Writers must explicitly obtain a mutable view;
ordinary reads, select/map/reduce and budget recompression never do so. A
tile's rows are a ``tile_row_codec`` stream; its entropy coding, in RAM and on
disk, is AbstractTensor LZ77 + canonical Huffman (``octet_codec``).  The owner's
reducers and loader preserve registry references in concordance facts.
"""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import weakref
from threading import RLock
from typing import Any, Callable

from .build_product_retention import _lock as _lock_lease
from .tile_row_codec import (
    compress_octets, decode_rows, decompress_octets, encode_rows, train_codebook,
)


def _checksum(data: bytes) -> int:
    """FNV-1a, 32 bits: the tile header's corruption check."""

    value = 0x811C9DC5
    for octet in data:
        value = ((value ^ octet) * 0x01000193) & 0xFFFFFFFF
    return value


def _close_tile_directory(path):
    shutil.rmtree(path, ignore_errors=True)


_SPILL_LEASE = ".turing-identity-tiles-v1"
_SPILL_MAGIC = b"Turing DiskTileStore v1\n"
_TILE_FILE = re.compile(r"(?:[0-9a-f]{16}\.tile|\.[0-9a-f]{16}\.[a-z0-9_]+\.tmp)\Z")


def _reclaim_tile_directory(path):
    """Reap only a marked store after its last OS lease handle has closed."""
    marker = path / _SPILL_LEASE
    try:
        if not marker.is_file() or path.resolve() != path or marker.resolve() != marker:
            return
        if hasattr(os, "getuid") and path.stat().st_uid != os.getuid():
            return
        with marker.open("r+b") as stream:
            # An empty marker is still being initialized. On Windows the
            # first byte of a live marker is mandatory-locked against reads.
            if stream.read(len(_SPILL_MAGIC) + 1) != _SPILL_MAGIC:
                return
            if not _lock_lease(stream, blocking=False):
                return
            # Keep the marker until every generated file is gone. A killed
            # reaper or a failed unlink leaves the store eligible for retry.
            with os.scandir(path) as entries:
                for entry in entries:
                    if entry.name == _SPILL_LEASE:
                        continue
                    if not _TILE_FILE.fullmatch(entry.name) or not entry.is_file(follow_symlinks=False):
                        return
            with os.scandir(path) as entries:
                for entry in entries:
                    if _TILE_FILE.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                        os.unlink(entry.path)
        marker.unlink()
        path.rmdir()
    except OSError:
        # Live Windows lock, concurrent reaper, or inaccessible directory.
        return


def _release_tile_directory(path, stream):
    # Closing the handle preserves the flock held by any forked reader.
    stream.close()
    _reclaim_tile_directory(path)


class DiskTileStore:
    """Independently replaceable compressed artifacts owned by one tile set.

    Each record is independently compressed (``octet_codec``); a record
    that would not shrink is stored raw. No table/page image is rebuilt.
    """

    def __init__(self, directory=None):
        directory = directory or os.environ.get("TURING_IDENTITY_SPILL_DIR") or None
        # The system temp root can contain many unrelated entries. Enumerate
        # only this compiler's private spill namespace on the same volume.
        namespace = ".turing-identity-spills-v1"
        if hasattr(os, "getuid"):
            namespace += f"-{os.getuid()}"
        parent = Path(directory or tempfile.gettempdir()).resolve() / namespace
        parent.mkdir(mode=0o700, exist_ok=True)
        if parent.resolve() != parent:
            raise OSError("identity tile spill namespace is a link")
        if hasattr(os, "getuid") and parent.stat().st_uid != os.getuid():
            raise OSError("identity tile spill namespace belongs to another user")
        for candidate in parent.glob("identity_tiles_*"):
            _reclaim_tile_directory(candidate)
        self.path = tempfile.mkdtemp(prefix="identity_tiles_", dir=parent)
        path = Path(self.path)
        try:
            lease = (path / _SPILL_LEASE).open("x+b")
            try:
                if not _lock_lease(lease, blocking=False):
                    raise OSError("could not lock new identity tile store")
                lease.write(_SPILL_MAGIC)
                lease.flush()
                self._finalizer = weakref.finalize(self, _release_tile_directory, path, lease)
            except BaseException:
                lease.close()
                raise
        except BaseException:
            _close_tile_directory(path)
            raise
        self._lock = RLock()
        self._next_record = 0
        self.reads = self.writes = self.bytes_written = 0

    def tile_path(self, tile_or_offset):
        offset = (
            tile_or_offset.offset
            if isinstance(tile_or_offset, DiskTile)
            else int(tile_or_offset)
        )
        return os.path.join(self.path, f"{offset:016x}.tile")

    def write(self, data, rows, *, heavy=True, compress=True):
        # ``heavy`` is retained for the disk-tier call contract.  Compression
        # effort is selected while the resident tile is made; offload must not
        # silently add a long level-9 encode to a memory-pressure operation.
        # ``compress=False`` stores raw: a chunk of hashes does not shrink.
        if not compress:
            return self._append(data, len(data), rows, "raw", _checksum(data))
        codec, payload = "lz-huffman", compress_octets(data)
        if len(data) <= len(payload):
            codec, payload = "raw", data
        return self._append(payload, len(data), rows, codec, _checksum(data))

    def write_tile(self, tile):
        """A resident ``CompressedTile`` on disk.  RAM and disk share one
        codec, so a compressed payload is written as it is, not re-encoded;
        decoding it only computes the header checksum."""

        data = tile.decode()
        if not tile.compressed or tile.codebook is not None:
            # A disk tile decodes alone: one coded against its table's
            # shared codebook is coded again without it.
            return self.write(data, tile.rows)
        return self._append(tile.payload, len(data), tile.rows, "lz-huffman",
                            _checksum(data))

    def copy_strong_tile(self, tile):
        """Relocate an already strong-compressed tile without encoding it again.

        Validate the original decoded bytes before committing its header.
        This is an explicit single-tile copy operation; storage maintenance
        never invokes it for unaffected tiles. Workspace is bounded to one tile.
        """
        if tile.codec != "lz-huffman":
            raise ValueError("only an already compressed tile can be copied")
        tile.decode()  # Retain the compaction corruption/length check.
        with open(tile.store.tile_path(tile), "rb") as stream:
            payload = stream.read()
        with tile.store._lock:
            tile.store.reads += 1
        if len(payload) != tile.stored_bytes:
            raise OSError("truncated compressed tile")
        return self._append(payload, tile.raw_bytes, tile.rows, tile.codec, tile.checksum)

    def _append(self, payload, raw_bytes, rows, codec, checksum):
        with self._lock:
            offset = self._next_record
            self._next_record += 1
        path = self.tile_path(offset)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{offset:016x}.", suffix=".tmp", dir=self.path,
        )
        try:
            with os.fdopen(descriptor, "wb", buffering=0) as stream:
                written = stream.write(payload)
                if written != len(payload):
                    raise OSError("short write of compressed tile")
                stream.flush()
            os.replace(temporary, path)
        finally:
            try:
                os.remove(temporary)
            except OSError:
                pass
        with self._lock:
            self.writes += 1
            self.bytes_written += len(payload)
        return DiskTile(self, offset, len(payload), raw_bytes, rows, codec, checksum)

    def read(self, tile):
        with open(self.tile_path(tile), "rb") as stream:
            payload = stream.read()
        with self._lock:
            self.reads += 1
        if len(payload) != tile.stored_bytes:
            raise OSError("truncated compressed tile")
        data = decompress_octets(payload) if tile.codec == "lz-huffman" else payload
        if len(data) != tile.raw_bytes or _checksum(data) != tile.checksum:
            raise ValueError("disk tile checksum/length disagrees with its header")
        return data

    def discard(self, tile):
        """Release exactly one superseded artifact without moving survivors."""
        if not isinstance(tile, DiskTile) or tile.store is not self:
            raise ValueError("cannot discard a tile owned by another store")
        try:
            os.remove(self.tile_path(tile))
        except FileNotFoundError:
            pass


@dataclass(frozen=True, slots=True)
class DiskTile:
    store: DiskTileStore
    offset: int
    stored_bytes: int
    raw_bytes: int
    rows: int
    codec: str
    checksum: int

    def decode(self):
        return self.store.read(self)


class DiskTileDirectory:
    """The existing physical tile headers in a fixed-window disk index.

    No per-tile Python objects are retained. Fixed-width addresses permit
    random reads/writes without a resident offset table; one 64KiB window is
    cached. Kind/row columns are views of this same entry, not parallel ledgers.
    Payloads live as independent DiskTileStore artifacts with per-tile
    compression/CRC. This temporary index and its artifacts are not a restart
    format.
    """
    _entry = struct.Struct("<QQQIBIB6x")
    window_items = (64 << 10) // _entry.size
    _codecs = ("raw", "lz-huffman")

    def __init__(self, store, directory=None, *, window_items=None, exclusive=False):
        if window_items is not None:
            if type(window_items) is not int or not 0 < window_items <= type(self).window_items:
                raise ValueError("tile-directory window exceeds its fixed RAM allowance")
            self.window_items = window_items
        self.store = store
        self.exclusive = bool(exclusive)
        self._file = tempfile.TemporaryFile(dir=directory)
        self._count = 0
        self._window_index = -1
        self._window = bytearray()
        self._dirty = False
        self._persisted_extent = 0
        self.kinds = _DirectoryColumn(self, 6)
        self.row_lengths = _DirectoryColumn(self, 3)

    def __len__(self):
        return self._count

    def flush(self):
        if self._dirty:
            self._file.seek(self._window_index * self.window_items * self._entry.size)
            if self._file.write(self._window) != len(self._window):
                raise OSError("short write of tile directory")
            self._file.flush()
            self._persisted_extent = max(self._persisted_extent, self._file.tell())
            self._dirty = False

    def _position(self, index):
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        window, position = divmod(index, self.window_items)
        if window != self._window_index:
            self.flush()
            self._file.seek(window * self.window_items * self._entry.size)
            data = self._file.read(self.window_items * self._entry.size)
            if (window * self.window_items * self._entry.size < self._persisted_extent
                    and len(data) != self.window_items * self._entry.size):
                raise OSError("truncated tile directory")
            self._window = bytearray(data.ljust(self.window_items * self._entry.size, b"\0"))
            self._window_index = window
        return position * self._entry.size

    def _fields(self, index):
        position = self._position(index)
        return self._entry.unpack_from(self._window, position)

    def _set_fields(self, index, fields):
        position = self._position(index)
        self._entry.pack_into(self._window, position, *fields)
        self._dirty = True

    def __getitem__(self, index):
        offset, stored, raw, rows, codec, checksum, kind = self._fields(index)
        if codec == 0:
            return None
        return DiskTile(self.store, offset, stored, raw, rows, self._codecs[codec - 1], checksum)

    def __setitem__(self, index, record):
        old = self._fields(index)
        previous = self[index]
        if record is None:
            fields = (0, 0, 0, old[3], 0, 0, old[6])
        else:
            if not isinstance(record, DiskTile) or record.store is not self.store:
                raise ValueError("tile directory needs a record in its own payload store")
            fields = (record.offset, record.stored_bytes, record.raw_bytes, record.rows,
                      self._codecs.index(record.codec) + 1, record.checksum, old[6])
        self._set_fields(index, fields)
        if (
            self.exclusive and previous is not None
            and (record is None or previous.offset != record.offset)
        ):
            self.store.discard(previous)

    def append(self, record, *, kind=0, rows=0):
        index = self._count
        self._count += 1
        try:
            self._set_fields(index, (0, 0, 0, rows, 0, 0, kind))
            if record is not None:
                self[index] = record
        except BaseException:
            self._count -= 1
            raise

    def __iter__(self):
        for index in range(self._count):
            yield self[index]

    def resident_bytes(self):
        return (sys.getsizeof(self) + sys.getsizeof(self.__dict__)
                + sys.getsizeof(self._window) + sys.getsizeof(self._file)
                + sys.getsizeof(self.kinds) + sys.getsizeof(self.row_lengths))


class _DirectoryColumn:
    __slots__ = ("directory", "column")
    def __init__(self, directory, column):
        self.directory, self.column = directory, column

    def __len__(self):
        return len(self.directory)

    def __getitem__(self, index):
        return self.directory._fields(index)[self.column]

    def __setitem__(self, index, value):
        fields = list(self.directory._fields(index))
        fields[self.column] = value
        self.directory._set_fields(index, fields)


class DiskPackedIndex:
    """Random-access uint64 index in independently compressed disk chunks.

    One last-read 8 KiB chunk is retained, not a reconstructed index. Bisect
    uses the same exact hash/ordinal values as the original packed arrays.
    """
    chunk_items = 1024

    def __init__(self, values, store):
        self._count = len(values)
        chunks = (self._count + self.chunk_items - 1) // self.chunk_items
        self._tiles = DiskTileDirectory(store, window_items=min(max(1, chunks),
                                                               DiskTileDirectory.window_items))
        for start in range(0, self._count, self.chunk_items):
            self._tiles.append(store.write(values[start:start + self.chunk_items].tobytes(),
                                           min(self.chunk_items, self._count - start),
                                           compress=False))
        self._tiles.flush()
        self._cache_index = -1
        self._cache = b""
        self._lock = RLock()

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        tile, position = divmod(index, self.chunk_items)
        with self._lock:
            if tile != self._cache_index:
                self._cache = self._tiles[tile].decode()
                self._cache_index = tile
            return int.from_bytes(self._cache[position * 8:(position + 1) * 8], sys.byteorder)

    def resident_bytes(self):
        return (sys.getsizeof(self) + sys.getsizeof(self.__dict__)
                + self._tiles.resident_bytes() + sys.getsizeof(self._cache)
                + sys.getsizeof(self._lock))

    def disk_bytes(self):
        return sum(t.stored_bytes for t in self._tiles)


@dataclass(frozen=True, slots=True)
class CompressedTile:
    payload: bytes
    raw_bytes: int
    rows: int
    compressed: bool
    #: The table's shared ``OctetCodebook`` the payload is coded against.
    codebook: Any = None

    @classmethod
    def encode(
        cls, data: bytes, rows: int, level: int, codebook: Any = None,
    ) -> CompressedTile:
        compressed = (
            compress_octets(data, codebook, level=level) if level else data
        )
        if len(compressed) < len(data):
            return cls(compressed, len(data), rows, True, codebook)
        return cls(data, len(data), rows, False)

    def decode(self) -> bytes:
        data = (
            decompress_octets(self.payload, self.codebook)
            if self.compressed else self.payload
        )
        if len(data) != self.raw_bytes:
            raise ValueError("compressed tile length disagrees with its header")
        return data


@dataclass(frozen=True, slots=True)
class CompressionStats:
    rows: int
    tiles: int
    raw_bytes: int
    payload_bytes: int
    resident_bytes: int
    largest_raw_tile: int
    decoded_tiles: int
    disk_tiles: int = 0
    disk_bytes: int = 0

    @property
    def ratio(self) -> float:
        return self.raw_bytes / max(1, self.resident_bytes)


#: Tiles coded alone before a table trains its shared codebook from them.
CODEBOOK_AFTER_TILES = 3


@dataclass(frozen=True, slots=True)
class BudgetFit:
    available_bytes: int
    resident_bytes: int
    target_ratio: float
    achieved_ratio: float
    met: bool


class CompressedTable(Mapping):
    """Ordered mapping with compressed values AND keys, accessed per tile.

    A lookup is O(log N + collision candidates * tile_rows), not a full scan.
    Missing hashes decode nothing. ``items``/``values`` scan O(N), decoding each
    tile once. No cache of decoded Python objects grows with table size.
    """

    def __init__(
        self, items: Iterable[tuple[Any, Any]], *, tile_rows: int = 128,
        level: int = 1, dispatch_table: dict | None = None,
        loader: Callable[[bytes], Any] = decode_rows,
    ) -> None:
        if type(tile_rows) is not int or tile_rows <= 0:
            raise ValueError("tile_rows must be a positive integer")
        if type(level) is not int or not 0 <= level <= 9:
            raise ValueError("compression level must be an integer in [0, 9]")
        self.tile_rows = tile_rows
        self.level = level
        self._dispatch = dispatch_table
        self._loader = loader
        # Trained on the first tile; every tile is coded against it.
        self._codebook = None
        self._lock = RLock()
        self._decoded_tiles = 0
        self._tiles: list[CompressedTile] = []
        hashes = array("Q")
        chunk: list[tuple[Any, Any]] = []
        for key, value in items:
            hashes.append(hash(key) & ((1 << 64) - 1))
            chunk.append((key, value))
            if len(chunk) == tile_rows:
                self._append(chunk, level)
                chunk.clear()
        if chunk:
            self._append(chunk, level)
        self._count = len(hashes)
        # Only construction needs a sort workspace; no key/value graph is kept
        # in the index. Stable ordinals are the existing insertion identity.
        order = sorted(range(self._count), key=hashes.__getitem__)
        self._hashes = array("Q", (hashes[i] for i in order))
        self._ordinals = array("Q", order)
        # The constructor consumes unique mapping entries. Refuse duplicates,
        # including equal keys spanning tiles, rather than violate Mapping.
        start = 0
        while start < self._count:
            stop = bisect_right(self._hashes, self._hashes[start], lo=start)
            if stop - start > 1:
                seen = set()
                last_tile, entries = -1, ()
                for index in range(start, stop):
                    tile, row = divmod(self._ordinals[index], self.tile_rows)
                    if tile != last_tile:
                        entries = self._entries(tile)
                        last_tile = tile
                    key = entries[row][0]
                    if key in seen:
                        raise ValueError("compressed table received duplicate keys")
                    seen.add(key)
            start = stop

    def _append(self, chunk: list, level: int) -> None:
        self._tiles.append(self._pack(chunk, level))

    def _pack(self, chunk, level):
        data = encode_rows(tuple(chunk), self._dispatch)
        if (
            level and self.__dict__.get("_codebook") is None
            and len(self._tiles) == CODEBOOK_AFTER_TILES
        ):
            # A shared codebook costs its dictionary once; it pays only on
            # a table of several tiles, so the first ones are coded alone
            # and train it.
            self._codebook = train_codebook(
                b"".join(
                    tile.decode()
                    for tile in self._tiles[:CODEBOOK_AFTER_TILES]
                ),
                level=level,
            )
        restored = self._loader(data)
        for (original, _), (key, _) in zip(chunk, restored):
            if hash(original) != hash(key) or original != key:
                raise TypeError("compressed key does not preserve hash/equality on round trip")
        return CompressedTile.encode(
            data, len(chunk), level, self.__dict__.get("_codebook"),
        )

    def _entries(self, tile: int) -> tuple:
        with self._lock:
            record = self._tiles[tile]
            self._decoded_tiles += 1
        entries = self._loader(record.decode())
        if len(entries) != record.rows:
            raise ValueError("compressed tile row count disagrees with its header")
        return entries

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, key: Any) -> Any:
        _tile, row, entries = self._lookup(key)
        return entries[row][1]

    def _lookup(self, key):
        code = hash(key) & ((1 << 64) - 1)
        begin = bisect_left(self._hashes, code)
        end = bisect_right(self._hashes, code)
        last_tile = -1
        entries = ()
        for index in range(begin, end):
            tile, row = divmod(self._ordinals[index], self.tile_rows)
            if tile != last_tile:
                entries = self._entries(tile)
                last_tile = tile
            candidate, value = entries[row]
            if candidate == key:
                return tile, row, entries
        raise KeyError(key)

    def with_value(self, key: Any, value: Any) -> CompressedTable:
        """Functional point update: encode one tile, share the untouched ones.

        Keys/order/index stay unchanged. Unsupported new keys refuse. No
        mutable whole-table view, no decode of unrelated tiles.
        """
        tile, row, entries = self._lookup(key)
        changed = list(entries)
        changed[row] = (changed[row][0], value)
        replacement = self._pack(changed, self.level)
        result = object.__new__(type(self))
        result.__dict__ = dict(self.__dict__)
        result._lock = RLock()
        result._decoded_tiles = 0
        with self._lock:
            if isinstance(self._tiles, DiskTileDirectory):
                # Functional update still owns a separate physical directory;
                # clone its scalar headers on disk, never list(N headers) in
                # RAM. Only the changed payload is decoded/re-encoded.
                directory = DiskTileDirectory(self._tiles.store,
                                               window_items=self._tiles.window_items)
                for record in self._tiles:
                    directory.append(record)
                directory[tile] = self._tiles.store.write(replacement.decode(), replacement.rows,
                                                         heavy=False)
                directory.flush()
                result._tiles = directory
            else:
                result._tiles = list(self._tiles)
                result._tiles[tile] = replacement
        return result

    def __iter__(self) -> Iterator:
        for tile in range(len(self._tiles)):
            for key, _value in self._entries(tile):
                yield key

    def items(self) -> Iterator:
        for tile in range(len(self._tiles)):
            yield from self._entries(tile)

    def values(self) -> Iterator:
        for _key, value in self.items():
            yield value

    def select(self, predicate: Callable[[Any, Any], bool]) -> CompressedTable:
        return self._derived((k, v) for k, v in self.items() if predicate(k, v))

    def map_values(self, operator: Callable[[Any, Any], Any]) -> CompressedTable:
        return self._derived((k, operator(k, v)) for k, v in self.items())

    def reduce(self, operator: Callable[[Any, Any, Any], Any], initial: Any) -> Any:
        result = initial
        for key, value in self.items():
            result = operator(result, key, value)
        return result

    def _derived(self, items: Iterable) -> CompressedTable:
        return type(self)(items, tile_rows=self.tile_rows, level=self.level,
                          dispatch_table=self._dispatch, loader=self._loader)

    def mutable(self) -> dict:
        """Explicit promotion for a writer; never used by read operators."""
        return dict(self.items())

    def stats(self) -> CompressionStats:
        with self._lock:
            resident = (sys.getsizeof(self) + sys.getsizeof(self.__dict__)
                        + (self._tiles.resident_bytes() if isinstance(self._tiles, DiskTileDirectory)
                           else sys.getsizeof(self._tiles)) + sys.getsizeof(self._lock))
            resident += sum(index.resident_bytes() if isinstance(index, DiskPackedIndex)
                            else sys.getsizeof(index) for index in (self._hashes, self._ordinals))
            codebook = self.__dict__.get("_codebook")
            if codebook is not None:
                resident += (sys.getsizeof(codebook) + sys.getsizeof(codebook.dictionary)
                             + sys.getsizeof(codebook.command_lengths)
                             + sys.getsizeof(codebook.literal_lengths))
            if not isinstance(self._tiles, DiskTileDirectory):
                resident += sum(sys.getsizeof(t) + (sys.getsizeof(t.payload)
                                                   if isinstance(t, CompressedTile) else 0)
                                for t in self._tiles)
            disk_bytes = sum(t.stored_bytes for t in self._tiles if isinstance(t, DiskTile))
            disk_bytes += sum(index.disk_bytes() for index in (self._hashes, self._ordinals)
                              if isinstance(index, DiskPackedIndex))
            return CompressionStats(
                self._count, len(self._tiles), sum(t.raw_bytes for t in self._tiles),
                sum(len(t.payload) for t in self._tiles if isinstance(t, CompressedTile)), resident,
                max((t.raw_bytes for t in self._tiles), default=0), self._decoded_tiles,
                sum(isinstance(t, DiskTile) for t in self._tiles), disk_bytes,
            )

    def offload_to_disk(self, *, store=None, target_bytes=0, directory=None):
        """Move resident tiles AND packed indexes, retaining the same accessors.

        Each tile is committed only after its file write succeeds. A failure
        may leave a mixed RAM/disk table, never a lost tile. Functional copies
        keep shared disk records alive until the last reader releases them.
        """
        if type(target_bytes) is not int or target_bytes < 0:
            raise ValueError("target_bytes must be a nonnegative integer")
        if not self._tiles or self.stats().resident_bytes <= target_bytes:
            return self.stats()
        store = store or self.__dict__.get("_disk_store") or DiskTileStore(directory)
        self._disk_store = store
        with self._lock:
            resident = self.stats().resident_bytes
            for index, tile in enumerate(self._tiles):
                if resident <= target_bytes:
                    break
                if isinstance(tile, DiskTile):
                    continue
                disk = store.write_tile(tile)
                self._tiles[index] = disk
                resident -= sys.getsizeof(tile) + sys.getsizeof(tile.payload) - sys.getsizeof(disk)
            if resident > target_bytes:
                for name in ("_hashes", "_ordinals"):
                    index = getattr(self, name)
                    if not isinstance(index, DiskPackedIndex) and len(index):
                        setattr(self, name, DiskPackedIndex(index, store))
            if all(isinstance(tile, DiskTile) for tile in self._tiles):
                # Disk tiles decode alone; a codebook no resident tile is
                # coded against is resident for nothing.
                self._codebook = None
            if (not isinstance(self._tiles, DiskTileDirectory)
                    and all(isinstance(tile, DiskTile) and tile.store is store for tile in self._tiles)):
                directory = DiskTileDirectory(store, directory,
                    window_items=min(max(1, len(self._tiles)), DiskTileDirectory.window_items))
                for tile in self._tiles:
                    directory.append(tile)
                directory.flush()
                self._tiles = directory
        return self.stats()

    def fit_budget(self, limit_bytes: int, *, reserved_bytes: int = 0) -> BudgetFit:
        """Target the actual headroom, returning failure if data won't fit.

        Recompress one encoded tile at a time at increasing effort, keeping a
        replacement only when smaller. Never retain a second whole-table copy.
        ``resident_bytes`` measures owned buffers/index/header, not interpreter
        allocator slack or memory retained by consumers/codec/registry.
        """
        if type(limit_bytes) is not int or limit_bytes < 0:
            raise ValueError("limit_bytes must be a nonnegative integer")
        if type(reserved_bytes) is not int or reserved_bytes < 0:
            raise ValueError("reserved_bytes must be a nonnegative integer")
        available = max(0, limit_bytes - reserved_bytes)
        stats = self.stats()
        for level in (3, 6, 9):
            if stats.resident_bytes <= available:
                break
            if level <= self.level:
                continue
            with self._lock:
                for index, tile in enumerate(self._tiles):
                    if isinstance(tile, DiskTile):
                        continue
                    candidate = CompressedTile.encode(
                        tile.decode(), tile.rows, level, self._codebook,
                    )
                    if len(candidate.payload) < len(tile.payload):
                        self._tiles[index] = candidate
                self.level = level
            stats = self.stats()
        return BudgetFit(
            available, stats.resident_bytes,
            stats.raw_bytes / available if available else float("inf"),
            stats.ratio, stats.resident_bytes <= available,
        )
