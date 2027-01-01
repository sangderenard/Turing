# Reading one call record rebuilt the whole row

`_BookCallList` (`src/transmogrifier/ssa.py`) gets `__iter__`, `__contains__`, `index` and `__reversed__` from `Sequence`, which read
through `__getitem__`. That attached the row's cell to all n records to return one, so reading a row cost n squared `replace` calls.
A read now attaches the cell only to the records it returns, and `len` to none.

## Do not iterate one tuple taken at the start

The call-frame linker's `for record in records` publishes the record it has just linked back into the same row
(`published_row.replace` in `fortran_c_shell.py`). The records after it must carry the row's NEW cell: decisions about those calls derive
from it. An `__iter__` over one `_records()` would hand out the superseded cell. `tests/test_call_list_reads.py` holds both properties.

## Measured

The joined training motion of engine_toy's `creature/school.py` (97 calls in its largest caller), before and after run side by side on a
busy PC: 3,042,825 call records rebuilt before, 49,942 after; 504 s and 489 s of wall time, 330 s and 313 s of CPU. The emitted `.ll` is
byte for byte the same (sha256 6436c583...). It was not the main cost of that compile.
