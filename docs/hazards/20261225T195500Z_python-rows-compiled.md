2026-12-25 NODUS PYTHON ROWS, THIRD ENTRY (Windows, branch python-rows-compiled; checkout at 31ae61d5f, main at f4c5c038c
merged).

Corrects 20261225T025956Z: it counts 4 of the 15 rows as compiled. The paper radio (printer_wifi_frame with a bytes port)
had compiled only as a cut-out of its one function (`build_row.py --def`). Submitted with its module as written it stops:
final concordance refuses 3 findings. 3 rows are native.

All 15 rows were run again, native first, then with calls left as calls into Python (tools/python_rows/row_order.py): 3
native, 0 with call-outs, 12 stay Python. Table and stops: tools/python_rows/ROWS.md.

Hazard: a library built with cpython-c-api call-outs does not take Python's lock (no PyGILState_Ensure in
src/compiler/cpython_runtime.py). Loaded in a process where Python already runs and called without the lock, it ends in an
access violation; with the lock held, or in a process with no Python started, the same library returned the right result.
Hazard: the same build stages installed packages only. A call-out to a function in a plain .py file stops with
"failed to harvest CPython module dependencies: module-unavailable".

Not run: any test file, tools/audit_identity_concordance.py, the corpus, fuzz, any gate table. No compiler source changed.
