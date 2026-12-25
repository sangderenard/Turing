# Nodus Python rows through the compiler

Tools and records for running Nodus's interpreted Python rows on a machine without this PC's Python tree. Run everything
from the root of a Turing checkout with the system Python 3.11. Output goes to `$PYTHON_ROWS_OUT/python_rows` (the system
temporary folder when unset), never into the repository. One compile at a time.

| File | What it does |
|---|---|
| `ROWS.md` | the outcome of each of the 15 rows |
| `row_order.py PYABI OUT ...` | the owner's order for one row: native, then with call-outs, then Python; keeps a record of each try |
| `time_rows.py ROW` | time a call of today's Python callable, on `route2.py`'s fixed inputs |
| `submit_row.py PYABI ...` | submits one row's callable as written and prints LOWERED or the exact stop; stops itself at 118 s |
| `submit_all.sh [row ...]` | the same for the known rows, one after another |
| `build_row.py PYABI TARGET` | lowers, links and writes a row library and its buffer record for a target |
| `call_dll.py FOLDER PYABI` | calls a built library and compares it with the Python callable |
| `repros.py CASE`, `repro_cases.json`, `repro_results.json`, `REPROS.md` | the small programs behind the stops, with CPython's answers |
| `route2.py ROW`, `route2_files/` | proves by running that a list of files is all a row needs; the proven lists |
| `ROUTES_2_AND_3.md` | what shipping files, or pulling repositories, would take for each row |
| `span_order.py`, `pin_handover.py` | show that the plant engine's state pin does not survive a change of process |
| `arm/` | the three linux-arm64 row libraries and `run_rows_arm.py`; expected values are inside the runner |
| `probe.py`, `parity.py`, `row_energy.py`, `arm_expected.py` | helpers the above use |

The scripts name the workspace as `C:/dev/Powershell`; they are records of work on this PC as much as tools.
