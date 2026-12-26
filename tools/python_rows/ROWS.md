# The 15 Python rows: native, with call-outs, or Python

Order for each row (the owner's): compile it native; if that stops, try again with calls left as calls into Python; if that
does not work or is not better, it stays the Python call it is. `row_order.py` runs that order for one row and keeps a record.

Run of 2026-12-25, this PC, system Python 3.11, checkout at `31ae61d5f` (Turing `main` at `f4c5c038c` merged), one compile
at a time, 240 s a try. The submitted text is a one-function wrapper (`from fab_chips import sheet_cycle`, then a call), with
the row's module admitted by path and unchanged. "Leaving" keeps as calls into Python every call that leaves the row's own
module; "direct" keeps every call the row's own function makes.

**3 rows are native, 0 work with call-outs, 12 stay Python.**

| Row callable | Result | Native | With call-outs (leaving / direct) | Today, a call |
|---|---|---|---|---|
| `energy_strategy.strategy` | native | built, 38 s: 188,928 bytes, 7.3 ns a call | not needed | 634 ns |
| `fab_chips.printer_wifi_frame`, int64 (two rows) | native | built, 17 s: 187,392 bytes, 0.9 ns a call | not needed | 42 ns |
| `fab_chips.printer_wifi_frame`, bytes (paper radio) | Python | stops, 21 s: final concordance refuses 3 findings on the bytes argument handed to `request`; the whole module as text: not finished in 260 s | no call to leave in Python | not timed |
| `fab_chips.sheet_cycle` | Python | stops, 79 s: `run_tape` returns different collections in return slot 0 | the same / an indexed call-out result has no class (value 119) | 7.2 us |
| `fab_chips.sheet_cutter_cycle` | Python | stops, 109 s: the same | the same / final concordance refuses 12 findings (type tags of the call-out arguments) | 13.0 us |
| `fab_chips.printer_cycle` | Python | stops, 120 s: the same | the same / input `cost` has no settled dtype | 11.9 us |
| `_nodus_studio_sampled_visibility.sample` | Python | stops, 88 s: loop exit state has no ingested control ownership | module global `_scene` has no class / the same | not timed |
| `fab_chips.fabricator_pickup_row` | Python | stops, 76 s: `incoming.files` read after a call that may store into it (`record_stored_by_call`) | bytes snapshot requires independent storage / an indexed value in `pack` has no settled dtype | not timed |
| `freight_lift_control.step` | Python | stops, 83 s: GetAttr value 67 read as a number, no class | GetAttr value 114, the same / the same | 12.9 us |
| `office_printer.print_packet` | Python | stops, 33 s: no call record reaches `order` of `print_single_sheet(*packet)` | the same / an indexed call-out result has no class (value 7) | 1.7 us |
| `_nodus_slime_stage.stage` | Python | stops, 27 s: bytes snapshot before its authored return requires independent storage | the same / the same | 7.3 us |
| `speaktome_bridge.exchange` | Python | stops, 185 s: `_dispatch` returns different collections in return slot 0 | the same / `ssa_block_geometry` revised without a changed source | not timed |
| `_nodus_dt_policy.steer` | Python | not finished in 240 s; still extracting dispatch subgraphs | an indexed call-out result has no settled dtype (value 26) / the same | 973 us |
| `generator_engine_chip.three_phase_plant` | Python | not finished in 240 s; still collecting definitions, nothing lowered | not finished in 240 s / an indexed call-out result has no settled dtype (value 24) | 16.4 ms |
| `chicken_flock.controller` (the coop, 2026-12-26) | Python | stops, 27 s: input `shape` has no settled dtype | the same, 26 s / the same, 24 s | see below |

**Compared with the Python, 2026-12-25.** In Nodus, by `nodus_row_build <row>.pyabi` (branch `claude/python-row-order`), the
built row beside the Python row, each value by its bits: 4,000 turns on a stack and 4,000 on a table's fields with their state
handed on. Energy 120,000 values, each `printer_wifi_frame` 8,000: none differ, none refused. With infinities, not-a-numbers
and numbers at the ends of the range, 1,000 turns more: none differ, but for 24 of energy's not-a-numbers, which have other
bits. A turn through Nodus: energy 6.1 us built, 15.4 us Python on a stack, 2.0 and 3.8 us on a table; the printer rows 0.6
and 2.8 to 3.7 us, 0.2 and 0.5 to 0.7 us. The inputs are drawn, not recorded from the house.

Reading the numbers:

- **Size.** Today's plugin for a row is 24,064 to 25,088 bytes, and all of them share one `nodus_python_row.dll` and the
  installed Python. The native libraries are larger than that plugin; what they save is the need for Python.
- **Time.** Native is the library's own entry called from C (2,000,000 calls, median of nine). Today is the Python callable
  alone, on fixed inputs with state fed back (`time_rows.py`). Nodus's own cost around a Python row, 0.3 to 0.5 us measured
  2026-12-24, is in neither.
- The two limits are not shown to be loops and not shown to end.
- An earlier version of this table counted the paper radio as compiled. That library came from `build_row.py --def`, a
  cut-out of the one function, which does not count as compiling the row.

## December 26 Nodus row rebuilds and retries

Ran the five rows one at a time with `nodus_row_build <row>.pyabi --turing=C:/dev/Powershell/turing` and
`PYTHONPATH=C:/dev/Powershell/engine_toy`. The local Turing checkout was `3b43c0be8`, with the same compiler
source as `main` at `e211a08b3`. The two retries used `--limit=240` per attempt. The results were written to the
main Nodus checkout's Python row cache.

| Row | Kept result | Native attempt | Call-out attempts |
|---|---|---|---|
| Energy strategy | Native | 29 s, 8,000 turns and 120,000 values compared, 0 differing turns | Skipped after native passed |
| Filament printer radio | Native | 17 s, 8,000 turns and 8,000 values compared, 0 differing turns | Skipped after native passed |
| Printer Wi-Fi radio | Native | 17 s, 8,000 turns and 8,000 values compared, 0 differing turns | Skipped after native passed |
| `freight_lift_control.step` | Python | 97 s, `GetAttr` consumed as a host scalar with `missing_source_value_class` and no planned scalar dtype. The compiler lane's direct lowering identified `ram.area_extend_m2`, whose receiver call `freight_plunger()` had no resolved class. | 22 s leaving, 21 s direct. Final concordance refused both because the row wrapper's source returns one value and its entry-block `Ret` returns none. |
| `fab_chips.fabricator_pickup_row` | Python | 66 s, the compiler driver reported `KeyError: 1872348145229` without a traceback | Both stopped at the Fortran product check because runtime-sized columns require the C/LLVM buffer ABI. The Fortran importer does not carry dynamic output shape sources. |

The three native comparisons covered 4,000 stack turns and 4,000 stateful table turns each. In the separate
1,000-turn edge-input comparison, 24 energy-strategy NaNs had different payload bits. All other values matched.

## The coop's controller

One row, `engine_toy/chicken_flock.py`: `controller` unpacks its byte ports, `flock_window` does the work on arrays, and the ecology behind
it is `chicken_ecology.py` (360 lines). What each spelling of the ports stopped on, all three tries alike:

- a helper `pack(value)` called for each output: no call record reaches the unannotated formal `value`;
- `np.frombuffer(world, dtype="<f8").reshape(habitat.shape)` under `if started:`: the reshape's result has no settled dtype
  (`region_2`, captures of a forked lexical read);
- the shapes held in a dict and zipped with the ports (as it is now): `shape` has no settled dtype.

So the first gap to close is one for every row with array ports: **the dtype of `np.frombuffer` on a `bytes` parameter has to settle, and pass
through `reshape`.** Nothing behind it has been reached yet. The ecology then needs, among others: boolean-mask selections whose length depends on the
data (`group[~live[group]]`), `np.bincount` with weights, lists grown in a loop, seeded generators (`SeedSequence`, `rng.choice`), and one call of
`dt_system` a window with its Python lane (`numpy_compiled=False`).

## What a call-out library costs, and what stands in its way

No row built with call-outs, so a control was used: `time.perf_counter() * 0.0 + left / 2.0 + right`, one call into Python.

- It builds: 162,347 bytes, plus 9.3 MB of Python staged beside it. 554 ns a call from a C program, result right. That is a
  larger file than today's plugin and no faster than one plain Python row.
- **It takes Python's lock itself** since `19f2d2d2f`. Before, a call from a thread that did not hold the lock, in a process
  where Python already ran, ended in an access violation. `tests/test_cpython_runtime.py` has both cases (four threads beside
  a running Python; four threads that start it). In Nodus: 4,000 turns on a stack beside the Python row, the same bits.
- **On a table's fields it does nothing in Nodus**: the wrapper of a Fortran product has no object mode. Nodus's comparison
  refuses it for that, so a call-out row is not kept today.
- **It cannot call our own modules.** A control calling a function in a plain `.py` file beside it lowers, then the build
  stops: `failed to harvest CPython module dependencies: module-unavailable`. The build stages installed packages only, so
  `pcb`, `fab_kpath`, `engine_*`, `freight_access`, `house_stock` and `server_os` would stop there too.
- A result kept as an opaque handle cannot be indexed or read for a field. That is what the direct tries of the plant
  engine, the dt policy, `print_packet` and `sheet_cycle` stop on.

`sample`, `fabricator_pickup_row` and `exchange` cannot run off this PC even if they lower (`ROUTES_2_AND_3.md`, section 2).
The small programs behind the earlier stops are in `REPROS.md`.
