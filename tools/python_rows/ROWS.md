# The 15 Python rows: what the compiler does with each

Turing `python-rows-compiled`, compiler source at `618cfe89a`, this PC, system Python 3.11, 2026-12-25. Each callable was
submitted as written through `submit_row.py`. Seconds are wall time of the lowering. Other sessions' tests ran during most
of these, so the times are upper values.

| Row callable | Outcome |
|---|---|
| `energy_strategy.strategy` | compiled for windows-amd64 and linux-arm64; run on Oracle, passed (4 ticks x 15 results, reported by the main session) |
| `fab_chips.printer_wifi_frame` (three descriptors, two libraries) | compiled for both; run on Oracle, passed (6 payloads, reported by the main session) |
| `fab_chips.sheet_cycle` | stops, 73 s: function 'run_tape' returns different collections in return slot 0 (values (103, 144)) |
| `fab_chips.sheet_cutter_cycle` | stops, 116 s: the same |
| `fab_chips.printer_cycle` | stops, 116 s: the same (its first run was cut at the limit while the compiler wrote its log of that failure) |
| `_nodus_studio_sampled_visibility.sample` | stops, 73 s: loop exit state has no ingested control ownership (`_fold_callsite_structural_values`) |
| `fab_chips.fabricator_pickup_row` | stops, 62 s: record field read after a call that may store into it: `incoming.files` (`record_stored_by_call`) |
| `freight_lift_control.step` | stops, 89 s: value 67 (GetAttr in 'step') consumed as a host scalar, missing_source_value_class |
| `office_printer.print_packet` | stops, 38 s: no call record reaches formal 'order' of 'print_single_sheet'; the source calls it as `print_single_sheet(*packet)` |
| `_nodus_slime_stage.stage` | stops, 28 s: bytes snapshot before its authored return requires independent storage |
| `_nodus_dt_policy.steer` | not finished at the two-minute limit, twice (115 processor seconds in the second run); it was planning call specializations |
| `speaktome_bridge.exchange` | not finished at the limit, twice (121 processor seconds); planning call sites |
| `generator_engine_chip.three_phase_plant` | not finished at the limit, twice (113 processor seconds); still collecting definitions (`_expand_unresolved_ast_parents`, then `deepcopy`), nothing lowered |

The three unfinished rows are not shown to be loops, and not shown to end: no run was alone from start to finish, and none
was allowed past the limit. `sample`, `fabricator_pickup_row` and `exchange` cannot run off this PC even if they lower
(`ROUTES_2_AND_3.md`, section 2). The small programs behind the stops are in `REPROS.md`.
