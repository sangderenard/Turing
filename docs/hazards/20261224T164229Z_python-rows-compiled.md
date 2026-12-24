2026-12-24 NODUS PYTHON ROWS AS COMPILED CALLABLES: energy_strategy (MEASURED, Windows, branch python-rows-compiled on main 7f16efcf2 merged into origin a157f2746).

A Nodus Python row calls one plain function with a scalar per port.
`nodus/module_library/source/tools/energy_strategy.py` (`strategy` calling
`_step`, 19 scalar ports, 15 results) was lowered as written, the whole module
text, through `lower_ast_source_to_ssa` with a contract that declares each port
as its `.pyabi` does (`float64` -> `builtins.float`, `uint8` -> `builtins.int`).
It stopped five times; four are repaired here, each at the pass that owned the
record.

1. `_materialize_control_constants` lifted a deferred constant out of a
   non-entry block without a record: `ssa_block_geometry` refused the REVISE
   ("without a changed source"). It now posts the move on `ssa_constant_hoist`
   (`record_constant_hoists`), the record the two other constant movers write.
2. A carried merge whose two arms agree on a numeric dtype took the entered
   version's class (`mode` enters float64, every branch rebinds it to an int),
   so the outer merge promoted and `ssa_numeric_joins` refused a join of int
   and float that has no float arm. The merge now has its arms' dtype.
3. A merge rebound its arms' own identities to itself; an arm that is a module
   constant is also read by value later (`mode == ISLAND`), from a block the
   merge does not dominate. Sources with a `consumer_operand` position that has
   no `lexical_read_binding` row are kept (`preserved_value_reader_*` on the
   Phi), and the audit `conditional-value-reader-preservation-disagreement`
   checks the receipt against the book.
4. `resupply_answered and not answered_seen`: the `not` was emitted into the
   reducer's identity with no class, so the operator's merge saw one int arm and
   left the bool unconverted (LLVM: "phi 38 physical element i8 disagrees with
   incoming ((37, 'i1'),)"). A comparison or logical result is stated bool where
   it is emitted. `uint8` is an int at a join and widens on its own edge; only a
   change of CLASS is `numeric_join_promoted`; a branch (`CondBr`) is not a
   class-visible reader of a promoted join.

Measured: native host LLVM (O3) against the Python function over 3000 ticks of
fed-back state, 15 outputs per tick: 0 mismatches, worst absolute difference
0.0; modes grid/parallel/island 2743/191/66; three resupply deliveries; final
`error_sum` 47.38657123436227 on both sides. Lowering 26 s.
`tests/test_python_row_scalar_ports.py` (new): 3 passed, 48.90 s.
`tests/test_ssa_numeric_joins.py`: 6 passed, 131.75 s. Nothing else was run:
no corpus, no fuzz, no gate table.

Not green / not done:
- The same branch pattern written in the ENTRY function itself (a typed port
  rebound to module int constants in every branch) still stops: "native union
  Phi has an incoming value without exact type evidence". Observed: the
  `source_value_class_concordance` rows of the three versions say exactly
  `builtins.int`, while their `value_type_abi` rows say float-or-int with a
  float64 slot. Not traced further.
- The new audit kind has no test of its own; it runs on every lowering.
- Only `uint8` was added to the join's integer classes; other narrow layouts
  (`int8`, `int16`, `uint16`, `uint32`) are unobserved and unchanged.
- An arithmetic result handed in as a reducer identity with no class is
  unchanged (only comparison and logical operators state bool).

Later the same day, second commit (freight_lift_control.step, printer_wifi_frame):

5. `freight_lift_control.step` with engine_toy's `actuators`, `bench`,
   `freight_access` and `machines` admitted by name and path (`with_sources`).
   Pursuit ingested `LinearActuator.step` and `HydraulicPowerUnit.step`; the
   runtime closure was seeded by `function_table.entry("step")`, the last
   definition so spelled, so the only deployment shell was
   `HydraulicPowerUnit.step` ("runtime-only deployment has no exact
   source-pursuit activation root"). The seed is now the exact FunctionTable
   address of the definition whose `source_pursuit_activation` cell was caused
   by the entry's own PURSUIT_ROOT demand (`_exact_pursuit_root_address`).
   Test `test_entry_sharing_its_name_with_a_pursued_function`: stops with that
   message when the seed is the bare name, passes now.
   `tests/test_python_row_scalar_ports.py`: 4 passed, 89.56 s.

`fab_chips.printer_wifi_frame` (`return request`, int64 port) lowered from its
own three lines, built and matched Python on 7 values including the int64
extremes.

Not green:
- `freight_lift_control.step` now stops at 66 s: "region value 3 (input 'UP' in
  function 'step') has no settled dtype". `UP` is bound by the module line
  `IDLE, UP, DOWN, STOP, RAIL_LOCK = range(5)`. Three-line repro: the same
  line with `range(3)` stops the same way; written `= 0, 1, 2` it builds and
  matches Python. Not repaired.
- `_nodus_dt_policy.steer` did not finish in two minutes: three stack samples
  40 s apart were in three different phases (source ingestion, entry digest,
  deployment strategy), so it is the size of the pursued dt system
  (`step_with_dt_control_used`), not one spinning loop. Stopped, not run longer.
- The whole 990-line `fab_chips.py` text as the submitted source ran past 100 s
  (60 functions ingested for a three-line entry). Not diagnosed.
- A timed `faulthandler.dump_traceback_later` dump crashes the compiling
  process with an access violation (seen twice). A watchdog thread that prints
  `sys._current_frames()` does not.
