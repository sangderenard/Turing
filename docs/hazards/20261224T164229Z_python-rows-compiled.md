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

Third commit (module constants through builtins; a map of where the engine_toy
pieces the rows call stop):

6. `graph_express2._import_ast_bindings` / `_resolved_ast_literal`: a module
   line `IDLE, UP, DOWN, STOP, RAIL_LOCK = range(5)` (freight_lift_control) and
   `MAGIC, VERSION = float(0x4B505450), 1.0` (engine_toy `fab_kpath`) left
   their names as public Inputs with no class ("region value 3 (input 'UP' in
   function 'step') has no settled dtype"). The builtin `range` over literal
   ints is now literal structure whose element at a literal position is a
   literal; `float`/`int`/`bool` over one resolved scalar literal is that
   literal converted. Test `test_module_constants_spelled_through_builtins`.

Stops observed after that, each one run, none repaired:

- `freight_lift_control.step` (73 s): "value 67 (GetAttr in function 'step')
  was consumed as a host scalar but class resolution returned
  missing_source_value_class": `pack.oil_l`, where
  `pack = freight_lift_cabinet().hpu`. The call result has no class row.
- Reduced: a factory returning `Machine(identity=..., hpu=Pack(...))` refuses
  with "record constructor requires a complete physical schema, but only an
  exact projection view is available: record='Machine'". `Machine` declares
  `parts: list`; `_authored_annotation_field_receipt` answers None for bare
  `list`, bare `dict`, a quoted annotation and `list[Record]`, and one such
  field refuses the whole dataclass constructor. engine_toy `machines.Machine`
  has seven such fields.
- Reduced: a dataclass whose method stores into `self`, then a field read
  (`s = pack.step(dt, 2.); pack.oil_l`): "local record field read after a call
  that may store into it has no reloaded value ... (record_stored_by_call)".
  This is the refusal `tests/test_class_construction_refusals.py` pins for a
  dataclass ("The dataclass constructor currently has no class-navigation
  slot"); a class with an authored `__init__` reloads. Every engine_toy object
  the rows reach (`HydraulicPowerUnit`, `LinearActuator`, `Machine`) is a
  dataclass with storing methods: bench 4, actuators 7, machines 9, pcb 13.
  A dataclass constructed and only read/written field by field in one
  function compiles and matches Python (repro `H_direct_object_fields`).
- `fab_kpath.fraction`: lowers and emits complete LLVM from the whole module.
- `fab_kpath.unpack` (27 s): "List 61 lacks one exact element producer":
  `deltas = [body[k * s:(k + 1) * s] for k in range(a)]`, a comprehension of
  array slices with a run-time count.
- `fab_chips.home_cycle` behind a one-function wrapper (28 s): "returned
  sequence views disagree about dynamic capacity: caller ... sequence=12,
  callee ... sequence=64" (the returned `base` list).
- `fab_chips._lanes` behind the wrapper, bytes port (12 s): final concordance,
  5 findings on the `isinstance(x, (bytes, bytearray))` union parameter
  ("accounting.native_type_tag_value_id ... names no value of this function").
- `office_printer.print_packet` behind the wrapper, `pcb` admitted (13.5 s):
  final concordance, "the source returns 1 value(s), but a Ret in block entry
  returns none": the bytes from `pcb.pack` (`b"".join(struct.pack(...))`).
- `_nodus_slime_stage.stage` as written, four bytes ports (14 s): "bytes
  snapshot before its authored return requires independent storage"
  (`_immutable_bytes_result_source`); the numpy calls before it were ingested.
- The whole 990-line `fab_chips.py` as the submitted text does not finish in
  two minutes: three samples were in the source-evidence digest (45 s) and
  twice in `_planned_scalar_dtypes` under callsite folding (75 s, 105 s),
  every function of the module being reduced. A one-function wrapper that
  imports the callable, with `fab_chips` admitted by name and path, lowers
  `printer_wifi_frame` in 9 s (only what the entry reaches is pursued).

Fourth commit (a bytes port):

7. `def printer_wifi_frame(request): return request` with `request` declared a
   `builtins.bytes` span (`dtype: int64`, as every existing bytes test
   declares one; a `uint8` declaration stops the same way). The formal's
   `value_type_abi` row said `builtins.bytes | AbstractTensor`, the formal
   entered as two union arms and a tag, and the final audit refused two
   unaccounted formals. `_class_surface_ssa_program` already held the rule for
   a declared `numpy.ndarray` span input ("the additional tensor span was the
   numerical lowering's carrier, not an authored runtime alternative"); a
   declared `builtins.bytes` span input now follows the same rule. Test
   `test_bytes_port_returned_as_it_arrived` (builds, three payloads).
   `printer_wifi_frame` with a bytes port lowers and emits complete LLVM.

Corrections to the list above: the bytes probes there declared `uint8`; with
`int64` elements `office_printer.print_packet` stops the same way (the bytes
from `pcb.pack`, i.e. `b"".join(struct.pack(...))`, have no value at the
return). Nothing found in the compiler lowers `struct.pack`,
`struct.iter_unpack`, `np.frombuffer(..., dtype)` or `ndarray.tobytes()`:
reading a bytes port as float64 or int64 words is not available, and every
bytes-port row but the pass-through needs it. Read, not run exhaustively.

Two existing bytes tests fail at this head with and without change 7 (each
run both ways): `tests/test_dynamic_byte_tensor_view.py::
test_public_octets_same_dtype_uses_proved_dynamic_sequence_view`
(`root.metadata["value_aliases"][8]`: KeyError 8, a written value number) and
`tests/test_forwarded_local_bytes.py::
test_direct_bytes_forwarding_executes_owned_native_result` ("type ABI does not
derive from its value identity", 4 findings). So change 7 has no passing older
bytes test behind it, only its own.

Built: `fab_chips.printer_wifi_frame` (int64 port) for windows-amd64
(187,904 bytes) and linux-arm64 (1,848 bytes, AArch64 ELF, entry symbol
present). Its one buffer is both the input and the result.
