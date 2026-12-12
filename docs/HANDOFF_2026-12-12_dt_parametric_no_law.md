# Handoff 2026-12-12: the dt system lowered with no laws, every extent parametric

Branch `claude/dt-inline-compile`. All work below was lowering through the
public entry `src.compiler.fortran_c_shell.lower_ast_source_to_ssa`. Nothing was
emitted to C and no native binary was built. The interpreter lane was never run.

## 1. The question and the target

The owner asked why the dt system takes so long to compile and why it sometimes
fails. What is actually complicated about it, and can it be compiled in
isolation? The later goal is a piece-by-piece port into a Nodus KPN canvas,
which has **not** started and is **not** approved. The owner mostly wants the
adaptive dt, with or without rewind, with the error metrics available.

The fixed target, in the owner's words: lower the dt system **with no laws,
keeping it parametric**. Batch and participant count are runtime extents, not
constants. `Targets`, `STController`, `round_dt`, `dt_initial` and `dx` stay
parameters. The 15 error channels and the 10 telemetry slots are the program's
declared layout and stay fixed.

Driver: `tools/dt_parametric_repros/lower_dt_parametric.py`. Run it from the
repository root. It makes exactly the request `examples/llvm_dt_system.lowered_system`
makes (module source plus generated source, `dt_system_contract`, the same options),
with `pieces=[]` and `batch=None` / `participants=None`. Give it all the time it
needs: no timeout and no watchdog. A watchdog's faulthandler dump caused one
access violation at 900 s (section 3).

## 2. What is "massive" about the dt system: measured answers

- **The math is small.** The controller is about 350 lines (`dt_controller.py`):
  judge the metrics, propose dt, run the PI update, apply the side-chain bounds,
  and step the window. No linker-split or too-many-locals failure was found for
  dt at any date.
- **The cost is planning, not size.** In the fixed-size no-law run (900 s
  before the watchdog stopped it), callsite tensor specialization took 542 s
  over three rounds, and the third round changed nothing. About 15 call
  boundaries that carry `Metrics`/`state`/`Targets`/`ctrl` records cost
  7–15 s each per round, while the other 26 callsites together cost about 5 s.
  The ProgramABI identity publication ran 239 times per round with `changed=0`.
  So most of the time goes into re-deriving record identities the compiler has
  already seen. That remains the efficiency target.
- **The source closure is padded.** `lowered_system` hands in the whole
  1,900-line example module. The real closure is about 2,000 of the 12,427
  catalogue nodes, but topology reduction extracts 96 function graphs, not 25.
  Host driver code (`piece_source`'s f-strings, `NativeSystem`, ...) rides
  along. A `print(f"...{x:.6g}")` in `run_superstep` pulls the
  glyph-formatting code into the closure.
- **Typical recent full parametric run** (about 40–45 min):
  - source closure 6–60 s;
  - topology reduction to about 150 s;
  - deployment select to about 1,290 s;
  - instantiate to about 1,790 s;
  - planning to about 2,000 s;
  - SSA lowering from about 2,000 s, ending at the current frontier (section 6).

## 3. Nondeterminism: graph-ingestion ids are object addresses

`GraphExpress2.ensure_node` (`src/transmogrifier/graph/graph_express2.py`)
keys every ingestion node by `id(node)`, the CPython address. That has been on
`main` since 2025-08.

- Topology reduction's `_normalize_lexical_values` relabels everything to
  canonical ids, so everything downstream is reproducible.
- But one run refused inside that relabel: the glyph fact of the f-string on
  `llvm_dt_system.py:389` (inside `piece_source`, host code) carried the
  address of an unrelated `Name fold` on line 440. Runs 2 and 4 passed the
  same step with identical input.
- **Not fixed.** The owner's position: that ingestion path has not been a
  problem in months. Address reuse after `deduplicate_node` deletes
  `node_map` entries is the suspected cause, but it is not proven. Trimming
  the program text to the dt program would also remove this exposure.

## 4. Decisions the owner made (do not re-ask)

- **`dt` is typed:** `dt_system_contract(dt_dtype="float64")` declares every
  formal named `dt` as a scalar of that dtype. It is the simulation clock's bit
  depth; narrower types are a later experiment.
- **String lists lower as int64 token lists**, using the existing fnv1a-64
  interning.
- **Tuples lower as runtime sequences** when their length is decided by a
  branch. Equal-length tuple merges use member Phis.
- **Parametric extents:**
  - each span field is its own pointer with its own length, as before, with
    the bookkeeping kept in the concordance;
  - one pointer per field per write and one length per pointer; equality of
    lengths comes from the book.
  - The owner dislikes copies.
- **Template vocabulary is kept, but the dt contract doesn't use it:**
  `template: __init__` plus span `extent:` are available, and
  `dt_system_contract` does not use them.
- **The concordance is the authority:** identity is read from the book, and
  every change is recorded and checked there.
- **The callable `advance` is the intended design**, not a defect. The
  compiler specializes it at the call site.

## 5. Commits on this branch (since the 2026-12-10 merge of main, `c7d590e8`)

| Commit | What |
|---|---|
| `62ef4035` | Port from `claude/zero-trip-loop-evaporation`: zero-trip loops, runtime-length and member-layout tuple merges |
| `14afa106` | Linked call ABI: an AbstractTensor return annotation is a class; a resolved rank-0 shape state is the physical view |
| `ea9e5735` | Restore: a rank-zero scalar region slot with no type-ABI ancestor is fully shape-proved |
| `a160e54b` | `dt_system_contract`: `batch` / `participants` of None are parametric extents |
| `150c75ce` | Runtime span length of a call's record field; live views cite inputs read through edges |
| `50ecc98a` | Runtime-extent record views cover their interface; runtime all-axis min/max |
| `352a801e` | Record-parameter span fields resolve to their field incumbent from the book |
| `81cee4e2` | Runtime bool span masks promote to float64 through the counted casts |
| `c6de3eda` | Runtime any/all: Boolean result stamp, proved through the row's history |
| `c0cb5d19` | Runtime `*_like` keeps its source's geometry; raw binaries over span formals stay in the call closure |
| `cbf420a5` | Record templates (vocabulary kept; dt use dropped in `8e32804f`) |
| `8e32804f` | Runtime-length where: each span arm brings its own length, checked at run time |
| `3d7d02a7` | One pointer per field, one length per pointer, recorded in the book |
| `2fe47822` | Literal-width `.item()` index; typed unread record span fields; field binding keeps its identity |
| `73bcf24c` | Runtime-sized spans keep their element width and their `item()`; `where_double` audited |
| `3a85a189` | Unbound span formals read their own length; six checked comparisons; source-call result proofs |
| `ed1e4cfe` | Optional field payloads carry their material arm into regions and settlement |
| `c76e474b` | `where` groups copies of one pointer's length by origin; releases after dominated uses |
| *this commit* | Runtime any/all over a bool/int64 span; counted span casts booked as elementwise extent bindings; repros and this report |

**This commit, in detail:**

- **`promote_dynamic_span_to_double`** (nested helper in
  `tensor_ssa_lowering`) is the existing counted promotion (bool → int64 →
  float64 via `cast_bool_to_int64_values` / `cast_int64_to_double_values`),
  extracted unchanged from the mixed-binary operand path so the reduction can
  share it.
- **Geometry of each cast:** each counted cast now posts a
  `TENSOR_ELEMENTWISE_EXTENT_BINDING` on its result (fact
  `(kernel, source, shape, rank, count)`).
  - `_elementwise_extent_execution` proves the cast call (a new
    `_COUNTED_SPAN_CASTS` lane).
  - The final audit accepts these one-source receipts beside `*_like`.
- **The reduction:** the runtime all-axis any/all branch reduces a dynamic bool
  or int64 span through that promotion, citing the promoted span's booked
  evidence.
- **Two failures that drove this:**
  - Re-deriving the promoted value's geometry from the block found nothing, so
    each closure revisit minted another promotion. That looped forever in
    settlement.
  - The fold audit refused a promoted source with no geometry of its own.

## 6. Where the full parametric run stops now

Full run on this commit's code (working tree identical to this commit), at
2,708 s (45 min). Stage starts:

| Stage | Start |
|---|---|
| Source closure | 3.5 s |
| Topology reduction | 50 s |
| Compilation units | 147 s |
| Deployment select | 147 s |
| Instantiate | 1,363 s |
| Planning | 1,817 s |
| SSA lowering | 2,070 s |

All 38 functions finished local lowering (106 module functions). Five regions
remain:

| Region | Refusal | Wall (section 7) |
|---|---|---|
| `publish_window` r0, r1 | `basic_index_store`: index assignment value extent is unknown | 3 |
| `step_with_dt_control_used` r20 | `greater`: mixed binary has no exact dynamic/static metadata binding | 1 |
| `step_with_dt_control_used` r32 | `any`: tensor extent not available (downstream of r20) | 1 |
| `worst_penalty` r0 | `max`: tensor extent not available (`penalties()` call result) | 2 |

Compared with the run on `c76e474b`:
- `exchange_time_bound` r13 (`(pub_contract == HOLD).any()`, a bool mask) is
  gone. This commit fixed it.
- r20's comparison now surfaces as itself; before, only its downstream `any`
  showed.

`exchange_time_bound` r10/r11 (the three-geometry `where` and its `min`) were
already fixed by `c76e474b`.

## 7. Open walls, with repros (each a few seconds to a minute)

The repros are in `tools/dt_parametric_repros/`. `TURING_ROOT` defaults to the
checkout. For the `call:*` forms (`repro_shape_call.py READ=...`),
**reaching** `advance_pieces value 50: missing_unique_span_abi` means SSA
lowering finished. That stop is the harness's own direct call into the
generated step and fails on `main` too. `castspy.py <repro>` with
`DUMPFN=<function>` prints one function's lowered SSA.

1. **Comparing a span with a region-computed span times a runtime scalar**
   (`step_with_dt_control_used` region 32, `participant_rollback.any()`).
   - Repro: `READ=scaleany` / `READ=rollany` in `repro_shape_call.py`.
   - Symptom: `greater (mixed binary has no exact dynamic/static metadata
     binding and terminal guard topology)` in the comparison's region. The
     downstream `any` then has no geometry.
   - The same refusal appears for a truediv in `READ=penalin`
     (`repro_penal.py`), so it is one defect in the mixed-binary path: a
     computed span arriving from another region next to a pointer's own
     length.
2. **Spans returned by a source function** (`worst_penalty` region 0 `max`;
   `penalties`' `where` over `judged()`'s mask).
   - Repro: `READ=worst` and `READ=where2f` in `repro_penal.py`.
   - The call result's length exists only after frame linking. Local lowering
     treats the reduction's refusal as final, so the post-link closure never
     revisits it. The `where` inside `penalties` waits silently and reports
     nothing.
   - The existing deferral `pending_source_scan_geometry` /
     `linked_source_scan_geometry_fulfilled` (fortran_c_shell local lowering)
     does exactly this, but only for `cumsum`. Extending it to reductions and
     `where`, with the post-link fulfilment check requiring each held
     instruction to have lowered, follows the design that is already there.
3. **`publish_window` regions 0/1, storing `advanced` and `dt_next`.**
   - The formals carry a `PARAMETER_SEED` binding with dtype float64 but no
     physical type (`physical_dtype=None, storage=None`).
   - No small repro reproduces it: `READ=pubret` (two-value return) and
     `READ=pubret3` (three-tuple with the `Metrics` record, as `run_superstep`
     returns) both lower.
   - The real `total` is carried through `run_superstep`'s retry loop. Trace
     those two call-edge actuals in the full run next.
4. **A genuine three-geometry `where`** (three unrelated lengths) has no
   chained guard. The runtime broadcast validity fact is a fixed 19-field pair.
   `penalties` needs it once wall 2 is fixed, since its mask comes from
   `judged()`.
5. **Baseline failures, unchanged:**
   - `dyn:fcmp` / `dyn:vcmp`: a bool span times a float, "storage types are
     immutable";
   - `shadow`: final concordance;
   - the harness's direct-call stop.

## 8. Regression status of this commit

`tools/dt_parametric_repros/run_regress_serial.sh`, run serially, matches the
previous commit exactly:
- every `dyn:*` form lowers except the baseline `fcmp` / `vcmp`;
- `condstore`, `pi_update`, `guarded_rebind` and `boundary_loop_dt` lower;
- `shadow` fails as on the baseline;
- every `call:*` form reaches the harness stop.

New forms `dyn:cmpany`, `dyn:vcmpany` and `dyn:cmpall` lower (about 14 s each).
The SSA for `cmpany` is `cast_bool_to_int64_values` →
`cast_int64_to_double_values` → `reduce_dim_double` over the runtime count.
The test suite was not run: the branch's standing rule is no broad sweeps.

## 9. Working rules learned this session

- **Run the full lowering with no timeout or watchdog.** For a long run,
  `faulthandler.dump_traceback_later` produced an access violation at the
  moment it fired.
- **Don't edit compiler files while a run is loading them.** Modules load
  lazily, and an edit mid-run taints the result. This happened once.
- **At most two compiles at once.** Run repros serially while a full run is
  going.
- **Check existing branches before fixing.** About half of one day's fixes
  already existed on this branch from November. Read the dt-inline memory note
  and `git log` for the symptom first.
- **A repro that loops** (settlement rounds repeating with `changed=0` for
  minutes) means a lowering attempt mints new book records every revisit
  without lowering. Stop it by process id and find the re-minting.
