# Compiling the YoungMan algorithm: the continuable record

This is the one place that says how far the authored YoungMan algorithm
(`src/common/tensors/youngman/young_man_algorithm.py`) compiles, how to make
the next attempt, and which stops are open.  It replaces the scattered
session notes. Branch `claude/youngman-compile` brought it in, and every
YoungMan compile fix lands through this record.

Continued 2027-01-01 on `codex/youngman-sorted-rows` from main `dc3497281`
(review `44aa2250`, `codex/youngman-compiler-continuation`).
The native regex review `ba3114d2` was at `c36ef3e5` (main base `ebc6629a7`).
Review `0a9b1b89` landed as `7462713ad` and `b1b02162` as `c5e557e5`.
Review `66b9d502` landed as `edbc1f371`.

## Rules of the loop

These came with the task (owner, 2026-12-29) and still hold:

- Compile the named algorithm as written.  `young_man_algorithm.py` is never
  edited to suit the compiler, and there is no stand-in algorithm.
- The fix goes in the compiler.  No new AbstractTensor names or changed
  meanings for this file.  If a stop can only be cured in AbstractTensor,
  stop and ask the owner.
- NumPy is translated to AbstractTensor, never accommodated.
- Never run the interpreter lane.  "Compiled" means a backend emitted an
  artifact and it ran.  SSA alone is not compiled, and a Python callout is not
  compiled either: say which parts are callouts.
- The only entry is `src.compiler.fortran_c_shell.lower_ast_source_to_ssa`.
  A global-scope program is compiled by wrapping it in one function.
- Fix identities, not intermediaries; everything goes through the
  concordance.  Never patch generated content.  Declare, don't string-match.
  No scalar cores.
- One Turing compile at a time on the machine; system Python 3.11; TMP and
  TEMP off C:.

## The loop

attempt → first stop → cause → a repro that runs in seconds → a general
compiler fix → a test that fails without it → commit → attempt again.

Make an attempt with

    py -3.11 -u tools/youngman_compile_attempt.py geometry float64 OUT_DIR
    py -3.11 -u tools/youngman_compile_attempt.py constructor float64 OUT_DIR

`phases.log` shows the phases as they run, `stacks.log` the main thread every
60 s, and `traceback.txt` the first stop.  The attempt passes
`tensor_ssa_reference=c_backend_repository_ssa_reference()`; without it the
tensor operations never reach the repository kernels (Codex's first attempt,
2026-12-29, stopped on exactly that).

## Where it stands

| Entry | State |
|---|---|
| `geometry`: `CompositeGeometry(...).configure_geometry("tetrahedron", 1.0, False)` | **Compiled and ran on LLVM** on `bc2628813` in `geo-bc262881` (235.6 s), `2dfa64a70` in `geo-2dfa64a7` (151.6 s), `fc63cc235` (133.0 s) and `f26b076a` (151.7 s). All five outputs match exactly. No Python callouts. |
| `constructor`: `YoungManAlgorithm(geometry="tetrahedron", ...)` | On `88988f7f0` the random branch passes the former Phi refusal. `ctor-88988f7f` reached stop 19 in 1207.6 s. Whole-row transport also remains open at stop 16. No accepted SSA or native result. |
| Constructor plus `evaluate` on the unit sphere | **Open.** The standard sheet extracts 144/144 graphs and converts the `Autograd.grad` context. Only `_disk_timing_entropy` still lacks resource edges at admission. No mesh. |
| Trainer-card reverse (graph VJP through `backward_registry.index_adjoint`, YoungMan's `p[:, k]` form) | **Compiled and ran on LLVM.** Full three-column sphere VJP on `eac16f4d7` matched NumPy for a weighted gradient and all four Jacobian rows. No Python callouts. |

The constructor's map cache (`pickle` + `open`) lowers through
`_PickleTensorPayloadLowerer`. The installed `_tensor_payload_receipt` in
`src/transmogrifier/graph/python_special_cases.py` declares both codec
operations as `repository_python` via `shell_io.external_references` and
`cpython-c-api`. Count them as Python callouts until the codec itself lowers.
Neither operation ran in these attempts.

## Forward stops (geometry, then constructor)

| # | Stop | Cause | Fix |
|---|---|---|---|
| 0 | `Indexed`, `get_tensor`: no LLVM emission | the attempt omitted `tensor_ssa_reference` | attempt corrected |
| 1 | `ConcordanceRefusal` REVISE on sequence 95 (`edge_pairs`) `()` → `(6,2)` | capture rebinding gave the caller a (6,2) view while its posted row said `()` | landed (loop branch) |
| 2 | dynamic cast lacks typed output (`define_offsets` int literal, `dtype=self.precision`) | the region sequence-arena formal posted span/rank but no dtype | landed |
| 3 | computed tensor metadata conflicts with static descriptor | the dynamic cast copied the flat source geometry onto a static (4,3) result | ac4fcc3c |
| 4 | tensor materialization requires one resident sequence value column | the identity wash `tensor_rect_literal_as_flat_reshape` never ran on an imported class | landed |
| 5 | native union call needs per-alternative frame binding (`norm(x, dim=1)`, `ord: Union[int, str] = 2`) | a folded union subject's payload formals were not retired with its tag | landed |
| 6 | `dynamic-growth-unavailable: private sequence 69 has no proven capacity` | the display's fixed arena took rows only from a consumer's shape | landed; g64-e2 ran |
| 7 | `MissingResourceControlTopology` on the map cache `with open(...)` | methods of an imported class were bound to module globals only; `open` resolved to None | 4fb93bfd, `tests/test_class_method_builtin_bindings.py` |
| 8 | `map_name` in `_load_geometry_maps` has no settled dtype | List 18 had eleven string class rows (7–17). No rule projected them onto loop Input 2, so the specialized copy inherited no class. | `69f01e0d`, `tests/test_iterated_display_class.py` |
| 9 | Region value 20 in `configure_geometry` has no dtype (`clone`). | Aliasing field merge 233 to specialized formal 1 erased the identity observed by read 234. Comparison 235 stayed live and kept the network arm. | `f26b076a`, `tests/test_specialized_field_merge.py`. |
| 10 | Region value 199 in `define_offsets` has no dtype. | The tensor at 200 takes `self.precision` as `kw:dtype`. The wrapper call binds its held object to the callee's receiver but lacks a `SOURCE_CALL_OBJECT_ALIAS`. | `dfbbbbea`, `tests/test_held_receiver_class_proof.py`. |
| 11 | `CompilationSubdivisionRequired` for loop input 0 (`edge`) in `_edge_lookup`. | `eaaa59031` carries whole appended tuple classes from zip row 2 through call 128, triangle 10 and the callee's enumerated formal. Confirmed in the full retry on `265a4639`. | `tests/test_appended_tuple_iteration.py`, `tests/test_tuple_projection_boundaries.py` |
| 12 | X11 in the full constructor. Indexed value 23 was consumed as a host scalar. | `ec1f233fd` derives the basic slice's class from the tensor, the selector and the indexing operator. Confirmed on `fc63cc235`. | `tests/test_tensor_slice_source_class.py`, `$s/edge_lookup.py` |
| 13 | `UnsettledRegionType`, Mul 9 in `nonzero`. | Initial count 8 is an int. The other operand is loop input 1 with no class. Both extent loops read Phi 45 of the shape tuple and the fallback (1,). | `01cf18578`, `tests/test_tensor_shape_iteration_class.py`. Confirmed on `7dbb9e51e`. |
| 14 | `UnsettledRegionType`, Mul 13 in `norm`. | Both operands are x 3. The linked specialization had no physical descriptor for the centroid and plane normal. | `44f78be57` masks, `caff989af` live returns. Plane normal shape remains open. |
| 15 | `CompilationSubdivisionRequired` for input 11 (`v1`) in `_build_triangle_map`. | The tensor row reader accepted flat targets only. Loop 289 unpacks the second result of enumerate 235. | `2dfa64a70`, `tests/test_enumerated_tensor_row.py`. Verified in the integrated constructor. |
| 16 | **open**. `UnsettledRegionType`, ListComp 313 in `_build_triangle_map`. | The sorted edge comprehension projects whole tuples without a physical row descriptor. | `ctor-2dfa64a7` |

The compiler's existing scalar class propagation in `topological_reducer`
now uses the loop's operand cell, the exact display layout and all member
class cells. They must agree on class and precision width. A list that
can change or escape does not qualify. Existing specialization and ABI
readers take the resulting class without a new dtype rule.

The full float64 refusal is in `F:/scratch/codex-youngman-map-loop/ctor-base`.
From this checkout run `py -3.11 -u F:/scratch/codex-youngman-map-loop/probe.py slice`
for the authored cache methods through the first loop, returning the map count.
The slice reached X10 in 52 s. The full retry in `ctor-69f01e0d` stopped
at 9 after 1086 s. Neither run reached LLVM.

Stop 9 reproduces in 44 s with the original conditional write, network
arm and forwarding method. Run from the Turing root with the scratch path
above as `$s` in PowerShell.

    py -3.11 -u $s/field_trace.py $s/real_field.py run

The slice's field Phi 24 became an alias of formal 0. Read 25 still
observed the MERGED cell for 24. In the repaired book both 24 and 25
are proven `"tetrahedron"`, comparison 26 is false and result 28 is 7.
The fold verifies that the Phi derives from the recorded field value
and cites its field-state cell alongside the existing operand and
specialization proofs. The rule needs a decided test and an immutable
scalar. It leaves mutable storage and the R7 slice aliases alone.
The clone is retired. The short form with a `None` network field also
exposes a later record-slot ABI refusal. Full attempts decide the next
numbered stop.

Geometry ran in g64-e2 on 2026-12-30, then regressed to 9 on
`c5e557e5` in `geo-69f01e0d` (327.7 s). For the restored run see
`geo-f26b076a/check.log`. The saved SSA has no external references.
Re-emitting it and running the resulting LLVM artifact gave the four
authored sign triples, scalar 4.0, all six ordered pairs with i < j,
six lengths of sqrt(8) and tile size (2, 2, 2). The check uses NumPy
array equality with strict shape and dtype checks.

    py -3.11 -u $s/check_geometry.py $s/geo-f26b076a

In the stop 10 book (`ctor-f26b076a`, 718.9 s) the geometry selection is correct. In
`YoungManAlgorithm._configure_geometry`, call 6 binds value 4 to
`CompositeGeometry.configure_geometry` formal 3. The class proof on 4
names the wrapper field declaration and the operand identities but lacks
the held class declaration. The alias from `configure_geometry` to
`define_offsets` exists. The chain from the constructor breaks earlier.

The reducer now includes the unique Map IR declaration of the field's
class among the causes of its value class. The existing alias writer
and field transfer then carry the precision through the held object.
The 24 s test checks the alias's actual, its declaration and the
literal at the nested reader. It stops at the compilation-unit plan.
The full retry (`ym_entry.20261231T151846.failed.log.xz`) has the alias
on call 6 and the precision transfer through call 178. The source literal
for 199 is `float64` in the original and all three recorded forks.

Stop 11 was the next refusal. The missing caller proof and the callee's
retained `enumerate` are separate questions. See the earlier evidence in
`docs/hazards/20261201T130200Z_claude-guarded-append-keeps-its-loop.md`.
The scratch repro uses the verbatim method and two literal pairs. On
`dfbbbbea` this **passes input 0** and instead reaches X11 after 58.44 s.
For the full program trace the class and layout of the two edge rows
at `triangles.append((e1, e2))` through `enumerate(triangles)` to value
10 before changing anything in the callee. The tensor constructor's
requested output dtype cannot prove the class of its input.

    py -3.11 -u $s/edge_lookup.py

### Stop 11, whole tuple class

The failed constructor book has an empty list 103, two int values 281
and 282, tuple 286 and append 287. Whole zip row 2 loses the class before
tuple 345, append 346, sort 194 and comprehension input 3. Indexed reads
315 and 318 feed tuple 319, then append 320 and enumerated triangle 10.
The callee sees no class for either the actual or its members.

The fix in `eaaa59031` uses the existing aggregate, mutation, sort and
operand cells. A complete inventory of appended tuples can prove the
class of a whole row or a column. Sorting retains the classes. The list
comprehension's element and an integer index prove the class of each
read. At the call, the existing inventory must agree on every actual
before the exact enumerate projection can class the callee's row.

The focused test failed at the first zip row on `c36ef3e5` in 19.08 s.
It passed through the compilation-unit plan in 20.29 s, including the
mixed-alias and extend refusals. No artifact or callout ran.

The full retry `ctor-265a4639` at 516.4 s confirms the class chain in
`ym_entry.20261231T200114.failed.log.xz`. Values 2, 3, 315, 318 and 10
in the caller, then formal 2 and Input 0 in the callee, have tuple class.
This settles the class obligation. No physical row has executed.
The next refusal is the reversed slice (12). The same log records the
tensor class of 22 and both the base 22 and Slice selector 10 of 23.

    py -3.11 -m pytest -q -p no:cacheprovider tests/test_appended_tuple_iteration.py

In `210600090` (“Require closed call and read inventories for tuple projections”)
the same proof excludes indexed writes to a comprehension, permits
direct unpacking loops, and requires an immutable actual from every
reaching call. A second call omitting the argument contributes no
actual binding. Its output must be live to exercise this case.
`tests/test_tuple_projection_boundaries.py` failed at the defaulted
formal on `d079956c2` in 30.39 s and passed in 20.19 s with the guard.
The next refusal remains 12.

## R1 evidence for a reduction gradient (2026-12-31)

The trainer card's graph VJP of `(p * p).sum(dim=1)` failed on
`c36ef3e5` in 54.14 s. The first unresolved formal was `G` in
`expand_to`. The public source repro in
`F:/scratch/codex-youngman-r1/read_fold.py` stopped earlier at `reshape`
with no exact target shape, rank or element count.

In the specialized `expand_reduction`, the concordance proves the input
shape `(4,)` at 27 and the axes `(1,)` at 54. Mutation 38 inserts the
constant 1 (node 23) into list 36 at the position held by loop target 4.
The list's only other use is tuple conversion 58. The loop composer
could publish the members of a private list built by append, but had
no corresponding rule for a list copied from a tuple and changed by
insert. The structural fold correctly withholds a mutated list's
initializer from readers.

The loop composer now checks the authored mutation and builtin identities
through their canonical copies, including specializations. For a fresh
copy of a proven integer tuple, one unconditional insert per proven
index and only later tuple reads under the same guards, it publishes
the ordered members via the existing loop unroller and operand writer.
The initial shape and the final shape keep separate identities.

Run `py -3.11 -m pytest -q tests/test_graph_reverse_of_an_axis_sum.py`.
With fix `ee4e7085b` on `codex/youngman-r1-shape-insert` it passed in 51.25 s.
LLVM emitted the VJP and ran it without a Python callout. All twelve
entries matched NumPy's `2 * points * seed[:, None]` exactly with
nonuniform incoming gradients.

Axis 0 also ran natively in 55.31 s, with all twelve entries equal
to `2 * points * seed[None, :]` in the scratch test
`F:/scratch/codex-youngman-r1/test_insert_front.py`. In
`tests/test_guarded_append_keeps_its_loop.py`, the guarded stack case
remained resident through SSA (20.08 s) and the unconditional case
unrolled and ran natively (19.59 s).

### Full sphere reverse on the integrated branch

On `eac16f4d7`, `py -3.11 -u $s/sphere_reverse.py reverse-eac16f4d`
used the original trainer-card `F:/scratch/diff-card/sphere_card_net.py`
on a (4, 3) graph input. The native graph reverse of the three squared
columns emitted `training_motion__column_vjp.dll` with no shortfalls.
At 127.9 s the LLVM runs matched `2 * points * seed[:, None]` exactly
for seed `[1, -2, 0.5, 3]` and the four rows of the identity matrix.
The DLL imports only the Windows runtime and kernel. The LLVM external
declarations are math and memory operations. No Python callout ran.
This is the field VJP. It does not run YoungMan's constructor or extract a mesh.

## Trainer-card reverse stops

The trainer card's BACKWARD slot is the graph backward of its forward
(`compile_native_graph_reverse`), not `.diff`.  Its repro is the VJP of
`x*x + y*y + z*z` over `p[:, k]`.

| # | Stop | Cause | Fix |
|---|---|---|---|
| R1 | `UnsettledRegionType` on `G` of `expand_to` | The unroller had no member publication for a private list populated by insertion | `ee4e7085b`, verified by the LLVM axis-sum VJP above |
| R2 | loop exit has no control ownership (`index_adjoint`) | stale span row; backward-rule graphs had no control IR | c8e665e8 |
| R3 | conflicting physical ProgramABI for a callee's formal | the `slices` literal took a float64 rank-0 descriptor | 90e812bc |
| R4–R7 | unfolded guards in `index_adjoint` (`reversed`, `any` over a generator, merge of a specialized formal) | see the commit messages | 4fbc455a |
| R8 | the `index` formal has no settled dtype | the literal-return proof did not reach unrolled helper calls | c057a8dd |
| R9 | the `index` formal reaches `result[index] = G` with no type | `bw_slice`'s generated `slices` constant had no class row | this branch: `process_graph_function_linking._admit_graph_tensor_classes` posts the literal's value and class rows from the constant's identity record |
| R10 | structural slice `Const` reached LLVM with no address use | the structural fold took the forward tensor `slice` ops (saved outputs) for `slice(None)` | this branch: the structural slice constructor needs only bound operands |
| R11 | `slice`: operation has no LLVM emission | the graph `slice` op carried no `basic_index` contract | this branch: the planner records it from the op's own `slices`; the shaped lowering admits it as `basic_index` |

## Constructor mask class before `nonzero` (2026-12-31)

The full attempt on `fc63cc235` stopped at `Mul` 9 in `nonzero`.
The failed book `ym_entry.20261231T202537.failed.log.xz` also shows
an earlier missing class in `_build_triangle_map`. The call at 168 maps
actual 165 to formal `self` 3. The shape record already says bool,
rank 1, runtime length. The class chain was incomplete.

- In specialization `1abcef6abef238f9`, tensor constructors 40 and 42
  and `arange` 162 have AbstractTensor result classes.
- The left shift 163 consumes 42 and 162. Its class is missing. AND 164
  consumes 40 and 163, then comparison 165 consumes 164 and integer 44.
  Neither downstream result had a class.
- The compiler's binary operator table omitted the five installed
  bitwise methods. It now declares the two shifts and AND, OR and XOR.
  The existing operator resolver requires the installed method and
  both operand classes and cites their cells on the result.

Run `py -3.11 -m pytest -q tests/test_tensor_bitwise_source_class.py`.
On `17873bfa8` the tensor test failed at the right shift with
`missing_source_value_class`. The negative case passed. With the change
both passed in 30.35 s. The tests check the source proofs for the
mask expression, the other three operators, an integer shift and
a reflected shift whose tensor method is absent.

The declaration fix is `e6bd754dd`.
These tests stop at the compilation-unit plan. They emit no artifact and
run no Python callout. The constructor still needs a separate proof for
the shape iteration variable feeding `Mul` 9. No full retry on this branch.

## Found on the way, not yet investigated

- X1: undimensioned `sum()` then `reshape(1, 1)`: physical transport
  disagreement, producer span (1, 1) vs consumer scalar.
- X6: two trainer compiles in one process sharing an identity book disagree
  on `call_link_order_concordance`.
- X7: `private owned tensor producer does not dominate its return` in a
  guarded return.
- X8: a call inside a branch guarded by a literal `False` is specialized
  twice (`REVISE without a changed source`).
- X9: two sequential inner loops carrying `y` inside an outer loop:
  `storage_root: no source cell` (reported by the holodeck lane).
- X10 (originally numbered 9 in the slice receipt at `69f01e0d`). Only the
  cache slice reached `IndexedStore` at `maps[map_name] = loaded_map`.
  Region 0 captures (4, 2, 18), records only (2, 4) and refuses output 23.
  The missing element dtype in the payload load receipt is a separate
  boundary concern. The cause of this store refusal is still open.
- X11 (literal-pair slice, now also stop 12). The canonical identity for Indexed 23
  is `edge_tensor[::-1]`, with base 22 and index 10. The host scalar
  check reports `missing_source_value_class`. See stop 12.
- A class tuple `(int, np.integer, slice)` folds to `()` when `isinstance`
  cannot be decided.  It is harmless so far, but it is a wrong fact.
- X2, X3 (literal constant views read wrong natively) were reported by the
  rigid-body lane; X4 and X5 were closed by 36c3bfb3.

### Stop 12, the class of a reversed tensor slice

In `ec1f233fd` (“Preserve tensor slice class through the declared indexing operator”),
the class fixed point now follows the concorded base and selector of a
basic slice read. In the failed full constructor on `265a4639`, 22 was
an AbstractTensor from the tensor constructor's return annotation.
Selector 10 was a Slice. Indexed 23 had both inputs but the only
Indexed case in operator propagation was a bytes element read.
The new proof derives from those operands, the base's class and the
installed tensor indexing operator. It does not classify scalar indices.

`tests/test_tensor_slice_source_class.py` failed on `265a4639` and
passed in 23.70 s after the change. The public-entry plan checked two
slices and negative cases. The verbatim method repro `$s/edge_lookup.py`
passed 23 and stopped at 45.11 s on the exception's formatted edge.
In `$s/artifacts/identity_logs/edge_slice.20261231T201644.failed.log.xz`,
component 15 of JoinedStr 16 has a scalar projection with no resident
producer. No SSA acceptance, execution or callout in this retry.

### Integrated receipts on fc63cc235

The full constructor's `ym_entry.20261231T202537.failed.log.xz` retains
the AbstractTensor class at both 22 and 23. Its first refusal is now
`count * extent` in the compositional `nonzero`. The dynamic rank-one
specialization has `shape` at Phi 45, with (1,) at 7 and
`tuple(self.shape)` at 40. Neither loop input 1 nor 2 gets a class.
The caller's bitwise mask also lacks the tensor operator class after
the shift of two known tensors. The smaller exception-text refusal
remains separate. The installed tuple formatter needs member identities
for the current row. All three native backends also explicitly refuse
dynamic exception messages without a native message owner.

The integrated geometry check ran `$s/check_geometry.py $s/geo-fc63cc23`
against the saved SSA. The native outputs matched NumPy exactly, including
shapes and dtypes, and the module had no external references.

`$s/re_test.py eval-fc63cc23 default evaluate` finalized all 144 graphs
and stopped at 413.9 s. No sphere SSA, backend run or mesh. The log
`regex_probe.20261231T203535.failed.log.xz` retains the tempfile factory
identity, with only entry, exit and cleanup missing at 2095177835968.
At 2095169020368, `Autograd.grad` still lacked a canonical call at the
selected context despite the focused test. The receiver is represented
by the class and its watched instance during full pursuit.

### Stop 13, iteration of an unknown tensor shape

In `01cf18578` (“Derive shape loop classes from the property and each immutable arm”),
the loop class projection follows exact operands of the tuple copy
and both arms of a conditional. The same primitive return declaration
reader handles the installed tensor shape getter. This proves each
dimension is an int without needing its runtime value or assigning
the rank-zero fallback to an unknown shape.

The constructor's `nonzero` had Mul 9 reading 8 and unclassified 1.
For 46 binds 1 and For 47 binds 2 from the same Phi 45 of (1,)
and `tuple(self.shape)`. The input-1 regression failed on `fc63cc235`
in 27.91 s. `tests/test_tensor_shape_iteration_class.py` and
`tests/test_iterated_display_class.py` passed in 51.16 s with this fix.
They stop at the plan. The integrated constructor at `7dbb9e51e`
passed the `nonzero` obligations and reached `norm`.

### Stop 14, missing descriptors in a full-tensor norm

Read the `ym_entry.20261231T205047.failed.log.xz` concordance alongside
`ctor-7dbb9e51`. Both operands of Mul 13 refer to x 3 in fork 5 of
`src.common.tensors.linalg.norm`. The default dim is None. Control 69
selects the body and control 12 selects the Euclidean norm. This is
live work. Do not borrow x from fork 4 (geometry, float64[6,3], dim=1)
or fork 6 (edge vector, float64[3]).

The call edges link two inputs from `_build_triangle_map` fork 2.

* Call 266 reads centroid Phi 258. Its zero arm 257 is float64[3].
  The mean at 187 reduces Indexed 167 along axis zero. The source is
  float64[4,3] value 16 and the selector 165 is a rank-one Boolean mask.
  The descriptor dropped the row extents and the physical ABI even
  reduced the rank to one. The two arms could no longer agree.
* Call 333 reads cross product 332. Its left input divides 327 by call
  330. The return-site slot of the selected full norm at 17 was retired
  in fork 6 along with the rejected returns. Check the return-site
  histories independently of the mask proof.

The fix `44f78be57` separates
Boolean prefix selection from integer gathering. The mask consumes its
prefix, leaving a runtime count and the known unindexed extents. The
structural reader and the physical tensor arm now use the indexed
value's own descriptor and shape receipt. No Phi relaxation, runtime
count estimate or tensor implementation change.

Run `tests/test_boolean_prefix_shape.py` and the two selectors
`test_selected_rows_keep_only_proven_axes` and
`test_leading_axis_reduction_uses_dynamic_sequence_row_shape` in
`tests/test_callsite_formal_shape_concordance.py`. The original
reduction fixture also failed on the base. Its missing ingestion cells
are now posted before requesting a shape proof. With those cells,
the seven Boolean cases failed and both controls passed on the clean
`7dbb9e51e` tree (18.66 s). All nine passed with the fix (22.02 s).
The public-entry test observes the exact dynamic float64 row at ABI
publication. It does not emit a backend artifact. Next check the
integrated constructor with the independent return-site fix.

### Stop 15, unpacking an enumerated tensor row

On `8748596e3` the log `ym_entry.20261231T213852.failed.log.xz`
records 167 as dynamic rank two with row shape (3,), and both mean
187 and centroid Phi 258 as float64[3]. In the full-norm forks 5 and 6,
41 is now retired and 17 is retained. The last recorded shape states
of 330, 331, 332 and 333 still show invalidation after comprehension
specialization. Passing the previous first refusal does not establish
that the plane calculation has a result.

The next refusal is the input to `int(v1)` at call 281. Its argument 11
and 282's argument 13 are the actual loop targets. The later comprehension
uses different versions. The indexed source is int64[6,2] parameter 5.
The existing tensor row publisher checked flat targets and never saw the
two columns under enumerate's second target. The fix `2dfa64a70` checks the
exact SOURCE_PYTHON_IDENTITY and both operand cells. It preserves the
counter independently. The ordinary rank and width checks and each
column's binding and occurrence proof remain mandatory.

`tests/test_enumerated_tensor_row.py` failed on `8748596e3` with no
selected row (47.34 s). The repaired publisher proved both columns and
their shape, argument and occurrence sources (27.40 s). This is a
publication test. The full retry proved 11 and 13 as int64 scalars.

### Stop 16, sorted whole rows (open)

On `2dfa64a70`, the constructor failed after 556.4 s. See
`ym_entry.20261231T215931.failed.log.xz`, `_build_triangle_map` fork 2.
The full norm at 330 now has scalar float64. The last recorded state of
cross 332 remains invalidated by 331. This is still open separately.

The first stop is `sorted_edges = [edge for _, edge in projected_edges]`.
The append at 346 stores tuple 345 (angle 344 and edge 2) on list 117,
then sort 194 reorders it. Generator 312 reads 117. ListComp 313
selects tuple 3. Both Indexed reads 315 and 318 have the tuple class,
then tuple 319 takes both as whole rows for append 320. The class proof
from stop 11 is present. The ledger has no physical shape state for 313.
An int64 scalar is not a whole row. The fixed-width reader in
`_build_shell_hierarchy_plan` admits only literal column reads of its
row handles. Here both readers pass a complete row into another tuple.
Preserve the column identities and sort order across this transition.

Reproduce with `py -3.11 -u $s/sorted_row.py <fresh-tag>` from Turing.
The same source as the earlier class repro, `$s/pair_source.py`, now
continues through regional ABI checks. On `2dfa64a70` it reached
`UnsettledRegionType` in 35.9 s (`sorted-2dfa64a7`, ListComp 53 at
line 19, `ordered = [pair for _, pair in ranked]`). See `phases.log`,
`traceback.txt` and `sorted_pair_rows.20261231T221330.failed.log.xz`.
It ended before the first 60 s stack sample. No SSA or artifact.
At this point the apparent question was how to transport a whole edge.
Inspection of the operand history then exposed an earlier loss, below.

The same compiler revision ran `geometry float64` in `geo-2dfa64a7`.
`py -3.11 -u $s/check_geometry.py $s/geo-2dfa64a7` re-emitted LLVM from
the saved SSA, ran it and compared the tetrahedron offsets, scalar count,
six endpoint pairs, six lengths and tile size against NumPy. All five
matched exactly including shapes and dtypes. No external references.
This does not exercise the cache codecs, constructor, or sphere mesh.

#### Stop 16a, a loop over a list after writes (fixed in `874d40809`)

The source always built a list of (angle, edge) pairs, sorted it and
selected whole edges. See `e1e6adb02`. The temporary key conversion
in `96c88cc53` disappeared in `32f3f4d9d` with the backend comparison
repair. The November 13 column experiment in
`docs/hazards/20261113T235413Z_claude-tuple-row-handles.md` led to the
region frontier fix `ad7acc395`. It did not install a tuple conversion.
The existing native sorter moves all dense scalar columns of each row
together. A fixed ordinal read must still use the current row index.

In the failed constructor's `process_graph_operands` history, fork 2
of `_build_triangle_map` first has (element 3, generator 312) on 313
and (element 113, generator 322) on 323. Revision 2 of **both** rows
is empty. The generator inputs are list 117 (append 346 and sort 194)
and list 103 (append 287). The small case loses the same two pairs
of operands on 53 and 63. The tuple classes survived this loss.

The static domain proof in `LoopComposer.describe` retried the bound
expression behind a name, a rule introduced for genuinely empty
iteration in `62ef40356`. Both names led to their original `[]`.
Zero trips allowed the loop materializer to retire the element and
generator before the regional ABI looked for them. The planner now
checks the iterable's canonical identity against the structural fold's
mutation and escape inventory before accepting a static domain. A write
can change length, values or order. An untouched empty list still folds.

Run `py -3.11 -m pytest -q tests/test_mutated_iterable_trip_count.py`.
On the tree of `dc3497281` (identical tree in `f09ebd681`) both failed
in 100.63 s. The pair generator had trip count 0. With one append the
LLVM artifact silently returned 0 for 1 despite a clean audit. Both
passed in 84.38 s with the repair. The plan check covers a populated
pair list, ranked rows, a nonempty display reordered by sort, and an
untouched empty list. Native LLVM on the digit loop gave 0, 1 and 1234
for counts 0, 1 and 4 with zero gated findings and no external calls.
The plan check ends at discovery.

On `874d40809`, `sorted-874d4080` reached the fixed-column guard in
43.7 s. In `sorted_pair_rows.20270101T004352.failed.log.xz` fork 1,
53 and 63 kept their element and generator operands. The next stop in
`project_appended_pair_member_reads` is explicit. Zip target 9 of list
11 reaches tuple 22 alongside key 7 and is appended to list 15 at 23.
There are no literal column reads of 9. The existing guard rejects this
whole value. No SSA or artifact. No stack sample before the 60 s timer.

The static tuple control passed. The following two earlier tests failed
identically on this branch and that same clean base, before discovery.
The missing proofs are traced below.

- `tests/test_loop_composer.py::test_authored_zip_pair_layout_requires_every_live_use[pair]`
  has no committed pair layout.
- `tests/test_youngman_comprehension_pair_selectors.py::test_row_pair_comprehension_selected_indices_keep_vertex_width[comp-then-zip]`
  reads `int` where the selected endpoint must be `int64`.

#### Stop 16b, resident column proofs before zip (fixed in `bc2628813`)

The `pair` test's archived book shows the enumerated tensor installing
two int64 column proofs on 5 and 6. This invalidated their cast readers
23 and 24. The pair layout survey ran with both readers withdrawn.
The same loss occurs on 281 and 282 in the constructor before the
survey for list 103. Later queries could restore the casts too late.
The publisher now replays the existing operand dependency cone after
all changed columns have been installed, before surveying readers.

In `comp-then-zip`, the projections on 4 and 5 went from `int` to
`int64` and back to `int`. A query for the zip input reached the two
indices again. Because a primitive class was present the reader bypassed
the current projection. The local tensor already carried the provisional
`int`, so the rule returned that cached width without even entering its
loop fallback. Reordering the fallback failed the same test and was
reverted. The descriptor reader now consults the derivation of the
current resolved state. An edge from the declared projected iterable
stage supplies the width. The ordinary range rule is unchanged.

Re-run the two exact test IDs above and `tests/test_enumerated_tensor_row.py`.
The extended enumerated case reads the cast states before any descriptor
query can repair them. It failed with cast 10 withdrawn on the base
(36.78 s). All three passed together after the repair (110.94 s).
These are source planning observations only. The whole-row use in the
sorted repro remains the next explicit guard.

### Stop 17, the norm of a cross product

The full `constructor float64` attempt on `bc2628813`, `ctor-bc262881`,
prepared 51 shells and settled 760 ABI contracts over 238 call edges.
At 837.9 s the terminal hierarchy refused `norm` value 13 (`x*x`).
The phases, sampled stacks and traceback are in the attempt folder.
No SSA or artifact. Neither cache codec ran.

In `ym_entry.20270101T011044.failed.log.xz`, `_build_triangle_map` fork
2 kept both operands of 313 and 323. List 103 now has two int64 columns.
Its selectors 12 and 14 have int64 and 323 has float64 rows of width 3.
Loop materialization published 353 as the resident midpoint sequence.
The stack and the two indexed reads now use 353. Both subtractions
327 and 329 finish as float64[3].

The norm spelling matches an earlier failure, but the specialized full
reduction in scope 5 still has float64[3] at 13 and scalar float64 at
17. The extra scope 6 has no tensor specialization for x. The call at
333 receives cross 332. Its inputs are 331 (327 divided by the first
norm 330) and 329. The last states of 330, 331 and 332 are withdrawn
by `loop-continuation-rewired`. Cross 332 never had a resolved state
in this copy, even before withdrawal.

#### Stop 17a, static cross identity (fixed in `8bc4f0108`)

Run `py -3.11 -m pytest -q tests/test_source_cross_norm.py`. Its
source computes the norm of the cross of two float64[3] inputs. On
`bc2628813` it reached the same multiply 13. In the reduced root both
arguments of value 2 have the right shape, but the result has none.
The operator candidate was cross. The resolved callable was the
scaling closure `src.common.tensors.power_scale._static_seam.<locals>.seam`.
No declaration linked the installed static method to its vector geometry.
All closures of this factory shared an empty-receiver static symbol.
Ingesting the signatures of cat and cross in one book reproduced an
actual disagreement on the second signature.

The public static slot now distinguishes these bindings in
`static_symbol_definition`. The reducer checks the installed descriptor,
the factory code and the captured name, rule and original function.
The public slot and the captured function must declare the same operator
program. Its `source_python_identity_concordance` record derives from
the call and the exact `source_callable_signature` chain. Cross uses the
existing three-vector plan, including the repository component pairs.
AbstractTensor places components on the left operand's selected axis.
The trailing plan requires that axis to remain last after broadcasting.
This does not implement other axes or arbitrary explicit dimensions.

The first fixed LLVM run (96.58 s) returned 12, 0 and 5 for the three
hand-computed cases with zero gated findings and no external references.
The two small identity and axis checks failed on the `dc3497281` tree
in 5.81 s. All three pass in 95.62 s. The first test of the provenance
expected a direct signature edge even on a relabeled row. The corrected
test follows each exact projection to the authored identity, then its
signature. The two static cat tests, the runtime cross/contraction
batch control and the live full-norm test also passed. The next
integrated check is constructor, including 330
and 331 after loop rewiring. Whole-row transport remains open.

The geometry retry on `bc2628813` ran LLVM in 235.6 s.
`py -3.11 $s/check_geometry.py $s/geo-bc262881` re-emitted the
saved module and checked all five results against NumPy. Values,
shapes and dtypes matched exactly and the external reference set
was empty.

#### Stop 17b, scalar call result after loop rewiring (fixed in `d6dca0eea`)

At `8bc4f0108` the full constructor in `ctor-8bc4f010` again stopped
in the terminal hierarchy with an untyped norm multiply 13 (1372.7 s).
It prepared 51 shells and settled 760 contracts over 238 call edges.
No accepted SSA or artifact. Neither cache codec ran.

In `ym_entry.20270101T021036.failed.log.xz`, call 333 first sees a
different descriptor from 266 and 330. In rounds 2 and 3 all three
read `84c45d58af5d`. The return decision for 333 revises unknown to
scalar float64. The state of 332 now reaches float64[3] and 333 reaches
scalar float64. Replacing the projections of the comprehension and then
rewiring to loop result 353 withdraws the downstream states. The two
subtractions 327 and 329 settle again. The first norm 330, division 331,
cross 332 and second norm 333 remain withdrawn. The extra norm scope 6
has an unknown rank-one input.

The two-vector control with normalization before cross still runs LLVM
and returns 4, 0 and 5 (121.06 s). The smaller source with the active
pair list and midpoint comprehension reproduces the loss. Immediately
after planning the second norm, both inputs to the plane calculation
are vectors but 39 (first norm), 40 (division), 41 (cross) and 42
(second norm) lack states. The observation ends in planning.

Fix `d6dca0eea` on `8bc4f0108`. In
`tests/test_reprojected_call_result.py` the first norm's specialized
return 17 is a known float64 scalar. The publisher accepted the scalar
then skipped it because the extent tuple was empty. Restoring a withdrawn
scalar now requires the exact selected return and a matching single-result
decision. A numerical opcode may still carry the source Call and its
callee edge. Reading only the generic Call opcode missed it.

Restoring that state alone still failed. At the second call the division
queried a proven vector and a proven scalar, then classified the scalar
as an unsettled tensor placeholder. The elementwise check now accepts
the current return transformation when its source and target are the
same callee and caller value as the matching return decision. No new
reduction spelling or assumption about the width of an empty shape.

The base refused at the input to call 42 in 115.48 s. With both repairs
the repro passed in 89.96 s. With `TURING_DEBUG_CALLSITE_ARGUMENTS=norm`
and `TURING_DEBUG_CALL_RESULT_SHAPE=1`, 39 and 42 both receive
float64[3] and return scalar float64. The extended test rejects an
unrelated vector and a mismatched scalar dtype. It passed with
`test_cross_supplies_the_full_norm_input` and
`test_full_norm_preserves_the_nested_return` in 185.95 s. Only those
two controls execute LLVM. The next check is the full
constructor. The whole sorted pair remains unverified in this path.

### Stop 18, the random branch of force_direction (passed in constructor)

In `ctor-d6dca0ee` (938.4 s), `_build_triangle_map` fork 2 has
scalar float64 on 330 and 333 and float64[3] on 331, 332 and 334
after the loop rewrite. The terminal hierarchy gets past norm.
See `ym_entry.20270101T025116.failed.log.xz`, the three attempt
logs and `$s/phi18.log`. No accepted SSA, native artifact, cache codec
execution or interpreter run.

The next refusal is `_refuse_unsettled_host_scalars` on the Phi at
272, consumed by multiply 273. Its other operand 233 is an int64 count.
The test 264 and both data operands of 272 have exact identities.
The normalized centroid 267 is float64[3]. The random call 97 has the
size operand 96 but no result shape. The torque call 102 has the same
problem. The two random calls have distinct source admissions.

Reproduce from Turing with
`py -3.11 -u F:/scratch/codex-youngman-map-loop/random_choice_plain.py`.
The uninstrumented repro stopped on Phi 8 in 36.63 s. The source uses
a float64[3] ProgramABI span for x and the normal extraction sheet and
repository SSA reference.

```python
from src.common.tensors import AbstractTensor
from src.common.tensors.abstraction_methods.random import RANDOM_KIND

def root(x: AbstractTensor, use_random: bool, n: int):
    if use_random:
        direction = AbstractTensor.random_tensor((3,), device="cpu", kind=RANDOM_KIND.PRNG)
    else:
        direction = x
    return direction * n
```

In the observed run (`$s/random_choice.py`, `$s/random-d6.log`),
call 6 retains its static PRNG kind, its signature and the admission
of `src.common.tensors.abstraction_methods.creation.random_tensor` as
`random_source`. The descriptor is absent on 6, then on Phi 8 and
multiply 9. The scalar diagnostic on 8 is downstream of that loss.
Read the size and distribution of the admitted tensor request. Other
requests sharing the canonical operator include scalar and like forms.
Do not assign an assumed dtype to the Phi.

The authored default PRNG draw requests a fresh seed at each invocation
(`abstraction_methods/random.py:831`), expands it with SplitMix64 and
uses Xoroshiro128**. The repository SSA feature
`xoroshiro128ss_fill_double` takes **two initialized words**. The
precompile mapping alone does not supply the seed or establish execution
through this source entry.

Fix `88988f7f0`, `Lower concorded uniform PRNG tensor requests through LLVM`,
on `codex/youngman-prng-paths` from `c5e35fd54`. The reducer now records
declared enum members, including aliases, by canonical definition. The
exact admitted creation callable, PRNG member and size operand supply
the constructor descriptor. The SSA kernel reader follows the result's
own canonical cause to this source request. The observer in
`$s/prng-d1.log` reports float64[3] on 6, 8 and 9.

The LLVM request draws 48 OS bytes or expands the configured module
seed, uses OpenSSL SHA256 and ChaCha20 block zero, then SplitMix64
twice and the repository Xoroshiro128** fill. The host passes an optional
module seed into native execution. There are no Python callouts. This
provision covers the default uniform PRNG, positive fixed counts fitting
i32 and float64. No claim for randn, other algorithms or dynamic shapes.
The existing fill had truncated `s0*5` before rotating. At s0 = 2**63
the authored right shift contributes 320, giving mantissa 1 instead of
0. Keeping the high part of the product fixes that difference.

Run `py -3.11 -m pytest -q tests/test_uniform_prng_constructor.py`.
The baseline stopped at Phi 8. The fixed LLVM join returns [6,-14,22]
on the non-random arm. Fresh draws differ and two calls each at module
seeds 0 and 42 match independent OpenSSL / NumPy exact integer vectors.
This test and the two random feature tests in
`tests/test_llvm_repository_ssa.py` passed in 48.12 s together.

To compare the boundaries, use a fresh output directory for each command.

    py -3.11 -u tools/youngman_prng_attempt.py native OUT_NATIVE
    py -3.11 -u tools/youngman_prng_attempt.py authored OUT_AUTHORED

On this shared Windows host, `$s/prng-n1/metrics.json` records 24.698 s
lowering, 0.946 s auditing and emitting, 1.516 s building. Native LLVM
ran the three-element draw with zero audit findings. The first prepared
call took 4514.3 us. After 50 warmups, the median and p95 of 21 means
of 250 prepared calls were 62.656 and 68.502 us per draw, including the
host invocation. Import time, queueing and SSA snapshot time are excluded.

For the same three-element float64 uniform request with no module seed,
`$s/authored-python-timing.json` records 218.639 us median and 254.119 us
p95 for the uncompiled Python tensor call. The native takeover's median
was 3.49 times faster in these separate runs. The generator-only median
of 142.682 us excludes tensor creation and is a different workload.
These are timing observations only. The authored lowering probe below
isolates the two seed words. A complete compiled timing must include
the draw itself.

The authored seed producer in `$s/prng-a1` reached 39 functions and
stopped in lowering after 49.368 s (58.056 s in the original probe).
The exact With 2851620541232 in phases.log owns
`tempfile.NamedTemporaryFile` in `_disk_timing_entropy`. Source pursuit
includes every arm of get_entropy before the PRNG_SYS.OS_URANDOM
binding is specialized. Resource admission requires enter, exit and
cleanup edges. The producer did not reach a native fill or emit a binary.
There is no runtime ratio. This is the same open resource problem as
evaluate. The full constructor reached stop 19.

#### Authored seed A1, a static enum match selected too late

Fix commit `Select concorded enum match arms before source pursuit` on
`codex/youngman-authored-seed` from `48c85ed8e`. The worklist merged
same-class enum arguments into one lookup context and visited all arms.
For directly called discovered functions the compiler now records the
call span, actual, formal, match, declared member and selected case.
A later unknown or disagreeing call reopens the other demands before
source projection. Resource admission remains unchanged.

`py -3.11 -m pytest -q tests/test_enum_match_pursuit.py` went from one
failure and one pass on the base to two passes in 50.83 s. The selected
case ran natively (11 gives 18) without a Python callout. A second caller
that needs the temporary file still gets the original refusal.

#### Authored seed A2, stored bound method

`py -3.11 -u tools/youngman_prng_attempt.py authored OUT` now reaches
17 functions instead of 39. In `$s/prng-a2` only the OS source is
pursued. After 24.317 s the compiler refuses `CSPRNG.random_bytes_fn`
as a non-whitelisted host callback. The constructor actual is the
authored bound method `ch.keystream`. The receiver and source method
must travel together. No whitelist or Python callback was added. No
authored seed execution time exists for this attempt.

Fix commit `Concord captured source methods with their stored receivers`
on `codex/youngman-authored-seed`, following A1 (`c4d096632`).
Method discovery only retained direct calls. The record's Callable
declaration survived but the defining method and receiver did not.
The pursuit worklist now follows an exact captured method and keeps
the declaration separate from its storage. The method and receiver,
constructor actuals, assignments and field reads are linked in the
identity book. This applies to a single required positional Callable
field with a single proved receiver class and implementation across
the constructions. Unproven callbacks retain their admission checks.

`py -3.11 -m pytest -q tests/test_bound_callable_state.py` failed on
`c4d096632` with the stored callback refusal. It passed in 27.63 s on
the fix. LLVM ran two calls on the same state, giving 18 and 4 for
starting values 4 and -3 with no external slots or audit findings.

#### Authored seed A3, literal bytes in concatenation

The integrated pursuit retry in `$s/prng-a3` got through all 42
structural shells including random_bytes, keystream and _block.
It stopped at 338.413 s in lowering, before emission. In make_csprng
the fold records 11 as `b"key"` and 12 as `b"nonce"`. Host scalar
planning refuses 11 with missing_source_value_class. The literal
writer records the value but omits its bytes class. The bytes Add
rule needs class evidence for both operands. No authored draw
runtime has been measured.

Fix commit `Carry byte literals through concorded sequence concatenation`
after `439acd6a0` (A2). Record the class at the literal writer. Match
the exact ingestion value across the operand scope's recorded fork.
The dispatcher formerly dropped an Add with a constant byte operand
as metadata. Its output descriptor survived with no writer. Keep the
proven bytes Add in its region and carry the literal's exact extent
and resident column type into that region.

`py -3.11 -m pytest -q tests/test_literal_bytes_prefix.py` reproduced
the same refusal on `439acd6a0` in 25.12 s. An intermediate artifact
returned a zero pointer. With the fix the test passed in 54.97 s.
It ran LLVM with zero audit findings and no external slots, returning
the five octets [107, 0, 255, 31, 65] and length 5 for the three-byte
prefix and runtime input [31, 65]. The PRNG attempt now shares the
main attempt's stack watchdog.

#### Authored seed A2b, receiver activation across a selected match

The integrated retry in `$s/prng-a4` hit the stored-callback refusal
again after 64.657 s of lowering. This run did not reach A3. A3 is
verified by its LLVM regression only. The last A2 tightening moved
method activation ahead of physical match projection to permit later
callers to widen the worklist. The activation check still walked both
assignments of `ch`, one in the CHACHA20 arm and one in the default,
so the selected method had no activation receipt at worklist close.
The selected-arm call itself was present exactly once. See the
source-pursuit trace in `$s/traceA-1.log`.

Fix commit `Use concorded match arms when activating captured methods`
after `81e67e542` (A3). Read the same SOURCE_ENUM_MATCH_ARM receipts
when checking receiver assignment and escape during pursuit. A later
caller can still widen the choices until the worklist closes.
`tests/test_bound_callable_state.py::test_selected_arm_alone_supplies_receiver`
failed on that base in 48.62 s. With the fix it passed in 53.62 s.
The selected arm preserves the input while the default would reset
it to zero. LLVM returned 18 and 4 with no external slots or findings.

#### Authored seed A4, type of the first quarter-round Add (open)

`$s/prng-a5` crossed the callback and byte-literal refusals and
prepared all 42 structural shells. It stopped during lowering after
482.146 s at region value 4 in ChaCha20._qr, the first `a + b`.
The static method takes four unannotated parameters. Its eight call
sites in _block index the copy `x = state[:]`. State includes int
literals, a masked counter and little-endian int.from_bytes results.
The planner could not settle a dtype from either the inputs or the
callers. The precise break in the evidence chain remains open.
No artifact or authored runtime. See phases.log, stacks.log,
traceback.txt and metrics.json under that attempt.

Partial fix commit `Check slice writer cycles across calls and preserve copied storage`
on `codex/youngman-slice-writers`, based on `a82675862` including
`d090d41ed` (A2b). The smaller unannotated call on two indexed
arguments returned 14 on LLVM without a loop (`$s/copy-a4-1.log`).
Writing the call's result back into the slice in a loop reproduced
the Add refusal (`$s/copy-a4-loop.log`). Arguments 10 and 12 read
slice 5, whose element type needed the result of call 13 for store 14.
The planner skipped all indexed nodes when proposing element types,
and tried the generic callee without its arguments' types. It now
checks a slice's initial element type against all writers. Trial
callee plans include the bound argument types in the memo key.

The first emitted binary wrote the slice and then read the original
list on exit (11 instead of 17). The alias walk mistook the indexed
slice for a borrowed row in a nested list. The slice's declared
producer kind now keeps the original and copied storage separate.

`tests/test_slice_writer_call.py` initially failed on the base at
the helper Add. The final test reads the copy and the original.
LLVM returned 17, -3 and 36028797018963979 for inputs 3, -7 and
2**54. The original remained 11. No audit findings or external slots.
The regression and `tests/test_unannotated_list_element_dtypes.py::test_int_float_cycle_is_refused_by_name`
passed in 141.50 s on this shared machine.

The integrated retry in `$s/prng-a6` prepared all 42 shells but
stopped again at value 4 of _qr after 2325.445 s of lowering under
load. See phases.log, stacks.log, traceback.txt and metrics.json.
No artifact. The new test covers one scalar return. The authored
caller instead unpacks a tuple into a chain of indexed stores.
Check computed tuple members against the call's actuals and check
that later stores contribute their types to the same storage.

Partial fix commit `Plan computed tuple members with concorded call arguments`
on `codex/youngman-tuple-writers` after `ecc367791`. Changing only
the helper return to `a + b, b` and unpacking it into the two slice
elements reproduced the refusal at Add 2 in combine. The tuple
planner received the argument types but only read them for a bare
formal in the returned tuple. It now plans computed members using
the same per-call trial types as scalar returns. Argument binding
uses the existing expanded callsite edges.

Run `py -3.11 -m pytest -q tests/test_slice_writer_call.py -k tuple`.
It failed on `ecc367791` in 96.14 s and passed in 113.76 s on the
repair under load. LLVM produced the same three hand-checked results
and preserved the original. No audit findings or external slots.
The next check is the authored seed producer, including the byte
decodes that supply the initial state. The tuple regression alone
does not establish a dtype for those decodes.

The retry after `22f8348c2` in `$s/prng-a7` completed structural
preparation of all 42 shells and ABI settlement. It stopped at Add
4 in _qr again after 502.237 s of lowering. No artifact. Read
metrics.json, phases.log, stacks.log and traceback.txt. A separate
scratch observer then misread the lazy planner accessor as a map
while inspecting the exception. Its partial parents.log does not
prove which _block actuals had settled.

#### Authored seed A5, integer from input bytes

`$s/diagwords.py octets` reproduces the Add refusal with no loop,
tuple assignment, or system access. From a bytes parameter n, form
`words = [11, int.from_bytes(n[0:4], "little")]`, copy the list,
then call a two-input Add on the indexed elements. In octets-1.log
the input and slice 5 have a bytes class, call 7 has no dtype,
list 8 and slice 10 supply no type to arguments 12 and 14, and
the helper refuses its first Add. This took 42.24 s including imports.
The _block list uses eight key words from w32 and three nonce words
from this conversion. The isolated repro proves a missing contract
independently of other potential failures on that path.

`$s/byteproducer.py octets` returns just the integer conversion.
octets-direct.log reports external-reference-result at callsite 6
because the native boundary has no recorded result_dtype. The input
ABI is a rank-one int64 span of builtins.bytes. No runtime,
interpreter, CPython callback or OS entropy is involved in this repro.

Partial fix commit `3de23a085`, `Share the static symbol module between extraction and the concordance`
after `22f8348c2`. With TURING_DEBUG_EXTERNAL_REFERENCE=1,
octets-id.log identified call 6 as `int.from_bytes`, classified by
the generic native extension rule as host_system. Its CPython
binding has neither __module__ nor __objclass__. Extraction missed
the __self__ class while STATIC_SYMBOL_DEFINITION recorded it.
Both now use the same declaring module from the concordance.

`tests/test_extraction_contract.py::test_bound_builtin_extraction_agrees_with_static_symbol_definition`
failed on the base in 3.10 s and passed in 5.61 s. Two bound
classmethods and two instance methods agree with their symbol rows.
math.sin and os.urandom retain their native extension classification.

The isolated retry in octets-id-fix.log reports no external calls.
Only the slice is in a region. Final concordance correctly refuses
output 6 because the entry Ret returns nothing. The integer conversion
still needs an implementation. No artifact or timing. OS entropy is
a separate system operation. The installed turing-system-v1 adapter
supports scalar and UTF-8 results for C and Fortran. Arbitrary bytes
must retain their binary values. The LLVM takeover measured earlier
calls the OS from its native seed provider directly.

Fix commit `7b2fd0759`, `Lower concorded integer byte conversions through shared SSA`
on `codex/youngman-integer-bytes` after `c29112053`. The builtin
identities had no sequence query or writer. The compiler now binds
the extracted callable and its exact operands in SOURCE_INTEGER_OCTETS.
The same receipt supplies the integer class, range and live-byte read
or the fresh bytes class, storage extent and writer. A constant slice
limit bounds storage even on a caller span, while actual length controls
the read. The return audit checks the writer's own receiver, source
class and specialization before transferring ownership to the public ABI.

Run `py -3.11 -m pytest -q tests/test_integer_octets.py`. On the base
the conversion results were absent at Ret. All three tests passed in
118.09 s in `$s/bytes-4.log`. LLVM ran empty and clipped reads, a
four-byte round trip checked by direction, eight-byte unsigned maximum,
signed minimum and both byte orders for reads. Little-endian writes
returned [3, 0, 0, 0] and [4, 3, 2, 255]. Zero audit findings and no
Python callouts. The reader is limited to eight live octets. The writer
uses a static length. Order and signedness must be known at compile time.

The integrated retry is `$s/prng-a8`. The two remaining external
operations on this path are OS entropy through the shell and SHA-256
through the native library. A timing for either operation, or for the
seed alone, is insufficient for the full three-element request.

#### Authored seed A6, system entropy and linked bytes

Fix commit `91f9e0a18`, `Route LLVM binary entropy results through the declared system shell`
after `7b2fd0759`. On that base, all three cases in
`tests/test_llvm_shell_entropy.py` failed. A runtime-length
`os.urandom(n)` had no binary result contract. The native takeover
also obtained its own OS entropy without using the shell gate.
Both now require the authorized native process shell. The ordered
external call reserves a resident column and checks status before
the bytes can be consumed. The SSA result retains the heap owner and
element dtype, separately from the pointer. No CPython callback.

The linked repro in `$s/entropy-link-obs-2.log` showed the late bytes
class at result 1 of acquire. The folded slice selector 4 left subscript
5 classified both as a scalar load and as a sequence arena. The existing
slice fixed point now projects the resolved base's class and layout with
the exact selector and call result evidence. The audit remains strict.

Run `py -3.11 -m pytest -q tests/test_llvm_shell_entropy.py
tests/test_uniform_prng_constructor.py::test_uniform_prng_constructor_at_join`.
The profile rejection and the native PRNG join passed in entropy-check-1.
After the ownership and slice repairs the runtime-sized and linked tests
passed separately in 31.67 and 42.23 s. LLVM handled 0, 48, 513, refused
-1, then handled 8. The linked case compared a word against the same four
returned octets with hand-computed weights at lengths 4, 48, 513.
Direct public return of OS-owned bytes is outside this receipt.

The integrated retry `$s/prng-a8` with the integer repairs stopped after
495.643 s at Add 4 in _qr. Its parents.log shows list 170, copy 171,
and reads 172–175 all int64. Call 176 binds them to formals 0–3. None
of these formals had a dtype. The next check is that linked argument
transfer. The independent digest test on the base also refuses its first
indexed read from hashlib.sha256(data).digest().

#### Authored seed A7, indexed actuals known only during linked settlement

Fix commit `d7338c52d`, `Carry settled indexed scalar types over concorded call arguments`
after `91f9e0a18`. A method builds a list with a record field, copies
it and passes two reads to a static method which returns (a+b, b) to
the same two positions in a loop. The first Add lost both argument
types in `$s/mix-static-red.log`. The early callsite plans in
obs-mix-2 have no answer even when recomputed. In obs-mix-3, during
ABI rounds 1 and 2 the writer-checked scalar planner proves int64 for
15 and 17 while the tensor descriptor and ABI query both return None.
The extra observer after refusal then tried to read a closed book.

Settlement now reads the current round's scalar plan on the full graph,
including its function table. It cites the exact formal's CALL_EDGE and
the actual's dtype producer cells. It leaves declared storage intact.
Run `py -3.11 -m pytest -q tests/test_linked_indexed_actual.py`. LLVM
ran 11 + 2*n for 3, -7 and 2**54 in the passing test (56.51 s).
Zero audit findings or external slots. The next integrated check is
`$s/prng-a9` at _qr. The digest operation is still independent.

#### Authored seed A8, directly consumed SHA-256 handle

Fix commit `17aeab9eb`, `Concord direct SHA-256 receivers and lower their binary results to OpenSSL`
after `d7338c52d`. The reduced digest in `$s/digest-red.log` had no
settled dtype for its first returned byte. The descriptor alone does
not identify the constructor. The extraction policy now qualifies
the native method by its exact receiver factory, including in the
decision cache. SOURCE_DIRECT_NATIVE_RECEIVER records the constructor,
method and argument spans and both static symbols. Only an immediately
consumed fresh receiver uses the OpenSSL one-shot call. It shares
the native library loader with the existing PRNG takeover.

Run `py -3.11 -m pytest -q tests/test_llvm_hashlib_digest.py`.
All three passed in 84.91 s. LLVM executed the installed OpenSSL
adapter with no Python callouts and returned all 32 checked bytes for
abc and the empty input. An authored class with the same spellings
returned 42, and the policy excluded the free and wrong-factory
descriptors. No claim about saved or updated hash objects.

`$s/prng-n2/metrics.json` retimes the native three-float64 draw
after the shell gate and shared loader. Build 36.524 s, first call
5780.2 us, then 50 warmups and 21 batches of 250 prepared invocations.
Per draw the median of batch means was 70.5988 us, mean 76.9240 us
and p95 89.3668 us. Zero concordance findings and no Python callouts.
This is the native takeover. See the separate retry `$s/prng-a9`
for the authored seed producer.

#### Authored seed A9, relative bounds for the key word slice

The prior retry `$s/prng-a9` passed _qr settlement and reached
whole-object SSA. In all eight w32 specializations, the incoming slice
to int.from_bytes lacked the required column contract. See phases.log,
stacks.log, traceback.txt and metrics.json. Lowering stopped in 622.752 s.
The benchmark had no native execution result.

The reduced test `test_word_interval_in_copied_list` uses the same
`data[4*i:4*i+4]` with a runtime index. On `58036675d` the decoder
uses its full eight-byte guard as a width and sends uint64 to the
int64 list append. The guard does not prove the slice length.

Fix commit `e38e5718`, `Prove relative byte slice bounds through concorded expressions`. Settle the decoder recipe after the
numeric formal classes. Prove the two occurrences of 4*i using the
existing pure expression comparison with exact operator, parameter
and operand cells. Use the proven four-byte limit for both the slice
and the decoded range [0, 4294967295]. Keep the actual clipped
length at runtime. The next integrated checks are the seed producer
and the full draw with source pursuit enabled for random_tensor.

Run `py -3.11 -m pytest -q tests/test_word_interval.py
tests/test_integer_octets.py`. All four passed in 162.38 s.
LLVM ran the runtime-indexed list case for full, high-bit, clipped
and empty slices, with the hand-computed sums, zero findings and
no Python callouts.

#### Authored seed A10, ordered generator bytes join

Fix commit `1af067b02`, `Lower generator byte joins through ordered resident extension` after `e38e5718`.
The baseline fixture with a two-item range refused Indexed 25 after
the generator join. Its independent bytearray.extend of returned bytes
already passed. In join-obs-1.log the join has its exact builtin
extraction and generator operands, but the yielded to_bytes on an
int constructor expression lacks a class. Resolve the declared builtin
descriptor on that receiver and admit each yield as ordered extend
on the join's own buffer.

The first corrected graph reached final audit. A replayed loop-body
Load lost rank 0 when it was freshened. Reuse the shared predicate for
present physical fields. The next artifact ran but the nonzero range
exposed the latch advancing from the element instead of the position.
An indexed result now takes a separate SSA version when it aliases
its own selector.

Run `py -3.11 -m pytest -q tests/test_bytes_gen_join.py`.
The final ordered test in join-ordered-4.log passed in 44.89 s and
checked two native inputs and octets across both chunks. Zero audit
findings and no external slots. The ordinary extend case passed in
join-ordered-1.log. The next integrated check enables pursuit of
the actual creation.random_tensor definition with the canonical
random_source key. Its first policy-only attempt `$s/prng-full-1`
stopped in 28.819 s with an untyped tensor primitive at value 2.

#### Full authored draw, enum member in the keyword mapping (open)

Run `py -3.11 -u tools/youngman_prng_attempt.py authored_full OUT`.
The benchmark uses the public tensor call and an explicit source reference
for the exact creation.random_tensor implementation. It requires a
three-element native float64 result and refuses the native seed takeover.
The original seed-only case is still available as authored.

The reference probe `$s/prng-full-ref` linked the actual creation function
and discovered random_generator. It stopped in the reducer after 34.273 s
at the assignment to kwargs['kind']. The enum member is a static Python
reference, which the existing indexed writer cannot store. See phases.log
and traceback.txt. The stop preceded the first watchdog stack sample.
The scratch regression `test_enum_mapping.py` reproduces that refusal
with a conditional write to a small dictionary in 31.77 s. The next
step is to specialize the map when the exact signature and call prove
its full keyword pack. Unresolved packs still go through runtime lowering.

Fix commit `19d8e4466`, `Specialize proven keyword membership during source pursuit`.
The source pursuit worklist ties the membership guard to its own call
and variadic formal and records every preserving operation on the map.
A copy, a pop of another literal key, and a default for another literal
key leave the tested key unchanged. Disagreeing call packs keep the
general function. Values are still passed as authored.

Run `py -3.11 -m pytest -q tests/test_keyword_presence.py`. The first
test failed by reducing the dead static enum store before the fix.
Both tests passed in 66.03 s after it. They check the source reduction
and the fallback pursuit at the compilation-unit plan. They do not emit
a backend artifact.

The integrated retry `$s/prng-full-closed1` cleared the enum store
and extracted the 86 function graphs. It stopped at 167.477 s at the
`with _CreationTapeCtx` in the actual tensor constructor. The
With node 2993229070288 lacks a concorded resource entry, exit and
cleanup topology. See phases.log, stacks.log and traceback.txt.
No LLVM artifact ran and keyword forwarding remains unverified.

The separate seed retry `$s/prng-a10` still refused all eight w32
specializations. The reduced `$s/test_linked_word.py` reproduces
the refusal with a bytes field passed to a nested word helper.
The read had a resident octet column but lacked its semantic class
before the formal and slice were specialized. A scratch repair
restores the four-byte recipe in the reduced case, then finds
two competing length and capacity bindings on the one call frame.
Fix commit `78dcdfe4`, `Carry linked byte columns and extents through native frames`.
Publish the exact bytes field class from its declaration at the GetAttr
that already has the bytes layout. The caller class supplies the exact
formal class, and the existing slice rule gives that formal a read-only
bytes column. Bind the sequence's extent cells in the late frame pass
once their data identity is agreed. Allocate LLVM root frame slots before
initializing those public extents.

Run `py -3.11 -m pytest -q tests/test_linked_word.py`. The baseline
refused the decode. The repair passed in 37.17 s on two hand-computed
inputs with zero audit findings and no external slots. The repeat on
the integrated seed uses `$s/prng-a11`. The final linked test and
direct from_bytes slice test passed together in 37.52 s.

The integrated seed retry a11 passed the w32 failures. After 210.405 s
it refused a structural disagreement in ChaCha20.nonce. Both views have
one int64 octet column. One has a fixed capacity and the other carries
a dynamic heap owner. Read phases.log, stacks.log and traceback.txt.
No artifact ran. The next seed repro isolates the sliced digest field.

#### Full authored draw, defaults for absent keyword pops

Fix commit `e273c960a`, `Project literal defaults from proven absent keyword pops`
after `78dcdfe4`. A proved-absent key permits using the original pop's
literal default when the intervening operations preserve that key.
The assignment still owns the value and carries both the call proof
and the authored default span. The builtin bool around a boolean
default preserves the literal. A shadowed callable, a prior write or
a supplied extra keyword keeps the authored pop.

Run `py -3.11 -m pytest -q tests/test_keyword_pop.py`. The same focused
assertion failed on the base with no literal for the enabled actual.
All three checks passed after the repair in 28.25 s at the
compilation-unit plan. False and None reach the ordinary call binding
with their exact identities. The next full-draw stop remains resource
entry, exit and cleanup for the class context.

#### Full authored draw, implicit class context methods

Fix commit `d74615f5d`, `Concord exact class contexts through existing protected cleanup`.
The focused fixture imports the same _CreationTapeCtx under an alias.
On the base it refuses its With with missing native resource topology.
Source discovery reached the constructor but found no ordinary Call
for the implicit entry and exit methods.

Admit the exact class and method declarations and use the existing
context inliner and exception control. The constructor is evaluated
once before protected execution. The exit may not observe the exception
parameters or suppress an exception in this path. Both those cases
retain the general resource demand.

Run `py -3.11 -m pytest -q tests/test_class_context_ingestion.py`.
All three tests passed in 71.53 s at the compilation-unit plan.
This does not establish a native timing. The next attempt of the full
draw is `$s/prng-full-context1`.

#### Full authored draw, value-pattern routing (open)

The context retry cleared resource admission and stopped after 336.425 s
partitioning make_csprng. In the instrumented repeat
`$s/prng-full-partition1/partition.log`, node 22 is the MatchValue for
`case CSPRNG_ALGO.CHACHA20`. Its GetAttr operand and case owner survive,
but the pattern itself entered the executable list and has no activity
binding. The no-artifact refusal is recorded in both attempts. Removing
the pattern from numerical scheduling cannot replace an unresolved
match's branch semantics.

#### Authored seed, nested digest slice ownership (open)

`$s/test_linked_nonce_slice.py::test_bound_nonce_slice` reproduces the
integrated nonce ownership disagreement with one exact projected
bound-method capture. The observer in `$s/bound-nonce-base2.log` identifies
the constructor formal as dynamic and the reader's same field as fixed.
The field aliases need to settle after the outer capture is bound.

The uncommitted experiment is saved at
`$s/bound-nonce-owner-experiment.patch` and was removed from the checkout.
Joining the aliases moved past the capacity disagreement. Subsequent
frame settlement tried to use the same stored value as opaque_ref and
int64 at separate calls. The schema observer sees the original callable
contract and a later record projection. The late merge alone did not
repair the call binding. No reduced native result or integrated timing
has been verified for this stop.

### Stop 19, the nested centroid row index (open)

On `88988f7f0` the unmodified float64 constructor progressed through
structural preparation of all 51 shells and stopped in stage 9 after
1207.6 s. See `$s/ctor-88988f7f/{phases.log,stacks.log,traceback.txt}`.
The terminal hierarchy refused input 2, bitmask, in
`_centroids_to_tensor`. No SSA was accepted, no constructor binary ran
and the declared pickle cache callouts were not executed.

From this checkout run
`py -3.11 -u F:/scratch/codex-youngman-map-loop/centroid_method.py`.
This diagnostic reads the original method from the algorithm file. A
producer appends a range index and float64[3] input as one tuple, then
returns the list to that method. It reproduces the exact refusal in
23.00 s of lowering (`$s/centroid-method-88988f7f.log`). In producer
copy 1, input 0 has integer class, input 2 has shape [3], tuple 5 is
appended at 6. In the consumer the comprehension 23 binds bitmask 1
and the separate nested For 12 binds bitmask 2 and x/y/z 5/6/7. The
indexed store 29 reads 2. Both index descriptors are missing. The two
same-spelled targets are distinct and must stay distinct.

`_project_appended_tuple_classes` reads a local list's mutations and
requires flat names for a direct tuple target. The actual list is
returned across a call, and the store loop has a nested target. The
formal enumerate projector also requires an enumerate call. Next trace
the member proofs from the returned list through actual/formal binding
to each projection path, checking aliasing and all writes before using
them. Do not assign an integer based on the name or index use.

Geometry regression on the same commit, `$s/geo-88988f7f`, emitted and
ran LLVM in 260.1 s. The independent replay in
`$s/geo-88988f7f-verify.log` matched all five outputs exactly, including
dtype and shape, with no Python callouts.

## Other lanes

- The dual-IR lane (YoungMan through dual IR to Nodus rows, on the Meowdoku
  graph) skips the native compiler.  As of 2026-12-31, on compiler commit
  4fb93bfd:
  - the constructor's dual IR is captured for all 8 configurations (4
    geometries × float64 and float32), under
    `F:/scratch/youngman-dual-ir/4fb93bfd/`;
  - Before the native regex work, `evaluate` stopped in every configuration inside Python's regex parser
    (`re/_parser.py`, a `merged_object_write` on `state.flags`).  That stop
    was passed by the standard sphere sheet below. The other seven
    configurations have not been rerun. The owner's ranking for
    `re`: compile it once; failing that, switch each use to the backend's
    own regex; an executable call (an `exec()` row in Nodus) is the last
    resort;
  - remeasured tetrahedron float64 at `f26b076a` (746.9 s, directory
    `evaluate-f26b076a`). The lexical reducer sees an IfExp selecting
    `State()` or the incoming parameter. `state.flags = flags` needs
    that object's storage. The default is declared but there is no
    complete caller binding inventory at this point. Python 3.11's
    `re/_compiler.py` line 745 calls `_parser.parse(p, flags)`. Its
    omission alone cannot establish the value for all calls. Both commands
    below reproduce the refusal through the public entry. Neither emits
    dual IR or runs any regex implementation.

        py -3.11 -u $s/observe_regex.py evaluate $s/evaluate-retry
        py -3.11 -u $s/observe_regex.py $s/parser_state.py

  - the plan for writing dual IR as Nodus rows, with the owner's D1–D3
    answers, is `F:/scratch/youngman-dual-ir/DUAL_IR_TO_NODUS_PLAN_2026-12-30.md`.
    Neither the writer nor the audit of what Python constructs become once
    lowered is built yet;
  - the Meowdoku graph's dynamic registry has landed and is configured.  It
    runs after nodus-messenger and the Meowdoku server are restarted and
    Apache is reloaded (the owner's restarts).
- Codex's YoungMan LLVM-callout work landed as 181f0e86.  Not carried, on
  purpose: `compiler_source_expression_cuts.py`, an opt-in runtime that execs
  an edited authored method and rebinds it on its class (beside the
  compiler's activation path).  It is kept on `claude/youngman-codex-carry`.

## How the sphere entry reaches regex (original investigation)

YoungMan contains no regex call. The sphere entry leaves both
`compute_vertex_normals` and `gradient_normals` false. The source walk
still discovers `Autograd.grad` at the guarded call in
`young_man_algorithm.py:1335`, then `GradTape` in `autograd.py`.
The class uses `re.compile` for optional label exclusions (line 248).
`required_cache` uses `re.escape` and `re.search` on backward-rule source
to distinguish references to values from references to their shapes
(line 753). The discovery log in `evaluate-f26b076a` shows these at
work items 222, 457, 538, 631 and 630. Discovery alone says nothing
about which calls run. The sphere entry has never produced a mesh here.

On `d62887dc2`, Windows Python 3.11.7, all probes used
`lower_ast_source_to_ssa`. The normal contract allows a Python host
and explicitly pursues the Python regex implementation by rule
`stdlib-re-module-is-real-program`. With that contract, an entry returning
only `re.compile("ab")` reached the same `parse` refusal on `state.flags`
in 60.6 s (`re-default-compile`). No SSA or executable. The short
`parser_state.py` repro above isolates the selected object's storage.

For diagnosis only, `re-text.yaml` in scratch gives the three identities
explicit `cpython-c-api` boundaries ahead of that rule. It declares
Unicode code point arguments, opaque pattern and match results, and a
UTF-8 sequence result for escape. The installed contract is unchanged.
The remaining declarations match the original after resolving the
sheet's relative roots. The scratch sheet points at the measured
checkout. To reproduce on a different tree, regenerate the scratch
sheets from that Turing root with `py -3.11 $s/re_contract.py` followed
by `py -3.11 $s/re_text_contract.py`. For these commands set
`$s = 'F:/scratch/codex-youngman-map-loop'`. Use fresh output tags and
run one compiler at a time.

    py -3.11 -u $s/re_test.py retry-original default compile
    py -3.11 -u $s/re_test.py retry-literal re-text compile
    py -3.11 -u $s/re_test.py retry-parameter re-text compile_arg
    py -3.11 -u $s/re_test.py retry-search re-text search
    py -3.11 -u $s/re_test.py retry-escape re-text escape
    py -3.11 -u $s/re_test.py retry-sphere re-text evaluate

Both `re.compile("ab")` and `re.compile(p)` with `p: str` and input
`"ab"` reached SSA and Fortran emission. Neither built. The shell
interface declares a scalar `a0_length`. The Fortran call passes the
rank-one length storage for sequence 0. See `re-text-compile` and
`re-text-argument`. In the literal case the concordance's
`GlyphComponent.glyph_tokens` also match the two emitted negative
integers. The CPython text adapter expects code points 97 and 98.
The rank error comes first, so this second disagreement was observed
in the records only. No regex callout ran.

An earlier contract without text argument declarations
(`re-host-compile`) built an executable that exited zero. Its Fortran
contained `! UNSUPPORTED Call` and returned zero. Exclude it from
coverage and check `emitted.complete` before building.

Two other isolated callout probes used the same text declarations.
`re.escape("a.b")` stopped in SSA lowering. The result at value 1
had no resident sequence status cell (`re-host-escape`). A search
for the parameter `foo` in `"foo + 1"` reached a Fortran shortfall
on `NoneValue` in the probe's `is not None` check (`re-host-search`).
Autograd uses a truth test. The comparison shortfall describes the
probe alone.

### Sphere with the three diagnostic boundaries (open)

The full tetrahedron float64 constructor plus `evaluate` entry in
`evaluate-re-watch` is the same source as `evaluate-f26b076a`. All three
regex calls were declared boundaries. Turing extracted 144/144 lexical
graphs, then refused two resource scopes in
`exception_graph.finalize_resource_admission_demands`
(`MissingResourceControlTopology`, 485.0 s including finalization).
No accepted SSA, binary, mesh, or runtime calls. An earlier process
(`evaluate-re-text`) exited mid-stack-dump without a Python exception.
The completed retry used the repository attempt's thread watchdog.

Join `native_exception_control_gap` to `source_resource_admission_demand`
by the exact `ingestion_value` in the failed identity log. Both gaps
need entry, exit and cleanup edges.

- `Autograd.grad`, `autograd.py:1310–1311`, ingestion node
  `2766860874128`. The factory is selected into `backward_context`
  from `nullcontext()` or `self.no_grad()`. For `with backward_context`
  the demand records `(None, None, ())` and reports
  `missing_canonical_call_identity`. The direct-call reader only
  handles an `ast.Call` at the context expression.
- `_disk_timing_entropy`, `abstraction_methods/random.py:222`, ingestion
  node `2766858256976`. The demand has the call for
  `tempfile.NamedTemporaryFile(delete=True)` and its keyword input.
  The callable proof is missing (`missing_callable_identity`). The
  source walk found `Random.set_seed`, `_reset_gen`, `random_generator`,
  `make_csprng`, `get_entropy` and the disk helper. It did not run them.

The later `native-evaluate-first` book shows where that path begins.
The sole constructor call (entry 5) omits `jitter_seed`. The held default
is `None`. The sole canonical write is constructor receiver 9, formal 4.
The constructed object reaches `evaluate` via entry call 23 and then
`tile_grid` via call 17. Its observed field value 28 is the explicit
keyword actual at call 49 for `generate_jitter` formal 0. The other
authored setter, `enable_jitter`, is absent from this closure.

In `generate_jitter` If 109 owns call 108 to `Random.set_seed` under
test 107 (`jitter_seed is not None`, literal 106). That call is the only
edge from this entry into the Python random module in the failed book.
The three independent tensor PRNG calls on lines 515–517 still run in
the authored body. The seed guard controls only the seed change.

Fix commit `f4441cc27` on `codex/youngman-none-field-proof` repairs a loss in
`post_receiver_field_transfers`. The literal reader already distinguishes
`(None, proof)` from `(None, ())`. The writer discarded both. It now
requires proof and posts the original value using the existing read,
field, alias, default and call evidence. Run
`py -3.11 -m pytest -q tests/test_none_field_transfer.py`. On `c36ef3e50`
the read returned `MISSING` (37.00 s). On the fixed checkout (base
`17873bfa8`, which includes `c36ef3e50`) the test passed in 32.26 s.
It inspects a public-entry unit plan. Both calls omit one default. An
unknown input and two disagreeing actuals remain unproved.

The next gap is the timing of source demand. Field transfer normally
runs in deployment planning, after resource admission. The failed sphere
has a pursuit activation for the disk helper. The field fix alone does
not reconsider that activation or admit the resource. No sphere rerun
or backend execution is claimed for this change.

These are separate from the constructor's map-cache scopes at stop 7.
Check the concorded control activity and caller bindings for the
actual entry before admitting these demands. Any live scope needs the
factory identity and all three control edges. No installed rule or
refusal was changed by this experiment.

The stock contract reproduces both gaps in 25.1 s without any regex
or tensor code. Run `py -3.11 -u $s/scope_probe.py retry-scopes`.
The source in `re_scopes.py` selects a `nullcontext` into a local,
uses `with` on that name, then uses `with` on a direct
`tempfile.NamedTemporaryFile(delete=True)` call. Both gap reasons and
both resource demand shapes match the full program in the
`re-scopes` identity log. The probe stops during lowering.

### External factory identity (2026-12-31, control still open)

The later native sphere attempt below has the same factory gap. Its
`source_resource_admission_demand` for `_disk_timing_entropy` retains
the exact ingestion call `2477880887520` with `kw:delete` and no
receiver. That call already owns the `source_extraction_identity` for
`tempfile.NamedTemporaryFile`. The resolver looked only for a local
callable with a function address and a receiver. It lost the proof when
the external factory had neither.

In fix `a25c2adfd` on `codex/youngman-tempfile-resource`,
`require_callable` follows the demand's exact source to its extraction
cell for receiverless calls.
The control gap cites that cell directly. Local bound methods still
require their address and receiver.

Run `py -3.11 -m pytest -q tests/test_external_resource_evidence.py`.
The aliased import failed on `c36ef3e5` in 28.46 s with the extra
`missing_callable_identity`. It passed in 25.53 s after the repair.
The remaining refusal is exactly `resource_enter`, `resource_exit`,
`cleanup`. The existing broker opens a supplied path and flushes the
stream. It has no declared temporary creation, delete-on-close or
descriptor sync operation. The probe stops before emission. It ran no
file operation from the source program, callout or sphere computation.
The integrated sphere retry on `7dbb9e51e` confirmed these three missing
operations and no missing factory identity.

## Native regex and the next sphere stop (2026-12-31)

The owner selected vendored PCRE2 and a native import boundary. The
definition receipts for `re.compile`, `re.search`, `re.match`,
`re.fullmatch` and `re.escape` now select `turing-pcre2-v1` in the C/Fortran
shell. Other definitions retain their own extraction decisions. Earlier
CPython experiments above are historical. The new rule makes no Python
regex callout. See [the exact upstream source](../src/compiler/vendor/PCRE2.md).
The Nodus `re` row in `c9daa27d` uses this same source. Its caller provides
record count and width in one writable tensor. The direct MSVC test with
AddressSanitizer passed without a graph or house.

The standalone regression is `py -3.11 -m pytest -q tests/test_native_regex.py`.
On base `ebc6629a7` the extraction test finds `ingest_python` and the
execution test fails on `parse: state.flags` (`merged_object_write`, 43.79 s).
The composite escape/search regression on that base stops at the same
write in 49.39 s.
The native branch passes both tests in 39.58 s. The executable checks
`\bfoo\b(?!\.shape)` on a match after an excluded occurrence, a miss,
a Unicode word boundary and a subject containing NUL. Expected branch
results by hand are 17, 6, 6, 17. No Python callout or Python DLL.
Source literal glyph tokens are identities. The external call retains
the exact `source_glyph_sequence` cell and checks the literal against its
glyphs before projecting UTF-8 bytes. A resident string parameter already
has a UTF-8 column and its live count is the first cell of its length
address. Only the declared nullable match handle uses zero for absence.

Fix commit `09c4f94c` on `codex/youngman-native-regex` introduced
`tests/test_native_regex.py`.
The initial `re.escape` repro lacked a status cell. Once a writable
sequence existed, comparing its whole status arena to 1 caused a
span/scalar refusal. The next probe showed the descriptor still at
sequence 2 after the result was versioned to 2305843010213693987.
Carry the source result sequence id on the call and load the int32
status from its address. The shell initializes capacity from the bound
columns. An external result returned directly needs output storage only.
The native binary returned the four cells 97, 92, 46, 98 for
`re.escape("a.b")`. Feeding the result to search distinguished
`xa.by` from `xaXby`. A standalone `re.compile(p)` for input `ab`
also ran and returned a nonzero, launch-local opaque handle. That
does not establish that a call on the pattern object works.

All three native regex tests and
`tests/test_fortran_c_shell.py::test_c_shell_harness_feeds_a_str_entry_formal_as_its_utf8_sequence`
passed together in 108.45 s. The binary checks used the C shell and
gfortran, with no CPython regex call. PCRE2 syntax, Unicode properties,
and option semantics can differ from Python. This is a subset of the
module, with no LLVM regex execution receipt.

### Two follow-up regex stops (open on 09c4f94c)

Reproduce separately from the Turing root using system Python 3.11.
Use `$s = 'F:/scratch/codex-youngman-map-loop'` and fresh output tags.
Both probes use the public entry and the standard extraction sheet.
The examples below are compiler repros. The sphere attempt above is
the algorithm receipt.

1. `py -3.11 -u $s/pc_exec.py <tag> default joined` in
   `pc-joined-fresh` (17.9 s). The entry takes `param: str, body: str`
   and uses the exact `if not re.search(rf"\b{re.escape(param)}\b(?!\.shape)", body)`
   from `autograd.py:753`. Both functions have a
   `source_extraction_identity`. The `source_glyph_sequence` for value 6
   records component 5 with operand 4, projection `scalar` and no
   `formatted_sequence_value_id`. The resident materializer correctly
   refuses it. Preserve the native result's text class and its UTF-8
   storage proof through formatted string composition. A glyph id and
   a UTF-8 byte are different representations.

   **Fixed for the joined probe** in `c51384477`
   on `codex/youngman-native-text-glyphs` (base `c36ef3e5`). The native
   result class publisher had only admitted float64. The declared
   `utf8_sequence` result now supplies `builtins.str` and the default
   interpolation keeps the actual result sequence. Canonical literal
   cells travel with the recipe across graph forks. The resident
   materializer checks the literals against their glyphs before writing
   bytes, then the native consumer reads the joined column and live length.
   Mixed token and byte recipes remain unsupported.

   `tests/test_native_regex.py::test_joined_native_text_keeps_its_utf8_producer`
   failed on the base at component 5 in 34.07 s. It passed in 62.82 s
   with five Fortran/C shell runs using native PCRE2 and no Python callout,
   including a literal dot, a Unicode parameter and refusal of `foo.shape`
   alone. The separate `glyph-02` probe returned 17 for `foo.shape + foo`.
   `test_native_regex_search_executes` passed in 52.66 s with the literal
   argument's book-backed token proof. The existing
   `test_string_slice_and_len_formatting_have_exact_resident_producers`
   passed its planning check in 18.65 s. The next independent regex stop
   is the compiled-pattern method below.
   This probe does not exercise the sphere's resource scopes.
2. `py -3.11 -u $s/pc_exec.py <tag> default method` in
   `pc-method-fresh` (17.5 s). The entry takes `p: str, subject: str`,
   assigns `rx = re.compile(p)`, then tests `if rx.search(subject)`.
   Only `re.compile` has a regex extraction identity. The call at value
   4 reaches final concordance with no dtype and only its execution
   receipt. Preserve the declared result class and bind its method
   through the receiver's concordance cells. A bare method spelling
   is insufficient. The current shell releases handles after a launch.
   A pattern saved on a tape across launches needs an ownership contract.

The original probes stopped before execution. The joined probe now runs
natively. The bound pattern method and cross-launch ownership are open.
The latest full attempt below retains only the temporary-file scope.

Full sphere, `$s/native-evaluate-first` under
`F:/scratch/codex-youngman-map-loop`. Run
`py -3.11 -u $s/re_test.py <fresh-tag> default evaluate` from Turing.
The source is the previous sphere entry. With the new extraction rules
the log records compile, search and escape as declared boundaries, then
144/144 lexical graphs. No descent into the Python regex parser.
At 545.8 s `MissingResourceControlTopology` refused both scopes before
SSA completion. No sphere binary, callout execution or reverse pass.

The failed identity log `regex_probe.20261231T191148.failed.log.xz`
joins each `native_exception_control_gap` to its
`source_resource_admission_demand` via the same `ingestion_value`.
The two causes reproduced by `scope_probe.py` above are still open.

* `2477901749488` in `Autograd.grad` lacks the canonical call of the
  selected context manager behind `with backward_context`.
* `2477880887904` in `_disk_timing_entropy` lacks the callable identity
  for `tempfile.NamedTemporaryFile(delete=True)`.

Recover the factories from their concorded bindings and preserve entry,
exit and cleanup. The full attempt ran with the new declarations before
the emission work, so it verifies source pursuit only.

### Selected generator context in Autograd.grad

Fix commit `323151ccf` on `codex/youngman-selected-context`
(base `c36ef3e50`). The sphere's
`2477901749488` is an authored `With` on a local name. Its two calls
were known after pursuit. The earlier context inliner only saw a name,
and later resource admission asked that name for a single call identity.
The repro under `F:/scratch/codex-selected-context/base` records the same
missing canonical call at `2420953837344`.

The post-pursuit pass now joins the adjacent, single-use assignment and
scope. It accepts the actual `contextlib.nullcontext` and simple
`@contextmanager` generators held by `source_definition_concordance`.
The `source_resource_conversion` row derives from the original scope,
binding, predicate, use, factory calls and generator source. A saved truth
value selects entry and cleanup around one body. The generator's depth
increment and finally decrement go through ordinary exception ingestion.
Escaping bindings, unproved calls and suppressing managers keep their scope.

Run `py -3.11 -m pytest -q tests/test_selected_context_ingestion.py`.
The test aliases the imports and changes the original predicate in the
body. On the base it stopped at `MissingResourceControlTopology`
(31.88 s). The fixed source reached a unit plan (22.40 s). No backend
artifact or callout ran.

The integrated attempt at `fc63cc235` in `eval-fc63cc23` still refused
`Autograd.grad` at ingestion value `2095169020368`. The earlier test
called the manager directly on the imported instance. In the actual
method, pursuit retains both the declaring class and the watched
instance for `self`. The two receivers resolve to the same method.
The context check looked for a descriptor on their alternatives
container, so it produced no `source_resource_conversion`.

Fix commit `34d261fc3` on `codex/youngman-selected-context`
checks the descriptor on each candidate's class. All must identify the
held method. A missing or different descriptor leaves admission pending.
The test in `tests/test_selected_context_ingestion.py` now also follows
`AbstractTensor.autograd.grad` through the installed extraction contract
and checks the conversion and guarded cleanup on its real method body.
On `fc63cc235` the watched case found zero conversions (15.34 s). On
the fixed branch the watched case and the descriptor exclusion passed
in 8.90 s. The observer stops after pursuit. No backend or callout ran
in these tests.

### Integrated sphere retry on 7dbb9e51e

`py -3.11 -u $s/re_test.py eval-7dbb9e51 default evaluate` reached
144/144 lexical graphs and numeric call contracts. At 335.7 s,
`MissingResourceControlTopology` named one scope. The identity log
`regex_probe.20261231T205825.failed.log.xz` records the conversion of
`Autograd.grad` body 10. Its sole remaining resource demand is
`_disk_timing_entropy` value 2650869620144. The factory has its identity,
and the missing operations are resource_enter, resource_exit and cleanup.
This is a source admission result. No SSA, native artifact or mesh ran.

The entry omits jitter_seed. The default None reaches the constructor
field write 334. The source path is evaluate 23, tile_grid 17, field
read 28, generate_jitter 49 and the guard at 109 comparing the formal
with None (106). Call 108 in its body is the only incoming call to
Random.set_seed from outside that subgraph. Ordinary random_tensor draws
elsewhere are separate. The resource check runs before the planner
specializes this guard. In the earlier full book, removing just this
edge from a read-only reachability count reduced 109 functions to 54.
This count is diagnostic and is not a control proof. Source pursuit,
control IR and thread admission currently share the activation record.
Do not rewrite that record to hide a demanded scope. The execution
decision and the native temporary-file lifetime remain open.

## Test receipts

Regression runs compare against the same tests on the base commit; several
files fail there already (see the hazard entries).  On this branch
(2026-12-31): `test_folded_capture_contract.py` and
`test_literal_return_of_unrolled_helper_call.py` pass;
`test_shape_tuple_arithmetic_folds_before_the_reshape` fails its three cases
on `llvm.copysign.f64` in the C lane, the same at 4fbc455a.

### Constructor follow-up — full norm return in _build_triangle_map

Fix `caff989af` on `codex/youngman-live-returns`, based on `7dbb9e51e`.
The constructor stopped at `norm` value 13 (`x*x`) with no settled
shape. In the separate float64[3] specialization of the same method,
the call on 327 supplies the denominator of 331, the left input of
cross 332. The fold lost the return that should provide that denominator.

The writer trace reproduced the loss on the installed `AbstractTensor.norm`.
Control 12 selected the full reduction ending at 17. Control 36 then
selected the axis reduction ending at 41. Only 61 and 64 were in its
rejected tail, yet the writer also marked 17 unreachable. The outer
guard 69 selected `dim is None`. Its arm ended in exception packet
statements after ingestion, so reading just the last statement missed
the nested decision. A dynamic earlier return also failed silently on
native LLVM, returning 13 instead of 16 for a positive input of 4.

The fold now retires exact rejected return-site cells. It follows the
specialized copy's recorded decisions through nested guards and keeps
the exit merge while multiple sites remain live. The trace now shows
41 retired by decisions 69 and 12, leaving 17 as the sole result.

Run `py -3.11 -m pytest -q tests/test_live_terminal_returns.py`.
Both tests failed on the base. The full norm reached an unproven
physical call to `append_decimal_integer_glyphs` before emission.
Both passed after the fix (64.30 s together) with zero audit findings.
Native LLVM gave 16 and 5 for the dynamic inputs 4 and -4, and 5.0
for the full norm of [3.0, 4.0, 0.0]. No Python callouts.

The integrated follow-ups are recorded at stops 15 and 16. The full
constructor has not emitted a working artifact.
