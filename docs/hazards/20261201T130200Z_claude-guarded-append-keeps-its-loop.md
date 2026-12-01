# 2026-12-01 — A GUARDED APPEND IS NOT ONE MEMBER PER ITERATION; YOUNGMAN GATE MAP

Base 042b835eaaa1d1c9c9bd0172db5f9075fcd1a857, Windows, system Python 3.11.
Everything below was measured today; nothing is carried over from older
entries. Packets: E:/SpeakToMe/temp/ym1201c (base) and ym1201d (candidate);
reduced programs in ym1201c/slices (`probe.py <root> <case>`, `native.py`,
`observe.py`, `observe_seq.py`, `observe_append.py`).

## The repair

Program (public entry, `vertex_offsets` declared float64 (4, 3)):

    def root(vertex_offsets: AbstractTensor, n: int):
        rows = []
        for idx in range(4):
            if idx < n:
                rows.append(vertex_offsets[idx] * 2.0)
        return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)

On the base this reached repository SSA and complete LLVM emission with a
root that has one formal, `vertex_offsets`; `n` was gone. The native result
was the four-row mean for every `n` (bit-equal to Python only at n = 4;
Python raises at n = 0). Silent.

Chain, observed: the append call's activity points carry two guards, the
loop's `body` and the `if`'s `body` (`control_activity.binding`,
SOURCE_ACTIVITY_NODE). `loop_composer.local_append_publication` answered
`(3, ((13, None),))` for it -- "iteration k defines member k" -- although
its own rule says the append must be unconditional; nothing read the guard.
The loop plan became UNROLL, the evaporator made the stack the display of
the four iteration values, and the guard's operand had no reader left.
The same happened with literal readers (`rows[0] + rows[1]`).

Rule now holding: the publication requires every activity point of the
append to carry exactly the loop entry's guards followed by the loop's own
`body` guard (`_effect_runs_every_iteration`). A guarded append, or one
with no readable activity binding, is not published; its loop stays
retained and sequence lowering owns the effect.

After the repair the guarded program reaches repository SSA with `n` a
formal and `rows` a resident sequence. It does not yet run natively: LLVM
and C emission refuse by name (`dynamic-growth-unavailable: private
sequence 3 ... has no proven capacity`, and for the row form
`runtime-sized result %t15 takes its extents from no public input`). The
wrong value became a refusal; the dynamic lane is not finished.

Receipts:
- `tests/test_guarded_append_keeps_its_loop.py`: 4 passed in 31.78 s on the
  candidate; against the untouched base the two guarded cases fail on the
  publication answer and the two unconditional controls pass.
- Unconditional controls (`rows.append(...)` directly in the body, and
  after an if/else that only picks a scale) still publish, unroll, and run
  bit-equal on integer-valued rows for n = 0..4, base and candidate alike.
- `tests/test_loop_composer.py -k "append or stack or pooled or publication
  or unroll"`: the same set on base and candidate, 20 passed and 1 failed
  (`test_ifexp_list_merge_preserves_each_args_extend_and_append_occurrence`,
  an unadmitted `Try`; it fails on the base).
- `test_youngman_fixed_zip_rows`, `test_youngman_comprehension_pair_selectors`,
  `test_youngman_stack_shape`, `test_source_tensor_row_iteration`: 34 passed
  in 256.66 s on the candidate.
- Whole YoungMan (original source, `lower_ast_source_to_ssa`, tetrahedron,
  CPU float64, unroll limit 11): base 881 s, candidate 835 s, same stop.
  The two streams are identical line for line (13,417 lines) once ids,
  timings and the time-throttled `compiler work:` progress lines are
  removed.

## YoungMan remeasure

Stop on the base, unchanged from the 01:06Z entry:

    ValueError: region value 0 (input 'edge' in function '_edge_lookup') has
    no settled dtype ...   (glsl_deployment_strategy._decide_value_shape,
    terminal refresh_hierarchy_plan, shell 38 of 44)

Run with `TURING_DEBUG_REGION_DTYPE=_edge_lookup:0`: loop Input 0 `edge`
(readers FormattedValue 15 and `tensor` 22), shape scope
`('_edge_lookup|shape', 6)`, name table holds only `edge_pairs` (6, 2)
int64. CALLED_INVENTORY has no row for `('_edge_lookup', 'edges_to_lookup')`;
the actual is caller value 10, the loop Input `triangle`, which has no
SOURCE_VALUE_CLASS row.

The stop has two independent halves.

Callee half, caller fully known: case `literal` (the verbatim method called
with `((0, 1), (1, 2))`) raises the same error in 8 s.
`_publish_exact_zip_loop_target_descriptors` finds the enumerate row
binding (formal 2 -> target 0), but `_tensor_descriptor` of the formal is
None: it is a `Tuple` aggregate node whose members are `Tuple` nodes with
int64 scalar leaves, while the same graph's `planner_tensor_descriptors`
says `edges_to_lookup` is (2, 2) int64. Nothing is posted for `edge`.
The smaller form of that hole, all with an `if ...: raise` body so the loop
is retained (NATIVE_SOURCE):

| retained loop over | flat tuple | tuple of pairs |
|---|---|---|
| local display | SSA (`local-flat-raise`) | refused (`local-pairs-raise`) |
| formal | SSA (`formal-flat-raise`) | refused (`formal-pairs-raise`) |

The refusals are final-concordance findings: the tuple is declared a
two-column resident sequence at `precompile_to_ssa.py` `sequence_declaration`;
for the formal, column 1 is minted and never defined; for both,
`accounting.iterable_target_value_id` names no value and the row target is
loaded as `int32` from an int64 column. Without the `raise` the plain loop
unrolls through `aggregate_member_iterable`; `enumerate(...)` over the same
tuple is not admitted by that rule and is retained with no control work
(`enum-members`). The real loop also consumes the row whole
(`AbstractTensor.tensor(edge, dtype="int64")`, the f-string), which the
`enum-fstring` case refuses with "formatted glyph component has no resident
producer".

Caller half: `tail-*` cases are lines 826-867 of `_build_triangle_map`
verbatim, cut after each stage. `tail-midpoints` reaches SSA in 7 s.
`tail-origin` is refused in 9 s at the Stack:
`region value 43 has no settled dtype ... occurrences=(('stack', (43,), (46,)),)`.
The whole run never gets this far in the caller; it dies in the callee
first. The Stack descriptor law (`_tensor_descriptor_rule`, stack/cat
branch) reads authored aggregate leaves or append records
(`_sequence_append_descriptor_sources`); a comprehension's list has neither:

| `stack` over | scalar members | (3,) row members |
|---|---|---|
| unconditional append, static trip (unrolled) | not measured | SSA and native |
| comprehension list | refused, 7 s (`stack-comp-scalar`) | refused, 7 s (`stack-comp-row`) |

Open gates in source order: the comprehension-fed dynamic Stack and its
`mean(dim=0)`; the whole pair row escaping the zip loop into
`projected_edges.append((angle, edge))` and the `angle = 0` join; the keyed
sort with that payload; the `sorted_edges` comprehension, `sorted_edges[i]`
and `triangles.append((e1, e2))`; the class of `triangle`; then the callee's
retained loop over pair rows, row-to-tensor transport and tuple-row glyphs.

## Not green, not caused here

- `mean(dim=0)` of four unrolled rows differs from the eager reference by
  one ULP in some components (n = 3 of the `always` control with
  non-integer rows; base and candidate alike). The eager reference ran on
  the pure-Python tensor backend; which side rounds differently is not
  measured.
- An unconditional append inside two nested static loops refuses with
  "process node 26 lacks an ingested evaluation point" on base and candidate.
- `tail-edges` (a pair-append list read only by `len`) refuses
  `input 'v1' ... has no settled dtype`.
