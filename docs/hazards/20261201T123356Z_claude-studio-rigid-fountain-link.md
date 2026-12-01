2026-12-01 A tuple passed to two calls is bound by its members (MEASURED, checkout branch claude/studio-rigid-fountain-link): Studio `convex_triangle_sat` source compile gets past "Indexed value 185 as an unresolved host scalar"; it now stops at a loop-carried update with no producer.

Base: main 042b835eaaa1d1c9c9bd0172db5f9075fcd1a857 plus operator-codex's
work as left (commit af4535989168eafcb56101fd3e412118c5a805b1 on this branch;
its own note is 20261201T072800Z_codex-studio-rigid-runtime.md). No publish,
no restart, no service was touched. Ticket named by Codex's note:
4bb978aca1c2448da694f9333fa110fb (the legacy ticket read returned 404 for it).

## Reproduction

Real program: `convex_triangle_sat` (examples/meowdoku/studio_rigid_collision.py)
wrapped as `studio_convex_pair(vertices, faces, edges, triangle)` and lowered
through `src.compiler.fortran_c_shell.lower_ast_source_to_ssa` with the Studio
cube hull's layout (vertices 8x3 float32, faces 12x3 int32, edges 18x2 int32,
triangle 3x3 float32), WGSL work contract. On this branch before the repair:
`ValueError: value 185 (Indexed in function 'convex_triangle_sat') was
consumed as a host scalar but class resolution returned
missing_source_value_class and there is no planned scalar dtype`, 9m41s.

## The chain, observed

Value 185 is `interval(triangle)[1]`, the second member of
`low_b, high_b = interval(triangle)`.

1. `call_result_descriptor(convex_triangle_sat, 183, interval)` binds
   `points` (3,3) float32 and, through Codex's `closure:` role in
   `_callsite_parameter_name`, the captured `unit` as three float64 scalars.
2. Inside that copy of `interval`, `call_result_descriptor(interval, 5, _dot)`
   and `(interval, 8, _dot)` bind `a` (3,) float32 and nothing for `b`:
   `aggregate_descriptors = {}`.
3. The writer of that absence is `_aggregate_binds_by_member(interval, 2,
   _dot, 'b', 5)`, which answered False. Its terms, printed side by side:
   escape edges of value 2 = [(5, 2), (8, 2)] (the tuple is passed to both
   `_dot` calls), caller-mutated False, callee-mutates-formal False,
   callee-returns-formal False. Only `escapes_elsewhere` was true.
4. `_dot` then stated no return, `interval` returned `(None, None)`, and
   hierarchy planning refused the caller's projection.

The two records that disagreed about value 2: the binder's escape term said
another callee may change it; the mutation survey states that only a mutable
collection can be changed by a call (`_mutated_sequence_node_ids`), and value
2's own `SOURCE_VALUE_CLASS` cell is `('builtins.tuple', 1, 'closure capture
from exact parent binding')`.

## Repair

`src/compiler/glsl_deployment_strategy.py`, at `_aggregate_binds_by_member`:
an aggregate whose concorded source class is `builtins.tuple` at every level
of its member ledger (`_aggregate_is_tuple_value`) is not disqualified by
escaping into another call. The class is read from the `SOURCE_VALUE_CLASS`
cell, never from `aggregate_kind`, because a member-split formal is stamped
"tuple" whatever its actual was. A level with no class cell, or any other
class, changes nothing.

Codex's `closure:` edit in `call_argument_binding._callsite_parameter_name`
is needed as well. Measured on the small slice with the repair in place and
that one role hooked off from a scratch script: the host-scalar refusal
returns. With both, it does not.

## Receipts

- Small slice (a closure capturing a tuple, `_dot` called at two sites, a pair
  returned and unpacked): before, `_aggregate_binds_by_member ... -> False`,
  `_dot -> ()`, refused at "value 48 (Indexed in function 'root')", 41 s.
  After: `-> True`, `_dot -> float64 scalar`, `interval -> (float64, float64)`.
- Real program after the repair: both `interval` call sites (nodes 180, 183)
  return two float64 members; value 185 is no longer refused.
- New test `tests/test_tuple_escape_member_binding.py`: 2 passed in 20.98 s.
  `t = (n, 6); first(t) * 10 + second(t)` binds by member and returns
  n * 10 + 6 natively (with the repair hooked off the same program is refused
  by the final concordance); `xs = [n, 6]; swap(xs); head(xs)` stays bound
  whole and returns 6.
- `tests/test_source_tensor_row_iteration.py` and
  `tests/test_meowdoku_studio_rigid_collision.py`: 30 passed, 1 skipped
  (`wgpu` not importable here) in 144.86 s. Codex's four new row-selector
  cases are in that count.
- Old/new SAT equality, main 042b835 against this branch, eager AbstractTensor
  on the numpy backend: `EXACT 1024 triangle lanes; 32 vertices; 60 faces; 90
  edges; 6 output columns; 649 lanes intersect`.

## Exact current stop

The real program, after the repair, 12m51s:
`SSALoweringIncompleteError: whole-object SSA lowering is incomplete:
studio_convex_pair__convex_triangle_sat__specialized_63be166c42fe::
root.sequence[19].body::loop_carried (carried update value 213 has no
producer inside the loop body; alias_source=None; declared_region_outputs=())`.
(12m51s was with a `sys.setprofile` trace attached; without it the same stop
is reached in 3m09s to 3m47s.)

Value 213, printed from the function's graph (228 nodes): the authored tuple
`best_normal = (T.where(take, T.where(forward, unit[0], -unit[0]),
best_normal[0]), ..., ...)`, type Tuple, member leaves (202, 207, 212), each a
`where`. Its initial is value 41, `(zero, zero, zero)`, leaves (21, 21, 21).
The loop over `axis_index` (source loop node 214) carries four pairs
(updated, initial): (197, 40) `best_depth`, (213, 41) `best_normal`,
(196, 37) `internal_axis`, (193, 35) `intersects`. Three are single `where` /
`bitand` instructions and have producers. The tuple is carried as ONE value,
and a tuple display is no instruction, so the body has no producer for it.
The members read `best_normal[0..2]` as values 103, 107, 111. Which pass
should have carried the three members instead (202, 207, 212 against 21) has
not been found; that is the next thing to observe.

The small slice stops somewhere else and may be a separate fault:
`ConcordanceRefusal: ... studio_interval__interval__specialized_df81254b1e3d
value 16: entry#13 Cast operand 0 is neither a formal nor defined by any
instruction`. Not investigated.

## Not measured

- The repaired gate was not rerun on untouched main; "before" for the control
  programs was produced by hooking `_aggregate_is_tuple_value` to False.
- A tuple holding a list (`t = ([n, 6], 1)`) stays bound whole (the nested
  level is not a tuple). That program is refused for another reason
  (`IndexedStore in function 'swap' has no settled dtype`); whether main
  refuses it the same way was not measured.
- No GPU execution: `wgpu` is not installed in this interpreter.
- The dense 32-vertex hull was not compiled from source; only the 8-vertex
  cube layout was.
