# 2026-12-01 — STACK OVER A COMPREHENSION LIST: GEOMETRY STATED, PHYSICAL LAW STILL MISSING

Base bf54166289474253044bcfda18ec8958fdf96d7e, Windows, system Python 3.11.
Reduced programs and observers: E:/SpeakToMe/temp/ym1201c/slices
(`probe.py <root> <case>`, `native.py`, `observe_stack.py`,
`show_stack_ssa.py`, `trace_stack.py`).

## What was wrong

YoungMan's plane origin is
`AbstractTensor.mean(AbstractTensor.stack(edge_midpoints), dim=0)` where
`edge_midpoints` is a list comprehension. The caller's authored tail (lines
826-867 of `_build_triangle_map`, case `tail-origin`) was refused in 9 s:
`region value 43 has no settled dtype ... occurrences=(('stack', (43,), (46,)),)`.

Observed side by side on 042b835e (`observe_stack.py`):

- `rows = []` filled by `rows.append(...)` in a retained loop: the Stack
  law (`_tensor_descriptor_rule`, stack/cat branch) reads the append record
  and states dynamic rank 2 float64.
- `rows = [... for ...]`: the operand is the ListComp, later its collection
  LoopResult. It has no display leaves and no append record, so the law
  stated nothing. The operand's own descriptor already said
  `{'shape': (), 'dtype': 'float64', 'rank': 2, 'metadata_state': 'dynamic',
  'sequence_row_shape': (3,)}`.

## Rule now holding

Stacking a comprehension collection's rows along axis 0 is that
collection's own geometry: the Stack law returns the operand's collection
descriptor (static shape when the collection states one, otherwise the
leading-unknown form with its row shape). A stated axis other than the
literal 0 is not this rule's and stays refused. With the row shape kept,
the incumbent reduction law gives `mean(dim=0)` a static (3,).

## What is not done: the physical law

With only the descriptor change, the native lanes computed a wrong value.
`tensor_ssa_lowering`'s stack branch read the one operand -- the
comprehension's resident arena, `sequence_id` equal to its own value id,
rows (3,), dynamic, live length in the region's `sequence_length_for`
formal -- as ONE member: `PointerArray` of one pointer, count 1, result
(1, 3). `mean(dim=0)` then returned row 0 for every length and zeros for
the empty list, on LLVM and C alike (case `stack-pairs-static-row`,
n = 2 and 3 wrong, n = 0 not refused).

That branch now refuses such an operand by name:
`stack over a resident sequence has no physical law: its live length and
dense rows are not read` (raised as `SSALoweringIncompleteError` when a
tensor reference is supplied). The Fortran lane already writes its
`! UNSUPPORTED stack` shortfall for the rank-unknown result. So the
lowering without a tensor reference reaches repository SSA with true
records, and every native lane refuses. No lane executes this Stack.

The law still to write: load the live length, refuse the empty list as
Python does, and copy the dense rows into an owned (length, *row) result.
`tensor_ssa_lowering` already builds the same view for a resident row
arena under `basic_index` (`binding: "sequence-tensor-length"`).

## Receipts

- `tests/test_stack_comprehension_collection.py` (new, 7 cases) and
  `tests/test_youngman_stack_shape.py` (its comprehension case now expects
  SSA with a rank-2 stack over rows (3,) and a (3,) result instead of the
  old refusal): 10 passed in 56.81 s.
- `test_youngman_fixed_zip_rows`, `test_youngman_comprehension_pair_selectors`,
  `test_source_tensor_row_iteration`: 31 passed in 177.30 s.
- `tests/test_loop_composer.py -k "append or stack or pooled or publication
  or unroll"`: 20 passed, 1 failed, the same set as on 042b835e (the failure
  is the unadmitted `Try` in `test_ifexp_list_merge_...`).
- A display Stack (`stack([a, b])`) still lowers natively and is bit-equal.

## Whole YoungMan on this candidate

Original source, `lower_ast_source_to_ssa`, tetrahedron, CPU float64,
unroll limit 11: 773 s, the same stop as on main,
`region value 0 (input 'edge' in function '_edge_lookup') has no settled
dtype`. The run dies in the callee before `_build_triangle_map`'s own
terminal check, so this change does not move the whole-source stop. Its
identity log shows the change inside the caller: in shape scope 6, Stack
325 is now `resolved ((), 'float64', 2, 'dynamic', (3,))` and Mean 326
`resolved ((3,), 'float64', 1, 'static')`; on 042b835e both were
`invalidated`. Packet E:/SpeakToMe/temp/ym1201e.

## Next gates measured on this candidate

- `tail-origin`: repository SSA in 7 s.
- `tail-basis`: refused at `AbstractTensor.norm(e1_vector)`. Observed:
  `edge_midpoints[1]` (Indexed 49 over the collection) is described
  `{'shape': (), 'dtype': 'float64', 'rank': 1, 'metadata_state':
  'dynamic'}` -- the row read drops the collection's row shape (3,) -- so
  the difference with the (3,) plane origin is dynamic rank 1 and `norm`
  has no descriptor.
- `tail-projected`: `projected integer pair requires only fixed reads in
  the current loop body` -- the whole pair row escaping the zip loop into
  `projected_edges.append((angle, edge))`.

Other open items seen while measuring, not caused here: a runtime row
index in a retained loop region (`vertex_offsets[i]`) has no repository
LLVM emission (`Indexed`); a comprehension with a filter over `range(4)`
stops at `native pointer constant requires an explicit null and scalar
physical receipt`; a private sequence appended in a `range(n)` loop has no
proven capacity.
