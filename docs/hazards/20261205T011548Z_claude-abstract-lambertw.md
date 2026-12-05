2026-12-05 A SymPy law's `linear_solve(A, b)` compiles natively to AbstractTensor `linalg.solve` (MEASURED, claude/abstract-lambertw on bf7a1871 + this change):

Program: scratch `solve_native.py 2` -- `pieces_from_equations` on
`x_i = linear_solve(A, b)[i] (+ a00 on the last)` for symbolic 2x2 A, b,
batch 1 (`symbolic_linalg.linear_solve` -> `symbolic_process_graph` Tensor
`solve` -> AbstractTensor `solve`). LLVM DLL, 200 random systems vs
`numpy.linalg.solve`: worst relative error 2.72e-15. Before this change it
was refused in turn by each of the three records below; bf7a1871's fixes had
already cleared the earlier `unbound_callee_formal` refusal.

Fixes, each with its receipt comment in the source:
- linalg `_lu_decompose_inplace`: `permutation` is seeded with `U`'s batch by
  `* (U * 0 + 1)`, the same seed `sign` already used (c9607d257). A carried
  binding is ONE storage across the loop that its seed states
  (glsl_deployment_strategy carried-port descriptor); the unbatched (n, n)
  identity was broadcast to (1, n, n) by the first masked exchange and the
  loop refused "Phi operands name different physical storage: rank 2 versus
  rank 3". (Considered and NOT done: widening a carried seed's shape in the
  compiler like `_carried_run_class` widens a scalar's class -- it would
  overturn the one-storage rule and re-specialize every body callee.)
  Eager: 100 unbatched systems worst 1.3e-11, batched 1.8e-14.
- tensor_ssa_lowering `enrich` (`own_storage_view_only`): `_row`'s planned
  `selector.unsqueeze(-1)` output is folded by
  `legalize_aggregate_output_views` onto formal 1 as a declared (2, 1) view of
  its own storage. enrich's retained-view restamp kept the occurrence (2, 1)
  -- correct -- then revised storage 1's `ssa_value` row to (2, 1) with rank
  still 1; `_refresh_scope_occurrences` copied it onto the formal; the final
  audit refused "parameter seed lacks its exact ABI physical fields" on three
  `_row` specializations. A view of its own id's storage now revises no row.
- ssa_result_type_resolution `_refresh_scope_occurrences`: the same rule from
  the other side -- the storage's row does not restamp that view occurrence.
- identity_concordance `_ssa_publication_findings` + `_booked_rebinding_view`:
  the audit was never taught the AGGREGATE_PASSTHROUGH_REBINDING row
  `(replacement, callee, caller_id, view_shape)` the fold books; it refused
  the (2, 1) occurrence as a second type of id 1. An occurrence of the row's
  dtype whose shape is exactly a view shape a rebinding row in that scope
  names for that replacement, same element count, is that booked view.

Regression (this change): direct `solve` 3x3tie (repro_solve.py,
qualified contract) still max abs error 0.0 after the linalg change. Gate:
see the following entry/commit message.
