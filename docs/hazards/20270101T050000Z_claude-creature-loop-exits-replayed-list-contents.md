2027-01-01 THE REVERSE OF A SUM OVER ONE AXIS LOST ITS RESHAPE TARGET (FIXED, Windows, on ad6338e3b)

Program: the VJP of `((x @ W).reshape((n, k, w))).sum(dim=2)`. `backward_registry.expand_reduction` restores the reduced axis with
`restored_shape = list(getattr(G, "shape", ()))`, `for reduced_axis in axes: restored_shape.insert(reduced_axis, 1)` and
`G.reshape(tuple(restored_shape))`. This is R1 of `docs/YOUNGMAN_COMPILE.md`.

## Wrong records

1. The structural fold held nothing for a list that is changed after it is made, so `tuple(restored_shape)` stayed a runtime call although
   the list `(n, k)`, the axes `(2,)` and the inserted 1 were all literal. The reshape had no target: "runtime view target has no exact
   shape, rank and element-count proof", or `UnsettledRegionType` for `G` of `expand_to`.
2. `getattr(G, "shape", ())` took its default in a copy whose `G` had no descriptor yet, after `descriptor_attribute` had answered "not
   known yet". With the first record repaired alone, that copy restored the axis onto `()` and gave `G` the shape `(1,)`.

## Rules (`_fold_callsite_structural_values`)

- `replayed_list_contents`: a local list whose every use is a recorded change or a read holds, at a read by `tuple`, `list` or `len`, its
  literal initializer with the changes that precede the read applied in order. Order and ownership are read from the ingested control
  activity. A change in another arm, in a loop that can be left early or whose trips are not literal, or in a loop the read is not in with
  the list, proves nothing, and the read stays live.
- `retire_unread_replayed_lists`: when no read is left, the changes go with their records, and so does a loop that did nothing else.
- The default of a `shape`, `ndim` or `ndims` read is not taken for a receiver nothing is known about.

## Measured

- `tests/test_graph_reverse_of_a_sum_over_a_reshape.py`: refused before, equal to the exact gradient after.
- `tests/native_semantics_corpus` c983, c984 (`length_read_between_changes`), c985 (`list_grown_across_and_inside_a_loop`), c986: pass.
- `c984_field_mapping_setdefault_tuple` returns 56 for 45 here and on untouched ad6338e3b. NOT FIXED.
- The loop-exit refusal of engine_toy's `wants` kernel needed only 55beb8536, which was not on main; its change is included here as it was.
- Neighbouring tests (ten files): 88 passed, 33 failed. None was traced to this change; NOT INVESTIGATED, the owner calls them
  long-standing.
  - `test_process_graph_autograd.py`: 14, the count `20261230T171353Z_claude-magical-maxwell-t5njdi.md` records on a clean checkout
    (count compared, not names).
  - `test_ir_sequence_tables.py`: 11 by name in `20261113T140000Z_fixed-glyph-key-lookup.md`, and
    `test_retained_loop_owns_each_unrolled_generator_arm` ("REVISE without a changed source").
  - `test_training_through_source_compiler.py`: all 4 ("final concordance refused 1 finding").
  - `test_aggregate_call_identity.py`: `test_history_tuple_members_bind_by_exact_identity`,
    `test_nested_call_result_projections_are_typed_call_outputs`, `test_unpacked_call_results_carry_a_retained_loop` (`where` operands
    (-1, 1, 1), (8, 4, 3), (8, 4, 3)).
  - The last three items' eight unlisted tests were run on untouched ad6338e3b and fail there too.
- engine_toy's creature kernels (`live.ORDER` and `mindful.KERNELS`): all 40 compile.
