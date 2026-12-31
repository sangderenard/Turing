# Starred tensor slice call arguments

The unchanged slime stage first stopped on Starred value 34. Its two
spreads each have one Indexed operand. The call binder already accepts
exact aggregate leaves. The planner now publishes leading-axis reads
when the extent proves which rows the slice contributes, and lets that
binder assign positional roles. Shapes with a fixed leading dimension
and a runtime width keep their runtime width. In slime, the extent of
five comes from the exact _rows call's reshape and carries through the
broadcasted add. The projection identities and source activity use the
existing concordance. Evaluation of the original tensor stays on the
same dependency path.

With the spread edges in place, slime first stopped on hypot result 35.
Source pursuit had already selected AbstractTensor.hypot. Exception
normalization copied the caller body, and graph ingestion looked up the
retired AST object for the exact definition edge. It now follows the
normalizer's recorded source-copy relation. The same path handles other
pursued calls in copied source.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_abstract_tensor_operator_catalog.py::test_numpy_hypot_accepts_starred_tensor_slice

The fixed-shape test reached the authored hypot as a native call after
exception normalization and the LLVM output equaled NumPy exactly.
One passed, zero failed, in 23.77 s.

    python -B -u tools/python_rows/row_order.py F:/nogodsnomasters/nodus/module_library/source/tools/_nodus_slime_stage.pyabi F:/scratch/compiler-row-gaps-slime-starred-source-copy --try=native --limit=110

The unchanged row passes both starred argument bindings and gets past
the hypot result dtype refusal. It stops in 53.6 s at
precompile_to_ssa.py:_post_storage_roots, specialized stage value 8.
Value 8 is the dynamic rank-two return of _rows(state, lanes). There is
no formal, alias or instruction-result cell for it at that storage
checkpoint. The row produced no native artifact for comparison. The
ABI's source path and the F: workspace source had matching SHA-256.

Separate runtime-width probes are still open. The helper-return probe
stopped at storage_root for the helper's tensor result. The local
reshape and hypot probe stopped in ir_indexing.py:declared_region_load
while reading a binding still marked Unresolved in the authored broadcast
helper. A local reshape passed to a simpler two-argument reduction
stopped when publish_computed_region_result_metadata refused a private
owned tensor's unproved escaping use. These probes produced no native
results. Their sources and logs are in F:/scratch.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_abstract_tensor_operator_catalog.py::test_hypot_scales_before_squaring_and_keeps_numpy_nonfinite_results tests/test_native_numpy_frombuffer.py::test_bytes_frombuffer_runtime_reshape_matches_numpy[saved-row]

Both previous NumPy parity regressions passed, zero failures, in 33.29 s.
The shared compile slot is free.
