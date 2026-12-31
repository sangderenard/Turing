# Runtime-sized tensor return in storage classification

Reproduced the unchanged slime row on 454f9e4a2 in 47.9 s. Its
`_rows(state, lanes)` result, stage value 8, had a canonical cell and an
exact callsite shape transformation for a dynamic rank-two float64 span.
Its lexical copy had no VALUE_TYPE_ABI row. The existing source-result
class fallback only admitted concrete extents. The storage survey then
took the tensor for a possible record payload and asked for a local
instruction producer for the source call result.

The fallback now uses the exact one-result callsite descriptor and matches
shape, dtype, rank and metadata against the resident caller value. The
existing linked ABI writer and span classifier then consume the proof.
The storage-root guard itself is untouched. A reduced frombuffer/reshape
source confirmed that all three direct causes are present on the ABI:
the canonical identity, the current local shape state and the exact
callsite return specialization. The same reduced source failed at
storage_root before the change.

    python -B -u tools/python_rows/row_order.py F:/nogodsnomasters/nodus/module_library/source/tools/_nodus_slime_stage.pyabi F:/scratch/compiler-row-gaps-slime-rows-storage --try=native --limit=110

The unchanged row clears storage_root after the repair and reaches SSA
physical concordance in 48.8 s. It stops at
structural_concordance.py:_ssa_physical_view with span versus sequence
for stage control value 2305843010213694396. No native artifact was
produced for a Python comparison.

The simple _rows return probe goes farther than storage classification.
In the callee, decoder value 4 has heap ownership in planned region 1.
Planned region 2 gives the reshape a view ID (7), which is the sole Ret
operand. The source owner-forwarding path currently matches the owned
producer tensor ID, so the release pass refuses that escaping view with
`private owned tensor view has no ordered nonescaping lifetime`. Proving
the span's ABI did not transfer the decoder owner through the returned
reshape. That native runtime probe remains unverified.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_dynamic_span_storage_candidate.py tests/test_call_result_span_storage_root.py 'tests/test_source_tensor_owned_return.py::test_source_owned_tensor_return_native[float64-quarter]'

Sixteen passed and three failed in 96.04 s. An isolated run loading the
454f9e4a2 version of fortran_c_shell.py reproduced all three failures in
64.55 s. The two static-return tests fail on a sum_int64 metadata
transport revision without a changed cause. The C owner-transfer test
reaches emission and fails on its unknown llvm.copysign.f64 call.

    python -B -m pytest -q -p no:cacheprovider --tb=short 'tests/test_native_numpy_frombuffer.py::test_bytes_frombuffer_runtime_reshape_matches_numpy[saved-row]' tests/test_abstract_tensor_operator_catalog.py::test_numpy_hypot_accepts_starred_tensor_slice

Both LLVM comparisons against NumPy passed, zero failures, in 36.71 s.
These exercise local bytes-to-reshape and fixed-shape starred hypot.

An additional LLVM probe using the existing C repository reference for
a direct owned arange/cast source return reproduced a wrong result at
count 7. LLVM returned 1.75 and NumPy returned 22.75. Reloading
454f9e4a2 produced the same mismatch. This probe does not certify
native owner-return parity.

The shared compile slot is free.
