# NumPy hypot through the AbstractTensor source reference

The NumPy and Torch frontend screen reads the canonical tensor operator
catalog. Adding hypot and its compositional source reference lets the
screen ingest AbstractTensor.hypot as source. Its extraction rule
precedes the general AbstractTensor intrinsic rule. Leaving the generic
intrinsic rule in charge paired the source signature of this method
with the live NumPy ufunc and failed static-call provenance.

The authored algorithm divides both magnitudes by the largest finite
nonzero magnitude before squaring. It retains positive zero and
propagates infinity when the other operand is NaN. It uses the existing
absolute value, comparison, where, arithmetic and square root operations.
The two-argument NumPy call picks the existing repository tensor reference
when the source caller leaves the reference unspecified.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_abstract_tensor_operator_catalog.py

The catalogue suite has an existing public API classification failure.
It also fails on d555f1c0b when loaded with the saved head_plugin.

The initial native probe with an explicit numpy.ndarray parameter ABI
left an unresolved linked call. Its input and callee formal both
recorded a union of numpy.ndarray and the AbstractTensor carrier. The
same carrier spelling revived the slime row's previously fixed
bytes(snapshot) refusal. This compilation records the carrier as
AbstractTensor, whereas the existing refinement recognized the
qualified defining identity. The refinement now accepts either carrier
spelling and proves the singleton declared span across its exact
argument edges for both bytes and ndarray. Native LLVM matched NumPy
with each of the AbstractTensor and numpy.ndarray parameter ABIs.

The final catalogue run had eight passes and one pre-existing failure.
Its new hypot test passed both eager execution and native LLVM through an
aliased NumPy call. It checked ordinary values, positive output zero,
extreme magnitudes, infinities and NaNs.

The unchanged slime row now passes the bytes snapshot check. It stops
after 92.1 s in glsl_deployment_strategy.py:_decide_value_shape on
Starred value 34. The source supplies hypot's two operands by unpacking
a tensor slice. This case still needs a lowering for that argument
binding. The retry produced no native artifact.

    python -B -u tools/python_rows/row_order.py F:/nogodsnomasters/nodus/module_library/source/tools/_nodus_slime_stage.pyabi F:/scratch/compiler-row-gaps-slime-hypot-final --try=native --limit=110

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_forwarded_local_bytes.py::test_exact_bytes_in_two_return_slots_reuse_their_own_inputs

The final catalogue command finished in 62.97 s with eight passes and
the one baseline failure. The forwarded bytes native regression passed
in 50.83 s with zero failures. The shared compile slot is free.
