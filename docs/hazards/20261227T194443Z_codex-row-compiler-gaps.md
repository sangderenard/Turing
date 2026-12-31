# NumPy float64 byte-buffer lowering on bb47e6cc0

The unchanged frombuffer_f64 case in tools/python_rows/repro_cases.json
goes through lower_ast_source_to_ssa and executes in native LLVM. The
source caller uses its normal extraction contract and the registered
repository tensor reference selected by the compiler. There is no
CPython call in the compiled numerical path.

The borrowed bytes input carries one native int64 lane per octet, as in
compression/octet_huffman.py:_octets. Casting those lanes to double
would change their values. The selected kernel groups eight of them,
assembles the little-endian word, and bitcasts it to binary64. The
result uses the existing owned tensor allocation, shape/rank/count, and
region result transport. The reshape verifies its element count before
constructing its distinct rank-two metadata. LLVM returns the already
concorded input address for that view rather than copying one element.
The leading index uses the existing bounds-checked repository gather
and a rank-one result whose length is the live column extent.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_native_numpy_frombuffer.py

One test passed in 22.46 s with the ordinary entry. It compares three
widths and extra trailing bytes against the unchanged NumPy source,
checks NaN and signed zero, and checks short and zero-size inputs for
ValueError. The exact float64 tensor descriptor owns its allocated
buffer and has a dynamic element-count value. Final concordance had
zero findings.

A source-helper experiment lowered an octet-to-list composition, but
withdrew the descriptor for a runtime-sized sequence and supplied
zero-capacity caller storage for a static control. The retained route
uses the incumbent tensor allocator and does not use the source helper.
On the retained route, an initial LLVM product copied one element into
a reshape output that was actually a view. Native comparison caught a
wrong subnormal before the existing pointer-cell output convention was
extended to that exact checked view.

This receipt covers little-endian float64 on a proved bytes span.
Other dtypes, public export of the decoded array, and the full installed
Nodus rows were outside the native comparison.

An additional aliased NumPy call uses literal dtype="<f8", omits count,
and skips one initial byte. Screening must retire the dtype role before
region capture, because the literal is representation metadata. The
parity test covers both the literal-dtype call and the unchanged saved
case. An all-static reshape(2, 3) followed by rows[1, 0] still refuses
in publish_computed_region_result_metadata with "computed tensor input has
no exact metadata formal proof".

The final parity run of the command above passed both cases in 40.81 s.
The counted primitive and public operator inventories also passed.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_c_backend_llvm_ssa.py -k "test_translation_table_uses_only_real_c_function_definitions or test_translation_operations_are_real_abstract_tensor_names"

The older reshape(-1, width) suites refused at final concordance before
native execution on both this patch and bb47e6cc0. The baseline was loaded
from Git using the saved head_plugin.py. The native scalar-first suite
had two failures and the validity audit suite had three. All five report
"runtime reshape lacks exact view geometry, checked width, guarded SSA
control or metadata result proof".

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_native_runtime_reshape_scalar_first.py
    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_runtime_reshape_validity_audit.py
