# Guarded reshape proof after extent transport and result folding

On 9c84b1a5b the old reshape(-1, width) programs reached final
concordance and failed the element-count proof. SSA had already moved the
declared span's extent reads to the owner and passed their results as
region formals. The reshape auditor accepted a local extent instruction
or a computed-result call binding, neither of which describes an owner
read on a declared input.

The auditor now asks the existing dynamic tensor geometry reader to
prove a transported count. For a declared input, that reader checks the
owner's declaration, the extent instructions, and the exact actual/formal
pairs on the live call. For computed metadata it follows the existing
result projection and metadata call binding. The reshape still checks
its shape stores, safety branch, source storage, and result proof.

The next refusal was a result-binding revision after aggregate folding.
The fold changes caller metadata destinations without changing the
callee's proven geometry. Its revision now keeps the guarded reshape
receipt as a direct cause along with the prior result binding and the
exact passthrough receipts.

The packed ledger also exposed old negative tests that attempted to
write its read-only cell and edge views. The same forgeries now go
through the test's read interface. An added probe swaps the inbound
element-count argument with the rank and confirms the reshape auditor
rejects it.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_native_runtime_reshape_scalar_first.py
    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_runtime_reshape_validity_audit.py
    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_native_numpy_frombuffer.py

The first pass of these commands after the concordance correction
passed both native C tests, all three adversarial audit tests after
updating their forgeries, and both NumPy parity cases in LLVM.

A fully literal reshape(2, 3) on a runtime-sized buffer exposed a
separate early-planning issue. The target shape reached the storage
identity before any count check, and the consumer inherited the decoded
rank-one extent instead of the rank-two view's geometry. The planner now
carries the rank across that boundary and the existing guarded reshape
establishes the literal shape for the view on its passing branch. The
storage keeps its own extent. A native read at [1, 0] matched NumPy
with six decoded elements and refused both four and eight at reshape. The
original fixed-count static probe also matched NumPy for three payloads.

The companion geometry test now compares callee metadata with callee
formals through the live call rather than comparing a callee count ID to
its folded caller actual. Its same-shape static fixture used to look for a descriptor in a reshape
region that aggregate legalization had already folded into the caller's
input. The native C product for the unchanged fixture matched NumPy for
both contents and shape. The test now checks the live consumer operand,
its shape, and the exact aggregate passthrough receipt.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_dynamic_reshape_geometry.py

The final focused runs passed 11 tests with zero failures. The NumPy
suite had three passes (55.14 s), the native C suite two (44.81 s), the
validity audit three (55.62 s), and the geometry suite three (53.68 s).
The shared compile slot was released after the geometry suite.
