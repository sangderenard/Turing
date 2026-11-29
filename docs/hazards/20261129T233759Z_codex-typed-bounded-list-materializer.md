# Bounded list materialization keeps the caller’s native scalar row

The 16-unit `octet-lz-encode` run at 157efe3a refused `_tensor` value 5 in the entry. In its exact retained graph lz_encode value 152 is the fresh display `[total]`, its one integer leaf is 109, and `_tensor` receives an int64 span in fork 12. The bounded policy uses the generic callee body. That input had no sequence-row proof for `list(values)`.

Under the original zero unroll/inline/custom-version policy, `make([len(data)])` reproduced the same refusal. The patched public entry lowered all six SSA functions. The two-member regression checks both eligible singleton physical scalar arms and proves that a conflicting member width or another display use precludes the claim. The replay auditor detects alteration of the second member’s recorded dtype. It handles same-row revision edges independently of the source formal’s row.

The patch accepts only a fresh positive-length direct call display, with one use and a callee formal used solely for materialization. Every incoming call must supply matching booked member ABIs and actual operands. It never fabricates a generic helper dtype or changes the bootstrap expansion limits.

11 focused tests passed (bounded list materialization and numeric iterable receipts). Public mapping audit 28 rows / 2 functions, zero findings, zero unsourced. This is a source/SSA repair. The registered 16-unit product and caller-owned variadic header ABI have independent acceptance conditions.
