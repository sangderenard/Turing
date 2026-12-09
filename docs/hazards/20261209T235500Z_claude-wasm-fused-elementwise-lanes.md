2026-12-09 Wasm module lane: the LLVM lane's fused elementwise lanes, and elementwise ops over spans (MEASURED, claude/half-integer-pow-identity)

Program: `engine_toy/crt_scope_law.py`, every stage that is independent per
row. Each stage is the law's AbstractTensor program
(`symbolic_abstract_tensor_source`), lowered whole by
`lower_ast_source_to_ssa` under `native_law_kernels.batch_contract`, then
emitted by `emit_ssa_module_to_wasm_core`. This is the native law pieces'
route, with the Wasm core in place of LLVM.

Wrong record:
- The texel law over 16,384 rows ran at 784 ns a row. The per-call scalar
  module, JavaScript overhead included, took 373.
- Each AbstractTensor operation was a call to `binary_double` /
  `binary_scalar_double` / `unary_double`. For every element these call
  `binary_value` / `unary_value`, which test an opcode that is constant at
  the call site against up to 24 cases.
- Every intermediate had its own static arena: 9.2 MB of reserved memory
  for one 11-input law.
- The LLVM lane has avoided this since its fused elementwise lanes
  (`ssa_llvm_backend._fusable_elementwise`, `_FUSED_BINARY`/`_UNARY`); the
  Wasm module lane had no equivalent and no optimizer behind it.
- `crt_optics` was refused outright: a bare tensor `less` over a (1024,)
  span had no module-lane spelling, and the C module lane refuses it by
  name too. The LLVM lane spells an elementwise op with a span result as a
  loop.

Change (`ssa_wasm_backend.emit_ssa_module_to_wasm_core`):
- Fused elementwise lanes, as the LLVM lane has them.
  - A run of constant-opcode `binary_double`/`binary_scalar_double`/
    `unary_double` calls over one element count, in one block, is emitted
    as one counted loop.
  - Interleaved `Const`s are hoisted ahead of the loop. Scalar operands are
    read once.
  - Each element's chain lives in f64 locals.
  - Only values something outside the run reads get an arena and a store.
- The spellings are the LLVM table's. Maximum and minimum are the
  `a > b ? a : b` select, mod is `a - floor(a/b)*b`. Exp, log, pow, atan2,
  tanh, sin and cos call the same `math` import the kernel calls. An opcode
  without a spelling ends the run.
- Elementwise ops with a span result (`emit_span_elementwise`) are spelled
  the same way, for same-shape spans and rank-0 operands. A predicate the
  SSA declares boolean is stored as an i32 0/1, the element the span
  `Cast` reads. Other shapes keep the named refusal.
- `Pi` and the `turing.turing_validation_error` import (earlier commit on
  this branch) remain.
- Withdrawn from this branch: `wasm_law_batch.py`,
  `turing-wasm-law-batch.js` and their test. They looped a scalar law
  through `ssa_scalar_batch` and published their own manifest, which
  duplicated `turing.wasm-core-abi.v1` (`wasm_core_product`,
  `turing-wasm-shell.js`).

Measured:
- tests/test_wasm_fused_elementwise.py: an op-rich batched law emitted
  fused equals the same module emitted as kernel calls bit for bit, and
  books less memory.
- Texel law: 784 -> 18 ns a row, reserved 9.2 MB -> 393 KB, 1 ulp from the
  per-call scalar module.
- All 16 per-row stages of the scope compile complete: 3-13 KB each, 7-25 s
  each.
- The page against v3 (per-call sim, scalar-loop batches):
  - sim 12 -> 5.5 ms a frame, draw 10.6 -> 7 ms a pass;
  - luminance equal to 9e-15 of its peak.
- Landings are equal to 1e-13 except the yoke field. There the old scalar
  module is the wrong one: its continuous cosine series gives
  cos(0) = 1.0000000013 (1.3e-9). Not changed here.
- On :8766: sim 4 ms a frame, draw 9 ms a pass, 99% of real time, nothing
  dropped.
- Also run: test_wasm_core_product, test_wasm_multiblock_callee,
  test_wasm_float32_storage, test_wasm_core_int64,
  test_half_integer_pow_identity.

Not covered:
- Broadcasting spans of different shapes in `emit_span_elementwise`.
- Fusing the `where_double` and `Cast` loops into a run.
- The direct (scalar) lane's continuous cosine error at 0.
