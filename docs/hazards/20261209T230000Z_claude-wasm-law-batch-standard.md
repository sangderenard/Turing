2026-12-09 Web standard for hot loops over a law: turing.wasm-law-batch.v1; the module lane gains Pi and the validation import (MEASURED, claude/half-integer-pow-identity)

Problem: a page that ran a compiled law over many rows called Wasm once per
row from JavaScript. engine_toy's CRT scope made 83,000 texel-law calls per
frame, each writing 11 inputs and reading 1 output through a slot memory.
`ssa_scalar_batch.add_scalar_batch` already loops a scalar law inside Wasm,
but its only web host was Studio's (float32/int32, capacity 16384, Studio
file verification), and the module lane could not emit a symbolic law
carrying Pi or signal-core faults.

Change:
- `src/compiler/wasm_law_batch.py`, `build_wasm_law_batch(module, law,
  capacity=, shared=)`: the order the existing pieces run in, plus a
  manifest naming every column.
  - The contract's exp/log signal cores, as the direct lane applies them
    under `continuous`.
  - Then `add_scalar_batch`.
  - Then `emit_ssa_module_to_wasm_core`.
  - The manifest's columns have role input, shared or output; it also
    records the parameter order, the reserved bytes and the imports.
- `examples/meowdoku/web/turing-wasm-law-batch.js`: the general host.
  - It places each column once in the module memory and hands out
    typed-array views by name.
  - Shared scalars are passed by value, and each batch is one call.
  - It records fault codes and refuses a count over capacity.
  - `web_export.py` copies it to the site root.
- `emit_ssa_module_to_wasm_core`:
  - `Pi` uses `materialize_pi`, like the direct lane, C and LLVM.
  - A call to `turing_validation_error` imports it from `turing` (i32),
    reports the code and traps. The direct lane returns instead; a module
    function may owe its caller results, so the batch throws and publishes
    nothing.

Measured:
- tests/test_wasm_law_batch.py: for a law with exp, sqrt, pi and one shared
  scalar, the batch output equals the direct lane bit for bit on 10 rows,
  including exp(-800). Over capacity is refused.
- CRT scope texel law, 82,944 rows of a real frame in Node: batch 5.7 ms,
  per-call 35 ms, every value identical.
- Scope draw pass with texel and phosphor as batches: 10-13 ms, against
  27 ms per-call, every texel identical over 40 passes. On the :8766 site
  the draw went from 24 to 46 passes a second with no frames dropped.
- Also run: test_half_integer_pow_identity, test_wasm_core_product,
  test_wasm_multiblock_callee, test_wasm_float32_storage and
  test_wasm_core_int64: 27 passed.
- test_studio_compiled_batch cannot be collected here: there is no
  `camera_designer` module in this environment.

Not done:
- The host still fills one row per (landing, texel) pair in JavaScript;
  expanding a window inside Wasm needs a loop shape add_scalar_batch does
  not have.
- The Studio host is not moved onto this one.
