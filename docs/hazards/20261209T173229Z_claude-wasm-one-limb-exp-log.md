2026-12-09 Wasm continuous solver: Exp/Log are signal cores; deploy builds them at one limb (MEASURED, claude/wasm-one-limb-exp-log)

Program: `engine_toy/crt_scope_law.py`, all 18 stages (workspace branch
claude/oscilloscope-machine), chained in Node the way a page runs them:
each stage's Wasm outputs feed the later stages.

Wrong record under `trig_solver="lut"` (the default; unchanged here):
- The exp table clamps its argument to [-30, 6] and the log table to
  [1/4, 64] (`wasm_math_tables`).
- The phosphor decay exp(-frame/tau) has an argument in the thousands. Wasm
  returned exp(-30) where the value is 0. texel_energy was 5.7e-21 where the
  value is 2.7e-2382, and luminance was -358,109 where it is 0.
- Each stage module carried its own tables, about 4 MB, so the 18 stages
  came to about 45 MB.
- Under `"continuous"`, Exp and Log raised KeyError: there were no tables
  and no series.

Change:
- `emit_ssa_function_to_wasm(trig_solver="continuous")` now lowers Exp and
  Log through `lower_transcendentals_to_signal_cores`, with the split
  two_product (Wasm has no single-rounding fma). This is the same route
  `wasm_scalar_power_signal_cores` takes for powers.
- `core_width` is 1 when the contract has `inexact_identities` (deploy,
  fast) and 2 otherwise.
- `lower_transcendentals_to_signal_cores(core_width=)` and
  `WideExpansionEmitter(core_width=)` are new keywords. Only the exp and log
  routes read the width; every other core stays at 2.
- `exp_expansion` and `log_expansion` gain width-1 paths:
  - `_exp_one_limb`: the reduction r = x - k*ln2 is carried in 2 limbs and
    collapsed once; the proof core runs at 1 limb; the rescale by 2**k is
    exact.
  - `_log_one_limb`: the square roots and the e*ln2 restore stay at 2 limbs,
    because at 1 limb they measured 29 ulp. The log1p core runs at 1 limb.
- `add_expansions` and `multiply_expansions` at width 1, on single-limb
  operands, emit the plain Add or Mul. renormalise gives the same double
  there; the error terms it carried were dead.

Measured on 20,000 arguments each over the whole double range, against
200-bit mpmath (Node 22):

| | ops | time per call | worst error | correctly rounded |
|---|---|---|---|---|
| exp, 1 limb | 269 | 82 ns | 1.01 ulp | 91% |
| log, 1 limb | 2,991 | 154 ns | 1.5 ulp | 89% |
| exp, 2 limbs | 4,386 | 693 ns | 0.5 ulp | 100% |
| log, 2 limbs | 12,435 | 2,870 ns | 0.5 ulp | 100% |

Math.exp and Math.log in the same Node take about 15-20 ns each, at
0.78 and 0.80 ulp.

Measurement hazard: lowering the cores without `two_product_flavor_scope("split")`
makes every two_product's residual zero in Wasm, and even the 2-limb core
then measured 491 ulp.

CRT chain under continuous and deploy, combined with
claude/wasm-share-value-locals: no faults.
- texel and phosphor are exact where the reference is finite.
- Stages using exp/log/pow agree to 1e-14 or better.
- The remaining errors of about 1e-9 are the continuous sin/cos series
  (7e-10, unchanged).
- Modules total about 1.6 MB; crt_yoke_solve alone is 1 MB of pow cores.

Tests: new `tests/test_ssa_wasm_exp_log_cores.py`, 6 tests:
- deploy stays within 1.1 ulp for exp and 1.6 ulp for log;
- prove stays within 0.5 ulp;
- exp(-5480) is 0;
- the math.exp overflow and math.log domain faults are still reported.

Existing tests:
- test_sympy_power_signal_core, test_ssa_wasm_scalar_cfg,
  test_ssa_wasm_signal_primitives, test_ssa_wasm_negative_integer_power,
  test_wasm_container, test_wasm_sequence and test_native_int_overflow_checked
  pass.
- test_transcendental_signal_cores and test_tensor_transcendental_signal_cores
  give 37 failed and 10 passed on this branch, and the same 37 failures, by
  name, on main 9e5d7c93. One cause read: transcendental_policy("scientific")
  now returns backend_intrinsic where the tests expect signal_cores. Not
  investigated further.

Not changed: the lut default, sin/cos under continuous, and the C, LLVM and
Fortran lanes (they pass width 2 as before).
