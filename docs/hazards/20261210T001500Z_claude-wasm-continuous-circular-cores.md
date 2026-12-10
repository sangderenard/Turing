2026-12-10 Wasm continuous solver: sine and cosine are the circular signal core (MEASURED, claude/half-integer-pow-identity)

Program: `engine_toy/crt_scope_law.py`, compiled by `emit_ssa_function_to_wasm`
under the deploy contract with `trig_solver="continuous"`.

Wrong record:
- `Sin`/`Cos` were an odd series through r^13 after reduction onto
  [-pi/2, pi/2]. The truncation reaches (pi/2)^15/15!, about 7e-10.
- cos(0) came out as 1.0000000013. The yoke's unit axis had a component
  above 1, and the field differed from the AbstractTensor batch cores
  (`Math.cos`) by 1.3e-9 of its peak.

Change: `_exp_log_signal_cores` (the `continuous` legalization) now also
takes Sin and Cos.
- They are respelled to the math vocabulary the signal cores route (`sin`,
  `cos`), as this lane's `_TABLE_OPS` and `_SSA_MATH_IMPORT_OPS` already
  equate them. They are lowered through `circular_double`: correctly
  rounded, with a domain fault on +-inf.
- The core table itself is unchanged, so other lanes under
  `signal_cores` route as before.

Measured:
- tests/test_wasm_continuous_circular.py: sin and cos under the deploy
  and prove contracts are within one ulp of mpmath from 0 to 1e300 (2^60,
  1e15 and 12345.678 included), and cos(0) is exactly 1.
- Also run: test_ssa_wasm_exp_log_cores, test_half_integer_pow_identity,
  test_wasm_fused_elementwise.
- The scope (v5-3745473012602b08): landings and luminance identical to
  v4; the scalar and batch modules agree to below 1e-13.
- Cost: crt_amplifiers runs its sine and cosine once per sample, so the
  sim is about 2 ms more a frame (6.5 ms in Node).
