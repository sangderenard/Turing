2026-12-04 AbstractTensor linalg.solve compiles natively under a real ProgramABI contract (MEASURED, claude/abstract-lambertw on f633b629 + this change):

Correction to 20261204T181615Z: it is NOT "the first program to put generic
AbstractTensor helper bodies through the native lane". f1df34d52 (2026-10-04)
compiled this same solve through tools/compiler_probes/probe_solve_c_lane.py
(LLVM, 2x2 and 3x3tie, max abs error 0.0). Since then the compiler changed
under that probe; the refusals below are what the present compiler needed.

Repro (each seconds to ~3 min, no full law lowering): scratch slices with
`lower_ast_source_to_ssa` + ProgramABI values `storage span, dtype float64,
rank, shape, python_type "src.common.tensors.abstraction.AbstractTensor"`,
LLVM -O0, numpy comparison:
  entry `lu(matrix)` -> `_lu_decompose_inplace(matrix)` : 2x2 err 0.0
  entry `solve_sys(matrix, rhs)` -> `solve(matrix, rhs)` : 2x2 err 0.0, 3x3tie err 0.0
  entry -> `solve_gauss_jordan(matrix, rhs)` (new, below)  : 3x3tie err 2.2e-16

CONTRACT SPELLING (the probe was stale): every present compiled contract
(electrical_llvm, native_law_kernels, external_functions) states a tensor's
python_type as `src.common.tensors.abstraction.AbstractTensor`; the October
probe states bare `AbstractTensor`. probe_solve_c_lane.py now uses the
defining identity.

Fixes, each at the writer, each with its receipt comment in the source:
- glsl_deployment_strategy `_decide_value_shape`: a settled `get_dtype` is a
  dtype handle recorded `opaque_ref` (as `_forward_substitute`'s captured
  handle already was), not "no record": `_lu_decompose_inplace`'s
  `dtype = U.get_dtype()` captured into the retained `for k` loop was an
  untyped capture ("region value 5 has no settled dtype").
- tensor_ssa_lowering: `unsqueeze(0|-1)` of an exact rank-0 scalar is
  `broadcast_to((1,))`, lowered by the existing "broadcasting an exact scalar
  is a fill" arm (`scalar_fill`). `pivot_value = (row*hot).sum(dim=-1)` is a
  whole reduction, a scalar by the scalar-ownership convention (hazard
  20261104 compressor boundaries); the runtime unsqueeze branch of 0b26eeaf8
  refuses non-span sources. TRIED AND REVERTED: a static view alias of the
  scalar -- concordance refused "physical transport disagreement" (scalar vs
  span (1,)); that refusal is correct.
- fortran_c_shell `_canonical_program_abi_type_identity` + node_special_cases
  `FRONTEND_TENSOR_IDENTITY`: the frontend tensor identity a `Tensor`/
  `AbstractTensor` annotation states (`tensor_annotation_identity`) is the
  repository class, keyed by its defining identity. Two spellings had made a
  two-arm native union whose type-tag formal no caller bound
  (`unbound_callee_formal`, solve and _lu formal A -> unlinked
  `__plan_callsite_N__` reached LLVM).
- ssa_result_type_resolution `settle_call_result_types`: a single
  non-aggregate call output is read through `callee_view_ids` /
  `semantic_view_output` like an aggregate projection; and a Ret carrier that
  the AGGREGATE_PASSTHROUGH_REBINDING book row names as the replacement of
  exactly one semantic value with a declared view reads that value back, so
  `static_view_proof` types it. Program: solve's `x.squeeze(-1)` (60, (2,))
  rebound to its storage 58 (2,1); the caller's result was typed (2,1) rank 2
  and enrich later revised only its shape -> "physical concordance
  disagreement rank: 2 versus 1". (A parallel frame-link reader edit was
  tried and removed: not needed once settlement reads the view.)
- Carried from f633b629 (earlier this day; still in): edge-merge dtype
  placeholder, _physical_type_arms rank from exact shape, linked receiver
  name join, precompile_to_ssa widthless int seed, frame-link storage-view
  rank. Restored from f633b629 after an over-eager revert: the reducer
  accessor and the two glsl get_dtype static-choice hunks (their removal
  re-opened "get_dtype in _axis_index has no settled dtype").

linalg: owner's `like`/`cast_like` helpers kept as written (5f0e51cd5). New
`solve_gauss_jordan(A, b)`: SOLVE_SOURCE's Gauss-Jordan with partial
pivoting stated in the same whole-axis masks. Eager vs numpy: 102 systems
(n=2,3,4,6, tie, zero diagonal) worst 3.3e-11 (ill-conditioned 6x6);
batched multi-rhs 3.6e-15.

OPEN:
- probe_solve_c_lane.py (torch.linalg.solve frontend source) now lowers but
  the final concordance refuses 11 findings "ordinary type ABI does not
  derive directly from its exact source_value_class cell" on formal 0 of
  `_row/_column/_axis_index/_one_hot_axis/_pivot_mask/_first_occurrence/
  _masked_pivot_rows`. Observed: e.g. `_masked_pivot_rows` fork 7 formal M's
  VALUE_TYPE_ABI cites class cell of specialization 06cc09cc...; the audit's
  ordinary set for that value's canonical base is the unspecialized cell and
  specializations 1823dea0.../1324a70e.... The audit could see this only once
  the arm identity became the defining identity (before, bare arm vs
  qualified class: identity not in alternatives, check skipped). The direct
  AbstractTensor route passes the same audit.
- Gate not rerun.
