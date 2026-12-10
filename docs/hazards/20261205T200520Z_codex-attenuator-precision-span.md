2026-12-05 Compensated attenuator Precision span follows settled graph extent (MEASURED, codex/attenuator-precision-span):

Program: the unchanged `engine_toy.probe_insert.ATTENUATOR.law()` from
workspace `085e5ec`, compiled by `src.compiler.native_package.pieces_from_equations`
for batch 1. The 54-row grid covers the 1x, 10x and 100x presets, six `dt`
values from 1e-12 through 1e-2, and three probe-voltage/charge states.
The native narrow piece compiled in 14.23 s. Against the same SymPy law at
60 digits its worst voltage error was 1.85e-16 relative; the worst charge
case was 1.0833 relative at a reference of -2.42338e-29, an absolute error
of 2.62533e-29. Four charge cases exceeded 1e-12 relative. The small
absolute scale is caused by the compensated divider's near-zero charge,
but the loss of its remaining digits is real conditioning.

`PrecisionPolicy(samples=the 54 rows, ulps=PRECISION_TIERS["faithful"])`
initially compiled its source through SSA but LLVM refused this instruction:

    probe_attenuator__probe_attenuator__precision_section__specialized_9ae83a9ec2c0__planned_region_0
    Add %t59, lowered_from=precision.collapse
    operand shapes (1,), (1,); result shape (), physical storage span rank 1
    shortfall: operand shape does not broadcast to result by static extents

The same value's `SHAPE_STATE_PAGE` row was resolved to static `(1,)`, while
`PRECISION_CHANNEL_SHAPE` recorded `((), (2,), 2)`. The writer was
`carry_precision_through_ssa.carry`: it copied the provisional occurrence's
empty `.shape` instead of the already settled graph shape. It now reads that
static shape-state row when the occurrence is provisional and records the
shape-state cell in the channel fact's provenance. The resulting channel
row is `((1,), (1, 2), 2)` and `%t59` and both operands are `(1,)` spans.
LLVM's broadcast refusal is retained.

The repaired faithful-policy DLL compiled in 31.64 s. On all 54 planning
rows, both outputs exactly matched the 60-digit reference rounded to
binary64. On a disjoint 45-row `dt` sweep (1e-11, 1e-9, 1e-7, 1e-5, 1e-3),
every voltage matched and the largest charge difference was one binary64
ulp, 2.80260e-45 absolute / 1.15648e-16 relative at the near-zero
100x output. The narrow DLL retained four charge cases above 1e-12 relative
on that holdout sweep. The production canvas rows have not yet been wired.

The workspace's `engine_toy/compile_probe.py` ABI hook also failed when the
public compiler called `values_for_function(method_owner=...)`: its wrapper
accepted no `method_owner`. The probe wrapper now forwards and records the
keyword on the separate workspace branch `codex/scope-probe-attenuator`.

Regression: the new focused shape-state test passed. The full changed
`tests/test_precision_pipeline.py` suite gave 58 passed and four failed in
386.52 s. The four failing names are the three widths of
`test_source_compiler_runs_precision_pipeline_at_completed_module_seam` and
`test_c621_precision_span_limbs_cross_regions_and_write_output`; the clean
`f78428b0` parent reproduced exactly those four failures in 298.50 s.
The changed and clean-parent `tools/audit_identity_concordance.py` runs both
lowered `mapping` with 28 rows and zero findings. Each had the same six
lowering refusals before a concordance report: `view`, `toplevel`, `energy`,
`controller`, `controller_untyped`, and `oscillator`. No new finding was
identified in the audit comparison.
