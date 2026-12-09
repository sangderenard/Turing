2026-12-08 Precision section: a law's Boolean literal is truth, and copied shapes cite their source (MEASURED, claude/precision-section-bool-inputs-1208):

Program: the unchanged `engine_toy.probe_insert.GROUND_LEAD` law (workspace
main) through `tools/build_law_nodus_row.py --value dt=1e-10
--precision-samples <72 rows> --precision-tier faithful`, turing main
`2cedae10`. Its `settled` is `Piecewise((~short, near), (slow*dt <= -1, far),
(False, True))`.

1. Refused in `plan_precision._captured` (`ValueError: setting an array element
with a sequence`). Captured value `t220 = AbstractTensor.where(t65, t218, t219)`
was a tensor of `Precision` objects. `t219` is the literal `False`; the
section promoted it (`t219 = Precision.of(AbstractTensor.tensor(t219), 4)`,
the constant promotion of `64c13130`), so the Select chose between a bool
tensor and a wide number. Wrong records: SSA `Const %t219` (payload Python
`False`, source `BooleanFalse`) and `Select %t220` (both arms truth) were
declared float64. Writer: `_compile_sympy_equations_uncached`'s blanket dtype
stamp, which already declared predicate operations bool but not a Boolean
literal or a Select of two truth values. Fix: the stamp reads truth from the
graph in topological order (predicate, `const` with a `bool` payload, Select
whose `if_true` and `if_false` are truth). Second side, at the section's
input promotion (`materialize_precision_sections`): an input whose producer
is declared bool enters the section as it is (a constant one stays in the
section's constant ids); every other input is promoted as before.

2. Then refused in native lowering: `post proven_shape
(('probe_ground_lead__precision_section|shape', 3), 277): Derived names no
source cell`. Node 277 is `t169 * t172` (`precision_mul`); its shape (1,) was
copied from operand 262 (`precision_sin`). Writer:
`specialize_python_precision_widths.publish_tensor` posted the proven shape
with no sources, so it succeeded only when the value already had a shape-state
row. Fix: `publish_tensor(value, descriptor, from_ids)` derives the proof from
the source values' proven-shape and shape-state cells; the operator, promotion
and pack callers pass the value they copied from.

3. OPEN, not fixed here. The ground lead then reaches LLVM and is refused:
`precision_section..._planned_region_10: Add: elementwise Add over span %t194
has an operand whose shape does not broadcast to the result by static
extents`. A fast reproduction (about 55 s) is the law
`gap = Piecewise((x*(sqrt(2) - float(sqrt(2))), And(x > 1, x < 3)), (0, True))`
at batch 1 with `PrecisionPolicy(samples={x: [0.5, 1.5, 2.5, 4.0]}, ulps=1)`;
it has no Boolean literal and fails identically, so it is not caused by fix 1.
Traced in `lower_python_precision`'s `collapse`: value 30, a wide Select, has
limbs `(1,), (1,)` but channel-shape row `((), (2,), 2)`, so the collapse Add
is declared `()` over rank-1 storage. Value 29 beside it is correct `((1,),
(1, 2), 2)`. The same gap shows earlier: in the ground lead, operand 245
(`precision_select`) had no tensor descriptor when 277 was specialized. The
planting of `precision_select` / `precision_abs`
(`topological_reducer`, the `AbstractTensor.where` / `abs` branch) names the
operation and class but gives the result no shape, unlike wide methods (whose
callee return carries one) and operators (widest operand). Not yet decided
where that shape is owned; see the continuation.

Measured: `tests/test_precision_boolean_literal_select.py` (new, 2 tests) fails
both on clean `2cedae10` (literal declared float64; capture refused) and passes
with the fix. With the fix: `test_precision_pipeline.py`,
`test_precision_constant_promotion.py`, `test_precision_surface.py` and the new
file give 94 passed, 4 failed; the four are
`test_source_compiler_runs_precision_pipeline_at_completed_module_seam[2,3,4]`
and `test_c621_precision_span_limbs_cross_regions_and_write_output`, the same
four Codex recorded on clean `f78428b0`; re-measured, the same four fail on a
clean `2cedae10` worktree (333.8 s). `test_symbolic_equation_compiler.py`,
`test_symbolic_law_batch_materialization.py`,
`test_symbolic_abstract_tensor_stage.py`, `test_precision_surface.py`,
`test_python_bool_numeric_add.py`: 50 passed, 5 failed with the fix; the same
5 fail on clean `2cedae10` (glyph_sequence_format source_call_actual_formal
refusal and others). The concordance audit was not run.
