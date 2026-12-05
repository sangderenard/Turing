2026-12-05 Ground-lead Precision sections compile and preserve the settled output (MEASURED, codex/precision-lane-truncation):

Program: `probe_ground_lead` from the workspace's landed `be6a545` SymPy law,
`pieces_from_equations` with `PrecisionPolicy(samples=72 rows,
ulps=PRECISION_TIERS["faithful"])`, batch 1. The sample grid is four lead
presets (clip, spring, 150 nH / 2000 ohm, 150 nH / 600 ohm), six `dt` values
from 1e-11 to 1e-3, and three source/current/voltage states. Native DLL vs
each law output evaluated at 60 digits: worst relative error
3.122724782242905e-14 (lead voltage, 2000 ohm, dt=1e-11); worst current
1.1667389496377392e-15. No nonfinite results. The 2026-12-05 handoff's
earlier narrow-lane receipt was 1.85e-11 relative; these are dated receipts
from different source and compiler revisions, not an A/B run on one tree.
The older, pre-`be6a545` law compiled with this compiler branch but retained
a 7.07e-13 relative long-step cancellation. Re-expressing that same exact
law as steady state plus its direct far propagator gave 3.12e-14; the landed
workspace law already uses that settled form. The production probe rows have
not yet been wired to pass a Precision policy.

Concordance records and writers fixed here:
- Two `materialise("exp", order)` calls for orders 38 and 22 tried to post
  different `FUNCTION_OUTPUT` values to `('exp_core', 0)` in one identity
  book. `signal_symbolic.materialise` now names each core by its order.
- Precision expansion re-used a callee output's SSA id for a caller `Load`.
  The callee's control-scope physical row could not serve the caller's
  physical structure. `lower_precision_operations` now mints caller ids,
  records them on the call's output binding, and retains the callee ids in
  `callee_output_ids`.
- The collapsed result's occurrence had a channel-derived shape while its
  posted `SSA_VALUE` row retained an earlier shape; a later refresh restored
  the wrong one. The collapse writer now revises that row from the
  `PRECISION_CHANNEL_SHAPE` fact.
- A `where_double` predicate had logical bool dtype but physical double
  storage. Its later occurrence was loaded as i1, so 1.0 read as false.
  Publication and same-scope refresh now copy the posted physical layout.
- A static `(4,)` Precision `Select` posted a span but LLVM emitted only
  element zero, then collapse read uninitialized later elements. The
  repository module emitter now loops over every declared Select span, and
  the public dispatch sends span Select there.

Native samples: `sin`, `cos`, and `tan` at 1, 2100, and 1e6 radians;
`atan` at -2, -0.5, 0.5, 1000; `abs` and `where` on four lanes; and
`sinh`/`cosh` at 0.5 and 350 and `tanh` at 0.5, 1, 350 matched their
80-digit references rounded to binary64 in the sampled lanes. An independent
overflow defect remains: native `sinh(710)` and `cosh(710)` return NaN where
the true finite binary64 result is about 1.1169973830808555e308;
`tanh(710)` returns NaN instead of 1. The eager identities likewise form
overflowing exponentials. This is outside the ground-lead sample range.

Regression gates: `test_precision_surface.py` and
`test_rational_precision.py` 43 passed. Combined LLVM/return-state/precision
run: 85 passed, 3 skipped, 4 failed; the four failing return-state cases
are identical on the clean `9ed7ba7` parent (19 passed, 4 failed there).
The new physical-bool and static-span Select tests pass. Other selected
source-lowering suites had the same failures on both trees:
`test_precision_pipeline.py` 4 failures and the complex/shader/reducer group
5 failures. `tools/audit_identity_concordance.py` lowered `mapping` with
0 findings; six other cases refused before producing a concordance report,
matching the clean parent's pre-existing audit state. `git diff --check`
passed. No newly failing case was identified in the compared suites.
