# Cross lost its callable identity before the full norm

On bc2628813 the YoungMan constructor stopped after 837.9 s with an
untyped multiply in norm. Both operands of _build_triangle_map cross
332 were float64 vectors of width three at discovery. The cross result
never had a shape. The norm on that result opened an unspecialized copy.

Run py -3.11 -m pytest -q tests/test_source_cross_norm.py. Two such
vectors reproduce the same norm value 13 refusal on bc2628813. The
static method reports power_scale._static_seam.<locals>.seam. The
public symbol previously had no receiver. In one identity book,
ingesting the installed cat then cross signatures demonstrated an
actual source_callable_signature disagreement on that single symbol.
The signature and axis tests both failed on the dc3497281 tree (5.81 s).

The reducer now preserves the installed static slot in the symbol row.
The descriptor, factory code, captured name, scale rule and original
must agree. A public declaration also requires the captured function's
identity to resolve to the same program. Its source Python identity
derives from the call and the wrapper signature. The program uses the
existing trailing-vector cross geometry and native expansion. It cannot
claim trailing output when a larger right rank would move the left
component axis. Neither the scaling layer nor the algorithm changed.

The isolated LLVM run gave norms 12, 0 and 5 with zero gated findings
and no external calls in 96.58 s. These are hand-computed checks.
All three tests passed in 95.62 s after tracing canonical projections
to the original signature instead of assuming a single direct edge
on every relabeled row. The expanded native case still failed at norm
on the dc3497281 tree in 58.39 s. Both static cat controls, the runtime
batch control and the full-norm control passed. The full constructor
must be retried after this commit.
