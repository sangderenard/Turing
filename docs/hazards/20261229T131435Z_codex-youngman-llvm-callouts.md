# Geometry dtype operands and specialized string parameter seeds

The exact dtype receipt for each failed geometry tensor constructor named
the right literal and the right output dtype. Its literal cell was a
read-scope copy and cited its prior literal rather than the canonical
operand directly. The audit now follows that exact same-value copy chain
to its originating literal and still checks the original consumer edge
and settled output type.

The four historical seed failures were an empty SSA adoption under a
logical string glyph-span ABI. The specialized formals actually passed
interned scalar tokens. The seed now posts the scalar storage, rank, and
width from its exact planner string specialization. The audit requires
the callee formal's named specialization and ABI causes. Generic string
spans and declared sequence formals retain the span check.

The targeted cast and seed suite passed five tests. The negative seed
checks override only the audit's read in the fixture, since the packed
identity cell store is read-only.

The next audit reached exact token constants that had been freshened after
an SSA identity collision. Their resident objects already carried the
scalar proof, but the new rows recorded only dtype and shape.
Collision freshening now copies the incumbent row's physical fields when
its dtype and shape match the value being freshened.

Both precisions passed final concordance and produced accepted repository
SSA. LLVM's repository emitter then refused a raw string payload in an
integer constant. The emitter now uses the incumbent string-token
encoding when the destination is a scalar I64 slot. The focused LLVM
test compiled and executed that path.

The retained geometry SSA still cannot produce an LLVM artifact. Both
precisions report missing emission for `Indexed` and `get_tensor`,
structural slice selectors, and two dynamic sequence capacities. F32
also reports unlowered axis reductions. The exact counts and functions
are in `geometry-llvm-shortfalls.json` under
`F:/scratch/codex-eigen-base-math/youngman-final-concordance/`.

The unchanged YoungMan constructor ran cold and warm in both precisions.
Each pair matched its prior output digest, kept 11 Python reads in each
case, and made 11 Python writes cold and zero warm. All four constructor
runs recorded zero native calls. The LLVM cache predicate was exercised
separately after the constructor. See `constructor-and-llvm-routes.json`.
