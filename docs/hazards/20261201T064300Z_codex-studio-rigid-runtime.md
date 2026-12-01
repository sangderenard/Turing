2026-12-01 Studio resident hull compiler closures and row views (INCOMPLETE PRODUCT)

Following 8f0c3a6e57b551c93b2de753d8fbddab9b50a4e1. Studio's existing
live rigid-body integration remains authoritative. No publish/restart run.

Three measured compiler defects repaired:
- Exact matrix-row targets consumed only by a nested closure can lack a
  region-value entry. Read their already-concorded scalar shape/dtype instead
  of refusing the exact declared row projection.
- Aggregate specialization preserves closure/external binding kinds on its
  member inputs. Record closure formals while the accepted specialized source
  graphs are available; the outer function catalogue need not own those graphs.
  Preserve those receipts when the outer catalogue is subsequently reconciled.
- Scalar indexing of a matrix can retain implicit trailing axes. Preserve that
  semantic operation for existing tensor-layout lowering instead of making a
  scalar GEP/load that reads one element and misclassifies the row as a pointer
  table. No new tensor runtime or backend substitute was added.

Validation:
- tests/test_source_tensor_row_iteration.py: 12 passed in 58.50s. Includes native
  LLVM DLL execution of all matrix columns/rows, integer and fractional input,
  flat/nested closure captures updated each loop iteration and invocation, and
  vector dot products with implicit, explicit and negative row selectors.
  The dot test now checks actual numerical output, not only shape settlement.
- Existing index dtype scope and slice-preservation checks: 2 passed.
- Six neighboring native-object hand-authored SSA tests fail on missing physical
  structure identities both with and without this indexing change. The baseline
  script reverses the branch predicate in memory only. No fixture was suppressed
  or unrelated ledger repaired. Logs: build/studio-row-address-regression.log,
  build/studio-row-address-baseline.log.
- Native output evidence: build/studio-row-views.log. Row-view source uses the
  existing C backend SSA reference for tensor lowering; float32 conversions to
  its double helper are explicit, not a pointer-width reinterpretation.

Unfinished: the complete convex_triangle_sat source still fails before SSA on
the nested interval's untyped unit[0] capture. Its callsite aggregate descriptor
is (None, None, None), unlike the now-working typed matrix-row closure cases.
Tracing those leaves reaches the untyped `axis` loop input in
`enumerate(axes)`, before dot/normalization. The reduced
build/studio_axis_collection_check.py reproduces row-typing failure with a
matrix, a tuple of vectors, and a list extended by row tuples. The retained
loop composer handles enumerate, but the eager descriptor writer only handles
exact zip and direct tuple targets. No guessed dtype was added; an attempted
late descriptor rule made no difference and was removed.

The source-contact prototype remains ignored diagnostic material under build/;
no failing production path is enabled and no dense-hull speed claim is made.
Continuation 4bb978aca1c2448da694f9333fa110fb; physics goal remains active.
