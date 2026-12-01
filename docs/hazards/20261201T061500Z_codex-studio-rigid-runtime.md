2026-12-01 Studio resident hull compiler repair (MEASURED, INCOMPLETE PRODUCT)

Following 95b8bb41995151b49ece2714b82210efcd44c2cc. The existing live Studio
D6/D12/D20 integration remains the product. No STM publish/restart was run.
This change repairs compiler defects found while attempting to keep detailed
hull tables resident instead of unrolling every axis/vertex into shader text.

Exact authored tensor-row destructuring now derives scalar dtype/shape from
the matrix and its actual target identities. Crossed, duplicate and wrong-width
bindings are refused as evidence. SSA row projection addresses the original
matrix with both row and column indices; previously it manufactured separate
collection-column formals. A compiled four-row weighted sum returned zero
instead of 1914 before this repair. Native LLVM now returns 1914 for int32
and 239.25 for the fractional float32 input.

LLVM recognizes the existing callee-less Call/tensor_operation=extent query
used by source loop bounds. No alternative source entry or loop runner is
introduced. Structural indexing also preserves an exact callsite extent:
it previously marked a (3,) input dynamic and oscillated during the real
Studio SAT source specialization. Explicit three-component subtraction and
triangle-edge tuples expose the existing 3D algebra without changing it.
The unit-vector and normal-selection tuples likewise spell their three axes
explicitly; no dynamic hull traversal is unrolled by those expressions.

Validation:
- Seven row provenance/native tests pass (29.08s), including real LLVM DLL
  execution on integer and fractional float inputs, negative entries and
  all three columns across four rows.
- Ten existing Youngman pair-selector cases pass in the combined run.
- Static vector callsite shape plus collision tests: 13 passed, one skipped
  (17.34s). The skipped test needs wgpu in that Python environment. The
  incumbent live Studio native evidence is recorded in the previous receipt.
- The broader formal-shape suite has twelve failures with both the repaired
  planner and its previous source definitions (42 existing cases pass).
  build/check_studio_shape_baseline.py reverses only this change's planner
  edits in memory; it does not alter checked-out files or the tests. These
  unrelated fixture/ledger failures were not suppressed or repaired here.

Important limits:
- The whole existing SAT source now gets past row-index dtype and the
  structural oscillation. Explicit vector components also get past the Div
  element-class failure, but compilation stops at captured unit[0] formal17
  in its nested interval helper (missing call record). Dense-hull
  source/native integration is NOT complete.
- A separate vector-row dot source lowers to SSA but LLVM refuses a row
  view load representation. The vector test checks shape settlement only;
  it does not claim native dot execution.
- The unfinished source-contact entry is retained only as ignored diagnostic
  material in build/studio_source_contact_module.py, not a production option.
  Existing Studio's AbstractTensor contact/solver path remains authoritative.

Evidence: build/tensor-row-final.log, build/tensor-row-regressions.log,
build/studio-row-collision.log, build/studio-vector-shapes.log,
build/studio-shape-baseline.log, build/studio-source-contact-static.log.
The final closure blocker is in build/studio-source-contact-axes.log.

Actual Studio D4 checked after these algebra-preserving tuple changes:
- Original Studio UI/scene, Phong buffers and ComputeRuntime, NVIDIA Ampere.
  Startup83.25s includes compilation. A short right-arrow nudge tips the
  tetrahedron to a face, retaining its real rendered mesh and rigid pose.
- After20s rest, position is unchanged at [.0039497553,1.52621877,.0039736517];
  omega=[1.09585e-5,-4.71281e-6,1.40698e-5]rad/s, KE8.54553e-13J.
  No NaN or out-of-room states. Further15s held steering stays in the room.
- Receipt232 consecutive native frames492..723, steps5904..8676. Independent
  ffprobe confirms232 VP9 frames at24fps. Every frame retains lens metadata.
  Fixture transport is in-process; this is not a public Nodus/publish claim.
- Evidence build/studio-d4-live.log and build/studio-live-d4/studio-rigid.webm.

Continuation: 4bb978aca1c2448da694f9333fa110fb. The physics goal stays active.
