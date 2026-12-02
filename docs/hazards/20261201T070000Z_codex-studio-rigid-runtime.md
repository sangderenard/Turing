2026-12-01 Studio streamed SAT axes and resident enumerated rows (PARTIAL)

Following 4c049711a9bdd313f60aca368c55599ab721e4f1. The active goal is still
the actual Studio rigid-body product. No publish/restart or server change.

Studio's existing convex_triangle_sat now traverses its ordered axis set
directly from faces and edges, retaining one axis instead of a mutable list
of all face/ridge crosses. It keeps the triangle axis first, every hull face
next, then every hull-edge/triangle-edge pair in the original order. No axis,
mesh feature, contact law, tolerance, or tie behavior is removed. Its three
components are explicit at branch joins for source typing.

Compiler repairs on the existing path:
- A shared exact_enumerate_row_binding correlates the two authored Name
  targets with the source row and counter. Eager descriptor publication and
  retained control composition use that same relation. Existing nested
  destructuring and counter start offsets retain their existing handling.
- indexed_load now uses its existing contiguous shaped-row view operation
  for a declared tensor matrix's whole row. A successful LLVM compile had
  been copying only the first float into a three-float allocation, leaving
  two values uninitialized and returning NaN in the numerical test. The row
  is now addressed at induction*row_width without copying a scalar into it.

Measured validation:
- tests/test_source_tensor_row_iteration.py: all 14 pass (98.54s); actual
  LLVM DLL execution includes start=0 and start=3 enumerated matrix loops,
  normalized tuple captures, every row/column, nested captures and row views.
  The two newly repaired execution tests also passed alone in 15.03s.
- tests/test_meowdoku_studio_rigid_collision.py: 12 passed, one skipped
  (15.09s) after the final component spelling. The skip needs Python wgpu;
  no new browser/native speed or public deployment measurement is claimed.
- Old/new SAT comparison is exactly equal on all outputs for 1024 triangle
  lanes against a 32-vertex, 60-face, 90-edge hull, including degenerate
  triangles and internal-edge flags. This checks contact classification,
  minimum penetration, normal components and internal-axis selection.
- Three adjacent enumerate control tests pass. One existing nested-zip
  fixture contradicts its own induction assertion and fails identically with
  the new helper disabled in memory; it was not changed or suppressed.

Evidence: build/studio-row-final.log, build/studio-enumerated-views.log,
build/studio-stream-components-comparison.log,
build/studio-stream-components-collision.log,
build/studio-enumerate-control-regression.log,
build/studio-enumerate-control-baseline.log.

Still incomplete: the full resident source contact compile now reaches a
missing dtype on Mul value6 in _dot, rather than the earlier unit[0] closure
formal. build/studio-source-contact-stream-components.log is the receipt.
No failing source-contact option is exposed in production. Studio still uses
its existing AbstractTensor trace and compiled physics integration. General
dense-hull source/native scaling remains ticket4bb978aca1c2448da694f9333fa110fb.
