2026-12-01 Studio resident row indexing (PARTIAL)

Following a050eff4a040881870025228e402cb2d24875847. Work remains inside
Studio's existing compiled rigid-body path. No publish/restart was run.

Measured compiler failures and fixes:
- A runtime scalar integer selecting a matrix row retained an unlowered
  Indexed operation. Tensor lowering now selects the complete retained axes
  through the existing checked repository index-select kernel. Negative
  indices and out-of-bounds errors retain that kernel's semantics.
- Imported llvm.memcpy.p0.p0.i64 now records destination argument zero as
  its write effect. Missing positional effects had classified the source as
  writable and prevented the existing physical input conversion machinery.
- Physical call adaptation now shares the existing imported-pointer witness
  used by pointer storage inference. Native int64 pointer formals had been
  mistaken for scalar int64 values, blocking int32 span conversion.
- Studio SAT computes its current triangle edge from the triangle table
  directly. Dynamic lookup into a tuple of computed edge vectors had left
  _dot without dtype evidence. Axis order and arithmetic are unchanged.

Validation:
- Native row execution: float32, float64, int32 above 2**30 and int64 above
  2**60; every component matches, positive/negative indices work, both bound
  errors raise IndexError. No integer-to-float loss is accepted.
- Full row/collision regression: 30 passed, 1 Python-wgpu-dependent skip in
  132.39s (build/studio-runtime-row-final.log).
- Imported copy effect and adjacent checked-gather execution: 8 passed,
  48 deselected in 39.23s (build/studio-copy-gather.log).
- Existing/changed SAT outputs exactly equal on 1024 triangle lanes against
  a 32-vertex/60-face/90-edge hull, including degeneracies/internal-edge flags
  (build/studio-direct-edges-comparison.log).

Limitations: the generic float32 row selector uses the existing double kernel
and explicit physical conversions, potentially converting the source buffer;
this is correctness evidence, not a dense-hull throughput claim. The full
resident Studio SAT source compile advances past _dot but currently refuses
Indexed value 185 as an unresolved host scalar. It is not exposed as a
production option. The already integrated Studio AbstractTensor trace and
compiled physics remain the working path. Dense source/native completion is
tracked in ticket 4bb978aca1c2448da694f9333fa110fb.
