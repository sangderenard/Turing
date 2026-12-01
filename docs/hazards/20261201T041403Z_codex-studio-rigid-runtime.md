# Live rigid state in the actual Studio renderer; robustness remains open

Managed Turing checkout `codex/studio-rigid-runtime`, based on `8033d0932`.
The current task is the displayed Studio subject against the displayed Studio
environment. No alternative scene, renderer, JavaScript integrator, surface-node
particles, or precomputed animation is added.

`build_visible_scene` now uses Studio's mass, COM, full inertia and contact
controls, extracts the authored exterior's convex envelope without moving its
retained vertices, and preserves every original render face/material. The
incumbent tensor-pass compiler emits quaternion/COM rigid state and finite
triangle contact/lever-arm impulse math from AbstractTensor. Triangle columns
are immutable native feeds; one body occupies lane zero. All source triangles
participate in the compiled contact reduction, rather than copying the solver
once per triangle. Particle-particle contacts are off.

Browser admission checks the real JSON wire representation (JSON changes -0
to 0) while in-memory transition checks remain exact. Studio camera typed
arrays are captured as exact numeric arrays before JSON/frozen frame staging.
The finite-state check uses an exactly representable f32 scaling bound; Chrome
rejected the previous decimal maximum-f32 literal. The large default capture
crosses the existing bounded Nodus result transport as a validated gzip
envelope; artifact bytes and SHA-256 receipts are unchanged.

The actual draw loop consumes the compiled model transform. It no longer
builds and reads back a second full mesh for each displayed physics frame.
The ordinary Studio transparency combiner still rebuilds its shared transparent
mesh when the model changes; this is not a claim of zero mesh uploads. The
existing arrow/D-pad gravity control now drives the rigid runtime, and the
existing frame-locked recorder receives that runtime's native samples.

## Measured

- `tests/test_meowdoku_studio_scene_prepare.py` and
  `tests/test_meowdoku_studio_rigid_dynamics.py`: 27 passed in 189.85 s,
  including native WebGPU finite-triangle and actual room/table execution.
  The 876-triangle room/table fixture compiles to 89 dispatches and about
  2.5 MB WGSL. Its cube rests above the actual tabletop.
- `tests/test_meowdoku_studio_pictures.py`: 15 passed, one existing skip,
  2.40 s. Compressed roundtrip and corrupt length/hash/truncation rejection.
- Node dynamic geometry (including typed camera regression), Phong partition,
  native request, checkpoint, and 24 compute-state checks pass. Pose-only
  display extraction is tested to avoid any per-frame subject.faces access.
- Prior focused source compiler checks: seven passed in 60.69 s. The small
  aggregate formal fix publishes a missing empty operand record at member
  creation; the native tuple-loop regression tests counts 0, 1 and 5.
- Actual current Studio handler/page in headless Chrome on NVIDIA Ampere:
  detail-48 D6, zero bevel, 103,936 original subject faces, 5,628 environment
  triangles. Native state advanced through frame 895 / over 10,000 steps,
  and the existing direction input changed translation and quaternion.
  A second stationary run reached frame 490 / step 5,880 in the same Studio
  renderer, with a visible numbered die on the table. Preparation takes
  minutes on this host; it is not yet a quick-start experience.

The browser fixture is `build/studio_live_check.py` (ignored local test data).
It uses actual Sessions/make_handler, compiler products, ComputeRuntime and
Studio canvas. It substitutes an in-process queue transport for the Nodus
HTTP hop; this run does not certify production Nodus routing or the public
site. It does not start/restart/publish a production service. The owner runs
stm publish/restart. Screenshots and artifacts are in `build/studio-live-check`.

## Still open; do not call the goal complete

Sustained steering escaped the room: at frame 895 the subject was hundreds of
metres outside. The active finite-triangle law is discrete and two-sided;
high-speed passage and compliant contact orientation require investigation.
That run proves live integration and exposes a contact failure, not successful
containment. No scientific accuracy or continuous collision guarantee is made.

The active law evaluates all triangles; source-compiled BVH traversal is not
composed into this product yet. Hull features still unroll in narrow phase;
large curved/beveled hulls are not qualified by the eight-vertex cube result.
Live frame-locked recording verification, robust full-scene contacts, detailed
Platonic hull performance and repository review/integration remain required.
Physics continuation ticket: `79a6b0fe51004f46932b5a0fe48fadbd` (v13 at writing).
Other unfinished work remains in its existing continuation tickets.

Native GPU tests use the optional wgpu package from the earlier managed
checkout's `build/rigid-webgpu-validation` via PYTHONPATH, plus
`NODUS_TOOLS=C:/dev/Powershell/nodus/tools`. Browser fixture uses service Python
with scoped Playwright in `build/studio-browser-tools`. No torch fallback.
