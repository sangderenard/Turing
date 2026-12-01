2026-12-01 Studio native startup and tabletop resting contact (MEASURED, live Studio and compiler tests)

Following 85968b236fe4ebbcde76b5c65381e6654aa53632 on codex/studio-rigid-runtime.

Actual Studio's D20 compiled and ran with the preceding full module (12 hull
vertices, 20 faces, original detail-48 render geometry). Its 134 submitted video
frames independently decoded as 134 at 24 fps, and sustained steering stayed
inside the full authored room with n_nan=0/n_out=0. This is a live compiled
subject in Studio, not a detached renderer or a motion prebake.

Startup measurement found 53,161 local values in the D20 narrow-phase entry
and 17,914 in its solve entry. The existing tensor-pass compiler now optionally
cuts dispatches by instruction count and uses its existing live-range arena
storage across cuts. Studio requests 1,024 instructions. This alone made
startup worse (483.119s); it was not accepted as a performance improvement.
The compiler additionally exposes each exact generated entry with its shared
declarations. Studio publishes these as a checksummed module bundle; the same
ComputeRuntime validates entries against its ABI and creates each pipeline
from its entry module in batches of eight. It no longer asks the driver to
optimize all unrelated functions for every pipeline. Other callers retain the
existing defaults. The subsequent real D20 page reached live state in 59.273s,
including capture/build; D6 in 48.252s. Maximum generated D20 entry locals were
1,615 in the measured split build. There is no handwritten physics WGSL.

The D6 still jittered on the table at about 0.7 rad/s. Inspection of its actual
captured contact state showed one table triangle selecting a nearly parallel
SAT edge axis. The existing face classification then projected onto that
edge's supporting plane rather than the actual triangle plane, dropping two
incident corners across the table seam. Face clipping now consistently uses
the actual face plane, preserving the selected side and finite extent. The
regression fixture reproduces the missing corners. Contact math is also kept
world-oriented but COM-relative through the impulse lever arms, avoiding
unnecessary subtraction of metre-scale world coordinates for millimetre
features. This is a translation identity; no damping/sleep hack was added.

Measured after correction in actual Studio: at D6 frame 496/step 6,012,
omega=[-7.6232e-7,-1.1338e-7,6.1011e-7] rad/s. The recording's focus target and
COM height remain stable; 131 frames submitted and independently decoded as
131. Sustained steering still remains inside the room, n_nan=n_out=0.

Validation:
- 17 collision/dynamics tests passed in 107.57s, including hardware execution,
  the table-seam regression, inward-room and finite-edge contacts.
- 12 compiler budget/module tests passed in 7.75s: native split and combined
  modules preserve uniforms, long-lived values, masks and gather dependencies
  at budgets 1, 7, 32 and unbounded; invalid budgets refuse.
- Two exact Studio product/admission/native scene tests passed in 39.78s after
  module publication and COM-relative integration (before the final face-plane
  correction, which the 17-test and actual D6 runs cover).
- Existing Node checks: 24 compute state, nine hidden preparation lifecycle,
  Studio native request and checkpoint passed.

Evidence: build/studio-d20-live.log, build/studio-d20-live-budget.log (stopped
only its isolated test browser after it reached frame210),
build/studio-d20-live-modules.log, build/studio-d6-live-contact.log,
build/studio-contact-relative-tri.log and build/studio-contact-plane.log.
Browser test uses real Studio handlers/UI/compiler/runtime/renderer with
in-process queue transport. Production Nodus HTTP and public deployment remain
separate; no STM publish/restart was run. Owner owns those scripts.

Still not certified: complex curved/beveled hull scaling, nearby-only native
traversal composition, continuous collision detection and general scientific
accuracy. Current source triangles are evaluated in parallel, not replaced by
an SDF stage. Detailed hull preparation can still be expensive. Goal remains
active pending the remaining scope and repository integration.
