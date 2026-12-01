# Rigid contact stages and web traversal; Studio activation remains open

Work on `codex/studio-contact-startup`, following `fec65666d`. The active task
is rigid Platonic solids/convex hulls in the actual Studio scene. The old
surface-vertex particle mode is removed; its useful spring construction lives
separately in `studio_mesh_blob.py`. No replacement renderer or recorded motion
is used to stand in for live Studio physics.

`aafacc462` retains loop-carried tensor subscripts through structural folding.
Before the correction, `table[at]` in a source `while` lowered to `table[0]`.
Native LLVM tests now match distinct table values at zero, one, five and sixteen
iterations, with both `for` and `while`. The existing LLVM-to-WASM path imports
the existing `turing_validation_error` channel and links Zig compiler-rt after
configured clang emits the object. Checked multiplication previously failed to
link `__multi3`; overflow checks have not been weakened or replaced by wrapping.

`contact_candidates_source` walks the existing stackless scene BVH with native
source loops and caller-owned AbstractTensor spans. Four queries against 400
triangles match the reference on LLVM and WebAssembly through the existing
TuringGraphProgram page loader: nearby, empty, all triangles, and zero-radius
boundary. The web run also deliberately overflows a candidate stride and
receives native fault 86. Eight source/index tests passed in 53.15 seconds;
nine neighboring index/shape regressions passed in 152.71 seconds.

`7a9739f4d` includes rigid pose/impulse laws, finite triangle SAT and manifold,
existing Studio mass/COM/inertia capture, and authoritative quaternion transport
through the incumbent compute snapshots/recordings. Native WebGPU testing caught
a real resting-face defect: using only the SAT-translated support feature left
a tilted cube rocking at 1.81 rad/s. Face candidates now retain their individual
penetrations, finite projected-edge crossings and line/convex-hull intersections.
The same GPU runs 720 consecutive steps of a tilted 20 mm cube: it rotates and
settles within 0.2 mm, with speed below 0.01 m/s and spin below 0.1 rad/s. A second
lane outside the source triangle falls below -4 m. Five focused GPU/geometry
tests passed in 16.73 seconds. The generic GPU helper is test transport only.

Twenty-four compute state checks and the dynamic geometry, retired-mode rejection,
checkpoint, native request and coordinate handoff Node checks pass. Old tests
were updated for removal of the spring-material request argument and for the
existing one-percent table clearance; the clearance itself was not changed.
The standalone product-check script needs a manifest argument; an invocation
without it is not evidence of a product failure or a completed product check.

## Explicit remaining work

The browser still refuses non-spherical native products. No live Studio convex
tumble has been demonstrated. Compose per-step scene traversal, finite contact
manifolds and the rigid solve into the actual Studio product, keep every nearby
scene surface including room faces, carry all admitted mechanical controls,
and bind the compiled COM/quaternion back to the subject's render origin.
Verify the actual Studio renderer and frame-locked recorder, then integrate.
The current SAT/manifold tensor graphs and native GPU proof do not certify
large-mesh scalability, continuous collision detection or arbitrary inertia
torque-free precession. Do not report these as a finished scientific engine.

Physics continuation: `79a6b0fe51004f46932b5a0fe48fadbd`. Direct WASM-module
lowering shortfalls are deferred as `af4c23282acf4aaba0c3466eda086f35`; the working
LLVM-to-WASM route is the active path. Other unfinished visual/import/lens work
is in the existing continuation tickets. The owner runs stm publish/restart.

For web traversal tests on this Windows host, use system Python with
`NODUS_TOOLS=C:/dev/Powershell/nodus/tools` and
`TURING_WASM_CLANG=C:/Program Files/LLVM/bin/clang.exe`. Native GPU tests used
the optional wgpu package in `build/rigid-webgpu-validation` via PYTHONPATH;
without wgpu those hardware checks skip and must not be claimed as executed.
