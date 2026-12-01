2026-12-01 Exact hull features and live Studio D12 (MEASURED)

Following c6bad996d70a4e23c5a9c360d0f9a33945066d6f. The first live Studio
integration landed on main in PR1667; its contact-patch settling follow-up is
review9cbc4b09d0a84d54b5fd221251c53356. This additional change remains on the
managed Studio branch until that review lands. No STM publish/restart run.

Static hull preparation now retains the original hull vertices/triangles and
adds contactFaces/contactEdges. Rational arithmetic proves identical planes
of the exact native-f32 coordinate constants. One halfspace representative
per identical plane and real ridge edges feed the existing AbstractTensor
SAT/manifold law. No angular threshold, decimation, or vertex movement is
introduced; a one-ULP fold remains a real ridge. A triangulated cube retains
its12 triangles but compiles6 contact planes and12 ridge edges instead of
12 planes and18 edges. The renderer still uses the full source mesh.

Validation:
-12 focused collision/compiler tests pass in8.06s, including finite triangle
 separation, small face footprints, exact coplanarity and one-ULP folds.
-2 actual Studio product/admission/native GPU tests pass in89.02s. These
 execute the product's state and uniform ABI, verify tumble/orientation and
 tabletop contacts, and recover a body crossing the inward room floor.
-Actual Studio D12 detail48/zero bevel: startup158.295s including compilation
 on NVIDIA Ampere; original scene, original renderer, native ComputeRuntime.
 Existing arrow controls cause rotation. After a short nudge and20s rest,
 omega=[.00015584,-6.48e-9,-.00012591]rad/s, KE1.17e-10J, n_nan=n_out=0.
 This is nearly stationary, not an assertion of exact zero residual motion.
 Further15s held steering stays inside the authored room.
-Recorder receipt has115 consecutive native frames/steps (12substeps/frame).
 Independent ffprobe decoding confirms115 VP9 frames at24fps. Per-frame
 focus/aperture and model time are retained. Playback fps is not solver dt.
 Local test transport is in-process; public Nodus deployment is not claimed.

Evidence: build/studio-d12-feature-live.log, build/studio-features-native.log,
build/studio-live-d12/studio-rigid.webm and recording.frames.json.

Limit: this exact feature reduction does not solve dense bevel scaling.
Detail48 D20 bevel.04 still has552 hull vertices,1076 distinct native planes,
1626 ridge edges. Existing support/BVH composition remains continuation
4bb978aca1c2448da694f9333fa110fb. The active physics goal is not complete.
