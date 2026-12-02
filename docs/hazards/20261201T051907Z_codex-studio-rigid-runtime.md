2026-12-01 Actual Studio contact patches settle after a D20 tumble (MEASURED)

Following 44e803165bcc171ce66cc8ce5999e99922a18bdf on codex/studio-rigid-runtime.

The longer real Studio test showed residual D20 rocking after a short nudge.
Inspection of the actual captured native state found two contact artifacts:
an internal table diagonal could supply an exposed-edge SAT normal, and an
interior point on that diagonal added an extra compliant spring beneath the
D20's triangular support face. Neither represents an independent surface of
the table. This change fixes them in the incumbent compiled contact law.

Static preparation marks only oppositely traversed, paired, exactly coplanar
native-f32 edges belonging to the same body. Boundaries, folds, different
bodies and ambiguous/duplicate faces remain ordinary finite edges. A new
immutable scene_triangle_seams feed carries three edge bits. When such an
edge supplies the SAT axis, face clipping uses its owning plane and the
correct two-sided exit; authored inward room faces remain inward. Native
checkpoint validation accepts the published static feed schema and checks
the feature bits. Original triangles/vertices/materials remain intact.

The global contact reducer now discards candidate points already covered by
three active, co-oriented selected contacts in the contact plane. It keeps
outer corners and other planes. It uses the existing 1e-7m contact-coordinate
tolerance for clipping, not a topology repair. All moving-body math remains
AbstractTensor compiled through Turing, with no sleeping or angular damping
added. D20 gets its three extreme support points; the square D6 retains four.

Measured actual Studio (detail48, zero bevel, original renderer and scene):
- D20 short ArrowRight nudge, then release: near end of recording omega was
  about .0023rad/s. After another20s: omega=[6.0173e-7,8.4376e-9,-2.3818e-9]
  rad/s, kinetic energy1.95094e-15J, vmax2=6.15391e-13, n_nan=n_out=0.
  COM=[.000920927,1.53161621,.002364645]m; it settled on the table. Continuing
  with15s held steering kept it inside the actual room.
- Recorded177 consecutive native snapshots; independent ffprobe decoding
  confirms177 VP9 frames at24fps. Focus target/distance/aperture and native
  step/model time remain recorded for each frame. Preview DOF was turned off
  using the existing control for a clearer diagnostic video.
- D6 real Studio run: omega approximately2.46e-7rad/s at frame525, COM height
  1.52933717m. Four equal corner springs predict .000436m static compression
  from mass .0038490018kg, gravity9.81, and effective stiffness21.650635N/m
  per corner. Measured compression .000436335m differs by .335micrometres.
  This is an independent static force-balance check of the declared compliant
  contact law, not a claim that the effective settings represent real glass.
  The UI now labels rad/s and no longer retains the retired explicit sphere
  solver's200rad/s ceiling. It accurately explains edit/recapture behavior.

Validation:10 non-hardware collision/feature tests passed in10.20s, including
paired-edge/fold/different-body/duplicate rejection and contact-patch coverage.
Two exact native Studio product/admission/room-table tests passed in86.95s
after the final patch reduction. Studio checkpoint Node checks pass. The
actual D20 and D6 runs both retain finite state and containment under steering.

Evidence: build/studio-d20-patch-rest.log, build/studio-d6-patch-rest.log,
build/studio-d20-contact-inspect.log, build/studio-d20-contact-covered.log,
build/studio-live-d20/studio-rigid.webm and recording.frames.json. Test queue
transport is in-process; the renderer, compiler and runtime are actual Studio.
No public deployment or STM publish/restart is claimed.

Detailed bevel/large convex scaling remains continuation4bb978aca1c2448da694f9333fa110fb.
Measured detail48 D20 bevel .04:552 hull vertices/1100 hull triangles from
138240 rendered faces. The small-hull live proof does not certify that case;
compose the existing support/BVH mechanisms into this same Studio path.
The parent physics goal remains active; do not declare general scientific
accuracy or continuous collision detection from these bounded measurements.
