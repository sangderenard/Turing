2026-12-01 Studio inward room contacts and verified frame encoding (MEASURED, actual Studio page and native kernels)

Branch: codex/studio-rigid-runtime, following 59eceb81fe17ce9e01f7a1f5157d506f54314f63.

The previous live steering check escaped the room. A two-sided triangle SAT
changes its exit normal after the body's center crosses a plane and loses
intersection after the whole hull crosses it. The admitted, fully verified
inward room surfaces now retain their authored halfspace side. Existing finite
footprint clipping still rejects contacts outside each triangle. Ordinary
scene triangles retain their finite, two-sided behavior. This is not CCD.

The Studio light rig is fixed to the captured initial subject target during a
native run. Previously every subject movement re-aimed static fixtures and
changed their geometry after collision capture; some directions also tripped
the strict stand horizontal-vector predicate and aborted the recorder.

Native state remains padded over scene triangles, but the display pack has one
body ID rather than 5,628 padded points. Physics and display pose still come
from the incumbent compiled law and Studio renderer.

The existing frame-locked recorder now awaits browser WebCodecs backpressure
and muxes explicit timestamped frames with unmodified, locally vendored
Mediabunny 1.66.5 (MPL-2.0, license exported). It compares packet timestamps and
counts before marking the receipt verified. Each receipt retains the compiled
step/model time and frame lens. Playback FPS is labelled as playback cadence;
it does not change native physics time. MediaRecorder fallback is explicitly
unverified. PNG and ordinary capture behavior are retained. No scene renderer,
physics backend, runtime CDN, or canvas upload was introduced.

Measured:
- Four selected collision/scene-product tests passed in 34.92s, including
  actual WebGPU recovery from a cube wholly below the inward room floor with
  initial downward velocity 6 m/s. Finite footprint and non-room two-sided
  behavior are also covered.
- Three recorder/controller/export checks passed in 0.40s. The asynchronous
  encoder test holds a frame pending and verifies stop waits before finalizing.
- Actual local Studio page, detail-48 D6 (zero bevel), original 103,936 subject
  faces and 5,628 scene triangles, NVIDIA Ampere: 133 consecutive compiled
  snapshots recorded at 890 x 844. Receipt and independently decoded ffprobe
  count both equal 133; VP9, 24/1 FPS, duration 5.542s. Native steps 4,992..6,576
  span 2.2 model seconds and playback spans 5.541667s. Each frame has lens data.
- Held ArrowRight for 15s: frame 1,468 ended at [7.30981,0.310198,-5.66382]m,
  inside the authored room. Diagnostics: n_nan=0, n_out=0, n_live=1;
  vmax2=3.6778e-10. Earlier broken run escaped hundreds of metres.

Evidence: build/studio-live-check/run.log, recording.frames.json,
studio-rigid.webm, active.png. Test fixture uses actual Sessions/page/compiler/
ComputeRuntime/Phong; it substitutes in-process request transport for the
Nodus HTTP hop. No production publish/restart performed; operator owns STM.

Still open: full-scene tabletop rest jitter remains; detailed/beveled hull
startup/scaling unqualified; native narrow phase still evaluates all triangles;
source-compiled BVH composition and integration review remain. D20 live check
is in progress. Do not mark the physics goal complete from these D6 results.
