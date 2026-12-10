2026-12-02 STUDIO: VIEWER EYE NORMAL IS THE LOG-AVERAGE; THE EYE LEARNS A THREE-UNIT CURVE (base 66a39258)

Owner, 2026-12-02: "let's take a look at adjusting what we think is eye normal ... can we give a
whole different curve to try to slowly learn to conform to? just a couple neurons and darks,
mids, highs ... more eye-like, more brain-like".

Eye normal: viewer_eye.meterImage also returns the centre-weighted log-average (geometric mean)
luminance, and eyeError adapts to it (falls back to the arithmetic centre mean for meters
without it). A half grey/4, half 4xgrey frame: arithmetic mean > 2x grey, log-average at grey.

Learned curve (viewer_eye.createEyeCurve): three units on 2-stop-wide bumps at -4, 0 and +2
stops from grey, each a gain in stops learned by a delta rule (20 s time constant):
- darks: the centre-weighted 10th percentile, lifted while below -3 stops;
- mids: the median, held on grey;
- highs: the 99th percentile, pulled down while above 0.95 white;
- a unit whose condition holds relaxes toward zero.
Gains are bounded at +-1 stop, so the slope stays >= 0.09 and the curve never inverts. It acts
on luminance in the lens pass (marble_studio_dof.js, both shaders, both paths: uEyeCurve), so
colour ratios are kept. Studio learns it from the same eye meter (0.2 s cadence), shows the
gains in the eye status, and the "Eye slowly learns its own curve" checkbox (on) turns it off
and resets it.

Measured: tests/meowdoku_eye_curve_check.mjs (monotone for all corner weights; closed loop on a
scene with shadows 6 stops under grey and clipping highlights learns darks +1.00 (bound),
mids +0.07, highs -0.35; slow; hold and reset). meowdoku_viewer_eye_check.mjs and the 9
DOF/eye/live node checks are identical to base (the GPU DOF check needs WebGL, absent in node,
on both). The shader is not GPU-compiled here.

Glass shine and DOF (owner question, same day): no glass pass is composited after the lens
pass; every glass draw, including the secondary field, lands in the DOF target before
finish(). Glass pixels are blurred at the glass surface's own depth, so anything reflected in
the glass is exactly as sharp as the surface. On a sphere focused through its middle, critical
focus falls on the silhouette, so the rim is the sharpest part (owner's own diagnosis).
