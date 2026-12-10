2026-12-02 STUDIO: GRADIENT-PROBE CALIBRATION PROTOTYPE (EYE CHART, FROZEN PROBES, ARROWS) (base 53c0e1f7 + claude/colour-science)

Owner, 2026-12-02: "run little classifiers and monitor their gradients without updating to run
a special calibration on scene lighting, a tool that always points the parameters in the
direction of making an eye chart and an image register as efficiently as possible." Design
(owner chose tumbling E, matched filters, arrows plus Step):
GRADIENT_PROBE_CALIBRATION_DESIGN_2026-12-02.md (session notes).

What is here:
- studioEyeChartArtwork / "Add eye chart (tumbling E)" gobo: 8 rows x 5 E's, 0.1 logMAR
  steps, seeded orientations, QR STUDIO-ACUITY-v1 (symbolBounds and quiet-zone bounds).
- qrCardToImage (marble_calibration_map.js): card -> image through the QR corners, same
  solver as calibrationImageMap.
- marble_vision_probes.js: frozen ideal-observer probes. Patch = 8x8 area-averaged cells
  (same footprint as the templates), in contrast units (exposure-invariant); logit_k = Q.T_k /
  sigma^2 with sigma^2 = 0.35^2 + 8-bit display quantisation at that brightness. Cumulative
  row acuity, ink/paper tone probe (authored 5.17 stops), objective = acuity - 0.5 * tone error.
  Display-side gradients (eye gain, three curve units) from one frame by inverting the current
  curve per sampled pixel.
- marble_vision_probe_panel.js in the viewer-eye section: Read eye chart, Measure scene arrows
  (nudges phong-exposure and the key strengths +/-0.25 stop, restores them), Step (one bounded
  step along all arrows). viewer_eye createEyeCurve gained nudge().

Measured (synthetic render through a known card map, tests/meowdoku_vision_probes_check.mjs):
sharp chart 8/8 rows; heavy defocus lowers only the smallest rows (acuity 7.87); crushed ink
(tone 0.00 stops) gives zero display-side arrows (Studio's eye acts on the encoded frame, so
only scene exposure can recover it); a clipping frame gives eye gain -0.50 per stop.

Two probe designs failed and are recorded in the code comments: point-sampled patches and
softmax-of-normalised-correlation both scored a blurred chart ABOVE a sharp one (0.90 sharp vs
0.95-0.98 blurred), which would have pointed the arrows toward defocus.

Open / not verified:
- Not run in a browser. Registration needs BarcodeDetector; Chrome on Windows may not provide
  it, in which case the panel says so. Corners are taken as the QR SYMBOL square (Shape
  Detection spec). The existing exposure card (detectCalibrationQr -> calibrationImageMap)
  maps the same cornerPoints to its quiet-zone square: one of the two conventions is wrong by
  four modules. Not changed here; needs a browser check.
- The ideal observer saturates: across ordinary exposures every row reads, so tone carries the
  exposure signal. Scene-side arrows are finite differences on live Phong frames.
- Rays and the colour probe are not included (design: later).
