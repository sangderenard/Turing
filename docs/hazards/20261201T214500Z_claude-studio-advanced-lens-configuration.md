2026-12-01 STUDIO LENS PANEL: ADVANCED LENS CONFIGURATION, FOCUS STEP BY DECADE (MEASURED, Windows, base a8439118)

Owner request (2026-12-01): tilt, shift and the thin/thick toggle belong in the
lens configuration, nestled into an advanced lens configuration, together with
barrel extenders; the focal distance control needs sub-millimetre increments at
the small end through a nonlinear step.

What existed (main at a8439118):
- Thin/thick: the "Optical camera" select `photo-optical-mode`, first control of
  the lens panel `photo-lens-controls`. Request field `camera.optical_mode`
  ("analytical", "compound-manifest-four-group", "compound-four-group") with
  `compound_focal_length_m`, `compound_zoom`, `compound_glass`.
- Shift: `photo-shift-x/y`, loose in the same panel. Request field
  `camera.tilt_shift`, two numbers in sensor half-sizes, each within 1.
- Tilt: `photo-tilt-x/y`, loose in the same panel. Request field
  `camera.lens_tilt`, two angles in radians (page travel 30 degrees).
- Barrel extenders: none. No Studio control, no request field. The only
  existing law is Spectral's `camera_software/base.py` `LensTransform`
  (`extension_mm`: effective focal length = focal + extension, field narrowed
  to match; focus and aperture are not touched there). The Studio worker does
  not use `LensTransform`.
- No panel was named "lens configuration" or "advanced lens configuration" on
  main, on the live tree or on any recent remote branch.

Changed (page only; no request field, server validator, worker or receipt changes):
- `web/marble_studio.html`: a nested `<details id="photo-lens-advanced">`,
  "Advanced lens configuration", inside the lens panel now holds the optical
  camera select with its note and glass choice, shift X/Y, tilt X/Y and their
  note. Element ids are unchanged. Its summary carries the current state
  (`photo-lens-advanced-state`), so a thick lens, a shift or a tilt is visible
  while the section is closed.
- `web/marble_lens_controls.js`: `focusStepMm` sets the step of the axial focus
  number field to a hundredth of its decade: 0.01 mm below 10 mm, 0.1 mm below
  100 mm, 1 mm below 1 m, 10 mm beyond. It was `step="any"`, which browsers
  step by 1 mm. Typed and programmatic values are not rounded. The logarithmic
  focus slider is unchanged.

Reading that is mine, not the owner's words: "focal distance" is taken as the
axial focus distance (1 mm to 10 m), not the effective focal length (10.07 to
500 mm). The focal length field still has `step="any"`.

Measured:
- `node tests/meowdoku_lens_controls_check.mjs` PASS, with a new case: the
  section's placement in the real page markup, unchanged `optical_mode`,
  `tilt_shift` and `lens_tilt` on the request, the state line, and focus steps
  with unrounded typed values.
- `node tests/meowdoku_camera_back_check.mjs` PASS.
- The page markup was opened as a static file in a browser: the nested section
  sits in the lens panel's grid and opens. Scripts do not run from a file
  address, so this is layout only.

Not green / not run:
- `tests/meowdoku_macro_actions_check.mjs` fails on `studio-orbit-lock` missing
  from its harness, and `tests/meowdoku_rangefinder_panel_check.mjs` fails on
  "Kernel fetch 404"; both fail the same way without this change.
- Not exercised on the running site. The published page changes only after this
  lands and the web assets are published.

Not done: barrel extenders. Adding one needs a new request field and a decision
on its physics (field only, as in Spectral's `LensTransform`, or also the focus
conjugate and the effective aperture).
