2026-12-01 STUDIO CAMERA BACK FIELD: 100 DEGREE CAP REMOVED (MEASURED, Windows, base 14a1649b)

Article item: newsletter 262a5e39da9d4d759d4e93c7f2c1b364, section 2 "Current
development status", remaining work 1 to 6 ("Diagnose the pytest collection
failure and execute the revised Python tests", "Confirm agreement between
JavaScript, Python, live rendering and photographic rendering", "Record the
hazard", "Update STUDIO_CAMERA_BACKS_2026-11-11.md", "Obtain the final commit
identity", "Submit the branch"). Item 7, landing and deployment, is the owner's.

Owner report: live rays refused a 6 x 6 back on the widest lens with "Live rays
stopped: Back field of view; increase focal length or reduce back if too wide
must be between 0.001 and 100." The 15 mm profile on the 56 mm gate is a
123.64 degree field.

Where the 100 came from: a48590dec (2026-11-07) validated the first photo
request with `_number(fov, 5, 100)`, an input range with no derivation;
0951e1e9f (2026-11-10) copied it onto the back-resolved field. Neither commit
nor its receipt states a physical reason.

What the rays need: both the photo and the live worker launch the analytical
camera with slope tan(field/2) = gate/(2f)
(spectral-analyzer demo_pluck_gl.py, "Analytical thin-lens path"); that is
finite for every positive finite focal length and diverges only at 180
degrees. The housing is placed behind the launch plane
(camera_designer/camera_frame.py thin_lens_housing_frame) and clips no ray.
The Spectral worker enforces no field bound of its own.

Changed: `marble_camera_back.py` (new `rectilinear_field`, 0 < field < 180),
`web/marble_camera_back.js`, and the incoming `camera.fov_degrees` check in
`marble_photo.py` (`_camera_field`) and `marble_live.py` when a back is
selected. Unchanged: the 24 mm reference range without a back (5-100 degrees
in spirit: FOV_MIN_DEGREES..100), the 10.07 mm focal floor it implies in
`marble_lens_contract.py` and `web/marble_lens_controls.js`, and the Phong
preview's `< 179` guards. Widest field now reachable: 172.3 degrees (300 mm
custom back at the 10.07 mm floor).

Measured:
- `node tests/meowdoku_camera_back_check.mjs` PASS, with new cases: 6 x 6 at
  15 mm and at 10.07 mm resolve, and a zero focal length is refused.
- `node tests/meowdoku_lens_controls_check.mjs`, `meowdoku_marble_live_check.mjs`,
  `meowdoku_marble_photo_camera_check.mjs`, `meowdoku_camera_binding_check.mjs` PASS.
- Scratch probe through `_camera_config` + `apply_camera_back` with the real
  Spectral lens collection: shortest profile fisheye_15mm, 6 x 6 gives
  123.6428 degrees with slope 1.866667 = 28/15; 4 x 5 gives 144.9489 degrees;
  180, 0 and NaN are refused.

- `tests/test_meowdoku_camera_back.py`: 47 passed in 2.66 s, run as
  `SPEAKTOME_REPO=C:/dev/Powershell/speaktome C:/dev/Powershell/srv/python/python.exe -m pytest tests/test_meowdoku_camera_back.py -q`
  with `MEOWDOKU_STATE_DIR` pointed at a scratch folder. The file imports
  `meowdoku.server`; the system Python 3.11 and the repository venv lack
  `cryptography` and fail at collection, and the service interpreter needs
  `SPEAKTOME_REPO` because the checkout has no sibling speaktome. The run
  includes the rewritten `test_custom_and_wide_field_bounds` (it asserted the
  old refusal) and the new
  `test_six_by_six_on_fifteen_mm_reaches_still_and_live`: the 123.64 degree
  field passes `decode_upload` and `update_live` with slope gate/(2f), and a
  live edit to 180 degrees is refused.

Not green / not run:
- No GPU exposure was made. The change is a validator change; no shader was
  rebuilt and none needs to be.

Hazard that remains, and is the owner's open decision: nothing that grows with
field angle is modelled on the analytical path. Distortion, cos^4 illumination
falloff, coverage (image circle), barrel or housing vignetting and field
curvature are all absent, so a lens that would not cover a 6 x 6 back in
reality still fills it evenly here. The profile coefficients
(distortion_k1/k2, vignetting) are carried in the lens contract as "retained,
not applied"; no profile carries an image circle.
