2026-12-02 STUDIO PROJECTION FAMILIES IN THE RAYS, FOCUS ABOUT THE PUPIL (MEASURED CPU ONLY, Windows, base 501521c1)

Article 262a5e39 section 3 ("Separate projection geometry from the lens
prescription"), the ray part. The law and the three fields landed earlier
(review 52eb58ab, marble_projection.py / web/marble_projection.js).

Owner direction (2026-12-02, one on one), answering where a non-rectilinear
thin lens focuses: "traced lenses should already supply focus unless they are
done wrong if you put the glass in the right shape and place it will be right
so long as you focus on the pupil". So: the analytical lens focuses on the
sphere of radius focus_distance_m about its pupil for every family except
rectilinear, which keeps its plane (SENSOR_ANALYTICAL_FOCUS_2026-11-09.md in
Spectral). Traced lenses (compound modes) get nothing added.

Request field camera.lens_projection: rectilinear (default, absent),
equidistant, equisolid, stereographic, orthographic.
- fov_degrees stays the film's slope angle, 2 atan(gate / 2v), for every family.
  The shader turns it back into film coordinates (fu, fv in units of v), so the
  Phong preview and the live ray reader keep one number
  (studio_dynamic_reader compares fov_degrees exactly).
- The family's own horizontal, vertical and diagonal fields at v are reported in
  projection_fields (None/null where the gate reaches past the image circle).
- Refused: an unknown family; lens tilt with a non-rectilinear family (tilt
  moves a plane, these focus on a sphere); lens_projection on a compound mode
  (the glass forms its own projection).
- Live updates change only named fields. The page now always sends
  lens_extension_m (0 when none) and lens_projection, so taking extenders off or
  returning to rectilinear in a live view clears the server's value. Before this,
  a zero extension was left out and the old one stayed: a defect from review
  861bef63, fixed here.

Spectral branch claude/studio-projection-rays (demo_pluck_gl.py, both workers):
uniform uProjection; studio_projection_angle(code, film_r) inverts the family;
film outside the image circle `continue`s (no ray, stays dark); otherwise
focus_pt = eye + (F cos theta + radial sin theta) * max(uFocusDist, 1 mm).
The rectilinear statements are unchanged and the branch is uniform, so
rectilinear output is the same program path as before.

Measured (CPU only):
- Spectral tests/test_sensor_analytical_focus.py: 253 passed. It reads the
  production GLSL: the five laws invert each family's forward law to 1e-12 and
  refuse past the domain; projected rays land at exactly the focus distance from
  the pupil at the right field angle and azimuth, under a rotated, translated
  camera with film shift; the rectilinear statements are pinned as before.
- Spectral tests/test_studio_camera_geometry.py: 4 failed, 12 passed, the same
  four on the untouched base d53e92eb (environment: _spectral_kernels, stubs).
- Turing, service interpreter, scratch copy beside Spectral: camera_back,
  lens_contract, projection, marble_live, camera_pose_sequences: 202 passed.
  test_meowdoku_marble_photo.py: 30 passed, 1 failed
  (timed_shop_trigger_metadata), same failure on main.
- Node: camera_back, lens_controls (extended: fisheye fields, orthographic past
  its circle, refusals), macro_framing, marble_scale, projection, viewer_eye
  pass. The full meowdoku_*check.mjs set fails the same 53 files on main.

Phong preview warp (owner, 2026-12-02: "we need to warp phong with the best
fast version of distortion we can"). Phong rasterizes straight lines, so for a
non-rectilinear family it draws one wider, unshifted rectilinear source at the
same canvas size, and the lens pass that already runs every frame
(web/marble_studio_dof.js) resamples it: screen pixel -> film point with shift
-> field angle by the family's law -> source sample. Depth-of-field blur is
gathered in the source around that sample, with the circle of confusion taken
against distance along the ray (focus on the sphere). One rectilinear source
cannot hold 90 degrees, and its centre resolution falls as it widens, so the
source stops at 80 degrees half-angle (PHONG_WARP_MAX_HALF_DEGREES); directions
beyond stay dark in the preview, and the status line says so. The source's
width comes from sampling the frame edge at 256 points per side with the angle
held at the cap. Frame records (lastStudioFrame, the field-feed comparison)
keep the camera's own fov_degrees. tests/meowdoku_phong_projection_warp_check.mjs
reads the GLSL laws and checks they equal the JS laws, and that every reachable
pixel lands inside the source and maps back to its film point; the full
meowdoku_*check.mjs set fails the same 53 files as main.

Known limits of the warp: centre resolution is the canvas's divided by
tan(source half-angle)/tan(film half-angle), so wide fisheyes are soft at the
centre; the rectilinear id, picking, rangefinder and autofocus passes still see
the rectilinear geometry, not the warped picture.

Not verified: no GPU run, so neither the ray shader nor the warped lens-pass
shader has been compiled with this change; no live page. Not done: cos^4 and
vignetting (article section 9) are still not applied.
