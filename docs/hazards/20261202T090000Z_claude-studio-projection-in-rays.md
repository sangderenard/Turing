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
fast version of distortion we can"; then "you need full coverage out to a 360
sphere image"). A first version drew one wider rectilinear source and left
directions past 80 degrees dark; it was replaced before landing. Now, for a
non-rectilinear family, Phong draws the scene as the faces of a cube about the
pupil (six 90 degree views, PHONG_CUBE_FACES) into a 3 x 2 atlas that is the
lens pass's own target, and a second lens program (CUBE_FRAGMENT in
web/marble_studio_dof.js) looks each screen pixel up by direction: film point
with shift -> field angle by the family's law -> direction -> face. Every
direction on the sphere has a face, so the preview covers each family's whole
domain, to 180 degrees from the axis (a 15 mm equidistant on 6 x 6 shows
184.7 degrees across). Blur is gathered around the direction on the sphere, so
it crosses face seams, with the circle of confusion as the angle
a |1/focus - 1/r| for distance r along the ray (focus on the sphere).
- Only faces the frame reaches, widened by the blur's reach, are drawn; the
  others are cleared. A narrow stereographic view draws one face.
- Face edge = twice the screen's finest pixels per radian over the frame, up to
  1024 px (PHONG_CUBE_MAX_FACE) and a third of MAX_TEXTURE_SIZE; single-sampled.
- Lights, fixture meshes and material rows are built once per frame; draws,
  light uniforms (in the face's view space), the scalar field binding and the
  transparent sort repeat per face.
- The rectilinear lens program is byte-for-byte what it was before this work
  (checked against 9884fa38), and rectilinear frames draw exactly as before.
- The secondary field pass draws one rectilinear view, so it is not used while
  a projection family is chosen.

Measured:
- tests/meowdoku_phong_projection_warp_check.mjs reads CUBE_FRAGMENT and
  evaluates its laws and scales against the JS ones; face matrices are
  rotations taking each axis to -Z; 20 000 random directions land inside their
  face; screen directions follow the law past 150 degrees and every one has
  its face drawn.
- WebGL2 in the app's browser pane, driving the real createStudioDof: each face
  of the atlas cleared to its own colour, then the cube pass for all four
  families at 256 x 256: every off-seam pixel showed its direction's face
  colour (0 wrong of 4096 each); pixels outside the image circle were black.
- The real Marble Studio page (branch web files over the built export's
  shaders and assets, served statically from a scratch folder): equidistant
  15 mm on 6 x 6 drew 6 faces of 1024 px, with the ceiling overhead and no
  visible seams; orthographic drew 5 faces of 442 px and showed its hemisphere
  as a disc with black outside. Frame rate not measured (the pane was hidden,
  so frames were throttled).
- The full meowdoku_*check.mjs set fails the same 53 files as main.

Known limits: up to six scene draws per frame while a wide family is chosen;
the rectilinear id, picking, rangefinder and autofocus passes still see the
camera's rectilinear geometry, not the warped picture.

Not verified: the Spectral ray shader has not been compiled with this change
(no GPU run of the worker); no live ray view. Not done: cos^4 and
vignetting (article section 9) are still not applied.
