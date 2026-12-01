2026-12-01 STUDIO PROJECTION FAMILIES APART FROM THE LENS, LAW ONLY (MEASURED, Windows, base a8439118 + claude/studio-back-field-rectilinear-domain 881b91df)

Article item: newsletter 262a5e39da9d4d759d4e93c7f2c1b364, section 3 "Separate
projection geometry from the lens prescription": "These mappings must each
have an explicitly defined validity and inverse domain", "180 degrees is a
boundary of the rectilinear projection family, not a universal boundary of
camera systems", and "Marble Studio should also distinguish horizontal,
vertical and diagonal fields". This entry covers the law and the field
report. It does not cover rays: live rays and photographs are still
rectilinear only.

Added:
- `examples/meowdoku/marble_projection.py` and `web/marble_projection.js`: the
  five families (rectilinear r = f tan t, equidistant r = f t, equisolid
  r = 2f sin(t/2), stereographic r = 2f tan(t/2), orthographic r = f sin t),
  each with its forward mapping, its inverse, the largest field angle at which
  it is still one-to-one and whether that angle is reachable, its image circle,
  and the horizontal, vertical and diagonal fields of a gate. A gate extent
  outside the family's image circle reports no field instead of a number.
- `tests/meowdoku_projection_cases.json`: one table of cases read by both the
  page check and the Python test, so the two statements of the law cannot
  drift apart unnoticed.
- The lens status line names three fields ("Rectilinear field 123.64°
  horizontal, 123.64° vertical, 138.51° diagonal for square output") where it
  said "FOV 123.64°". `fov_degrees` on the request is unchanged and is the
  vertical field.
- `marble_projection.js` is added to `web_export.py` and to
  `tools/publish_marble_studio_product.py`; the lens controls import it, so a
  publish without it would leave the Studio page unable to load.

Not changed: no request field, no resolved camera field, no job digest, no
server validator, no worker, no shader. A camera that names no projection is
rectilinear, as before.

Measured:
- `node tests/meowdoku_projection_check.mjs` PASS.
- `python -m pytest tests/test_meowdoku_projection.py -q`: 34 passed (system
  Python 3.11; the file imports no server module).
- `tests/test_meowdoku_camera_back.py`: 47 passed under the service
  interpreter with `SPEAKTOME_REPO` set, as in the field-bound entry.
- Node checks for lens controls, camera back, live, photo camera and camera
  binding PASS.
- For the same 6 x 6 gate at 15 mm the families give: rectilinear 123.64 /
  123.64 / 138.51 degrees; stereographic 172.10 / 172.10 / 211.41; equidistant
  213.90 / 213.90 / 302.51; equisolid 275.84 horizontal and vertical with the
  corners outside its 30 mm image circle; orthographic nothing, since its
  image circle is 15 mm.

Not done, and why:
- The mapping is not in the rays. That is a change to the analytical branch of
  the sensor shader in spectral-analyzer (`demo_pluck_gl.py`, "Analytical
  thin-lens path") and a named projection on the request. It is held on one
  question: the thin lens focuses on a plane at an axial distance
  (`SENSOR_ANALYTICAL_FOCUS_2026-11-09.md`, which replaced an earlier sphere on
  purpose), and a plane cannot serve a ray at 90 degrees or more from the axis.
  Where non-rectilinear families focus is not written down.
- `tests/test_sensor_analytical_focus.py` in spectral-analyzer reads the
  shader's analytical block as an exact list of six statements; any shader
  change must carry that test with it.
- Not exercised on the running site; the page changes only after landing and a
  publish of the web assets.
