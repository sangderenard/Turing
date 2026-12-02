2026-12-02 STUDIO TRIPOD CAMERA: THIN-LENS CONJUGATES, FILM LIGHT, VIEWER'S EYE (MEASURED, Windows, base e1ae0097)

Owner direction (2026-12-01, one on one): barrel extenders "should have all real
effects"; "apply dimming inside the code that handles dof for phong so an
aperture always applies dimming, and then one more knob on the brightness for
any kind of perspective pupil like the person's eyes"; the Studio camera is "a
camera on a tripod"; focus breathing and the bellows factor apply "every focus
setting ... I don't want to do half measures"; "to the extent that we can
accurately dim the light from every component we add we should, then our eyes
would adapt to it, the linear data from rays can be interpreted any way you
like". Also the owner's earlier lens-panel list (barrel extenders in the
advanced lens configuration) and article 262a5e39 section 9 ("Radiometry is not
distortion"), thin-lens part.

The law, stated once for the page (web/marble_camera_back.js) and once for the
server (marble_camera_back.py): a lens of focal length f focused on a plane at
axial distance u stands v = f u / (u - f) from the film. Then
- field: tan(field/2) = gate/(2v) (was gate/(2f) at every focus);
- magnification v/f - 1, working f-number v/(2a);
- film irradiance per unit scene radiance pi a^2 / v^2 (a = entrance pupil radius);
- nothing nearer than f can be focused; refused with that reason;
- extension e (tubes or bellows, new request field camera.lens_extension_m)
  adds lens-to-film distance: the lens's own travel spans v in [f, v(u_min)],
  with extension [f + e, v(u_min) + e]. Far focus beyond f (f + e)/e is
  refused; a profile's minimum focus moves closer. Field, magnification and
  light then follow v as at any focus.
The resolved camera carries focal_length_m, image_distance_m, lens_magnification,
working_f_number and film_irradiance_ratio; back_reference_fov_degrees is now
always the lens at infinity on the 24 mm reference, so re-resolution never compounds.
Compound (traced four-group) cameras are untouched: their own film moves.

Light, in three layers: scene radiance -> camera (pi a^2/v^2) -> viewer's eye.
- Phong: the depth-of-field pass now always runs and multiplies linear colour by
  film light times the eye gain; the blur checkbox only drops the blur. The Phong
  target is 8-bit, so highlights clipped before the pass stay clipped.
- Viewer's eye: web/viewer_eye.js, rebuilt from the Alpha Kakarot renderer's
  iris/retina shaders (C:\Alpha ... Kakarot/Renderer/shaders). Centre-weighted
  metering (Alpha's exp(-2 r^2) weight) toward middle grey 0.18; never opens past
  the 99th percentile reaching white; closes in proportion to clipped highlights;
  closes faster (0.5 s) than it opens (4 s). Controls: adapt on/off and a
  brightness preference in stops. It starts adapted, so an unchanged scene looks
  as before; a change of aperture or focus shows, then the eye follows.
- Live rays: new default normalizer "Viewer's eye": W = 1/(film g) sent as the
  manual white, in eighth-stop steps; the eye starts at the scene's first
  automatic white and meters the ray image. Stills are unchanged: they record
  film_irradiance_ratio in the resolved camera and keep their display transform.

Framing: studioFrameDistance solves for the nearest focus whose field (now
narrower at that focus) fits the subject; autofocus and recorded shots re-resolve
the field at the focus they set.

Measured (all in this checkout or a scratch copy of it beside a link to
spectral-analyzer, since the checkout has no sibling Spectral tree):
- node checks PASS: lens_controls, camera_back, projection, macro_framing,
  marble_scale, marble_studio_dof, autofocus, camera_binding, marble_live,
  marble_photo_camera, camera_movements, and the new viewer_eye check.
- Python (service interpreter, SPEAKTOME_REPO set): camera_back, projection,
  lens_contract, marble_live, camera_housing, camera_pose_sequences, studio_agent
  pass. job_collation, live_ray_batch and marble_photo_room each fail one test on
  this tree and identically on an export of main e1ae0097: not this change.
- Updated tests to the tripod law (each assertion now names v): the old ones
  asserted gate/(2f) and focus nearer than f (5 mm with a 50 mm lens).

Behaviour that changes for users: every close-up reframes tighter and darkens on
the film (the Studio default, 75.8 mm at 110 mm focus, is 2.2x magnification:
field 3.2x narrower, 3.4 stops less light; the eye adapts back). A custom lens
can no longer focus nearer than its focal length; "Focus camera target" on a
marble closer than f is refused with the reason.

Not done / not run: no GPU exposure or browser session with scripts (the page
was not run live); the Phong pass stays 8-bit; the compound lens reports no film
light figure, so live rays with it fall back to the automatic white; cos^4 and
vignetting are not added (article section 9 leaves them to a traced lens).
