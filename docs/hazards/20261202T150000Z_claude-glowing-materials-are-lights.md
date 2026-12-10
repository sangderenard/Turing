2026-12-02 STUDIO: A LIGHTS-OFF SCENE STILL LIT IN RAYS BY A GLOWING TABLE MATERIAL (MEASURED, Windows, base cf23bb7e)

Owner, 2026-12-02: with every light turned off in every setting they could find, the scene
still appears white lit in rays; "that light needs to not exist or be properly disabled".

Found with rays (ray worker and the page's own request, not Phong):
- The owner's newest live jobs (account 3, 10:34-10:52) had no light fixture emitting. The
  one emitting material was row 13, 60 triangles = the Studio table (top + four legs, 8 x 4
  ft), material calibration_cyan: a calibration emitter (base 0.02, emission 0, 30, 30).
  Its job log: 4236 emissive sources.
- The same room through marble_preview_worker with every emission row at zero: 0 emissive
  sources, raw HDR exactly 0 in every pixel. The ray tracer adds no light of its own.
- Only the cyan table emitting: 4236 emissive sources (as the owner's job), the image lit.
- In the page: table set to calibration_cyan, every individual light and shop light off,
  sceneForPhoto still carried "row 13 emission 0,30,30 tris 60". No light control reached it:
  packStudioPhotoParts copied every used catalogue row unchanged and rewrote only the Studio
  light rows and shop emitter rows. Phong never showed it (Phong draws emission only for
  fixtures), and the ray display normalises to the scene's own white, so it looked lit.
- Every scene-part material list (table, stands, shop housings, backdrops, gobos, surfaces)
  offers the calibration_* emitters; the calibration backdrop chart uses them on purpose.

Fix: glowing materials are lights the controls own.
- Rack state gains glowDimmer (null = not overridden; old saved states load as null).
- Lighting rack controls: a "Glowing materials" slider beside "Studio lights"; Clear all
  overrides clears it.
- applyLightingRackOverrides resolves materialGlow = 0 under All out or a solo on another
  bus, else houseDimmer x glowDimmer (each 1 when not overridden).
- packStudioPhotoParts scales the emission of every row except the Studio light rows and the
  shop emitter rows by materialGlow (scaleMaterialGlow). Photos and live rays both build
  their request here.

Measured (page served from a scratch copy of main with the changed files): table
calibration_cyan, every light off -> request still glows (row 13) until "Glowing materials"
is 0 or All out is pressed; then the request has no emitting row. Node:
tests/meowdoku_glowing_materials_are_lights_check.mjs passes; lighting rack, rack controls
and shop-light checks pass; shop-light-controls and studio-scene-builder checks fail
identically on the base (pre-existing).

Material lists name their features (owner: "list features of the materials in their lists").
marble_material_labels.js reads each material's PBR row once at boot and every material list
(scene selects, table and skirt, stands, light tools and grid accents, shop lights, backdrops,
gobos, lighting panel, relief, scene-material targets, optical names) shows e.g.
"calibration cyan · glows (0, 30, 30)", "marble milk glass · translucent", "metal gold · metal".
Node: tests/meowdoku_material_labels_check.mjs passes; light stand settings check passes.
studio-lighting, shop-light-controls, studio-table and gobo-scene checks fail identically on the
committed head b7fa0103 (pre-existing).

Not done: Phong still does not draw a glowing scene material (it never did).

Colour finding, same day (rays, cyan table alone): the raw sensor red band is 0.09 of green for
an emitter whose authored red is 0, and the sensor-to-sRGB matrix maps (0,1,1) to
(0.264, 1.068, 1.008), so the displayed R/G is 0.31: rays show the cyan glow as pale cyan toward
white where Phong shows pure cyan. Where the 9% raw red enters is not yet traced.
