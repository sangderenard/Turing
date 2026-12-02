2026-12-02 STUDIO: COLOUR PICKERS WERE READ AS LINEAR (MEASURED, Windows, base 398cf7d2)

Colour audit step 3 (Spectral side: CIE table and per-band material colour, branch
claude/colour-science).

Every <input type="color"> in the Studio (albedo, inner, emission, enamel, paint A/B and the ten
light filters) was read with parseInt/255 and written straight into linear tables and light
colours: #808080 became 0.502 linear instead of 0.216. Picked colours were too light and too
pale in both Phong and rays, and the material picker displayed linear values as if encoded.

Fix: web/colour_encoding.js decodes sRGB to linear once on the way in (hexToLinearRgb) and
encodes once on the way out (linearRgbToHex). marble_studio.js (rgb/hex) and
studio_scene_builder.js (filter rgb) use it.

Effect on saved work: stored material floats are unchanged (the picker now shows them
encoded). Stored filter hexes are now read as the colour their swatch shows; white and pure
primaries are unchanged by the transfer.

Measured: tests/meowdoku_colour_encoding_check.mjs passes (all 256 grey levels round-trip).
The 43 node checks that import the scene builder or Studio give identical results to the base;
24 of them crash on the base too (e.g. sameStudioTransitionState is not defined).
