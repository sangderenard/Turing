"""Authored scene materials for the shared spectral MaterialDatabase.

The names are stable browser material IDs.  Every record carries the PBR
surface fields and all four authored Phong properties; MaterialDatabase also
derives the enamel, texture-stack, and ray records from these same entries.
"""

from __future__ import annotations


def _surface(albedo, *, roughness, metallic=0.0, transmission=0.0,
             ior=1.5, opacity=1.0, emission=(0.0, 0.0, 0.0), ambient=0.0,
             spec_strength=0.5, shininess=80.0, grain=0.0, inner_color=None):
    return {
        "albedo": albedo, "roughness": roughness, "metallic": metallic,
        "transmission": transmission, "ior": ior, "opacity": opacity,
        "emission": emission, "ambient": ambient,
        "spec_strength": spec_strength, "shininess": shininess,
        "grain": grain, "inner_color": inner_color or albedo,
    }


# Linear RGB values are artistic surface colours, not measured conductor IORs.
# Distinct polish, roughness, and grain make the metal families useful in the
# studio and as parts of composite marble meshes.
MATERIAL_CATALOG = {
    "metal_gold": _surface((1.00, 0.72, 0.29), roughness=0.12, metallic=1.0,
                           spec_strength=0.96, shininess=180, grain=0.006),
    "metal_silver": _surface((0.91, 0.93, 0.96), roughness=0.10, metallic=1.0,
                             spec_strength=0.98, shininess=210, grain=0.003),
    "metal_copper": _surface((0.91, 0.47, 0.26), roughness=0.18, metallic=1.0,
                             spec_strength=0.90, shininess=120, grain=0.012,
                             inner_color=(0.55, 0.24, 0.13)),
    "metal_brass": _surface((0.83, 0.68, 0.29), roughness=0.21, metallic=1.0,
                            spec_strength=0.88, shininess=105, grain=0.015,
                            inner_color=(0.58, 0.43, 0.15)),
    "metal_bronze": _surface((0.55, 0.36, 0.17), roughness=0.32, metallic=1.0,
                             spec_strength=0.77, shininess=62, grain=0.026),
    "metal_steel": _surface((0.59, 0.64, 0.68), roughness=0.27, metallic=1.0,
                            spec_strength=0.84, shininess=86, grain=0.020,
                            inner_color=(0.39, 0.44, 0.48)),
    "metal_chrome": _surface((0.82, 0.86, 0.89), roughness=0.055, metallic=1.0,
                             spec_strength=1.0, shininess=340, grain=0.002),
    "metal_aluminum": _surface((0.72, 0.75, 0.77), roughness=0.24, metallic=1.0,
                               spec_strength=0.83, shininess=88, grain=0.016),
    "metal_titanium": _surface((0.49, 0.52, 0.57), roughness=0.29, metallic=1.0,
                               spec_strength=0.79, shininess=70, grain=0.022),
    "metal_iron": _surface((0.34, 0.36, 0.37), roughness=0.43, metallic=0.92,
                           spec_strength=0.68, shininess=40, grain=0.040),
    "metal_oxidized_copper": _surface((0.20, 0.47, 0.42), roughness=0.72, metallic=0.42,
                                      spec_strength=0.38, shininess=18, grain=0.055),
    # Nominal artistic glass compositions, not measured dispersion curves:
    # soda-lime-like clear glass n=1.52 and slightly higher-index dyed glass
    # n=1.54. Transmission=1 / opacity=0 enables the dielectric branch; its
    # Fresnel reflection remains. Opacity is a forced surface-reflection mix
    # in the current ray shader, not pigment density or volume scattering.
    "marble_clear_glass": _surface((0.93, 0.97, 1.0), roughness=0.035,
                                   transmission=1.0, opacity=0.0, ior=1.52,
                                   spec_strength=0.96, shininess=260,
                                   grain=0.002, inner_color=(0.91, 0.95, 1.0)),
    # Retained artistic milky preset; not a calibrated scattering medium.
    "marble_milk_glass": _surface((0.96, 0.92, 0.88), roughness=0.38,
                                  transmission=0.42, opacity=0.79, ior=1.48,
                                  spec_strength=0.48, shininess=30,
                                  grain=0.045, inner_color=(0.93, 0.86, 0.79)),
    # Opaque legacy inner defaults requested by the user. Optical rod/dye
    # snapshots independently use explicit volume spectra and transparent interfaces.
    "marble_cat_eye_blue": _surface((0.10, 0.43, 0.91), roughness=0.12,
                                    transmission=0.0, opacity=1.0, ior=1.54,
                                    spec_strength=0.88, shininess=160,
                                    grain=0.012, inner_color=(0.07, 0.23, 0.77)),
    "marble_cat_eye_green": _surface((0.08, 0.73, 0.39), roughness=0.13,
                                     transmission=0.0, opacity=1.0, ior=1.54,
                                     spec_strength=0.86, shininess=150,
                                     grain=0.014, inner_color=(0.05, 0.46, 0.24)),
    "marble_cat_eye_amber": _surface((0.98, 0.49, 0.08), roughness=0.13,
                                     transmission=0.0, opacity=1.0, ior=1.54,
                                     spec_strength=0.86, shininess=150,
                                     grain=0.013, inner_color=(0.78, 0.24, 0.04)),
    "stone_onyx": _surface((0.028, 0.035, 0.045), roughness=0.16,
                           spec_strength=0.68, shininess=130, grain=0.015),
    "stone_jade": _surface((0.13, 0.48, 0.31), roughness=0.25,
                           transmission=0.17, opacity=0.95, ior=1.61,
                           spec_strength=0.65, shininess=72, grain=0.025),
    "ceramic_porcelain": _surface((0.91, 0.89, 0.84), roughness=0.16,
                                  spec_strength=0.62, shininess=120, grain=0.008),
    # A genuine photographic blackout material: dead matte black cloth, not
    # polished black stone. stone_onyx is glossy (spec_strength 0.68,
    # shininess 130) -- it still catches a visible highlight. Felt has
    # near-zero albedo AND near-zero specular/shininess, so it absorbs
    # instead of reflecting: the real studio technique of blacking out
    # everything except the lights actually being tested.
    "black_felt": _surface((0.012, 0.012, 0.013), roughness=1.0,
                           spec_strength=0.0, shininess=1.0, grain=0.08),
    # Real architectural matte plaster: a warm bone/cream wall finish, not a
    # polished studio surface -- very rough (plaster is matte, not glossy),
    # near-zero specular, no metallic/transmission.
    "stucco_plaster": _surface((0.82, 0.76, 0.63), roughness=0.92,
                               spec_strength=0.08, shininess=8, grain=0.035),
    # Colour calibration chart: real pure-reference materials (not a texture
    # swap) so the backdrop roll can hang an actual emissive colour chart on
    # the Studio wall -- each patch a real catalog material with a genuine
    # emission colour, carried through the same emission-profile pipeline
    # every other emissive material uses.
    "calibration_white":   _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(30, 30, 30)),
    "calibration_red":     _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(30, 0, 0)),
    "calibration_green":   _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(0, 30, 0)),
    "calibration_blue":    _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(0, 0, 30)),
    "calibration_yellow":  _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(30, 30, 0)),
    "calibration_magenta": _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(30, 0, 30)),
    "calibration_cyan":    _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(0, 30, 30)),
    "calibration_gray20":  _surface((0.02, 0.02, 0.02), roughness=1.0, emission=(6, 6, 6)),
    # Studio finishes are distinct opaque dielectric materials, not aliases for
    # cream stucco, porcelain or polished onyx. Append to preserve existing IDs.
    # These are artistic paint/plaster approximations, not measured samples.
    # Gloss belongs to the solid paint's surface; no thin-film interference
    # enamel is authored (MaterialDatabase keeps coating thickness at zero).
    "white_gloss_paint": _surface((0.90, 0.90, 0.90), roughness=0.065,
                                  spec_strength=0.82, shininess=220, grain=0.002),
    "white_plaster": _surface((0.90, 0.90, 0.90), roughness=0.96,
                              spec_strength=0.025, shininess=4, grain=0.04),
    "black_gloss_paint": _surface((0.012, 0.012, 0.012), roughness=0.065,
                                  spec_strength=0.82, shininess=220, grain=0.002),
    # Illustrative opaque matte paint, not measured optical calibration or felt.
    # Append only: existing saved material IDs must not move.
    "black_matte_paint": _surface((0.025, 0.025, 0.025), roughness=0.8,
                                  spec_strength=0.25, shininess=12, grain=0.0),
    # Artistic polished reflectors: RGB conductor approximation, not measured n/k spectra.
    "polished_silver": _surface((0.91, 0.93, 0.96), roughness=0.005, metallic=1.0,
                                spec_strength=0.98, shininess=512, grain=0.0),
    "polished_gold": _surface((1.00, 0.72, 0.29), roughness=0.005, metallic=1.0,
                              spec_strength=0.96, shininess=512, grain=0.0),
    # Reflective reference paints. Registered after legacy ribbon rows by
    # web_export so adding this target cannot renumber saved Studio materials.
    "reference_gray18_matte": _surface((0.18, 0.18, 0.18), roughness=1.0,
                                        spec_strength=0.0, shininess=1, grain=0.0),
    "reference_red_matte": _surface((0.65, 0.025, 0.025), roughness=1.0,
                                     spec_strength=0.0, shininess=1, grain=0.0),
    "reference_green_matte": _surface((0.025, 0.65, 0.025), roughness=1.0,
                                       spec_strength=0.0, shininess=1, grain=0.0),
    "reference_blue_matte": _surface((0.025, 0.025, 0.65), roughness=1.0,
                                      spec_strength=0.0, shininess=1, grain=0.0),
    "reference_yellow_matte": _surface((0.65, 0.65, 0.025), roughness=1.0,
                                        spec_strength=0.0, shininess=1, grain=0.0),
}

# The spectral calibration QR shares each chart cell's visible paint. These
# rows have identical RGB/PBR/Phong values; only their native 850 nm emission
# profile distinguishes them during the camera exposure.
for _paint in ("white_plaster", "black_matte_paint", "reference_gray18_matte",
               "reference_red_matte", "reference_green_matte",
               "reference_blue_matte", "reference_yellow_matte"):
    MATERIAL_CATALOG[_paint + "__nir850"] = dict(MATERIAL_CATALOG[_paint])

# Append fabric finishes after every existing row so saved Studio material IDs
# remain stable. These are artistic surface profiles, not measured BRDFs.
MATERIAL_CATALOG["fabric_canvas_cotton"] = _surface(
    (0.68, 0.57, 0.42), roughness=0.96, spec_strength=0.035,
    shininess=4, grain=0.11)
MATERIAL_CATALOG["fabric_muslin_white"] = _surface(
    (0.78, 0.76, 0.69), roughness=0.99, spec_strength=0.025,
    shininess=3, grain=0.09)
MATERIAL_CATALOG["fabric_velvet_blue"] = _surface(
    (0.025, 0.09, 0.23), roughness=1.0, spec_strength=0.018,
    shininess=2, grain=0.13)

# Light-table bench hardware (engine_toy light_table_parts, bridged by
# engine_toy/studio_materials.py). Appended so saved IDs stay put. Each row is
# that bridge's transport_row of the optical catalogue record
# (camera_designer/optical_material.py): normal-incidence reflectance from n, k
# for the mirror, scatter albedo for the opaque finishes. Phong terms keep
# _surface's defaults; nothing here is authored beyond the optical record.
# web_export registers these after every older row (BENCH_HARDWARE).
BENCH_HARDWARE = ("black_anodize", "aluminum_mirror", "blackened_steel", "sf5_prism_glass")
MATERIAL_CATALOG["black_anodize"] = _surface(
    (0.04, 0.04, 0.04), roughness=0.5, ior=1.7)
MATERIAL_CATALOG["aluminum_mirror"] = _surface(
    (0.9253667524430728, 0.9253667524430728, 0.9253667524430728),
    roughness=0.0, metallic=1.0, ior=0.96)
MATERIAL_CATALOG["blackened_steel"] = _surface(
    (0.05, 0.05, 0.05), roughness=0.5, ior=2.9)
# Phong presentation of the canonical planar SF5 optic. Native T2 still owns
# its dispersive refraction; the preview row uses the glass catalogue n_d.
MATERIAL_CATALOG["sf5_prism_glass"] = _surface(
    (1.0, 1.0, 1.0), roughness=0.0, transmission=1.0, opacity=0.0,
    ior=1.6726855961765683, spec_strength=1.0, shininess=260)

# The receiver meter's separate enamel card. The existing texture-stack remit
# term returns a small fraction of incident light with a warm body colour; it
# is a steady-state coating preview, not a temporal phosphorescent afterglow.
MATERIAL_CATALOG["vu_dial_gloss_white"] = {
    **_surface((0.96, 0.92, 0.85), roughness=0.075,
               spec_strength=0.82, shininess=220, grain=0.002),
    "remit_gain": 0.12,
}
MATERIAL_CATALOG["vu_pointer_orange_glass"] = _surface(
    (0.96, 0.36, 0.04), roughness=0.045, transmission=1.0,
    opacity=0.0, ior=1.54, spec_strength=0.96, shininess=260,
    inner_color=(0.82, 0.19, 0.015))

# Rack display emitters. Their output is set per photographic slice by
# materialEdits; these catalogue rows establish stable, separate material IDs.
MATERIAL_CATALOG["rack_lcd_backlight_green"] = _surface(
    (0.25, 0.43, 0.30), roughness=0.85, emission=(0.15, 0.42, 0.20),
    spec_strength=0.06, shininess=4)
MATERIAL_CATALOG["rack_lcd_segment_ink"] = _surface(
    (0.014, 0.035, 0.018), roughness=0.95, spec_strength=0.03, shininess=2)
MATERIAL_CATALOG["rack_disk_read_led_green"] = _surface(
    (0.025, 0.45, 0.055), roughness=0.22, emission=(0.04, 18.0, 0.20),
    spec_strength=0.65, shininess=95)
# Panel LEDs and a lamp button's cap, one emitter per colour (engine_toy
# led_parts): diffused epoxy lenses, tinted when dark; the nominal emission
# is a lit LED's (dominant wavelengths 570, 590 and 630 nm), scaled per slice.
MATERIAL_CATALOG["rack_led_green"] = _surface(
    (0.05, 0.32, 0.06), roughness=0.30, emission=(0.35, 9.0, 0.25),
    spec_strength=0.6, shininess=90)
MATERIAL_CATALOG["rack_led_amber"] = _surface(
    (0.40, 0.18, 0.02), roughness=0.30, emission=(9.0, 3.6, 0.15),
    spec_strength=0.6, shininess=90)
MATERIAL_CATALOG["rack_led_red"] = _surface(
    (0.38, 0.03, 0.03), roughness=0.30, emission=(10.0, 0.35, 0.25),
    spec_strength=0.6, shininess=90)
MATERIAL_CATALOG["rack_led_blue"] = _surface(
    (0.03, 0.08, 0.40), roughness=0.30, emission=(0.25, 1.6, 10.0),
    spec_strength=0.6, shininess=90)
MATERIAL_CATALOG["rack_lamp_white"] = _surface(
    (0.80, 0.78, 0.72), roughness=0.55, transmission=0.3, emission=(6.0, 5.4, 4.2),
    spec_strength=0.3, shininess=30)
# The same lenses dark: no emission, the tinted epoxy's own colour well down
# (a dark lens reads as coloured glass, deep and glossy, never as lit), so an
# off segment, LED or button is told from a lit one at a glance.
MATERIAL_CATALOG["rack_led_green_off"] = _surface(
    (0.010, 0.050, 0.014), roughness=0.18, spec_strength=0.75, shininess=140)
MATERIAL_CATALOG["rack_led_amber_off"] = _surface(
    (0.060, 0.028, 0.006), roughness=0.18, spec_strength=0.75, shininess=140)
MATERIAL_CATALOG["rack_led_red_off"] = _surface(
    (0.055, 0.008, 0.008), roughness=0.18, spec_strength=0.75, shininess=140)
MATERIAL_CATALOG["rack_led_blue_off"] = _surface(
    (0.006, 0.012, 0.060), roughness=0.18, spec_strength=0.75, shininess=140)
MATERIAL_CATALOG["rack_lamp_white_off"] = _surface(
    (0.30, 0.29, 0.27), roughness=0.55, transmission=0.3, spec_strength=0.3, shininess=30)

# A rack cabinet's door pane: grey-tinted (smoked) float glass, n_d of
# soda-lime glass; its body absorbs most of what it passes, so the racked
# instruments read dimly through it.
MATERIAL_CATALOG["rack_door_smoked_glass"] = _surface(
    (0.16, 0.16, 0.17), roughness=0.03, transmission=1.0,
    opacity=0.0, ior=1.52, spec_strength=0.95, shininess=260,
    inner_color=(0.10, 0.10, 0.11))

# A patch cable's colour band (engine_toy bench_cables): a glossy PVC sleeve
# on each plug's boot, the same colour at both ends; the ten colours of the
# resistor colour code (EIA-RS-279), the marking palette cables are dealt from.
for _band, _rgb in (("black", (0.020, 0.020, 0.020)), ("brown", (0.20, 0.090, 0.035)),
                    ("red", (0.62, 0.035, 0.030)), ("orange", (0.85, 0.30, 0.025)),
                    ("yellow", (0.85, 0.70, 0.030)), ("green", (0.040, 0.42, 0.090)),
                    ("blue", (0.030, 0.12, 0.58)), ("violet", (0.34, 0.080, 0.52)),
                    ("grey", (0.36, 0.36, 0.36)), ("white", (0.86, 0.86, 0.84))):
    MATERIAL_CATALOG["cable_band_" + _band] = _surface(
        _rgb, roughness=0.18, spec_strength=0.7, shininess=120, grain=0.0)
# A patch cable's cord label: a flag of cream crepe masking tape folded on
# itself round the jacket near each plug (engine_toy bench_cables).
MATERIAL_CATALOG["masking_tape"] = _surface(
    (0.80, 0.74, 0.58), roughness=0.90, spec_strength=0.05, shininess=6, grain=0.06)
# Fibre plug and adapter housings (engine_toy connector_bin): their colour
# says what fibre they carry (TIA-598): beige multimode, aqua laser-optimised
# OM3/OM4; single-mode blue and APC green use the cable bands.
MATERIAL_CATALOG["fibre_beige"] = _surface(
    (0.72, 0.64, 0.50), roughness=0.35, spec_strength=0.4, shininess=60, grain=0.0)
MATERIAL_CATALOG["fibre_aqua"] = _surface(
    (0.12, 0.62, 0.66), roughness=0.30, spec_strength=0.45, shininess=70, grain=0.0)
# A mains cord's jacket: light grey PVC, as lab and studio gear's cords
# commonly are (engine_toy rack_power); an earth strap's insulation: the
# green of a protective-earth conductor (engine_toy rack_ground).
MATERIAL_CATALOG["mains_cord_grey"] = _surface(
    (0.64, 0.64, 0.62), roughness=0.45, spec_strength=0.35, shininess=40, grain=0.0)
MATERIAL_CATALOG["earth_wire_green"] = _surface(
    (0.05, 0.42, 0.12), roughness=0.30, spec_strength=0.5, shininess=70, grain=0.0)
# A wiring device's ivory moulding (a NEMA receptacle's face) and a MIL
# connector's olive drab anodised aluminium shell (engine_toy connector_bin).
MATERIAL_CATALOG["ivory_nylon"] = _surface(
    (0.86, 0.82, 0.70), roughness=0.35, spec_strength=0.45, shininess=55, grain=0.0)
MATERIAL_CATALOG["olive_drab_anodise"] = _surface(
    (0.26, 0.27, 0.17), roughness=0.55, spec_strength=0.30, shininess=30, grain=0.0)
# A pixel display's face, dark until it is drawn (engine_toy lcd_display: a
# page lays the screen's picture over it), and the amber polyimide of its
# flex ribbon.
MATERIAL_CATALOG["display_screen"] = _surface(
    (0.03, 0.035, 0.04), roughness=0.08, spec_strength=0.9, shininess=160, grain=0.0)
MATERIAL_CATALOG["kapton_flex"] = _surface(
    (0.80, 0.45, 0.08), roughness=0.25, spec_strength=0.6, shininess=80, grain=0.0)

# A UPS's batteries: a VRLA block's moulded ABS case (dark grey, its lid's
# terminals proud) and a lithium iron phosphate cell's blue PVC sleeve.
MATERIAL_CATALOG["vrla_case_abs"] = _surface(
    (0.16, 0.16, 0.17), roughness=0.55, spec_strength=0.25, shininess=40)
MATERIAL_CATALOG["lfp_cell_sleeve"] = _surface(
    (0.05, 0.22, 0.55), roughness=0.35, spec_strength=0.4, shininess=60)
# A board-to-board ribbon: grey PVC flat cable, its pin-1 edge striped red.
MATERIAL_CATALOG["ribbon_grey"] = _surface(
    (0.62, 0.62, 0.60), roughness=0.5, spec_strength=0.25, shininess=30)
# Tiny print (engine_toy print_labels): each a label's ink. A label's glyphs come from its atlas texture
# (nearest-neighbour, its alpha the glyphs); without the texture a label is a patch of its ink.
for _name, _rgb in (("print_silkscreen", (0.93, 0.93, 0.90)), ("print_pad_white", (0.95, 0.95, 0.95)),
                    ("print_pad_black", (0.04, 0.04, 0.04)), ("print_laser", (0.55, 0.56, 0.58)),
                    ("print_pencil", (0.22, 0.22, 0.24)), ("print_pad_yellow", (0.95, 0.80, 0.10))):
    MATERIAL_CATALOG[_name] = _surface(_rgb, roughness=0.7, spec_strength=0.1, shininess=10)

# Hot-dip galvanized steel (EMT conduit, boxes, straps): the zinc's pale,
# slightly spangled grey. The Studio exporter appends this after the served rows.
MATERIAL_CATALOG["metal_galvanized"] = _surface(
    (0.70, 0.72, 0.74), roughness=0.42, metallic=1.0,
    spec_strength=0.62, shininess=40, grain=0.045, inner_color=(0.50, 0.52, 0.54))


# A planned machine (engine_toy/planned_machine.py): a clear blue stand-in for what is not built yet. Index 1 keeps
# it from bending what is seen through it.
MATERIAL_CATALOG["planned_blue_glass"] = _surface(
    (0.25, 0.78, 1.0), roughness=0.10, transmission=1.0,
    opacity=0.0, ior=1.0, spec_strength=0.20, shininess=40,
    inner_color=(0.20, 0.62, 0.85))

# Authored matte olive powder finish. It carries no measured spectral signature.
MATERIAL_CATALOG["tactical_olive"] = _surface(
    (0.084, 0.099, 0.058), roughness=0.85, metallic=0.,
    spec_strength=0.075, shininess=7, grain=0.033)
