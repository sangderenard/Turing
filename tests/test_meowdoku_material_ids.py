"""Export registration preserves the IDs included in immutable mesh receipts."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from meowdoku.tiles import SPECTRAL_ROOT
from meowdoku.web_export import register_material_catalog

LEGACY_NAMES = (
    "cat x_mark heart metal_gold metal_silver metal_copper metal_brass metal_bronze "
    "metal_steel metal_chrome metal_aluminum metal_titanium metal_iron metal_oxidized_copper "
    "marble_clear_glass marble_milk_glass marble_cat_eye_blue marble_cat_eye_green "
    "marble_cat_eye_amber stone_onyx stone_jade ceramic_porcelain black_felt stucco_plaster "
    "calibration_white calibration_red calibration_green calibration_blue calibration_yellow "
    "calibration_magenta calibration_cyan calibration_gray20"
).split()

# Rows 32-34 are private Studio coatings. The named rows below were
# served at 35-110 before galvanized steel appended at 111.
APPENDED_NAMES = (
    "white_gloss_paint white_plaster black_gloss_paint black_matte_paint polished_silver "
    "polished_gold white_plaster__nir850 black_matte_paint__nir850 "
    "rack_led_green rack_led_amber rack_led_red rack_led_blue rack_lamp_white "
    "rack_led_green_off rack_led_amber_off rack_led_red_off rack_led_blue_off rack_lamp_white_off "
    "cable_band_black cable_band_brown cable_band_red cable_band_orange cable_band_yellow "
    "cable_band_green cable_band_blue cable_band_violet cable_band_grey cable_band_white "
    "masking_tape fibre_beige fibre_aqua mains_cord_grey earth_wire_green ivory_nylon "
    "olive_drab_anodise display_screen kapton_flex vrla_case_abs lfp_cell_sleeve ribbon_grey "
    "print_silkscreen print_pad_white print_pad_black print_laser print_pencil print_pad_yellow "
    "ribbon_1 ribbon_2 ribbon_3 ribbon_4 ribbon_5 ribbon_6 ribbon_7 "
    "reference_gray18_matte reference_red_matte reference_green_matte reference_blue_matte "
    "reference_yellow_matte reference_gray18_matte__nir850 reference_red_matte__nir850 "
    "reference_green_matte__nir850 reference_blue_matte__nir850 reference_yellow_matte__nir850 "
    "fabric_canvas_cotton fabric_muslin_white fabric_velvet_blue "
    "black_anodize aluminum_mirror blackened_steel sf5_prism_glass vu_dial_gloss_white "
    "vu_pointer_orange_glass rack_lcd_backlight_green rack_lcd_segment_ink rack_disk_read_led_green "
    "rack_door_smoked_glass metal_galvanized planned_blue_glass"
).split()

pytestmark = pytest.mark.skipif(not SPECTRAL_ROOT.is_dir(), reason="spectral-analyzer checkout beside turing")


def test_export_material_ids_and_private_slots_are_stable():
    sys.path.insert(0, str(SPECTRAL_ROOT))
    from material_db import MaterialDatabase

    db = MaterialDatabase()
    index, extra = register_material_catalog(db)
    assert index == dict(zip(LEGACY_NAMES, range(32), strict=True)) | dict(
        zip(APPENDED_NAMES, range(35, 113), strict=True))
    assert extra == {"coated": 32, "paintA": 33, "paintB": 34}
    assert not set(index.values()) & set(extra.values())
    assert not any(name.startswith("meowdoku_studio_") for name in index)
    tables = db.build_tensors()
    for name in ("pbr", "phong_compat", "enamel", "texture_stack"):
        table = np.asarray(tables[name])
        assert table.shape[0] == 113
        assert np.isfinite(table).all()
        np.testing.assert_array_equal(table[32], table[index["marble_clear_glass"]])
        np.testing.assert_array_equal(table[33], table[index["ceramic_porcelain"]])
        np.testing.assert_array_equal(table[34], table[index["ceramic_porcelain"]])
    assert np.asarray(tables["texture_stack"])[index["vu_dial_gloss_white"], 12] == pytest.approx(0.12)


def test_local_legacy_object_digest_is_unchanged_when_available():
    from meowdoku.marble_objects import Store

    directory = ROOT / "build" / "meowdoku" / "marble_objects"
    legacy = dict(zip(LEGACY_NAMES, range(32)))
    for path in directory.glob("*.json"):
        raw = path.read_bytes()
        value = json.loads(raw)
        if value["materials"]["index"] != legacy:
            continue
        restored = Store(directory).get(path.stem)
        assert restored["digest"] == path.stem
        assert restored["materials"]["extra"] == {"coated": 32, "paintA": 33, "paintB": 34}
        assert path.read_bytes() == raw
        return
    pytest.skip("no local 32-name saved object fixture")
