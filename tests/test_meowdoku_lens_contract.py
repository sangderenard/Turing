"""Actual source profile -> wire validation -> live camera, without a GPU job."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from meowdoku.marble_lens_contract import (lens_catalog, apply_lens_selection,
    SELECTION_SCHEMA, SPECTRAL_ROOT, FOCUS_SEMANTICS)
from meowdoku.marble_photo import decode_upload, PhotoError
from meowdoku.marble_live import update_live
from tests.test_meowdoku_marble_photo import photo_payload, _wire
from tests.test_meowdoku_marble_live import fake_jobs


def selection(key=None, sha=None, f=.05, n=4):
    return dict(schema=SELECTION_SCHEMA, key=key, source_sha256=sha,
                focal_length_m=f, f_number=n, sensor_height_m=.024)


def test_current_profiles_and_unavailable_compound_inventory():
    catalog = lens_catalog()
    assert len(catalog["profiles"]) == 7 and len(catalog["references"]) == 13
    assert all(not c["selectable"] for c in catalog["references"])
    assert catalog["custom_focus_minimum_m"] == .001
    assert catalog["reference_sensor_height_m"] == .024


def test_source_identity_units_aperture_focus_and_unresolved_calibration():
    c = next(p for p in lens_catalog()["profiles"] if "Macro" in p["key"] or "macro" in p["key"])
    s = selection(c["key"], c["source_sha256"])
    out = apply_lens_selection({"focus_distance_m": .23}, s)
    assert out["aperture_radius_m"] == .00625
    # apply_lens_selection states the lens at infinity focus; apply_camera_back moves it to the focus.
    assert out["fov_degrees"] == pytest.approx(math.degrees(2 * math.atan(.024/.1)))
    assert out["focus_semantics"] == FOCUS_SEMANTICS
    assert "not calibrated/applied" in out["lens_calibration"]
    for cam, spec in [({"focus_distance_m": .019}, s), ({"focus_distance_m": .23}, {**s,"source_sha256":"0"*64}),
                      ({"focus_distance_m": .23}, {**s,"focal_length_m":.06}),
                      ({"focus_distance_m": .23}, {**s,"f_number":2})]:
        with pytest.raises(ValueError): apply_lens_selection(cam, spec)
    cleared = apply_lens_selection(out, None)
    assert "lens_selection" not in cleared and "lens_calibration" not in cleared


@pytest.mark.parametrize("field,bad", [("f_number",True),("f_number",float("nan")),("sensor_height_m",.036),
                                      ("focal_length_m",.3),("focal_length_m",10**400),("key","gullstrand_eye")])
def test_malformed_or_unavailable_selection_refused(field,bad):
    with pytest.raises(ValueError): apply_lens_selection({"focus_distance_m":.06}, {**selection(),field:bad})


def test_still_wire_custom_lens_focuses_beyond_its_focal_length(photo_payload):
    store,digest,vertices,normals,ids = photo_payload
    # A thin lens forms an image only of planes farther than its focal length (50 mm here).
    for focus in (.001,.005,.019,.05):
        with pytest.raises(PhotoError, match="cannot focus at"):
            decode_upload(_wire(digest,vertices,normals,ids,camera={"focus_distance_m":focus,"lens_selection":selection()}),store)
    for focus in (.0501,.06,.19):
        raw = _wire(digest,vertices,normals,ids,camera={"focus_distance_m":focus,"lens_selection":selection()})
        config = decode_upload(raw,store)[3]
        assert config["camera"]["focus_distance_m"] == focus
        assert config["camera_focus_semantics"] == FOCUS_SEMANTICS
        assert config["camera"]["lens_selection"] == selection()
        assert config["camera"]["aperture_radius_m"] == .00625
        v = .05 * focus / (focus - .05)
        assert config["camera"]["image_distance_m"] == pytest.approx(v)
        assert math.tan(math.radians(config["camera"]["fov_degrees"]) / 2) == pytest.approx(.024 / (2 * v))
    with pytest.raises(PhotoError):
        decode_upload(_wire(digest,vertices,normals,ids,camera={"focus_distance_m":.0009}),store)


def test_live_same_selection_rules_and_explicit_clear(tmp_path):
    jobs,digest,directory = fake_jobs(tmp_path); jobs.spectral_root = SPECTRAL_ROOT
    with pytest.raises(PhotoError, match="cannot focus at"):
        update_live(jobs,digest,{"revision":1,"camera":{"focus_distance_m":.005,"lens_selection":selection()}})
    update_live(jobs,digest,{"revision":1,"camera":{"focus_distance_m":.06,"lens_selection":selection()}})
    c = json.loads((directory/"live-control.json").read_text())["camera"]
    assert c["focus_distance_m"] == .06 and c["aperture_radius_m"] == .00625
    assert c["image_distance_m"] == pytest.approx(.3) and c["working_f_number"] == pytest.approx(24)
    with pytest.raises(PhotoError):
        update_live(jobs,digest,{"revision":2,"camera":{"focus_distance_m":.0009}})
    # Clearing returns to the original 18 degree lens (75.77 mm), which cannot focus at 60 mm: the clear
    # carries a focus it can reach, and its field then follows that focus.
    with pytest.raises(PhotoError, match="cannot focus at"):
        update_live(jobs,digest,{"revision":2,"camera":{"lens_selection":None,"fov_degrees":18.,"aperture_radius_m":.002}})
    update_live(jobs,digest,{"revision":2,"camera":{"lens_selection":None,"fov_degrees":18.,"aperture_radius_m":.002,"focus_distance_m":.11}})
    c = json.loads((directory/"live-control.json").read_text())["camera"]
    assert "lens_selection" not in c and c["back_reference_fov_degrees"] == pytest.approx(18)
    f = .024 / (2 * math.tan(math.radians(9)))
    assert math.tan(math.radians(c["fov_degrees"]) / 2) == pytest.approx(.024 / (2 * f * .11 / (.11 - f)))


def test_still_validator_uses_explicit_source_checkout(photo_payload, tmp_path, monkeypatch):
    from meowdoku import marble_photo as photos
    store,digest,vertices,normals,ids = photo_payload
    seen = []
    original = photos.apply_lens_selection
    def capture(camera, chosen, root):
        seen.append(root)
        return original(camera, chosen, root)
    monkeypatch.setattr(photos, "apply_lens_selection", capture)
    raw = _wire(digest,vertices,normals,ids,camera={"focus_distance_m":.06,"lens_selection":selection()})
    photos.decode_upload(raw,store,tmp_path)
    assert seen == [tmp_path]
    def intercept(payload, saved, root):
        assert root == tmp_path
        raise PhotoError("intercepted before process launch")
    monkeypatch.setattr(photos, "decode_upload", intercept)
    jobs = photos.PhotoJobs(tmp_path/"jobs",tmp_path)
    with pytest.raises(PhotoError,match="intercepted"):
        jobs.start(raw,store)


def test_fresh_web_export_carries_lens_module_dependency():
    import ast
    tree=ast.parse((ROOT/"examples/meowdoku/web_export.py").read_text(encoding="utf-8"))
    tuples=[n for n in ast.walk(tree) if isinstance(n,ast.Tuple)]
    assert any(any(isinstance(v,ast.Constant) and v.value=="marble_lens_controls.js" for v in n.elts) for n in tuples)
    studio=(ROOT/"examples/meowdoku/web/marble_studio.js").read_text(encoding="utf-8")
    assert 'document.addEventListener("studio-lens-change", () => liveRay?.cameraChanged())' in studio


def test_specs_only_mirror_fixed_aperture_and_extended_bounds(photo_payload, tmp_path):
    contract = next(p for p in lens_catalog()["profiles"] if p["key"] == "mirror_500mm_f8")
    assert contract["controls"]["focus_distance"]["minimum"] is None
    assert contract["effects"]["transmission"] is None
    chosen = selection(contract["key"], contract["source_sha256"], .5, 8)
    camera = apply_lens_selection({"focus_distance_m": 5}, chosen)
    assert camera["aperture_radius_m"] == .03125
    assert camera["fov_degrees"] == pytest.approx(2.74966956113881)
    for f, n in ((.499, 8), (.501, 8), (.5, 7.9), (.5, 8.1)):
        with pytest.raises(ValueError):
            apply_lens_selection({"focus_distance_m": 5}, selection(contract["key"], contract["source_sha256"], f, n))
    store, digest, vertices, normals, ids = photo_payload
    assert decode_upload(_wire(digest, vertices, normals, ids, camera=camera), store)[3]["camera"]["lens_selection"] == chosen
    jobs, digest, directory = fake_jobs(tmp_path)
    jobs.spectral_root = SPECTRAL_ROOT
    update_live(jobs, digest, {"revision": 1, "camera": camera})
    assert json.loads((directory / "live-control.json").read_text())["camera"]["aperture_radius_m"] == .03125


def test_player_camera_table_holds_each_lens_to_its_own_iris_and_nearest_focus(tmp_path):
    from src.compiler.machine_studio_property_target import _package_camera_optics

    stops = [1.4, 2., 2.8, 4., 5.6, 8., 11.]
    lenses = {24: "wide_24mm", 35: "standard_35mm", 50: "macro_50mm", 85: "portrait_85mm", 135: "tele_135mm"}
    optics = dict(focal_mm=list(lenses), lenses=list(lenses.values()), focus_m=[.45, 1., 2., 4., 8.], f_numbers=stops,
                  backs=["micro_four_thirds", "aps_c", "full_frame", "medium_44x33"])
    _package_camera_optics(optics, tmp_path, SPECTRAL_ROOT)
    header, shape, *lines = (tmp_path / "camera-optics.txt").read_text().splitlines()
    assert (header, shape, len(lines)) == ("studio-camera-optics-v1", "5 5 7 4", 700)
    rows = [tuple(map(float, line.split())) for line in lines]
    widest = {focal: min(row[2] for row in rows if row[0] == focal) for focal in lenses}
    nearest = {focal: min(row[1] for row in rows if row[0] == focal) for focal in lenses}
    assert widest == {24: 2.8, 35: 1.4, 50: 2.8, 85: 1.4, 135: 2.8}
    assert nearest == {24: .45, 35: .45, 50: .45, 85: .85, 135: 1.1}
    # The dials' own order: the last dial, the back, turns fastest.
    assert [row[2] for row in rows[:len(stops)*4:4]] == [2.8, 2.8, 2.8, 4., 5.6, 8., 11.]
    with pytest.raises(ValueError):
        _package_camera_optics({**optics, "lenses": ["tele_135mm", *optics["lenses"][1:]]}, tmp_path, SPECTRAL_ROOT)
