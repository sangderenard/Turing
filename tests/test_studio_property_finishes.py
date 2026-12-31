"""A model's own finish is added to every material table, and no installed material changes its place."""
import copy

import pytest

from src.compiler.machine_studio_property_target import _add_engine_finishes


def tables():
    strides = {"pbr": 16, "phong": 16, "enamel": 8, "texstack": 16}
    return {"material_index": {"other": 0, "reference_gray18_matte": 1},
            "materials": {name: {"floats_per_record": n, "records": 2, "data": [0.0] * n + [float(k) for k in range(n)]}
                          for name, n in strides.items()}}


def test_a_finish_goes_after_the_installed_materials():
    assets = tables()
    before = copy.deepcopy(assets)
    pbr, phong = [0.7] * 16, [0.3] * 8
    _add_engine_finishes({"engine_sim_hide": {"pbr": pbr, "phong": phong}}, assets)
    assert assets["material_index"]["engine_sim_hide"] == 2
    for name, table in assets["materials"].items():
        n = table["floats_per_record"]
        assert table["records"] == 3 and len(table["data"]) == 3 * n
        assert table["data"][:2 * n] == before["materials"][name]["data"]
    grey = [float(k) for k in range(16)]
    assert assets["materials"]["pbr"]["data"][32:] == pbr
    assert assets["materials"]["phong"]["data"][32:] == phong + grey[8:]
    assert assets["materials"]["texstack"]["data"][32:] == grey


@pytest.mark.parametrize("finishes", [
    {"hide": {}}, {"engine_sim_hide": {"pbr": [0.7] * 15}}, {"engine_sim_hide": {"phong": [float("nan")] * 8}}])
def test_a_wrong_finish_is_refused(finishes):
    with pytest.raises(ValueError):
        _add_engine_finishes(finishes, tables())


def test_a_finish_is_added_once():
    assets = tables()
    _add_engine_finishes({"engine_sim_hide": {}}, assets)
    with pytest.raises(ValueError):
        _add_engine_finishes({"engine_sim_hide": {}}, assets)
