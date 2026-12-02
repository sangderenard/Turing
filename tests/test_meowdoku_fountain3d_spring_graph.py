"""The optional spring graph acts inside the existing fountain step."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from meowdoku import fountain3d as F
from src.common.tensors import AbstractTensor


def _step(*, groups=(0, 0), enabled=1, intergrain=0, positions=(0.1, 0.22), pair_contacts=True):
    n = 2
    columns = F.initial_columns(n, mix=0.0)
    columns["x"] = np.asarray(positions, dtype=np.float64)
    columns["y"] = np.full(n, 0.3)
    columns["z"] = np.full(n, 0.01)
    columns["age"] = np.full(n, 100.0)
    for axis in "xyz":
        columns[f"grav_{axis}"] = 0.0
    for species in range(4):
        columns[f"r{species}"] = 0.01
        columns[f"rho{species}"] = 1.0
        columns[f"irr{species}"] = 0.0
    columns["bi_ratio"] = 1.0
    columns["fl_rho"] = columns["fl_mu"] = columns["temp"] = 0.0
    columns.update(spring_group=np.asarray(groups, dtype=np.float64),
                   spring_intergrain=float(intergrain),
                   spring_j0=np.asarray((1, 0), dtype=np.float64),
                   spring_rest0=np.full(n, 0.1),
                   spring_k0=np.full(n, 1e-5),
                   spring_damp0=np.zeros(n),
                   spring_on0=np.full(n, enabled, dtype=np.float64))
    names = F.ARGUMENTS + F.spring_graph_arguments(1)
    args = [AbstractTensor.get_tensor(np.asarray(columns[name], dtype=np.float64)) for name in names]
    result = F.make_law(n, n, sdf=False, spring_slots=1, pair_contacts=pair_contacts)(*args)
    return {name: np.broadcast_to(np.asarray(value.numpy(), dtype=np.float64), (n,)).copy()
            for name, value in zip(F.OUTPUTS, result)}


def test_paired_springs_pull_nodes_together_and_preserve_internal_momentum():
    off = _step(enabled=0)
    on = _step()
    change = on["vx_next"] - off["vx_next"]
    assert change[0] > 0 and change[1] < 0
    assert change[0] + change[1] == pytest.approx(0, abs=1e-10)
    assert on["x_next"][0] > off["x_next"][0]
    assert on["x_next"][1] < off["x_next"][1]


def test_cross_grain_springs_are_off_until_explicitly_enabled():
    off = _step(groups=(0, 1), enabled=0)
    default = _step(groups=(0, 1))
    enabled = _step(groups=(0, 1), intergrain=1)
    assert default["vx_next"] == pytest.approx(off["vx_next"])
    assert enabled["vx_next"][0] > default["vx_next"][0]


def test_graph_contract_requires_positive_fixed_degree():
    with pytest.raises(ValueError):
        F.spring_graph_arguments(0)
    with pytest.raises(ValueError):
        F.make_law(2, spring_slots=-1)
    with pytest.raises(ValueError, match="spring graph"):
        F.make_law(2, pair_contacts=False)


def test_single_graph_omits_grain_pair_search_but_keeps_spring_force():
    off = _step(enabled=0, pair_contacts=False)
    on = _step(pair_contacts=False)
    change = on["vx_next"] - off["vx_next"]
    assert change[0] > 0 and change[1] < 0
    assert change[0] + change[1] == pytest.approx(0, abs=1e-10)
    assert np.all(on["n_drop"] == 0)
