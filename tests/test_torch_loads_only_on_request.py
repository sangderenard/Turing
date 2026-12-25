"""A dt policy step does not load torch; torch values still work.

The managed-dt controller imports the tensor package. That import loaded torch
for one isinstance check and five dtype comparisons, over two seconds in every
process that runs a dt policy row.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(program):
    return subprocess.run(
        [sys.executable, "-c", program], cwd=ROOT, capture_output=True,
        text=True, timeout=120,
    )


def test_a_dt_policy_step_leaves_torch_unloaded():
    # The step nodus's _nodus_dt_policy row takes. Tensor arithmetic is not
    # claimed here: choosing a default backend registers all of them.
    completed = _run(
        "import sys\n"
        "from src.common.dt_system.dt_controller import STController, Targets, step_with_dt_control_used\n"
        "from src.common.dt_system.dt_scaler import Metrics\n"
        "measured = Metrics(max_vel=1.0, max_flux=0.0, div_inf=0.0, mass_err=0.0, dt_limit=0.02, advanced_dt=0.01)\n"
        "_, next_dt, _ = step_with_dt_control_used(None, 0.01, 1.0, Targets(cfl=1.0, div_max=1.0, mass_max=1.0),\n"
        "    STController(), lambda _state, _dt: (True, measured), rollback=False)\n"
        "assert float(next_dt) > 0.0\n"
        "assert 'torch' not in sys.modules\n"
    )

    assert completed.returncode == 0, completed.stderr


def test_torch_values_are_read_when_torch_is_loaded_later():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")
    completed = _run(
        "import numpy as np\n"
        "from src.common.tensors.abstraction import AbstractTensor\n"
        "value = AbstractTensor.tensor([1.0, 2.0])\n"
        "import torch\n"
        "read = value.ensure_tensor(torch.tensor([3.0, 4.0]))\n"
        "assert type(read) is type(value) and read.tolist() == [3.0, 4.0]\n"
        "for theirs, ours in ((torch.float32, np.float32), (torch.float64, np.float64),\n"
        "                     (torch.int64, np.int64), (torch.int32, np.int32), (torch.bool, np.bool_)):\n"
        "    assert value._torch_dtype_to_numpy(theirs) is ours\n"
        "assert value._torch_dtype_to_numpy('float64') == np.float64\n"
    )

    assert completed.returncode == 0, completed.stderr
