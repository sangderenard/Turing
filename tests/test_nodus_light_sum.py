"""The compiled light law against the shader's own loop, written per point and lamp in NumPy."""
import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from nodus_laws import light_sum as law  # noqa: E402

LIBRARY = ROOT / "build" / "nodus_laws" / "windows-amd64" / "light_sum.dll"


def scene(seed=3):
    rng = np.random.default_rng(seed)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    points = np.concatenate([rng.uniform(-4, 4, (law.POINTS, 3)), unit(rng.normal(size=(law.POINTS, 3))),
                             unit(rng.normal(size=(law.POINTS, 3))), rng.uniform(0.2, 200, (law.POINTS, 1)),
                             rng.integers(0, 6, (law.POINTS, 1))], axis=1)
    lamps = np.concatenate([rng.uniform(-6, 6, (law.LAMPS, 3)), rng.uniform(0, 1, (law.LAMPS, 3)),
                            rng.uniform(0, 30, (law.LAMPS, 1)), unit(rng.normal(size=(law.LAMPS, 3))),
                            rng.uniform(0.8, 0.95, (law.LAMPS, 1)), rng.uniform(0.3, 0.7, (law.LAMPS, 1)),
                            rng.integers(0, 6, (law.LAMPS, 1))], axis=1)
    lamps[::3, 7:10] = 0.0          # point lamps
    lamps[100:, 6] = 0.0            # unused lamps
    return points, lamps.T.copy()


def shader(points, lamps):
    out = np.zeros((law.POINTS, 6))
    for k, row in enumerate(points):
        P, N, V, shininess, group = row[0:3], row[3:6], row[6:9], row[9], row[10]
        for lamp in lamps.T:
            if lamp[12] == group:
                continue
            Lvec = lamp[0:3] - P
            r2 = max(Lvec @ Lvec, 1e-8)
            L = Lvec / np.sqrt(r2)
            colour = lamp[3:6] * (lamp[6] / max(r2 + max(lamp[6], 0.0) * 0.0795774715, 1e-8))
            if lamp[7:10] @ lamp[7:10] > 0.25:
                t = np.clip((-L @ (lamp[7:10] / np.linalg.norm(lamp[7:10])) - lamp[11]) / (lamp[10] - lamp[11]), 0, 1)
                colour = colour * (t * t * (3 - 2 * t))
            H = (L + V) / np.linalg.norm(L + V)
            out[k, :3] += colour * max(N @ L, 0.0)
            out[k, 3:] += colour * max(N @ H, 0.0) ** max(shininess, 1.0)
    return out


@pytest.mark.skipif(not LIBRARY.is_file(), reason="built by examples/nodus_laws/build.py")
def test_compiled_light_sum_is_the_shaders_loop():
    points, lamps = scene()
    entry = ctypes.CDLL(str(LIBRARY)).light_sum__light_sum
    entry.restype = None
    columns = [np.zeros((law.POINTS, 1)) for _ in law.OUTPUTS]
    buffers = (ctypes.c_void_p * 8)(*(a.ctypes.data for a in (points, lamps, *columns)))
    entry(buffers, None)
    expected = shader(points, lamps)
    assert np.abs(np.concatenate(columns, axis=1) - expected).max() <= 1e-10 * np.abs(expected).max()
