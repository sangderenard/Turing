"""Turing evaluation of a native Studio clear-sphere dispersion record.

Spectral measures the index from linked exterior entrance/exit points. This
consumer keeps its fitted frequency knots and uses the existing AbstractTensor
interpolant; the physical ray path remains the native clear-glass reference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.interpolants import Interpolant


@dataclass(frozen=True)
class StudioClearSphereIndex:
    object_digest: str
    frequency_hz: np.ndarray
    n_real: np.ndarray
    source_runs: tuple[dict, ...]
    interpolant: Interpolant

    @classmethod
    def from_record(cls, record: dict) -> "StudioClearSphereIndex":
        if not isinstance(record, dict) or record.get("schema") != "studio-clear-sphere-index-v1":
            raise ValueError("unknown native clear-sphere coefficient record")
        frequency = np.asarray(record.get("frequency_hz"), np.float64)
        index = np.asarray(record.get("n_real"), np.float64)
        runs = record.get("source_runs")
        digest = record.get("object_digest")
        if (frequency.ndim != 1 or index.shape != frequency.shape or len(frequency) < 2
                or not np.isfinite(frequency).all() or np.any(np.diff(frequency) <= 0)
                or not np.isfinite(index).all() or np.any((index <= 1.) | (index >= 3.))
                or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or not isinstance(runs, list) or not runs):
            raise ValueError("invalid native clear-sphere spectral coefficients")
        for source in runs:
            if (not isinstance(source, dict) or not isinstance(source.get("run"), str)
                    or not isinstance(source.get("gimbal_pose"), dict)
                    or not isinstance(source.get("scene_digest"), str)
                    or not isinstance(source.get("manifest_sha256"), str)):
                raise ValueError("clear-sphere coefficients lost their scan provenance")
        return cls(digest, frequency, index, tuple(runs),
                   Interpolant(frequency, index, method="linear", limbs=2))

    def evaluate(self, frequency_hz):
        """Return (index, in_range) as batch AbstractTensors.

        An outside query must not use the interpolant's end extrapolation as
        calibrated glass. The caller observes the mask before drawing.
        """
        value = (frequency_hz if isinstance(frequency_hz, AbstractTensor)
                 else AbstractTensor.get_tensor(np.asarray(frequency_hz, np.float64)))
        valid = (value >= self.frequency_hz[0]) & (value <= self.frequency_hz[-1])
        return self.interpolant.evaluate(value), valid
