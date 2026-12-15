"""Slime's placement of the interpreted dt chip and its installed law."""

import numpy as np

from src.compiler.machine_desktop_runtime.dt_board import DtBoard, Targets


def dynamics(_time, state):
    ports = (*state, *_control)
    if state.shape[1] == 65536:
        return np.stack([np.frombuffer(port, np.float64) for port in law_batch(*ports)])
    return np.asarray([law_scalar(*(float(port[i]) for port in ports))
                       for i in range(state.shape[1])], dtype=np.float64).T


_board = DtBoard(dynamics, rate=250, algorithm="rk4", dx=1.0,
                 targets=Targets(cfl=1.0, div_max=1.0, mass_max=1.0))


def advance(state, controls, reset):
    global _control
    columns = np.frombuffer(state, np.float64).reshape(5, -1)
    _control = np.frombuffer(controls, np.float64).reshape(12, columns.shape[1])
    if reset:
        _board.reset()
    return _board.advance(columns).tobytes()
