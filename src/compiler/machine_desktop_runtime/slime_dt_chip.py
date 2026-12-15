"""Slime's placement of the interpreted dt chip and its installed law."""

import numpy as np

from src.compiler.machine_desktop_runtime.dt_board import DtBoard, Targets


def dynamics(_time, state):
    ports = (*state, *_control)
    if state.shape[1] == 65536:
        return np.stack([np.frombuffer(port, np.float64) for port in law_batch(*ports)])
    return np.asarray([law_scalar(*(float(port[i]) for port in ports))
                       for i in range(state.shape[1])], dtype=np.float64).T


def measure(metrics, previous, current):
    if not np.isfinite(current).all():
        raise FloatingPointError("Slime law produced non-finite state")
    metrics.max_vel = max(float(np.hypot(*previous[2:4]).max()),
                          float(np.hypot(*current[2:4]).max()))


_board = DtBoard(dynamics, algorithm="rk4", dx=1.0, measure=measure,
                 targets=Targets(cfl=1.0, div_max=1.0, mass_max=1.0))


def advance(state, controls, reset, window_s, step_limit_s):
    global _control
    columns = np.frombuffer(state, np.float64).reshape(5, -1)
    _control = np.frombuffer(controls, np.float64).reshape(12, columns.shape[1])
    if reset:
        _board.reset()
    state, report = _board.advance(columns, window_s, step_limit_s)
    return state.tobytes(), report.dt_next, report.steps
