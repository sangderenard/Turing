"""Slime law board. Run the seated native law for one requested RK4 step."""

import numpy as np

from src.common.dt_system.integrator.integrator import Integrator


def dynamics(_time, state):
    ports = (*state, *_control)
    if state.shape[1] == 65536:
        return np.stack([np.frombuffer(port, np.float64) for port in law_batch(*ports)])
    return np.asarray([law_scalar(*(float(port[i]) for port in ports))
                       for i in range(state.shape[1])], dtype=np.float64).T


_integrator = Integrator(dynamics, algorithm="rk4")


def advance(state, controls, reset, step_s):
    global _control
    columns = np.frombuffer(state, np.float64).reshape(5, -1)
    _control = np.frombuffer(controls, np.float64).reshape(12, columns.shape[1])
    if reset:
        _integrator.world_time = 0.0
    _, _, advanced = _integrator.step(step_s, columns)
    if not np.isfinite(advanced).all():
        raise FloatingPointError("Slime law produced non-finite state")
    peak_speed = max(float(np.hypot(*columns[2:4]).max()),
                     float(np.hypot(*advanced[2:4]).max()))
    return advanced.tobytes(), peak_speed
