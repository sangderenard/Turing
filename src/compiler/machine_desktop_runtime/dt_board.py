"""Interpreted timestep chip for a board with a synchronous dynamics provider."""

from src.common.dt_system.dt import SuperstepPlan
from src.common.dt_system.dt_controller import STController, Targets, run_superstep_plan
from src.common.dt_system.integrator.integrator import Integrator


class DtBoard:
    def __init__(self, dynamics, *, rate, algorithm, dx, targets):
        interval = 1.0 / rate
        self.integrator = Integrator(dynamics, algorithm=algorithm)
        self.plan = SuperstepPlan(interval, interval, allow_increase_mid_round=False, rollback=False)
        self.controller = STController(dt_min=interval, dt_max=interval)
        self.dx = dx
        self.targets = targets

    def reset(self):
        self.integrator.world_time = 0.0

    def advance(self, state):
        next_state = state

        def advance(engine, dt):
            nonlocal next_state
            ok, metrics, next_state = engine.step(dt, state)
            return ok, metrics

        result = run_superstep_plan(self.integrator, self.plan, self.dx,
                                    self.targets, self.controller, advance)
        if result.accepted_dts != (self.plan.round_max,):
            raise RuntimeError("The dt board did not accept its fixed tick")
        return next_state
