"""Interpreted board for a managed-dt integrator and a synchronous dynamics provider."""

from src.common.dt_system.dt import SuperstepPlan
from src.common.dt_system.dt_controller import STController, Targets, run_superstep_plan
from src.common.dt_system.integrator.integrator import Integrator


class DtBoard:
    def __init__(self, dynamics, *, algorithm, dx, targets, measure):
        self.integrator = Integrator(dynamics, algorithm=algorithm)
        self.dx = dx
        self.targets = targets
        self.measure = measure
        self.reset()

    def reset(self):
        self.integrator.world_time = 0.0
        self.controller = STController()
        self.next_dt = None

    def advance(self, state, window, step_limit):
        next_state = state
        first_dt = step_limit if self.next_dt is None else min(self.next_dt, step_limit)
        plan = SuperstepPlan(window, first_dt, rollback=False)
        self.integrator.dt_limit_hint = step_limit

        def advance(engine, dt):
            nonlocal next_state
            previous = next_state
            ok, metrics, next_state = engine.step(dt, previous)
            self.measure(metrics, previous, next_state)
            metrics.dt_limit = step_limit
            return ok, metrics

        result = run_superstep_plan(self.integrator, plan, self.dx,
                                    self.targets, self.controller, advance)
        self.next_dt = result.dt_next
        return next_state, result
