"""Stable managed-time boundary for external process coordinators.

The runtime accepts an absolute requested time window, converts authored event
times into exact relative superstep boundaries, and delegates microstep choice
to Turing's adaptive controller.  It is intentionally unaware of camera,
optical, fluid, or Nodus semantics.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, Callable

from .dt import SuperstepPlan, SuperstepResult
from .dt_controller import STController, Targets, run_superstep_plan
from .dt_scaler import Metrics
from .state_table_archive import StateTableArchive


ManagedAdvance = Callable[[Any, float], tuple[bool, Metrics]]
ManagedCommitGate = Callable[["TimeWindowRequest", SuperstepResult], bool]


def _time_close(left: float, right: float, *, eps: float = 1.0e-15) -> bool:
    scale_tolerance = max(
        math.ulp(float(left)),
        math.ulp(float(right)),
    ) * 8.0
    return math.isclose(
        float(left),
        float(right),
        rel_tol=0.0,
        abs_tol=max(float(eps), scale_tolerance),
    )


@dataclass(frozen=True)
class TimeWindowRequest:
    request_id: int
    generation: int
    t_start: float
    t_end: float
    dt_initial: float
    event_times: tuple[float, ...] = ()
    allow_increase_mid_window: bool = True

    def validate(self) -> None:
        values = (self.t_start, self.t_end, self.dt_initial, *self.event_times)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("managed-time request values must be finite")
        if int(self.request_id) < 0 or int(self.generation) < 0:
            raise ValueError("managed-time request identity must be non-negative")
        if not self.t_end > self.t_start:
            raise ValueError("managed-time request must have a positive window")
        if self.dt_initial <= 0.0:
            raise ValueError("managed-time initial dt must be positive")
        if tuple(sorted(set(self.event_times))) != self.event_times:
            raise ValueError("managed-time event times must be unique and ordered")
        if any(
            not self.t_start < event < self.t_end
            for event in self.event_times
        ):
            raise ValueError("managed-time events must lie inside the window")

    @property
    def duration(self) -> float:
        return float(self.t_end - self.t_start)

    @property
    def relative_event_boundaries(self) -> tuple[float, ...]:
        return tuple(float(event - self.t_start) for event in self.event_times)


@dataclass(frozen=True)
class TimeAdvanceReport:
    request_id: int
    generation: int
    t_start: float
    t_end: float
    result: SuperstepResult

    @property
    def exact_landing(self) -> bool:
        return _time_close(
            float(self.result.advanced),
            float(self.t_end - self.t_start),
        )


@dataclass
class TimeExposure:
    actor: int
    samples: StateTableArchive


class ManagedTimeRuntime:
    """Scientific managed-time process with revision and transaction checks."""

    def __init__(
        self,
        state: Any,
        advance: ManagedAdvance,
        *,
        dx: float,
        targets: Targets,
        controller: STController | None = None,
        generation: int = 0,
        initial_time: float = 0.0,
    ) -> None:
        if not (
            hasattr(state, "copy_shallow")
            and callable(state.copy_shallow)
            and hasattr(state, "restore")
            and callable(state.restore)
        ):
            raise TypeError(
                "managed scientific state requires copy_shallow()/restore()"
            )
        if not callable(advance):
            raise TypeError("managed-time advance callback is required")
        if not math.isfinite(float(dx)) or float(dx) <= 0.0:
            raise ValueError("managed-time dx must be finite and positive")
        if int(generation) < 0 or not math.isfinite(float(initial_time)):
            raise ValueError("managed-time generation/time are invalid")
        self.state = state
        self.advance_callback = advance
        self.dx = float(dx)
        self.targets = targets
        self.controller = controller or STController()
        self.generation = int(generation)
        self.current_time = float(initial_time)
        self.last_report: TimeAdvanceReport | None = None
        self.last_request_id: int | None = None
        self._exposures = None

    def _checkpoint(self):
        return self.state.copy_shallow(), copy.deepcopy(vars(self.controller))

    def _restore(self, checkpoint):
        state, controller = checkpoint
        self.state.restore(state)
        vars(self.controller).clear()
        vars(self.controller).update(copy.deepcopy(controller))

    def begin_exposures(self, t_end, actors, *, capture, prepare):
        """Latch a window for the supplied (causally ordered) actors.

        ``capture(state, actor)`` returns the actor's owned result columns.
        ``prepare(state, actor, start, end, committed)`` makes earlier actors'
        archived columns available to an attempt over [start, end]. The
        engine owns their meaning/interpolation, as with other dt inputs.
        """
        actors = tuple(actors)
        if self._exposures is not None or not actors or len(set(actors)) != len(actors):
            raise ValueError("invalid or already active exposure sequence")
        if not math.isfinite(t_end) or t_end <= self.current_time:
            raise ValueError("exposure window must advance time")
        if not callable(capture) or not callable(prepare):
            raise TypeError("exposures require registered capture and prepare operations")
        self._exposures = {
            "start": self.current_time, "end": float(t_end), "actors": actors,
            "base": self._checkpoint(), "capture": capture, "prepare": prepare,
            "committed": [], "samples": StateTableArchive(), "undo": [],
        }

    @property
    def exposure_actor(self):
        span = self._exposures
        return None if span is None else span["actors"][len(span["committed"])]

    def undo_exposure_window(self):
        span = self._exposures
        if span is None or not span["undo"]:
            raise RuntimeError("no provisional exposure window to undo")
        checkpoint, time, report, samples = span["undo"][-1]
        self._restore(checkpoint)
        span["undo"].pop()
        self.current_time = time
        self.last_report = report
        for key in samples:
            span["samples"].delete(key)

    def accept_exposure(self):
        span = self._exposures
        if span is None or not _time_close(self.current_time, span["end"]):
            raise RuntimeError("exposure has not completed its time window")
        actor = self.exposure_actor
        final = len(span["committed"]) + 1 == len(span["actors"])
        checkpoint = self._checkpoint()
        try:
            if final:
                span["prepare"](self.state, actor, self.current_time, self.current_time,
                                tuple(span["committed"]))
            else:
                self._restore(span["base"])
        except Exception:
            self._restore(checkpoint)
            raise
        span["committed"].append(TimeExposure(actor, span["samples"]))
        if final:
            result = tuple(span["committed"])
            self._exposures = None
            return result
        self.current_time = span["start"]
        self.last_report = None
        span["samples"] = StateTableArchive()
        span["undo"].clear()
        return None

    def advance(
        self,
        request: TimeWindowRequest,
        *,
        commit_gate: ManagedCommitGate | None = None,
    ) -> TimeAdvanceReport:
        request.validate()
        if request.generation != self.generation:
            raise RuntimeError("stale managed-time generation")
        if (
            self.last_request_id is not None
            and request.request_id <= self.last_request_id
        ):
            raise RuntimeError("managed-time request was replayed or reordered")
        if not _time_close(
            request.t_start,
            self.current_time,
        ):
            raise RuntimeError(
                "managed-time request does not start at current committed time"
            )

        state_checkpoint, controller_checkpoint = self._checkpoint()
        previous_report = self.last_report
        span = self._exposures
        advance_callback = self.advance_callback
        accepted_callback = None
        event_times = set(request.event_times)
        pending_samples = []
        if span is not None:
            if request.t_end > span["end"] and not _time_close(request.t_end, span["end"]):
                raise ValueError("advance exceeds the latched exposure window")
            actor = self.exposure_actor
            committed = tuple(span["committed"])
            for exposure in committed:
                event_times.update(key[0] for key in exposure.samples.available_t_vectors()
                                   if request.t_start < key[0] < request.t_end)
            elapsed = 0.0

            def advance_callback(state, dt):
                start = request.t_start + elapsed
                span["prepare"](state, actor, start, start + float(dt), committed)
                return self.advance_callback(state, dt)

            def accepted_callback(state, total):
                nonlocal elapsed
                elapsed = total
                time = request.t_start + total
                if _time_close(time, request.t_end):
                    time = request.t_end
                pending_samples.append(((time,), span["capture"](state, actor)))

        plan = SuperstepPlan(
            round_max=request.duration,
            dt_init=request.dt_initial,
            allow_increase_mid_round=request.allow_increase_mid_window,
            event_boundaries=tuple(time - request.t_start for time in sorted(event_times)),
        )
        try:
            if span is not None and not span["samples"].available_t_vectors():
                span["prepare"](self.state, actor, request.t_start, request.t_start, committed)
                pending_samples.append(((request.t_start,), span["capture"](self.state, actor)))
            result = run_superstep_plan(
                self.state,
                plan,
                self.dx,
                self.targets,
                self.controller,
                advance_callback,
                on_accepted=accepted_callback,
            )
            if not _time_close(
                float(result.advanced),
                request.duration,
                eps=plan.eps,
            ):
                raise RuntimeError("managed-time advance did not land exactly")
            if commit_gate is not None and not commit_gate(request, result):
                raise RuntimeError("managed-time commit gate rejected window")
        except Exception:
            restore_failure: Exception | None = None
            try:
                self._restore((state_checkpoint, controller_checkpoint))
            except Exception as exc:
                restore_failure = exc
            finally:
                vars(self.controller).clear()
                vars(self.controller).update(controller_checkpoint)
            if restore_failure is not None:
                raise RuntimeError(
                    "managed-time state rollback failed"
                ) from restore_failure
            raise

        self.current_time = float(request.t_end)
        report = TimeAdvanceReport(
            request_id=request.request_id,
            generation=request.generation,
            t_start=request.t_start,
            t_end=request.t_end,
            result=result,
        )
        self.last_report = report
        self.last_request_id = request.request_id
        if span is not None:
            span["undo"].append(((state_checkpoint, controller_checkpoint),
                                 request.t_start, previous_report,
                                 tuple(key for key, _ in pending_samples)))
            for key, sample in pending_samples:
                span["samples"].insert(key, sample)
        return report

    def supersede(self, generation: int, *, at_time: float | None = None) -> None:
        if self._exposures is not None:
            raise RuntimeError("cannot supersede an active exposure sequence")
        if int(generation) <= self.generation:
            raise ValueError("managed-time generation must increase")
        self.generation = int(generation)
        if at_time is not None:
            if not math.isfinite(float(at_time)):
                raise ValueError("managed-time supersession time must be finite")
            self.current_time = float(at_time)
        self.last_report = None
        self.last_request_id = None


__all__ = [
    "ManagedAdvance",
    "ManagedCommitGate",
    "TimeWindowRequest",
    "TimeAdvanceReport",
    "TimeExposure",
    "ManagedTimeRuntime",
]
