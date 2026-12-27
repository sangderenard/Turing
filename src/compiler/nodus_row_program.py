"""Write a supplied tensor program as Nodus tables of tensor rows, without SSA.

The writer takes a FusedProgram supplied by its caller.

One axis of the feeds is the series axis: the samples of a signal. A signal is
one f32 tensor on a cable, [2, n] when complex (its real parts over its
imaginary ones) and [1, n] when real. Every other axis is structure, and is
worked out here: a value is an array of lanes, each a weighted sum of signals.
An array at a program boundary uses one named signal per lane, keeping the
series axis intact. Products can contract the matrix dimensions of two live
arrays when both carry the same series as a batch axis.
So a solver's pivoting, its reshapes and what it does to constants leave no
rows; what it does to signals does. A named output is a signal of its own, and
whatever uses it is joined to it, which keeps the shape of the graph.

An operation this cannot carry is refused by name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from ..common.tensors.fused_ir import FusedProgram, OpStep


class RowProgramUnsupported(NotImplementedError):
    """The rows have nothing that carries this operation."""


def _array(value: Any) -> np.ndarray:
    return np.array(getattr(value, "data", value))


# WARNING: DEGENERATIVE TRASH. Do not use or uncomment this recorder.
# The recorder calls Turing's internal compiler-tracing hook
# `autograd.forward_capture()` directly and misuses it as a standalone Nodus
# exporter. That hook observes forward tensor operations for the compiler.
# Calling it here bypasses the compiler's source ingestion and control planning.
# It cheapens the repo by using the most brute-force possible way to make
# Nodus fluff out of Python crap: execute Python once, tape whatever tensor
# operations happened, then inflate that tape into rows. The tape has no
# source process graph or control flow and misses every path the example
# run did not take. Retained in comments as a record of the mistake.
#
# from ..common.tensors.autograd import GradTape, _tensor_identity, autograd
# from ..common.tensors.fused_ir import Meta
#
# class _Recorder(GradTape):
#     """The tape, and each value as it was when its step ran.
#
#     ``index_set`` writes in place, so one tensor is several values: each gets
#     an id of its own.
#     """
#
#     def __init__(self) -> None:
#         super().__init__()
#         self.steps: list[OpStep] = []
#         self.values: dict[int, np.ndarray] = {}
#         self.current: dict[int, int] = {}
#         self.kept: list[Any] = []       # an identity is only good while its tensor lives
#         self.next_id = 0
#
#     def name(self, tensor: Any, *, fresh: bool = False) -> int:
#         key = _tensor_identity(tensor)
#         if fresh or key not in self.current:
#             self.kept.append(tensor)
#             self.current[key] = self.next_id
#             self.values[self.next_id] = _array(tensor)
#             self.next_id += 1
#         return self.current[key]
#
#     def record(self, op, inputs, result, *, start=None, end=None, params=None):
#         inputs = list(inputs) if isinstance(inputs, (list, tuple, set)) else [inputs]
#         ids = [self.name(value) for value in inputs]
#         self.steps.append(OpStep(
#             step_id=len(self.steps), op_name=str(op), input_ids=ids,
#             attrs=dict(params or {}), result_id=self.name(result, fresh=True),
#         ))
#         return result
#
#
# def record(run: Callable[[Mapping[str, Any]], Mapping[str, Any]],
#            feeds: Mapping[str, Any]) -> tuple[FusedProgram, dict[int, np.ndarray]]:
#     """The dual IR of one ``run(feeds)``, and the value every id had."""
#     tape = _Recorder()
#     names = {name: tape.name(value) for name, value in feeds.items()}
#     with autograd.forward_capture(tape):
#         outputs = run(feeds)
#     ids = {str(name): tape.name(value) for name, value in outputs.items()}
#     program = FusedProgram(
#         version=1, feeds=set(names.values()), steps=tape.steps, outputs=ids,
#         meta={i: Meta(shape=v.shape, dtype=str(v.dtype)) for i, v in tape.values.items()},
#         extras={"feed_names": names},
#     )
#     return program, tape.values


# ---- lanes -------------------------------------------------------------------
# A lane is {(signal, samples): weight}: a sum over signals. ``samples`` is None
# when the signal is taken as it is, or for each place the sample it takes (-1:
# nought). A weight is one complex number or one for each place. Signal None is
# the number one.


def _slim(weight: Any) -> Any:
    weight = np.asarray(weight)
    if weight.ndim and weight.size and np.all(weight == weight.flat[0]):
        weight = weight.flat[0]
    return complex(weight) if np.ndim(weight) == 0 else weight.astype(complex)


class Lane:
    __slots__ = ("terms",)

    def __init__(self, terms: Mapping[Any, Any]) -> None:
        self.terms = {k: w for k, w in ((k, _slim(w)) for k, w in terms.items()) if np.any(w != 0)}

    def __add__(self, other: "Lane") -> "Lane":
        terms = dict(self.terms)
        for key, weight in other.terms.items():
            terms[key] = terms.get(key, 0) + weight
        return Lane(terms)

    def scaled(self, by: Any) -> "Lane":
        return Lane({key: weight * by for key, weight in self.terms.items()})

    def constant(self) -> Any | None:
        if any(signal is not None for signal, _ in self.terms):
            return None
        return self.terms.get((None, None), 0j)

    def taken(self, samples: np.ndarray) -> "Lane":
        """The lane whose place j has this one's place samples[j]; -1: nought."""
        there = samples >= 0
        whole = bool(np.all(there))
        out: dict[Any, Any] = {}
        for (signal, at), weight in self.terms.items():
            if np.ndim(weight):
                weight = np.where(there, weight[samples], 0)
            elif not whole and signal is None:
                weight = np.where(there, weight, 0)
            if signal is not None:
                at = samples if at is None else np.where(there, np.asarray(at)[samples], -1)
                at = tuple(map(int, at))
            key = (signal, at)
            out[key] = out.get(key, 0) + weight
        return Lane(out)


@dataclass
class _Value:
    lanes: np.ndarray       # objects; its series axis has extent 1
    axis: int
    length: int

    @property
    def shape(self) -> tuple[int, ...]:
        shape = list(self.lanes.shape)
        shape[self.axis] = self.length
        return tuple(shape)


def _each(function: Callable, *arrays: np.ndarray) -> np.ndarray:
    arrays = np.broadcast_arrays(*arrays)
    out = np.empty(arrays[0].shape, dtype=object)
    for at in np.ndindex(out.shape):
        out[at] = function(*(a[at] for a in arrays))
    return out


# ---- the tables --------------------------------------------------------------


@dataclass
class SeriesPorts:
    """A tensor boundary and its wires in row-major order outside the series axis."""

    shape: tuple[int, ...]
    axis: int
    words: tuple[str, ...]
    complex: bool

    def pack(self, values: Any) -> dict[str, np.ndarray]:
        values = _array(values)
        if values.shape != self.shape or (np.iscomplexobj(values) and not self.complex):
            raise ValueError(f"expected {self.shape} with complex={self.complex}, got {values.shape}")
        lanes = np.moveaxis(values, self.axis, -1).reshape(len(self.words), self.shape[self.axis])
        return {
            word: np.stack((lane.real, lane.imag)) if self.complex else lane.real[None, :]
            for word, lane in zip(self.words, lanes)
        }

    def unpack(self, held: Mapping[str, np.ndarray]) -> np.ndarray:
        lanes = []
        for word in self.words:
            pair = held[word]
            lanes.append(pair[0] + 1j * pair[1] if self.complex else pair[0])
        moved = np.stack(lanes).reshape((*self.shape[:self.axis], *self.shape[self.axis + 1:], self.shape[self.axis]))
        return np.moveaxis(moved, -1, self.axis)


@dataclass
class RowProgram:
    """What ``text`` writes: constants, and tables of rows in postfix.

    In a table's program a name is what another table sends, ``#name`` a
    constant and ``@ + - * / sqrt`` ... an operation, as Nodus's program layer
    reads them.
    """

    length: int
    constants: dict[str, np.ndarray] = field(default_factory=dict)
    holds: list[tuple[str, str, np.ndarray]] = field(default_factory=list)
    tables: list[tuple[str, str]] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)
    feeds: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    feed_ports: dict[str, SeriesPorts] = field(default_factory=dict)
    output_ports: dict[str, SeriesPorts] = field(default_factory=dict)

    def pack_feeds(self, feeds: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return {word: lane for name, ports in self.feed_ports.items()
                for word, lane in ports.pack(feeds[name]).items()}

    def unpack_outputs(self, held: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {name: ports.unpack(held) for name, ports in self.output_ports.items()}

    def constant(self, name: str, values: Any) -> str:
        values = np.atleast_2d(np.asarray(values, dtype=np.float32))
        for known, held in self.constants.items():
            if held.shape == values.shape and np.array_equal(held, values):
                return "#" + known
        base, k = name, 2
        while name in self.constants:
            name, k = f"{base}_{k}", k + 1
        self.constants[name] = values
        return "#" + name

    def text(self) -> str:
        def numbers(values: np.ndarray) -> str:
            return " ".join([*map(str, values.shape), *(repr(float(v)) for v in values.reshape(-1))])

        lines = [f"length {self.length}"]
        lines += [f"constant {name} {numbers(values)}" for name, values in self.constants.items()]
        lines += [f"hold {name} {after} {numbers(first)}" for name, after, first in self.holds]
        lines += [f"table {name} {program}" for name, program in self.tables]
        outputs = dict.fromkeys(self.outputs.values())
        for ports in self.output_ports.values():
            outputs.update(dict.fromkeys(ports.words))
        lines += [f"output {name}" for name in outputs]
        return "\n".join(lines) + "\n"


_TURN = np.array([[0, -1], [1, 0]])     # times i, on [real, imaginary]
_SAME = {"to", "clone", "sext", "zext", "detach", "contiguous", "positive"}
_ONLY_ITS_SHAPE = {"zeros_like", "ones_like", "full_like", "empty_like"}
_REAL_FUNCTIONS = {"sqrt", "exp", "log", "sin", "cos", "tanh"}


def _word(name: str) -> str:
    word = "".join(c if c.isalnum() else "_" for c in str(name))
    return word if word[:1].isalpha() else "n" + word


class _Writer:
    def __init__(self, program: FusedProgram, values: Mapping[int, np.ndarray], series: Mapping[str, int]) -> None:
        self.program, self.values = program, values
        names: Mapping[str, int] = (program.extras or {})["feed_names"]
        lengths = {values[i].shape[series[name]] for name, i in names.items()}
        if len(lengths) != 1:
            raise RowProgramUnsupported(f"the feeds' series are of different lengths: {sorted(lengths)}")
        self.n = lengths.pop()
        self.out = RowProgram(self.n)
        self.live: dict[int, _Value] = {}
        self.real: dict[str, bool] = {}
        self.made: dict[tuple, str] = {}
        self.taken_names: set[str] = {"d", "sqrt", *_REAL_FUNCTIONS}
        self.owner = ""
        for name, i in names.items():
            shape = values[i].shape
            axis = series[name] % len(shape)
            lanes = np.empty((*shape[:axis], 1, *shape[axis + 1:]), dtype=object)
            if not lanes.size or not self.n:
                raise RowProgramUnsupported(f"{name}: empty feed {shape}")
            complex_feed = np.iscomplexobj(values[i])
            words = []
            for at in np.ndindex(lanes.shape):
                word = self.fresh(self.lane_name(f"{name}_in", at, lanes.size))
                words.append(word)
                lanes[at] = Lane({(word, None): 1})
                self.real[word] = not complex_feed
            self.out.feeds.extend(words)
            self.out.feed_ports[name] = SeriesPorts(shape, axis, tuple(words), complex_feed)
            self.live[i] = _Value(lanes, axis, self.n)

    @staticmethod
    def lane_name(name: str, at: tuple[int, ...], size: int) -> str:
        return name if size == 1 else name + "_" + "_".join(map(str, at))

    def fresh(self, name: str) -> str:
        base = word = _word(name)
        k = 2
        while word in self.taken_names:
            word, k = f"{base}_{k}", k + 1
        self.taken_names.add(word)
        return word

    def signal_value(self, word: str, shape: tuple[int, ...], axis: int) -> _Value:
        lanes = [d for k, d in enumerate(shape) if k != axis]
        if any(d != 1 for d in lanes):
            raise RowProgramUnsupported(f"{word}: a feed or a named output has to be one signal, not {shape}")
        held = np.empty([1] * len(shape), dtype=object)
        held[...] = Lane({(word, None): 1})
        return _Value(held, axis, self.n)

    # -- a lane as a table --
    def is_real(self, lane: Lane) -> bool:
        return all((signal is None or self.real[signal]) and np.all(np.imag(weight) == 0)
                   for (signal, _), weight in lane.terms.items())

    def program_of(self, lane: Lane) -> tuple[str, bool]:
        """The rows that work the lane out, and whether what they leave is real."""
        real, words = self.is_real(lane), []
        c = self.out.constant
        for (signal, at), weight in lane.terms.items():
            if signal is None:
                v = np.broadcast_to(weight, (self.n,))
                words.append(c("level", [v.real] if real else [v.real, v.imag]))
            else:
                term = signal
                if at is not None:
                    pick = np.zeros((self.n, self.n))
                    for place, sample in enumerate(at):
                        if sample >= 0:
                            pick[sample, place] = 1
                    late = [p - s for p, s in enumerate(at) if s >= 0]
                    term += " " + c(f"late_by_{late[0]}" if late and len(set(late)) == 1 and late[0] >= 0 else "samples", pick) + " @"
                if np.ndim(weight):         # a weight for each sample
                    if real:
                        term += " " + c("weights", [weight.real]) + " *"
                    else:
                        if self.real[signal]:
                            term = c("as_complex", [[1], [0]]) + " " + term + " @"
                        term = f"{term} {c('weights', [weight.real])} * {c('turned', _TURN)} {term} @ {c('weights', [weight.imag])} * +"
                elif real:
                    if weight != 1:
                        term += " " + c("weight", [[weight.real]]) + " *"
                elif self.real[signal]:
                    term = c("weight", [[weight.real], [weight.imag]]) + " " + term + " @"
                elif weight.imag:
                    term = c("weight", [[weight.real, -weight.imag], [weight.imag, weight.real]]) + " " + term + " @"
                elif weight != 1:
                    term += " " + c("weight", [[weight.real]]) + " *"
                words.append(term)
            if len(words) > 1:
                words.append("+")
        if not words:
            words.append(c("level", np.zeros((1 if real else 2, self.n))))
        return " ".join(words), real

    def table(self, what: str, program: str, real: bool) -> str:
        name = self.made.get((program,))
        if name is None:
            name = self.fresh(what)
            self.out.tables.append((name, program))
            self.real[name] = real
            self.made[(program,)] = name
        return name

    def signal(self, lane: Lane, what: str) -> str:
        """The name of a signal that is this lane."""
        if len(lane.terms) == 1:
            ((name, at), weight), = lane.terms.items()
            if name is not None and at is None and np.ndim(weight) == 0 and weight == 1:
                return name
        return self.table(f"{self.owner}_{what}", *self.program_of(lane))

    # -- operations on signals that are no weighted sums --
    def part(self, name: str, k: int) -> str:
        return name if self.real[name] and k == 0 else f"{self.out.constant('real_part' if k == 0 else 'imaginary_part', [[1 - k, k]])} {name} @"

    def product(self, a: Lane, b: Lane) -> Lane:
        for lane, other in ((a, b), (b, a)):
            if (k := lane.constant()) is not None:
                return other.scaled(k)
        x, y = self.signal(a, "in"), self.signal(b, "in")
        if self.real[x] and not self.real[y]:
            x, y = y, x
        if self.real[y]:
            made = self.table(f"{self.owner}_times", f"{x} {y} *", self.real[x])
        else:
            turn = self.out.constant("turned", _TURN)
            made = self.table(f"{self.owner}_times", f"{x} {self.part(y, 0)} * {turn} {x} @ {self.part(y, 1)} * +", False)
        return Lane({(made, None): 1})

    def loudness(self, a: Lane, root: bool) -> Lane:
        x = self.signal(a, "in")
        square = f"{x} {x} *" if self.real[x] else f"{self.out.constant('both', [[1, 1]])} {x} {x} * @"
        made = self.table(f"{self.owner}_{'size' if root else 'power'}", square + (" sqrt" if root else ""), True)
        return Lane({(made, None): 1})

    def quotient(self, a: Lane, b: Lane) -> Lane:
        if (k := b.constant()) is not None:
            return a.scaled(1 / k)
        y = self.signal(b, "under")
        if self.real[y]:
            x = self.signal(a, "over")
            made = self.table(f"{self.owner}_part", f"{x} {y} /", self.real[x])
            return Lane({(made, None): 1})
        conjugate = self.table(f"{self.owner}_mirror", f"{self.out.constant('mirror', [[1, 0], [0, -1]])} {y} @", False)
        return self.quotient(self.product(a, Lane({(conjugate, None): 1})), self.loudness(b, False))

    def function(self, op: str, a: Lane) -> Lane:
        if (k := a.constant()) is not None:
            return Lane({(None, None): getattr(np, op)(k)})
        x = self.signal(a, "in")
        if not self.real[x]:
            raise RowProgramUnsupported(f"{op} of a complex signal ({x}) has no row")
        return Lane({(self.table(f"{self.owner}_{op}", f"{x} {op}", True), None): 1})

    # -- values --
    def lanes_of(self, i: int, shape: tuple[int, ...], axis: int) -> np.ndarray:
        """The value as lanes that broadcast to shape, whose series axis this is."""
        if i in self.live:
            value = self.live[i]
            if value.lanes.ndim - value.axis != len(shape) - axis:
                raise RowProgramUnsupported("two operands have their series on different axes")
            return value.lanes
        whole = np.moveaxis(np.broadcast_to(self.values[i], shape), axis, -1)
        lanes = np.empty(whole.shape[:-1], dtype=object)
        for at in np.ndindex(lanes.shape):
            lanes[at] = Lane({(None, None): whole[at]})
        return np.expand_dims(lanes, axis)

    def step(self, step: OpStep) -> _Value | None:
        op, ids = step.op_name, step.input_ids
        shape = self.values[step.result_id].shape
        first = next(self.live[i] for i in ids if i in self.live)
        axis = len(shape) - (len(first.lanes.shape) - first.axis)       # as broadcasting lines them up
        if op in _SAME:
            return first
        if op in {"broadcast_to", "expand"}:
            wide = [1 if k == axis else d for k, d in enumerate(shape)]
            return _Value(np.array(np.broadcast_to(first.lanes, wide)), axis, first.length)
        if op in {"reshape", "view", "unsqueeze", "squeeze", "flatten"}:
            before = int(np.prod(first.shape[:first.axis], dtype=int))
            places = [k for k, d in enumerate(shape) if d == first.length and int(np.prod(shape[:k], dtype=int)) == before]
            if not places:
                raise RowProgramUnsupported(f"{op} {first.shape} -> {shape} cuts the series")
            axis = places[0]
            return _Value(first.lanes.reshape([1 if k == axis else d for k, d in enumerate(shape)]), axis, first.length)
        if op in {"add", "sub", "mul", "div", "truediv"}:
            a, b = (self.lanes_of(i, shape, axis) for i in ids)
            work = {"add": lambda x, y: x + y, "sub": lambda x, y: x + y.scaled(-1),
                    "mul": self.product}.get(op, self.quotient)
            return _Value(_each(work, a, b), axis, first.length)
        if op == "neg":
            return _Value(_each(lambda x: x.scaled(-1), first.lanes), axis, first.length)
        if op in {"abs", "conj"} | _REAL_FUNCTIONS and first.length == self.n:
            if op == "conj":
                raise RowProgramUnsupported("conj has no row yet")
            work = (lambda x: self.loudness(x, True)) if op == "abs" else (lambda x: self.function(op, x))
            return _Value(_each(work, first.lanes), axis, first.length)
        if op == "sum":
            over, keep = step.attrs.get("axis", step.attrs.get("dim")), bool(step.attrs.get("keepdim"))
            if not isinstance(over, (int, np.integer)):
                raise RowProgramUnsupported(f"sum over {over!r}")
            over = int(over) % len(first.lanes.shape)
            if over == first.axis:
                raise RowProgramUnsupported("a sum along the series has no signal to put it in")
            moved = np.moveaxis(first.lanes, over, 0)
            total = moved[0:1]
            for part in moved[1:]:
                total = _each(lambda x, y: x + y, total, part[None])
            total = np.moveaxis(total, 0, over)
            return _Value(total if keep else np.squeeze(total, over), first.axis - (0 if keep or over > first.axis else 1), first.length)
        if op == "matmul":
            return self.matmul(ids, shape)
        if op == "slice":
            if step.attrs.get("index_tensors"):
                raise RowProgramUnsupported("indexing by a tensor")
            samples = np.empty(first.shape, dtype=object)
            along = np.arange(first.length).reshape([-1 if k == first.axis else 1 for k in range(samples.ndim)])
            for at in np.ndindex(samples.shape):
                inside = list(at)
                inside[first.axis] = 0
                samples[at] = (first.lanes[tuple(inside)], int(np.broadcast_to(along, first.shape)[at]))
            return self.collect(samples[step.attrs["slices"]], shape)
        if op == "index_set":
            base, new = ids
            series = self.live.get(base, first).axis if base in self.live else None
            if series is None:
                series = next(k for k in range(len(shape)) if shape[k] == self.n and self.fits(shape, k, step.attrs["idx"], new))
            whole = np.empty(shape, dtype=object)
            old = self.lanes_of(base, shape, series)
            wide = np.broadcast_to(old, [1 if k == series else d for k, d in enumerate(shape)])
            for at in np.ndindex(shape):
                inside = list(at)
                inside[series] = 0
                whole[at] = (wide[tuple(inside)], at[series])
            target = whole[step.attrs["idx"]]
            put = np.empty(np.shape(target), dtype=object)
            if new in self.live:
                value = self.live[new]
                lanes = np.broadcast_to(value.lanes, [1 if k == value.axis + put.ndim - value.lanes.ndim else d for k, d in enumerate(put.shape)])
                place = value.axis + put.ndim - value.lanes.ndim
                for at in np.ndindex(put.shape):
                    inside = list(at)
                    inside[place] = 0
                    put[at] = (lanes[tuple(inside)], at[place])
            else:
                numbers = np.broadcast_to(self.values[new], put.shape)
                for at in np.ndindex(put.shape):
                    put[at] = (Lane({(None, None): numbers[at]}), 0)
            whole[step.attrs["idx"]] = put
            return self.collect(whole, shape, series)
        raise RowProgramUnsupported(f"{op} of a signal has no rows (step {step.step_id})")

    def fits(self, shape: tuple[int, ...], k: int, idx: Any, new: int) -> bool:
        """Whether axis k of what idx picks is where the new value has its series."""
        if new not in self.live:
            return True
        marks = np.broadcast_to(np.arange(shape[k]).reshape([-1 if j == k else 1 for j in range(len(shape))]), shape)[idx]
        value = self.live[new]
        place = value.axis + marks.ndim - value.lanes.ndim
        return marks.shape[place] == value.length and bool(np.all(np.diff(marks, axis=place) == 1))

    def collect(self, cells: np.ndarray, shape: tuple[int, ...], axis: int | None = None) -> _Value:
        """Cells of (lane, place in it) as lanes again, each a run along one axis."""
        def runs(k: int) -> bool:
            line = np.moveaxis(cells, k, -1)
            return all(len({id(lane) for lane, _ in line[at]}) == 1 and len({place for _, place in line[at]}) == line.shape[-1]
                       for at in np.ndindex(line.shape[:-1]))

        if axis is None:
            found = [k for k in range(cells.ndim) if runs(k) and cells.shape[k] > 1]
            if len(found) != 1:
                raise RowProgramUnsupported(f"a slice to {shape} leaves no one series axis")
            axis = found[0]
        line = np.moveaxis(cells, axis, -1)
        lanes = np.empty(line.shape[:-1], dtype=object)
        for at in np.ndindex(lanes.shape):
            total = Lane({})
            for lane in {id(lane): lane for lane, _ in line[at]}.values():
                places = np.array([place if held is lane else -1 for held, place in line[at]])
                same = len(places) == self.n and np.array_equal(places, np.arange(self.n))
                constant = lane.constant()
                if constant is not None and np.ndim(constant) == 0:
                    total = total + Lane({(None, None): np.where(places >= 0, constant, 0)})
                else:
                    total = total + (lane if same else lane.taken(places))
            lanes[at] = total
        return _Value(np.expand_dims(lanes, axis), axis, cells.shape[axis])

    def matmul(self, ids: list[int], shape: tuple[int, ...]) -> _Value:
        left, right = ids
        if left in self.live and right in self.live:
            for operand in (self.live[left], self.live[right]):
                if operand.axis >= operand.lanes.ndim - 2:
                    raise RowProgramUnsupported("a live matrix product must carry the series on a batch axis")
            return self.matrix_batch(ids, shape, self.live[left])
        live, flipped = (self.live[left], False) if left in self.live else (self.live[right], True)
        rank = live.lanes.ndim
        if live.axis == rank - (2 if flipped else 1):       # along the series: every sample into every place
            matrix = self.values[left if flipped else right]
            matrix = matrix.T if flipped else matrix
            if matrix.ndim != 2 or matrix.shape != (self.n, self.n):
                raise RowProgramUnsupported(f"a product along the series with {matrix.shape}")
            out = _each(lambda x: self.along(x, matrix), live.lanes)
            return _Value(out, live.axis, self.n)
        if live.axis >= rank - 2:
            raise RowProgramUnsupported("a product whose rows are the series")
        return self.matrix_batch(ids, shape, live)

    def matrix_batch(self, ids: list[int], shape: tuple[int, ...], live: _Value) -> _Value:
        left, right = ids
        axis = live.axis + len(shape) - live.lanes.ndim
        a = self.lanes_of(left, (*shape[:-1], self.values[left].shape[-1]), axis)
        b = self.lanes_of(right, (*shape[:-2], *self.values[right].shape[-2:]), axis)
        if not a.shape[-1]:
            raise RowProgramUnsupported("an empty matrix contraction")
        total = None
        for k in range(a.shape[-1]):
            part = _each(self.product, a[..., :, k:k + 1], b[..., k:k + 1, :])
            total = part if total is None else _each(lambda x, y: x + y, total, part)
        return _Value(total, axis, live.length)

    def along(self, lane: Lane, matrix: np.ndarray) -> Lane:
        x = self.signal(lane, "in")
        c = self.out.constant
        real = np.real(matrix)
        if not np.any(np.imag(matrix)):
            made = self.table(f"{self.owner}_mix", f"{x} {c('mix', real)} @", self.real[x])
        else:
            z = x if not self.real[x] else f"{c('as_complex', [[1], [0]])} {x} @"
            made = self.table(f"{self.owner}_mix", f"{z} {c('mix', real)} @ {c('turned', _TURN)} {z} @ {c('mix_i', np.imag(matrix))} @ +", False)
        return Lane({(made, None): 1})

    def run(self) -> RowProgram:
        named = {i: name for name, i in self.program.outputs.items()}
        left = {i: k for k, i in enumerate(i for step in self.program.steps for i in [step.result_id] if i in named)}
        order = sorted(left, key=left.get)
        used = 0
        for i, name in named.items():
            if i in self.live:
                value = self.live[i]
                if value.lanes.size == 1:
                    word = self.signal(value.lanes.flat[0], name)
                    self.out.outputs[name] = word
                    self.out.output_ports[name] = SeriesPorts(value.shape, value.axis, (word,), not self.real[word])
                else:
                    self.matrix_output(name, value, np.iscomplexobj(self.values[i]))
        for step in self.program.steps:
            if step.op_name in _ONLY_ITS_SHAPE or not any(i in self.live for i in step.input_ids):
                continue
            pending = [i for i in order if i not in self.live]
            self.owner = _word(named[pending[0]]) if pending else "after"
            used += 1
            value = self.step(step)
            if step.result_id in named:
                name = named[step.result_id]
                if value.length != self.n:
                    raise RowProgramUnsupported(f"{name}: output {value.shape} must keep the series length {self.n}")
                if value.lanes.size != 1:
                    self.live[step.result_id] = self.matrix_output(name, value, np.iscomplexobj(self.values[step.result_id]))
                    continue
                lane = value.lanes.flat[0]
                program, real = self.program_of(lane)
                ((signal, at), weight), = lane.terms.items() if len(lane.terms) == 1 else (((None, None), 0),)
                last = self.out.tables[-1][0] if self.out.tables else None
                if signal is not None and signal == last and at is None and np.ndim(weight) == 0 and weight == 1 and signal not in self.out.outputs.values():
                    word = self.fresh(name)         # its last step is the output itself
                    made = self.out.tables[-1][1]
                    self.out.tables[-1] = (word, made)
                    self.real[word] = self.real.pop(signal)
                    self.made[(made,)] = word
                else:
                    word = self.fresh(name)
                    self.out.tables.append((word, program))
                    self.real[word] = real
                self.out.outputs[name] = word
                self.out.output_ports[name] = SeriesPorts(value.shape, value.axis, (word,), not real)
                value = self.signal_value(word, value.shape, value.axis)
            self.live[step.result_id] = value
        for name, i in self.program.outputs.items():
            if name in self.out.output_ports:
                continue
            primary = named[i]
            if primary in self.out.output_ports:
                self.out.output_ports[name] = self.out.output_ports[primary]
                if primary in self.out.outputs:
                    self.out.outputs[name] = self.out.outputs[primary]
                continue
            word = self.fresh(name)         # it does not depend on any feed
            v = np.broadcast_to(self.values[i].reshape(-1), (self.n,))
            self.real[word] = not np.iscomplexobj(v)
            self.out.tables.append((word, self.out.constant("level", [v.real] if self.real[word] else [v.real, v.imag])))
            self.out.outputs[name] = word
            self.out.output_ports[name] = SeriesPorts((self.n,), 0, (word,), not self.real[word])
        self.out.counts = {"steps": len(self.program.steps), "steps on signals": used, "tables": len(self.out.tables)}
        return self.out

    def matrix_output(self, name: str, value: _Value, complex_output: bool) -> _Value:
        lanes = np.empty_like(value.lanes)
        if not lanes.size:
            raise RowProgramUnsupported(f"{name}: empty output {value.shape}")
        words = []
        for at in np.ndindex(lanes.shape):
            program, real = self.program_of(value.lanes[at])
            if real and complex_output:
                program = f"{self.out.constant('as_complex', [[1], [0]])} {program} @"
            elif not real and not complex_output:
                raise RowProgramUnsupported(f"{name}: a complex lane cannot be exported as a real output")
            word = self.fresh(self.lane_name(name, at, lanes.size))
            self.out.tables.append((word, program))
            self.real[word] = real and not complex_output
            lanes[at] = Lane({(word, None): 1})
            words.append(word)
        self.out.output_ports[name] = SeriesPorts(value.shape, value.axis, tuple(words), complex_output)
        return _Value(lanes, value.axis, value.length)


def write(program: FusedProgram, values: Mapping[int, np.ndarray], series: Mapping[str, int]) -> RowProgram:
    """The tables that do what the program did; series: each feed's series axis."""
    return _Writer(program, values, series).run()


def run_with_numpy(rows: RowProgram, feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The tables' own meaning, in f64: what laid rows are to be checked against."""
    held = {name: np.asarray(value, dtype=float) for name, value in feeds.items()}
    binary = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "@": np.matmul}
    for name, program in rows.tables:
        stack: list[np.ndarray] = []
        for word in program.split():
            if word in binary:
                right = stack.pop()
                stack.append(binary[word](stack.pop(), right))
            elif word in _REAL_FUNCTIONS:
                stack.append(getattr(np, word)(stack.pop()))
            else:
                stack.append(rows.constants[word[1:]].astype(float) if word[0] == "#" else held[word])
        held[name], = stack
    return held
