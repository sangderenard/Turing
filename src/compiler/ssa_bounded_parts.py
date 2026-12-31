"""Divide one straight-line SSA function into bounded parts.

A traced tensor program (``SSATensorProgram``) is one function holding one
basic block.  It never passes through the deployment planner, so the planner's
region bound (``WorkContract.graph_region_node_limit``) never divides it, and
the LLVM lane used to hand the backend compiler the whole program as a single
function.  Measured on the pose fountain law (85,506 kernel calls in one
block): the optimizer inlines every small kernel, the function becomes 85,506
loops, and each loop pass pays for the whole function -- quadratic, 122.7 s
for the first 8,000 calls, hours for the law
(docs/hazards/20261201T213900Z_claude-llvm-bounded-parts.md).

This pass is the cut.  It reads only the function's own instructions:

* a part is a run of consecutive instructions holding at most ``bound``
  instructions of work;
* a constant of any rank is not work and never crosses a cut: a part that
  reads a constant an earlier part stated restates it (the same instruction),
  so a kernel's opcode, count, shape vector and literal operand stay the
  literals they are.  The backend writes a constant as a literal or as its
  module's own private table and never into the shared buffer table, so one
  that crossed as a boundary value would be read as an unwritten buffer;
* a part's formals are the other values it reads that an earlier part (or the
  function's own formals) defined -- its live-in set;
* a part returns the values it defines that a later part reads or that the
  function itself returns -- its live-out set.

Order is kept and no work is duplicated or dropped, so running the parts in
order is the function.  The backend decides what a boundary value is
physically; in the LLVM buffer lane every boundary value is a caller-owned
buffer of one shared table, so a cut carries no register across it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..transmogrifier.ssa import BasicBlock, Function, Instr
from ..transmogrifier.ssa_registry import Handler

_RETURNS = frozenset({"Ret", "ret", "Return", "return"})


@dataclass(frozen=True)
class BoundedPart:
    """One part of a divided function.

    ``first``/``count`` place its own instructions in the source block;
    ``work`` counts those that are not constants; ``restated`` are the
    ids of the constants it restates from earlier parts (they open its
    block); ``live_in``/``live_out`` are its boundary values.
    """

    index: int
    function: Function
    first: int
    count: int
    work: int
    restated: tuple[int, ...]
    live_in: tuple[int, ...]
    live_out: tuple[int, ...]


#: Operations whose result the backend spells in the module that states them
#: (a literal or a private table) and that therefore own no buffer.
_LITERALS = frozenset({
    "Const", "Pi", "StaticRef", "string_token", "NoneValue", "nonevalue",
})


def is_constant(instruction: Instr) -> bool:
    """A literal of any rank: stated by its instruction, with no operands."""

    return (
        str(instruction.op) in _LITERALS
        and not instruction.args
        and instruction.res is not None
    )


def _attribute_value_ids(value: Any, defined: set[int]) -> Iterable[int]:
    """Value ids an instruction's attributes name.

    An instruction can name a value outside its operand list (an index, a
    source, a mask).  Any integer in its attributes that is the id of a value
    this function defines is read as a use.  A coincidence only widens a
    boundary -- one more value passed and returned, or one more constant
    restated -- and never narrows one.
    """

    if isinstance(value, bool):
        return
    if isinstance(value, int):
        if value in defined:
            yield value
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _attribute_value_ids(item, defined)
        return
    if isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            yield from _attribute_value_ids(item, defined)
        return
    identity = getattr(value, "id", None)
    if isinstance(identity, int) and not isinstance(identity, bool):
        if identity in defined:
            yield identity


def bounded_parts(
    function: Function, bound: int | None, *, part_name: Any = None,
) -> tuple[BoundedPart, ...]:
    """The parts of ``function``, or ``()`` when it is not divided.

    Not divided: no bound, more than one block, work that fits the bound, or
    a return that is not the block's single last instruction.
    ``part_name(index)`` names each part's function; by default
    ``<function>__part_<index>``.
    """

    if bound is None or int(bound) < 1 or len(function.blocks) != 1:
        return ()
    (block,) = function.blocks.values()
    instructions = list(block.instrs)
    returns = [
        position for position, instruction in enumerate(instructions)
        if instruction.op in _RETURNS
    ]
    if len(returns) > 1 or (returns and returns[0] != len(instructions) - 1):
        return ()
    body = instructions[:-1] if returns else instructions
    constant = [is_constant(instruction) for instruction in body]
    bound = int(bound)
    if len(body) - sum(constant) <= bound:
        return ()
    returned = (
        tuple(int(value.id) for value in instructions[-1].args)
        if returns else ()
    )
    values: dict[int, Any] = {int(value.id): value for value in function.args}
    definer: dict[int, int] = {int(value.id): -1 for value in function.args}
    for position, instruction in enumerate(body):
        if instruction.res is not None:
            values[int(instruction.res.id)] = instruction.res
            definer.setdefault(int(instruction.res.id), position)
        for value in instruction.args:
            values.setdefault(int(value.id), value)
    defined = set(definer)

    def reads(instruction: Instr) -> tuple[int, ...]:
        return tuple(dict.fromkeys((
            *(int(value.id) for value in instruction.args),
            *_attribute_value_ids(instruction.attributes, defined),
        )))

    # A span closes when it holds ``bound`` instructions of work; the
    # constants stated between two pieces of work ride with the later one,
    # beside the instruction that reads them.
    spans: list[tuple[int, int]] = []
    first = 0
    work = 0
    for position in range(len(body)):
        if constant[position]:
            continue
        work += 1
        if work == bound:
            spans.append((first, position + 1))
            first = position + 1
            work = 0
    if first < len(body):
        if work:
            spans.append((first, len(body)))
        else:
            # Only constants remain: they belong to the last span.
            spans[-1] = (spans[-1][0], len(body))
    part_of = {
        position: index
        for index, (start, stop) in enumerate(spans)
        for position in range(start, stop)
    }
    live_out: list[dict[int, None]] = [{} for _span in spans]
    live_in: list[dict[int, None]] = [{} for _span in spans]
    restated: list[dict[int, None]] = [{} for _span in spans]
    for position, instruction in enumerate(body):
        reader = part_of[position]
        for value_id in reads(instruction):
            source = definer.get(value_id)
            if source is None or source >= position:
                # A value no instruction of this function defines and that
                # is no formal is the backend's to resolve (a constant
                # buffer).  An id defined at or after this instruction is not
                # a read of it: a call's own output operand, or an attribute
                # integer that merely equals a later value's id.
                continue
            source_part = -1 if source < 0 else part_of[source]
            if source_part == reader:
                continue
            if source >= 0 and constant[source]:
                restated[reader][source] = None
                continue
            live_in[reader][value_id] = None
            if source_part >= 0:
                live_out[source_part][value_id] = None
    for value_id in returned:
        source = definer.get(value_id)
        if source is not None and source >= 0:
            live_out[part_of[source]][value_id] = None
    name_of = part_name or (lambda index: f"{function.name}__part_{index}")
    parts = []
    for index, (start, stop) in enumerate(spans):
        ins = tuple(live_in[index])
        outs = tuple(live_out[index])
        again = tuple(sorted(restated[index]))
        entry = BasicBlock("entry")
        entry.instrs.extend(body[position] for position in again)
        entry.instrs.extend(body[start:stop])
        entry.instrs.append(Instr(
            Handler.Ret.value, [values[value_id] for value_id in outs], None,
        ))
        part = Function(
            str(name_of(index)), [values[value_id] for value_id in ins],
            {"entry": entry},
            metadata={
                "bounded_part_of": str(function.name),
                "bounded_part_index": int(index),
                "bounded_part_span": (int(start), int(stop - start)),
            },
        )
        parts.append(BoundedPart(
            index=index, function=part, first=start, count=stop - start,
            work=sum(not constant[position] for position in range(start, stop)),
            restated=tuple(int(body[position].res.id) for position in again),
            live_in=ins, live_out=outs,
        ))
    return tuple(parts)
