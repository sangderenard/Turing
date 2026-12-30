"""One record per outlined deployment lane, lowered by destination.

The compiler proves a loop's iterations independent and outlines one
iteration as a callable lane (``deployment_outlining``); it judges that lane
against the GPU dialect (``deployment_compute_selection``); and the GL
compute lane spells it as one shader, one invocation per iteration
(``ssa_glsl_compute_backend``). A :class:`ComputeLane` holds all of it in
one place -- the outline, the verdict, the shader and its bindings, the
element extent of every buffer -- so each destination reads the same facts
instead of re-deriving them:

- a CONVENTIONAL destination (a compiled C or LLVM library) owns its own
  OpenGL context and dispatches the shader at the deploy site, ahead of the
  worker pool and the serial loop (``turing_gl_lane.c``);
- a NODUS destination dispatches the same lane itself, and derives a Nodus
  row or a tensor-library kernel from the record.

Every reason a lane cannot take its GL lowering is kept, by name, in
``refusals``; a refused lane keeps its pool and serial lowerings, which
compute the identical result.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

from .deployment_compute_selection import ComputeLaneVerdict, select_compute_lanes


@dataclass(frozen=True)
class ComputeLane:
    function: str
    region_id: int
    outline: Any
    verdict: ComputeLaneVerdict
    #: ``GLSLComputeArtifact`` of the lane, or None when it was not emitted.
    shader: Any
    #: float64 elements of each buffer, in ``shader.buffer_order``.
    buffer_elements: tuple[int, ...]
    refusals: tuple[str, ...]

    @property
    def gl_ready(self) -> bool:
        return not self.refusals

    def as_record(self) -> dict[str, Any]:
        shader = self.shader
        return {
            "schema": "turing.compute-lane.v1",
            "function": self.function,
            "region_id": self.region_id,
            "outline": self.outline.as_manifest(),
            "verdict": self.verdict.as_record(),
            "gl_ready": self.gl_ready,
            "refusals": list(self.refusals),
            "shader": None if shader is None else {
                "name": shader.name,
                "source": shader.source,
                "local_size": shader.local_size,
                "buffer_order": list(shader.buffer_order),
                "buffer_elements": list(self.buffer_elements),
                "written_buffers": list(shader.written_buffers),
                "scalar_order": list(shader.scalar_order),
                "baked_count": shader.baked_count,
            },
        }


def _wrapper_values(function: Any) -> dict[int, Any]:
    values = {int(value.id): value for value in function.args}
    for block in function.blocks.values():
        for instruction in block.instrs:
            if instruction.res is not None:
                values[int(instruction.res.id)] = instruction.res
    return values


def _wrapper_constant(function: Any, value_id: int) -> Any:
    for block in function.blocks.values():
        for instruction in block.instrs:
            if (
                str(instruction.op) == "Const"
                and instruction.res is not None
                and int(instruction.res.id) == int(value_id)
            ):
                return instruction.attributes.get(
                    "constant", instruction.attributes.get("value")
                )
    return None


def _static_elements(value: Any) -> int | None:
    shape = getattr(value, "shape", None)
    if not isinstance(shape, tuple) or not shape:
        return None
    if not all(isinstance(extent, int) and extent > 0 for extent in shape):
        return None
    return prod(shape)


def compute_lanes(module: Any) -> dict[tuple[str, int], ComputeLane]:
    """Build the record of every outlined lane in ``module``."""

    from .ssa_glsl_compute_backend import emit_ssa_module_to_glsl_compute

    outlines = (module.metadata or {}).get("deployment_outlines", {})
    deploys_per_function: dict[str, int] = {}
    for function_name, _region in outlines:
        deploys_per_function[str(function_name)] = (
            deploys_per_function.get(str(function_name), 0) + 1
        )
    lanes: dict[tuple[str, int], ComputeLane] = {}
    for verdict in select_compute_lanes(module).verdicts:
        key = (verdict.function, verdict.region_id)
        outline = outlines[key]
        wrapper = module.functions[verdict.function]
        refusals: list[str] = []
        if not verdict.eligible:
            refusals.extend(verdict.reasons)
        if deploys_per_function[verdict.function] != 1:
            refusals.append(
                f"{verdict.function} deploys "
                f"{deploys_per_function[verdict.function]} lanes; the GL "
                "compute lane reads one counted loop per wrapper function"
            )
        # The shader maps invocation k to element k, so the loop must count
        # 0, 1, ... in steps of one.
        start = _wrapper_constant(wrapper, outline.start_id)
        step = _wrapper_constant(wrapper, outline.step_id)
        if start != 0 or step != 1:
            refusals.append(
                f"loop runs from {start!r} in steps of {step!r}; the GL "
                "compute lane maps invocation k to element k, so it needs "
                "start 0 and step 1"
            )
        shader = None
        buffer_elements: tuple[int, ...] = ()
        if not refusals:
            shader = emit_ssa_module_to_glsl_compute(module, verdict.function)
            refusals.extend(
                f"{item.operation}: {item.reason}" for item in shader.shortfalls
            )
            values = _wrapper_values(wrapper)
            extents = []
            for value_id in shader.buffer_order:
                elements = _static_elements(values.get(int(value_id)))
                if elements is None:
                    refusals.append(
                        f"buffer %t{value_id} has no static shape, so the "
                        "deploy site cannot size its storage buffer"
                    )
                extents.append(elements or 0)
            buffer_elements = tuple(extents)
        lanes[key] = ComputeLane(
            verdict.function, verdict.region_id, outline, verdict, shader,
            buffer_elements, tuple(refusals),
        )
    return lanes


__all__ = ["ComputeLane", "compute_lanes"]
