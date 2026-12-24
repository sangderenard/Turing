"""Deployment geometry of a runtime-sized Indexed or scatter SSA region.

The selected SSA instruction owns the operation and its operand roles. The
same typed region is read by the SPIR-V and GLSL emitters. No dimensions or
index capacities are specialized; the launch derives its extents from the
actual component ports.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeIndexedPlan:
    operation: str
    source_slot: int
    selector_slot: int
    updates_slot: int | None
    axis_slot: int | None
    axis: int
    source_rank: int
    selector_rank: int
    output_rank: int

    def axis_sources(self, slot, output_slot):
        if self.operation == "gather" and slot == output_slot:
            return tuple((self.selector_slot, axis) for axis in range(self.selector_rank)) + tuple(
                (self.source_slot, axis) for axis in range(1, self.source_rank))
        if self.operation == "scatter" and slot == self.updates_slot:
            return tuple((self.selector_slot, 0) if axis == self.axis else (self.source_slot, axis)
                         for axis in range(self.source_rank))
        if self.operation == "scatter" and slot == output_slot:
            return tuple((self.source_slot, axis) for axis in range(self.source_rank))
        return None

    def controls(self, port_count):
        output = port_count - 1
        return (
            ("element_count", ({"rule": "max_element_count", "port_slots": [output, self.selector_slot]}
                               if self.operation == "gather" else {"rule": "element_count", "port_slot": output},)),
            ("source_extent", ({"rule": "axis_extent", "port_slot": self.source_slot, "axis": self.axis},)),
            ("inner_extent", ({"rule": "axis_product", "port_slot": self.source_slot,
                              "axes": list(range(self.axis + 1, self.source_rank))},)),
            ("selector_count", ({"rule": "element_count", "port_slot": self.selector_slot},)),
            ("output_count", ({"rule": "element_count", "port_slot": output},)),
            ("status", ({"rule": "literal", "value": 0},)),
            ("port_element_count", tuple({"rule": "element_count", "port_slot": slot} for slot in range(port_count))),
        )


def runtime_indexed_plan(function, outputs):
    """Accept one exact leading-axis integer gather or sum scatter region."""
    from .ssa_spirv_backend import _declared_rank, _runtime_sized

    if len(function.blocks) != 1 or len(outputs) != 1:
        return None
    block, = function.blocks.values()
    instructions = tuple(i for i in block.instrs if i.op not in {"Ret", "ret", "Return", "return"})
    if len(instructions) != 1:
        return None
    instruction, = instructions
    result, = outputs
    if instruction.res is None or int(instruction.res.id) != int(result.id):
        return None
    operands = instruction.args
    operation = str(instruction.attributes.get("tensor_operation") or instruction.op)
    gather = operation == "Indexed" and len(operands) == 2
    scatter = operation == "scatter" and len(operands) in (3, 4)
    if not (gather or scatter) or not all(_runtime_sized(v) for v in (*operands[:2], result)):
        return None
    source, selector = operands[:2]
    source_rank, selector_rank = _declared_rank(source), _declared_rank(selector)
    slot = {int(value.id): index for index, value in enumerate(function.args)}
    if set(slot) != {int(value.id) for value in operands} or len(slot) != len(operands):
        return None
    if selector.dtype != "int64" or source.dtype not in {"float64", "int64"} or result.dtype != source.dtype:
        return None
    if gather:
        output_rank = source_rank + selector_rank - 1
        if _declared_rank(result) != output_rank:
            return None
        return RuntimeIndexedPlan("gather", slot[source.id], slot[selector.id], None, None,
                                  0, source_rank, selector_rank, output_rank)
    updates = operands[2]
    reduction = instruction.attributes.get("reduce", "sum")
    dim = instruction.attributes.get("dim", instruction.attributes.get("axis"))
    if (reduction != "sum" or source.dtype != "float64" or updates.dtype != source.dtype
            or type(dim) is not int or not -source_rank <= dim < source_rank
            or selector_rank != 1 or _declared_rank(result) != source_rank
            or not _runtime_sized(updates) or _declared_rank(updates) != source_rank):
        return None
    axis_slot = None
    if len(operands) == 4:
        if operands[3].dtype != "int64" or _declared_rank(operands[3]) != 0:
            return None
        axis_slot = slot[operands[3].id]
    return RuntimeIndexedPlan("scatter", slot[source.id], slot[selector.id], slot[updates.id], axis_slot,
                              dim % source_rank, source_rank, 1, source_rank)


def indexed_glsl_source(function, result, plan, local_size):
    """Direct GLSL for one indexed invocation or one destination's sum."""
    types = {"float64": "double", "int64": "int64_t"}
    fields = ("element_count", "source_extent", "inner_extent", "selector_count", "output_count", "status")
    lines = ["#version 450", "#extension GL_ARB_gpu_shader_fp64 : require",
             "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require",
             f"layout(local_size_x = {local_size}, local_size_y = 1, local_size_z = 1) in;"]
    for index, value in enumerate(function.args):
        lines.append(f"layout(set=0,binding={index},std430) readonly buffer Feed{index} {{ {types[value.dtype]} data[]; }} feed{index};")
    lines.append(f"layout(set=0,binding={len(function.args)},std430) writeonly buffer Output {{ {types[result.dtype]} data[]; }} output_data;")
    lines.append(f"layout(set=0,binding={len(function.args)+1},std430) buffer Control {{ " +
                 " ".join(f"uint {field};" for field in fields) + " uint port_element_count[]; } control;")
    lines.extend(("void main() {", "  uint gid = gl_GlobalInvocationID.x;"))
    if plan.axis_slot is not None:
        lines.extend((f"  int64_t dim = feed{plan.axis_slot}.data[0];",
                      f"  if (dim < int64_t(0)) dim += int64_t({plan.source_rank});",
                      f"  if (dim != int64_t({plan.axis})) {{ atomicOr(control.status, 1u); return; }}"))
    lines.extend(("  if (gid >= control.element_count) return;",))
    if plan.operation == "gather":
        lines.extend((
            "  uint width = max(control.inner_extent, 1u);",
            "  uint selector = gid / width;",
            f"  int64_t index = feed{plan.selector_slot}.data[selector];",
            "  if (index < int64_t(0)) index += int64_t(control.source_extent);",
            "  if (index < int64_t(0) || index >= int64_t(control.source_extent)) { atomicOr(control.status, 1u); return; }",
            "  if (gid >= control.output_count) return;",
            f"  output_data.data[gid] = feed{plan.source_slot}.data[uint(index) * width + gid % width];",
        ))
    else:
        lines.extend((
            "  uint width = control.inner_extent;",
            "  uint row = (gid / width) % control.source_extent;",
            "  uint batch = (gid / width) / control.source_extent;",
            f"  precise double accumulated = feed{plan.source_slot}.data[gid];",
            "  for (uint k = 0u; k < control.selector_count; ++k) {",
            f"    if (feed{plan.selector_slot}.data[k] == int64_t(row)) {{",
            "      uint index = (batch * control.selector_count + k) * width + gid % width;",
            f"      accumulated += feed{plan.updates_slot}.data[index];",
            "    }", "  }", "  output_data.data[gid] = accumulated;",
        ))
    lines.append("}")
    return "\n".join(lines) + "\n"
