"""Emit WebGPU WGSL compute shaders directly from Turing SSA."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..transmogrifier.ssa import BasicBlock, Function, Instr, IRModule, SSAValue


_BINARY: dict[str, str] = {
    "Add": "({0} + {1})", "Sub": "({0} - {1})",
    "Mul": "({0} * {1})", "Div": "({0} / {1})",
    "Max": "max({0}, {1})", "Min": "min({0}, {1})",
    "Mod": "({0} % {1})", "Pow": "pow({0}, {1})",
    "FloorDiv": "floor({0} / {1})",
    "Eq": "f32({0} == {1})", "Ne": "f32({0} != {1})",
    "Lt": "f32({0} < {1})", "Le": "f32({0} <= {1})",
    "Gt": "f32({0} > {1})", "Ge": "f32({0} >= {1})",
    "LAnd": "f32(bool({0}) && bool({1}))",
    "LOr": "f32(bool({0}) || bool({1}))",
    "And": "bitcast<f32>(bitcast<u32>({0}) & bitcast<u32>({1}))",
    "Or": "bitcast<f32>(bitcast<u32>({0}) | bitcast<u32>({1}))",
    "Xor": "bitcast<f32>(bitcast<u32>({0}) ^ bitcast<u32>({1}))",
    "Shl": "bitcast<f32>(bitcast<u32>({0}) << bitcast<u32>({1}))",
    "Shr": "bitcast<f32>(bitcast<u32>({0}) >> bitcast<u32>({1}))",
    "add": "({0} + {1})", "sub": "({0} - {1})",
    "mul": "({0} * {1})", "truediv": "({0} / {1})",
    "mod": "({0} % {1})", "pow": "pow({0}, {1})",
    "floordiv": "floor({0} / {1})",
    "maximum": "max({0}, {1})", "minimum": "min({0}, {1})",
    "atan2": "atan2({0}, {1})",
    # ``math.copysign``: WGSL has no builtin; the sign-bit splice is the
    # IEEE operation itself, exact, and keeps a -0.0 sign.
    "Copysign": "bitcast<f32>((bitcast<u32>({0}) & 0x7fffffffu) | (bitcast<u32>({1}) & 0x80000000u))",
    "copysign": "bitcast<f32>((bitcast<u32>({0}) & 0x7fffffffu) | (bitcast<u32>({1}) & 0x80000000u))",
    "equal": "f32({0} == {1})", "not_equal": "f32({0} != {1})",
    "less": "f32({0} < {1})", "less_equal": "f32({0} <= {1})",
    "greater": "f32({0} > {1})", "greater_equal": "f32({0} >= {1})",
    "logical_and": "select(0.0f, 1.0f, ({0} != 0.0f) && ({1} != 0.0f))",
    "logical_or": "select(0.0f, 1.0f, ({0} != 0.0f) || ({1} != 0.0f))",
    "bitand": "bitcast<f32>(bitcast<u32>({0}) & bitcast<u32>({1}))",
    "bitor": "bitcast<f32>(bitcast<u32>({0}) | bitcast<u32>({1}))",
    "bitxor": "bitcast<f32>(bitcast<u32>({0}) ^ bitcast<u32>({1}))",
}

_UNARY: dict[str, str] = {
    "Neg": "(-{0})", "Abs": "abs({0})", "Sqrt": "sqrt({0})", "Tanh": "tanh({0})",
    "LNot": "f32(!bool({0}))",
    "Not": "bitcast<f32>(~bitcast<u32>({0}))",
    "neg": "(-{0})", "abs": "abs({0})", "sqrt": "sqrt({0})",
    "exp": "exp({0})", "log": "log({0})", "sin": "sin({0})",
    "cos": "cos({0})", "tan": "tan({0})", "asin": "asin({0})",
    "acos": "acos({0})", "atan": "atan({0})", "sinh": "sinh({0})",
    "cosh": "cosh({0})", "tanh": "tanh({0})", "floor": "floor({0})",
    "ceil": "ceil({0})", "round": "round({0})", "trunc": "trunc({0})",
    "sign": "sign({0})", "logical_not": "select(0.0f, 1.0f, {0} == 0.0f)",
    "invert": "bitcast<f32>(~bitcast<u32>({0}))", "copy": "{0}",
    "bool_to_float64": "f32({0})",
}

_REDUCTION: dict[str, str] = {}
_SHAPE_ONLY = frozenset({"reshape", "view"})
_DTYPE: dict[str, str] = {
    "float32": "f32", "float": "f32", "f32": "f32",
    "int32": "i32", "int": "i32", "i32": "i32",
    "uint32": "u32", "u32": "u32", "bool": "bool",
}
_FLOAT64 = frozenset({"float64", "double", "f64"})

#: Storage buffers per shader stage a WebGPU implementation must provide.
#: Devices commonly offer more, but a shader that needs more than this is
#: not portable, so it is the point at which feeds are packed into one span.
_MAX_GUARANTEED_STORAGE_BINDINGS = 8
_COMPARISON = {
    "Eq": "{0} == {1}", "Ne": "{0} != {1}",
    "Lt": "{0} < {1}", "Le": "{0} <= {1}",
    "Gt": "{0} > {1}", "Ge": "{0} >= {1}",
    "equal": "{0} == {1}", "not_equal": "{0} != {1}",
    "less": "{0} < {1}", "less_equal": "{0} <= {1}",
    "greater": "{0} > {1}", "greater_equal": "{0} >= {1}",
}


def supported_tensor_operations() -> frozenset[str]:
    from ..common.tensors.operator_catalog import CANONICAL_ABSTRACT_TENSOR_OPERATORS

    registered = frozenset(_BINARY) | frozenset(_UNARY) | _SHAPE_ONLY
    return frozenset(registered & CANONICAL_ABSTRACT_TENSOR_OPERATORS)


def benchmarkable_tensor_operations() -> Mapping[str, int]:
    """Return the executable elementwise vocabulary and each operation's arity."""

    supported = supported_tensor_operations()
    return {
        operation: 2 if operation in _BINARY else 1
        for operation in sorted(supported)
        if operation in _BINARY or operation in _UNARY
    }


@dataclass(frozen=True)
class WGSLComputeLimits:
    max_workgroup_size: tuple[int, int, int] = (256, 256, 64)
    max_invocations_per_workgroup: int = 256
    max_workgroups_per_dimension: int = 65535


@dataclass(frozen=True)
class WGSLLaunchPlan:
    count: int
    workgroup_size: tuple[int, int, int]
    groups: tuple[int, int, int]
    limits: WGSLComputeLimits = WGSLComputeLimits()
    deployment: Any = None

    @property
    def skipped(self) -> bool:
        return self.count == 0


def plan_wgsl_launch(
    count: int, *, preferred_local_size: int = 256,
) -> WGSLLaunchPlan:
    limits = WGSLComputeLimits()
    from .deployment_lowering import (
        ComputeDispatchLimits,
        select_deployment_strategy,
    )
    choice = select_deployment_strategy(
        backend="webgpu",
        execution_class="shader-compute",
        work=int(count),
        preferred_local_size=preferred_local_size,
        compute_limits=ComputeDispatchLimits(
            max_group_count=(limits.max_workgroups_per_dimension,) * 3,
            max_group_size=limits.max_workgroup_size,
            max_invocations=limits.max_invocations_per_workgroup,
        ),
    )
    if choice.compute is None:  # profile regression, never a silent fallback
        raise RuntimeError("WebGPU deployment did not produce compute geometry")
    return WGSLLaunchPlan(
        choice.compute.count,
        choice.compute.workgroup_size,
        choice.compute.groups,
        limits,
        choice,
    )


def plan_gemm_matrix_deployment(
    matrix: Mapping[str, Any], *, preferred_local_size: int = 256,
):
    """Read the universal GEMM matrix through WebGPU's device contract."""

    from .deployment_lowering import ComputeDispatchLimits
    from .tiling_strategy import interpret_gemm_compute_matrix

    limits = WGSLComputeLimits()
    return interpret_gemm_compute_matrix(
        matrix,
        backend="webgpu",
        preferred_local_size=preferred_local_size,
        limits=ComputeDispatchLimits(
            max_group_count=(limits.max_workgroups_per_dimension,) * 3,
            max_group_size=limits.max_workgroup_size,
            max_invocations=limits.max_invocations_per_workgroup,
        ),
    )


@dataclass(frozen=True)
class WGSLShortfall:
    function: str
    operation: str
    reason: str

    def format(self) -> str:
        return f"{self.function}: {self.operation}: {self.reason}"


class WGSLEmissionError(ValueError):
    """The supplied IR is not eligible for repository-SSA WGSL emission."""


@dataclass
class WGSLModule:
    name: str
    source: str
    complete: bool
    shortfalls: tuple[WGSLShortfall, ...]
    api: Any
    launch_plan: WGSLLaunchPlan
    io_layout: Any = None
    component_abi: Any = None
    backend_identity_decisions: tuple[Any, ...] = ()

    def deployment(self):
        from .shader_deployment import wgsl_deployment
        return wgsl_deployment(self)

    def write(self, directory: str | Path) -> Path:
        """Publish source, API sidecar, request manifest and digests."""

        if self.api is None or self.component_abi is None:
            path = Path(directory) / f"{self.name}.wgsl"
            path.write_text(self.source, encoding="utf-8", newline="\n")
            if self.api is not None:
                self.api.write(path.with_suffix(".api.yaml"))
            return path
        from .shader_deployment import publish_shader_source
        return publish_shader_source(
            directory, name=self.name, source=self.source, suffix=".wgsl",
            api=self.api, deployment=self.deployment(),
        ).source_path


def _op(instr: Instr) -> str:
    return str(instr.attributes.get("tensor_operation") or instr.op)


def _name(value: SSAValue) -> str:
    return f"v_{value.id}"


def _literal(value: Any, dtype: str = "f32") -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if dtype == "u32":
        return f"{int(value)}u"
    if dtype == "i32":
        return f"{int(value)}i"
    text = repr(float(value))
    if "." not in text and "e" not in text.lower():
        text += ".0"
    return f"{text}f"


class _FunctionEmitter:
    def __init__(
        self,
        function: Function,
        *,
        outputs: Sequence[SSAValue],
        loop_records: Sequence[Mapping[str, Any]],
        callees: Mapping[str, tuple[SSAValue, ...]] | None = None,
        store_outputs: bool = True,
        packed_outputs: bool = False,
        invocation_count: int = 1,
        gather_slots: Mapping[int, int] | None = None,
        gather_base: int = 0,
        gather_iota: Sequence[int] = (),
        gather_refs: Mapping[int, tuple[str, int]] | None = None,
    ):
        self.gather_refs = None if gather_refs is None else dict(gather_refs)
        self.gather_iota = frozenset(int(i) for i in gather_iota)
        self.gather_slots = None if gather_slots is None else dict(gather_slots)
        self.gather_base = int(gather_base)
        self.function = function
        self.outputs = tuple(outputs)
        self.loops = tuple(loop_records)
        self.callees = dict(callees or {})
        self.aggregate_call_arities = {
            int(instruction.res.id): len(self.callees[str(instruction.attributes["callee"])])
            for block in function.blocks.values() for instruction in block.instrs
            if instruction.op == "Call" and instruction.res is not None
            and instruction.res.dtype == "ssa.aggregate"
            and str(instruction.attributes.get("callee", "")) in self.callees
        }
        self.store_outputs = store_outputs
        self.packed_outputs = bool(packed_outputs)
        self.invocation_count = int(invocation_count)
        self.shortfalls: list[WGSLShortfall] = []
        self.lines: list[str] = []
        self.declared: set[int] = set()
        self.aliases: dict[int, str] = {}
        self.output_bindings = {value.id: index for index, value in enumerate(outputs)}

    def fail(self, operation: str, reason: str) -> None:
        item = WGSLShortfall(self.function.name, operation, reason)
        if item not in self.shortfalls:
            self.shortfalls.append(item)

    def aggregate_dtype(self, callee: str, returns) -> str | None:
        """The WGSL type of a span of published values.

        One element type for the whole span, because that is what an
        array is. A region publishing a mixture is refused rather than
        widened: the caller reads each slot at a declared type, and
        silently promoting one of them would change a value on the way
        out of the call.
        """

        spelled = {self.dtype(value) for value in returns}
        if None in spelled:
            return None
        if len(spelled) != 1:
            self.fail(
                "Call",
                f"region {callee!r} publishes a mixed-type span "
                f"{sorted(item for item in spelled if item)}; WGSL returns "
                f"one array element type",
            )
            return None
        return f"array<{spelled.pop()}, {len(returns)}>"

    def dtype(self, value: SSAValue) -> str | None:
        dtype = str(value.dtype or "float32").lower()
        if dtype in _FLOAT64:
            self.fail(f"value %{value.id}", "float64 has no WebGPU core equivalent")
            return None
        result = _DTYPE.get(dtype)
        if result is None and dtype not in {"ptr", "ssa.aggregate"}:
            self.fail(f"value %{value.id}", f"unsupported WGSL dtype {dtype!r}")
        return result

    def operand(self, value: SSAValue) -> str:
        return self.aliases.get(value.id, _name(value))

    def emit_assignment(self, instr: Instr, indent: str) -> None:
        operation = _op(instr)
        result = instr.res
        if result is None:
            self.fail(operation, "instruction has no result")
            return
        if operation in {"NoneValue", "nonevalue"}:
            self.fail(
                operation,
                "WGSL has no absence value; lower an optional to explicit "
                "presence and payload values before WebGPU emission",
            )
            return
        dtype = self.dtype(result)
        args = [self.operand(value) for value in instr.args]
        if "right_scalar" in instr.attributes:
            scalar = _literal(instr.attributes["right_scalar"], dtype)
            args = [*args, scalar]
            if instr.attributes.get("reverse"):
                args.reverse()
        expression: str | None = None
        if operation in _COMPARISON and len(args) == 2:
            comparison = _COMPARISON[operation].format(*args)
            expression = (
                comparison if dtype == "bool"
                else f"select(0.0f, 1.0f, {comparison})"
            )
        elif operation in {"LAnd", "LOr"} and len(args)==2 and dtype=="bool":
            expression = f"(bool({args[0]}) {'&&' if operation=='LAnd' else '||'} bool({args[1]}))"
        elif operation == "LNot" and len(args)==1 and dtype=="bool":
            expression = f"(!bool({args[0]}))"
        elif operation in _BINARY and len(args) == 2:
            expression = _BINARY[operation].format(*args)
        elif operation in _UNARY and len(args) == 1:
            expression = _UNARY[operation].format(*args)
        elif operation in _SHAPE_ONLY and len(args) == 1:
            expression = args[0]
        elif operation == "Pi" or instr.attributes.get("constant_identity") == "pi":
            expression = "3.14159265358979323846f"
        elif operation in {"Const", "const"}:
            constant = instr.attributes.get("constant")
            if constant is None:
                constant = instr.attributes.get("value")
            if constant is None and "values" in instr.attributes:
                values = tuple(instr.attributes["values"])
                if len(values) == 1:
                    constant = values[0]
            if constant is not None:
                expression = _literal(constant, dtype or "f32")
        elif operation == "gather" and len(args) == 2 and self.gather_slots is not None:
            # A gather reads another invocation's element of a value an
            # EARLIER dispatch materialized into its arena slot.
            slot = self.gather_slots.get(int(instr.args[0].id))
            count = self.invocation_count
            if int(instr.args[0].id) in self.gather_iota:
                # an iota's element k is k: there is no memory to read
                expression = f"f32(min(u32(max({args[1]}, 0.0f)), {count - 1}u))"
            elif slot is None:
                self.fail(operation, f"gather source %{instr.args[0].id} has no arena slot")
                return
            elif self.gather_refs is not None:
                var, base = self.gather_refs[int(instr.args[0].id)]
                expression = f"{var}[{base}u + min(u32(max({args[1]}, 0.0f)), {count - 1}u)]"
            else:
                expression = (
                    f"arena[{self.gather_base + slot * count}u + min(u32(max({args[1]}, 0.0f)), {count - 1}u)]"
                )
        elif operation in {"Call", "call"}:
            callee = str(instr.attributes.get("callee", ""))
            returns = self.callees.get(callee)
            if returns is None:
                self.fail(operation, f"unknown WGSL callee {callee!r}")
                return
            if len(returns) == 1:
                dtype = self.dtype(returns[0])
            else:
                # A region publishing many values returns ONE SPAN, which
                # is what the caller already reads it as: the call result
                # is an aggregate and every use is a GetElementPtr at a
                # constant index. WGSL returns a fixed-size array by
                # value, so the span crosses the call intact and each
                # index resolves below without a temporary.
                dtype = self.aggregate_dtype(callee, returns)
            if dtype is None:
                return
            expression = f"{callee}({', '.join(args)})"
        elif operation in {"GetElementPtr", "getelementptr"} and args:
            # Indexing an aggregate the callee returned. The index is on
            # the instruction rather than in the operand, and taking it
            # from there keeps this exact when the constant that spells it
            # has been folded away.
            index = instr.attributes.get("aggregate_index")
            arity = self.aggregate_call_arities.get(int(instr.args[0].id))
            if arity is not None and (
                type(index) is not int or not 0 <= index < arity
            ):
                self.fail(operation, "aggregate index is outside the callee return contract")
                return
            self.aliases[result.id] = (
                args[0] if index is None or arity == 1 else f"{args[0]}[{int(index)}]"
            )
            return
        elif operation in {"Load", "load"} and args:
            expression = args[0]
        elif operation in {"Select", "select", "where"} and len(args) == 3:
            expression = f"select({args[2]}, {args[1]}, bool({args[0]}))"
        if expression is None:
            self.fail(operation, "unsupported SSA operation for WGSL")
            return
        if dtype is None:
            return
        keyword = "let" if result.id not in self.declared else ""
        declaration = f"{keyword} {_name(result)}: {dtype}" if keyword else _name(result)
        self.lines.append(f"{indent}{declaration} = {expression};")
        self.declared.add(result.id)

    def emit_block(self, block: BasicBlock, indent: str, *, omit_control: bool = False) -> None:
        for instr in block.instrs:
            operation = str(instr.op)
            if operation in {"Phi", "phi"}:
                continue
            if operation in {"Br", "br", "CondBr", "condbr", "Ret", "ret", "Return", "return"}:
                if not omit_control:
                    self.fail(operation, "unsupported control-flow shape for structured WGSL lowering")
                continue
            self.emit_assignment(instr, indent)

    def phi_assignment(self, phi: Instr, predecessor: str, indent: str) -> None:
        incoming = tuple(phi.attributes.get("incoming_blocks", ()))
        if predecessor not in incoming:
            self.fail("Phi", "phi incoming block does not match structured predecessor")
            return
        value = phi.args[incoming.index(predecessor)]
        self.lines.append(f"{indent}{_name(phi.res)} = {_name(value)};")

    def emit_loop(self, record: Mapping[str, Any], indent: str) -> set[str]:
        blocks = self.function.blocks
        names = {str(record[key]) for key in ("preheader", "header", "body", "latch", "exit") if key in record}
        if len(names) != 5 or not names <= set(blocks):
            self.fail("loop", "unsupported control-flow shape for structured WGSL lowering")
            return names
        preheader, header, body, latch = (
            blocks[str(record[key])] for key in ("preheader", "header", "body", "latch")
        )
        self.emit_block(preheader, indent, omit_control=True)
        phis = [instr for instr in header.instrs if str(instr.op) in {"Phi", "phi"}]
        for phi in phis:
            dtype = self.dtype(phi.res)
            incoming = tuple(phi.attributes.get("incoming_blocks", ()))
            if dtype is None or preheader.name not in incoming:
                continue
            initial = phi.args[incoming.index(preheader.name)]
            self.lines.append(f"{indent}var {_name(phi.res)}: {dtype} = {_name(initial)};")
            self.declared.add(phi.res.id)
        header_work = [instr for instr in header.instrs if str(instr.op) not in {"Phi", "phi", "CondBr", "condbr"}]
        condition_instr = next((instr for instr in header.instrs if str(instr.op) in {"CondBr", "condbr"}), None)
        if condition_instr is None or not condition_instr.args:
            self.fail("loop", "unsupported control-flow shape for structured WGSL lowering")
            return names
        self.lines.append(f"{indent}loop {{")
        for instr in header_work:
            self.emit_assignment(instr, indent + "  ")
        self.lines.append(f"{indent}  if (!{self.operand(condition_instr.args[0])}) {{ break; }}")
        self.emit_block(body, indent + "  ", omit_control=True)
        self.lines.append(f"{indent}  continuing {{")
        self.emit_block(latch, indent + "    ", omit_control=True)
        for phi in phis:
            self.phi_assignment(phi, latch.name, indent + "    ")
        self.lines.append(f"{indent}  }}")
        self.lines.append(f"{indent}}}")
        return names

    def emit_diamond(self, record: Mapping[str, str], indent: str) -> set[str]:
        blocks = self.function.blocks
        source, passed, failed, merge = (
            blocks[record[key]] for key in ("source", "true", "false", "merge")
        )
        branch = source.instrs[-1]
        phis = [
            instruction for instruction in merge.instrs
            if str(instruction.op) in {"Phi", "phi"}
        ]
        self.emit_block(source, indent, omit_control=True)
        for phi in phis:
            dtype = self.dtype(phi.res)
            incoming = tuple(phi.attributes.get("incoming_blocks", ()))
            if dtype is None or incoming != (passed.name, failed.name):
                self.fail("Phi", "diamond merge phi does not match branch predecessors")
                continue
            self.lines.append(f"{indent}var {_name(phi.res)}: {dtype};")
            self.declared.add(phi.res.id)
        self.lines.append(f"{indent}if ({self.operand(branch.args[0])}) {{")
        self.emit_block(passed, indent + "  ", omit_control=True)
        for phi in phis:
            self.phi_assignment(phi, passed.name, indent + "  ")
        self.lines.append(f"{indent}}} else {{")
        self.emit_block(failed, indent + "  ", omit_control=True)
        for phi in phis:
            self.phi_assignment(phi, failed.name, indent + "  ")
        self.lines.append(f"{indent}}}")
        self.emit_block(merge, indent, omit_control=True)
        return {source.name, passed.name, failed.name, merge.name}

    def emit(self) -> tuple[str, tuple[WGSLShortfall, ...]]:
        for value in self.function.args:
            self.dtype(value)
            self.declared.add(value.id)
        loop_blocks: set[str] = set()
        for record in self.loops:
            loop_blocks |= self.emit_loop(record, "  ")
        if not self.loops:
            blocks = list(self.function.blocks.values())
            if len(blocks) == 1:
                self.emit_block(blocks[0], "  ", omit_control=True)
            else:
                diamond = _canonical_diamond_record(self.function)
                if diamond is None:
                    self.fail("control", "unsupported control-flow shape for structured WGSL lowering")
                else:
                    self.emit_diamond(diamond, "  ")
        else:
            for block in self.function.blocks.values():
                if block.name not in loop_blocks and block.instrs:
                    self.emit_block(block, "  ", omit_control=True)
        if self.store_outputs:
            for value_id, binding in self.output_bindings.items():
                target = (
                    f"outputs[{binding * self.invocation_count}u + linear_index]"
                    if self.packed_outputs else f"output_{binding}[linear_index]"
                )
                value = self.aliases.get(value_id, f"v_{value_id}")
                output = next(item for item in self.outputs if item.id == value_id)
                if self.dtype(output) == "bool": value = f"select(0u, 1u, {value})"
                self.lines.append(f"  {target} = {value};")
        elif len(self.outputs) == 1:
            self.lines.append(f"  return {self.operand(self.outputs[0])};")
        elif self.outputs:
            # The span, constructed in publication order so slot k is the
            # value the caller reads at aggregate index k.
            element = self.dtype(self.outputs[0])
            values = ", ".join(
                self.operand(value) for value in self.outputs
            )
            self.lines.append(
                f"  return array<{element}, {len(self.outputs)}>({values});"
            )
        return "\n".join(self.lines), tuple(self.shortfalls)


def _loop_records(module: IRModule, function_name: str) -> tuple[Mapping[str, Any], ...]:
    records: list[Mapping[str, Any]] = []
    tables = [module.recursion_table, module.functions[function_name].metadata.get("recursion_table", {})]
    for table in tables:
        for region in table.values():
            if str(region.get("function", function_name)) == function_name:
                records.extend(region.get("loops", ()))
    unique: list[Mapping[str, Any]] = []
    for record in records:
        if record not in unique:
            unique.append(record)
    if not unique:
        unique.extend(_canonical_loop_records(module.functions[function_name]))
    return tuple(unique)


def _branch_target(block: BasicBlock) -> str | None:
    if not block.instrs or str(block.instrs[-1].op) not in {"Br", "br"}:
        return None
    return str(block.instrs[-1].attributes.get("target", ""))


def _canonical_loop_records(function: Function) -> tuple[Mapping[str, str], ...]:
    """Recognize only the exact structured loop contract emitted by lower_loop."""
    records: list[Mapping[str, str]] = []
    blocks = function.blocks
    for header in blocks.values():
        phis = [item for item in header.instrs if str(item.op) in {"Phi", "phi"}]
        branch = next(
            (item for item in header.instrs if str(item.op) in {"CondBr", "condbr"}),
            None,
        )
        if not phis or branch is None:
            continue
        incoming = tuple(phis[0].attributes.get("incoming_blocks", ()))
        if len(incoming) != 2 or any(
            tuple(phi.attributes.get("incoming_blocks", ())) != incoming
            for phi in phis
        ):
            continue
        preheader_name, latch_name = map(str, incoming)
        body_name = str(
            branch.attributes.get("true_target") or branch.attributes.get("true") or ""
        )
        exit_name = str(
            branch.attributes.get("false_target") or branch.attributes.get("false") or ""
        )
        names = {preheader_name, header.name, body_name, latch_name, exit_name}
        if len(names) != 5 or not names <= set(blocks):
            continue
        if (
            _branch_target(blocks[preheader_name]) != header.name
            or _branch_target(blocks[body_name]) != latch_name
            or _branch_target(blocks[latch_name]) != header.name
        ):
            continue
        records.append({
            "preheader": preheader_name,
            "header": header.name,
            "body": body_name,
            "latch": latch_name,
            "exit": exit_name,
        })
    return tuple(records)


def _canonical_diamond_record(function: Function) -> Mapping[str, str] | None:
    blocks = function.blocks
    if len(blocks) != 4:
        return None
    source = next(
        (
            block for block in blocks.values()
            if block.instrs
            and str(block.instrs[-1].op) in {"CondBr", "condbr"}
        ),
        None,
    )
    if source is None or not source.instrs[-1].args:
        return None
    branch = source.instrs[-1]
    passed_name = str(
        branch.attributes.get("true_target") or branch.attributes.get("true") or ""
    )
    failed_name = str(
        branch.attributes.get("false_target") or branch.attributes.get("false") or ""
    )
    if passed_name not in blocks or failed_name not in blocks:
        return None
    passed_target = _branch_target(blocks[passed_name])
    failed_target = _branch_target(blocks[failed_name])
    if not passed_target or passed_target != failed_target or passed_target not in blocks:
        return None
    merge = blocks[passed_target]
    phis = [
        instruction for instruction in merge.instrs
        if str(instruction.op) in {"Phi", "phi"}
    ]
    if any(
        tuple(phi.attributes.get("incoming_blocks", ()))
        != (passed_name, failed_name)
        for phi in phis
    ):
        return None
    return {
        "source": source.name,
        "true": passed_name,
        "false": failed_name,
        "merge": merge.name,
    }


def emit_module(
    module: IRModule | Mapping[str, Function],
    *,
    name: str = "turing_ssa",
    outputs: Mapping[str, Sequence[SSAValue]] | None = None,
    count: int = 1,
    preferred_local_size: int = 256,
    packed_outputs: bool = False,
    uniform_args: Sequence[int] = (),
) -> WGSLModule:
    """Emit one compute shader, one invocation per element of ``count``.

    ``uniform_args`` names formals (by value id) that are ONE value shared by
    every invocation rather than one element per invocation: they are read at
    index 0 of their span instead of ``linear_index``."""
    uniform_ids = frozenset(int(item) for item in uniform_args)
    ir_module = module if isinstance(module, IRModule) else IRModule(dict(module))
    # Precision sections are refused BEFORE anything is spelled, mirroring
    # the wasm/llvm lanes: WGSL's fma() is explicitly permitted to round
    # twice and the language has no `precise` and no contraction control, so
    # "webgpu" claims neither obligation in BACKEND_PRECISION_CAPABILITIES.
    # A section emitted anyway would produce plausible-looking arithmetic
    # whose error terms are algebraically zero -- the residual comes back
    # zero and nothing announces the failure -- which is exactly what this
    # loud shortfall exists to prevent. Checked against the module as handed
    # in (the pipeline receipt travels on the repository module's metadata),
    # before the identity pass rebuilds anything.
    from .ir_identities import precision_backend_shortfalls
    precision_shortfalls = tuple(
        WGSLShortfall(
            str(item["function"]), "precision_section",
            "backend cannot honour precision obligations "
            + repr(item["missing"]),
        )
        for item in precision_backend_shortfalls(ir_module, "webgpu")
    )
    named_outputs = dict(outputs or {})
    from .backend_identities import apply_backend_identities
    identity_result = apply_backend_identities(
        ir_module, named_outputs, backend="webgpu",
    )
    ir_module = identity_result.module
    named_outputs = identity_result.outputs
    webgpu_intrinsics = [
        instruction
        for function in ir_module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "BackendIntrinsic"
        and dict(instruction.attributes.get("backend_intrinsic") or {}).get(
            "backend"
        ) == "webgpu"
    ]
    if webgpu_intrinsics:
        if precision_shortfalls:
            # The intrinsic path replaces the module wholesale with a
            # hand-written kernel and returns early, so an accumulated
            # shortfall would never reach the caller -- refuse through the
            # module-level channel instead of silently dropping the section.
            raise WGSLEmissionError(
                "backend cannot honour precision obligations: "
                + "; ".join(item.format() for item in precision_shortfalls)
            )
        if len(webgpu_intrinsics) != 1:
            raise WGSLEmissionError(
                "one WebGPU module cannot consume multiple backend intrinsics yet"
            )
        intrinsic = webgpu_intrinsics[0]
        record = dict(intrinsic.attributes["backend_intrinsic"])
        if record.get("semantic_family") != "blas.gemm":
            raise WGSLEmissionError(
                "unsupported WebGPU backend intrinsic family "
                f"{record.get('semantic_family')!r}"
            )
        positions = tuple(map(int, record.get("operand_positions") or ()))
        if positions != (0, 1):
            raise WGSLEmissionError("WebGPU GEMM intrinsic requires A,B operands")
        left, right = (intrinsic.args[index] for index in positions)
        if len(left.shape) != 2 or len(right.shape) != 2:
            raise WGSLEmissionError("WebGPU GEMM intrinsic requires rank-two shapes")
        m, k = map(int, left.shape)
        right_k, n = map(int, right.shape)
        if k != right_k:
            raise WGSLEmissionError("WebGPU GEMM intrinsic inner dimensions disagree")
        return webgpublas_gemm(
            m, n, k,
            variant=str(record.get("shader_variant") or "webgpu_tiled_gemm"),
            identity_decisions=identity_result.decisions,
            intrinsic_record=record,
        )
    from .machine_dialect_ssa import (
        format_machine_dialect_occurrences,
        module_machine_dialect_occurrences,
    )
    machine_residuals = module_machine_dialect_occurrences(ir_module)
    if machine_residuals:
        raise WGSLEmissionError(
            "WebGPU emission requires legalized repository SSA; retained "
            "machine-state SSA remains: "
            + format_machine_dialect_occurrences(machine_residuals)
        )
    functions = ir_module.functions
    launch_plan = plan_wgsl_launch(count, preferred_local_size=preferred_local_size)
    shortfalls: list[WGSLShortfall] = list(precision_shortfalls)
    requested_entries = [key for key in named_outputs if key in functions]
    if requested_entries:
        function_name = requested_entries[0]
    elif len(functions) == 1:
        function_name = next(iter(functions))
    else:
        function_name = next(iter(functions), "")
        shortfalls.append(WGSLShortfall(
            name, "module", "multiple SSA functions require a named output entry",
        ))
    if not function_name:
        raise ValueError("WGSL compute emission requires at least one SSA function")
    function = functions[function_name]
    output_values = tuple(named_outputs.get(function_name, ()))
    if not output_values:
        shortfalls.append(WGSLShortfall(
            function_name, "outputs", "compute module has no named output",
        ))
    function_returns = {
        current_name: tuple(
            instruction.args
            for block in current.blocks.values()
            for instruction in block.instrs
            if str(instruction.op) in {"Ret", "ret", "Return", "return"}
        )[-1]
        for current_name, current in functions.items()
        if any(
            str(instruction.op) in {"Ret", "ret", "Return", "return"}
            for block in current.blocks.values()
            for instruction in block.instrs
        )
    }
    called_names = {
        str(instruction.attributes.get("callee", ""))
        for block in function.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) in {"Call", "call"}
        and "tensor_operation" not in instruction.attributes
    }
    def _published_span(callee: str) -> tuple:
        """What a planned region hands back, when it has no ``Ret``.

        A region does not return -- it PUBLISHES, and the list of what it
        published lives on the callsite as ``output_ids`` while the values
        themselves are produced inside the region. Reading only ``Ret``
        therefore saw an empty signature and every such region looked like
        it returned nothing at all.
        """

        produced = {
            int(instruction.res.id): instruction.res
            for block in functions[callee].blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        }
        for block in function.blocks.values():
            for instruction in block.instrs:
                if str(instruction.op) not in {"Call", "call"}:
                    continue
                if str(instruction.attributes.get("callee", "")) != callee:
                    continue
                published = instruction.attributes.get("output_ids") or ()
                resolved = tuple(
                    produced[int(identifier)] for identifier in published
                    if int(identifier) in produced
                )
                if len(resolved) == len(tuple(published)):
                    return resolved
        return ()

    callees = {
        callee: (
            function_returns.get(callee)
            or _published_span(callee)
        )
        for callee in called_names
        if callee in functions
    }
    from .shader_stages import COMPUTE, BufferBinding, ShaderIOLayout

    bindings = []
    feed_bindings = []
    feed_dtypes = {
        _DTYPE.get(str(value.dtype or "float32").lower(), "f32")
        for value in function.args
    }
    # ONE BINDING PER FORMAL runs out of bindings: WebGPU guarantees only
    # eight storage buffers per stage, and a wide kernel has dozens of
    # coefficients. Measured, this kernel asked for 69 against a device
    # limit of 16 -- the shader itself compiled, and the pipeline was
    # refused for counting alone.
    #
    # The feeds are a SPAN, so they are bound as one: formal k occupies
    # `[k * count, (k + 1) * count)` and reads its own element at
    # `linear_index`. Packing only when the count would exceed the
    # guaranteed minimum keeps small kernels spelled the readable way,
    # and it needs one element type for the whole span -- a mixed one
    # stays unpacked and says so by simply not fitting.
    packed_feeds = (
        len(function.args) + len(output_values)
        > _MAX_GUARANTEED_STORAGE_BINDINGS
        and len(feed_dtypes) == 1
    )
    output_dtypes = {
        _DTYPE.get(str(value.dtype or "float32").lower(), "f32")
        for value in output_values
    }
    if packed_outputs and len(output_dtypes) != 1:
        raise WGSLEmissionError(
            "packed WGSL outputs require one shared element dtype"
        )
    if packed_feeds:
        element = next(iter(feed_dtypes))
        bindings.append(
            "@group(0) @binding(0) var<storage, read> feeds: "
            f"array<{element}>;"
        )
        feed_bindings.append(BufferBinding(
            "feeds", "feed", element, 0, value_id=None,
        ))
    else:
        for binding, value in enumerate(function.args):
            dtype = _DTYPE.get(str(value.dtype or "float32").lower(), "f32")
            bindings.append(
                f"@group(0) @binding({binding}) var<storage, read> feed_{value.id}: array<{dtype}>;"
            )
            feed_bindings.append(BufferBinding(
                f"feed_{value.id}", "feed", dtype, binding, value_id=value.id,
            ))
    output_bindings = []
    output_binding_base = 1 if packed_feeds else len(function.args)
    if packed_outputs:
        dtype = next(iter(output_dtypes), "f32")
        if dtype == "bool": dtype = "u32"
        bindings.append(
            f"@group(0) @binding({output_binding_base}) var<storage, read_write> outputs: array<{dtype}>;"
        )
        output_bindings.append(BufferBinding(
            "outputs", "output", dtype, output_binding_base, value_id=None,
        ))
    else:
        for index, value in enumerate(output_values):
            binding = output_binding_base + index
            dtype = _DTYPE.get(str(value.dtype or "float32").lower(), "f32")
            if dtype == "bool": dtype = "u32"
            bindings.append(
                f"@group(0) @binding({binding}) var<storage, read_write> output_{index}: array<{dtype}>;"
            )
            output_bindings.append(BufferBinding(
                f"output_{index}", "output", dtype, binding, value_id=value.id,
            ))
    io_layout = ShaderIOLayout(
        COMPUTE.name, feeds=tuple(feed_bindings), outputs=tuple(output_bindings),
    )
    from .shader_component_abi import component_abi_from_layout
    component_abi = component_abi_from_layout(
        name,
        "wgsl",
        io_layout,
        decorations={
            "execution_model": "compute",
            "workgroup_size": launch_plan.workgroup_size,
            "sentinel_policy": "validate-before-dispatch/publish-after-dispatch",
        },
    )
    helpers: list[str] = []
    for callee, returns in callees.items():
        helper = functions[callee]
        element_types = {
            _DTYPE.get(str(value.dtype or "float32").lower())
            for value in returns
        }
        if len(returns) == 1:
            return_dtype = _DTYPE.get(str(returns[0].dtype or "float32").lower())
        elif None in element_types or len(element_types) != 1:
            # Mixed or unrepresentable slots: refused rather than widened,
            # because the caller reads each slot at a declared type.
            shortfalls.append(WGSLShortfall(
                callee, "return",
                "region publishes a span WGSL cannot spell as one array "
                f"element type: {sorted(str(item) for item in element_types)}",
            ))
            continue
        else:
            # The published values ARE a span, so the region returns one:
            # WGSL returns a fixed-size array by value, and the caller
            # indexes it at the aggregate positions it already uses.
            return_dtype = f"array<{element_types.pop()}, {len(returns)}>"
        parameter_types = [
            _DTYPE.get(str(value.dtype or "float32").lower())
            for value in helper.args
        ]
        if return_dtype is None or any(item is None for item in parameter_types):
            shortfalls.append(WGSLShortfall(
                callee, "signature", "unsupported numerical-region WGSL dtype",
            ))
            continue
        helper_emitter = _FunctionEmitter(
            helper,
            outputs=returns,
            loop_records=_loop_records(ir_module, callee),
            callees=callees,
            store_outputs=False,
        )
        helper_body, helper_shortfalls = helper_emitter.emit()
        shortfalls.extend(helper_shortfalls)
        parameters = ", ".join(
            f"{_name(value)}: {dtype}"
            for value, dtype in zip(helper.args, parameter_types)
        )
        helpers.append(
            f"fn {callee}({parameters}) -> {return_dtype} {{\n{helper_body}\n}}"
        )
    emitter = _FunctionEmitter(
        function, outputs=output_values,
        loop_records=_loop_records(ir_module, function_name),
        callees=callees,
        packed_outputs=packed_outputs,
        invocation_count=count,
    )
    for position, value in enumerate(function.args):
        dtype = _DTYPE.get(str(value.dtype or "float32").lower(), "f32")
        index = "0u" if value.id in uniform_ids else "linear_index"
        emitter.lines.append(
            f"  let {_name(value)}: {dtype} = "
            f"feeds[{position * int(count)}u + {index}];"
            if packed_feeds else
            f"  let {_name(value)}: {dtype} = feed_{value.id}[{index}];"
        )
    body, function_shortfalls = emitter.emit()
    shortfalls.extend(function_shortfalls)
    local_x, local_y, local_z = launch_plan.workgroup_size
    source = "\n".join([
        *bindings,
        "",
        *helpers,
        "" if helpers else "",
        f"@compute @workgroup_size({local_x}, {local_y}, {local_z})",
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {",
        f"  let linear_index: u32 = gid.x + gid.y * grid.x * {local_x}u + gid.z * grid.x * grid.y * {local_x * local_y}u;",
        f"  if (linear_index >= {int(count)}u) {{ return; }}",
        body,
        "}",
        "",
    ])
    from .compiled_program_api import CompiledProgramAPI, EntryPoint

    api = CompiledProgramAPI(
        module=name,
        language="wgsl",
        entry="main",
        entry_points=(EntryPoint("main", "main", "numerical"),),
        metadata={
            "execution_model": "compute",
            "storage": "WebGPU storage buffers",
            "workgroup_size": launch_plan.workgroup_size,
            "dispatch_workgroups": launch_plan.groups,
            "deployment": launch_plan.deployment.as_record(),
            "backend_identities": [
                decision.as_record()
                for decision in identity_result.decisions
            ],
            "count": launch_plan.count,
            "stage": COMPUTE.name,
            "io_layout": io_layout.to_mapping(),
            "feed_bindings": [item.to_mapping() for item in feed_bindings],
            # When the feeds are packed, the binding can no longer name the
            # value it carries -- there is one binding for all of them -- so
            # the ORDER is stated here instead. Without it a host has to
            # guess the layout from a pre-emission module, and this lane
            # rebuilds the module through apply_backend_identities before
            # emitting, so the guess can be wrong: every constant lands in
            # the wrong slot, the arithmetic overflows, and the field comes
            # back entirely NaN with no error anywhere. The layout is part
            # of the ABI and belongs in it.
            "feed_span": (
                [int(value.id) for value in function.args]
                if packed_feeds else None
            ),
            "uniform_feeds": sorted(
                int(value.id) for value in function.args
                if value.id in uniform_ids
            ),
            "outputs": [item.to_mapping() for item in output_bindings],
            "packed_outputs": bool(packed_outputs),
            "output_span": (
                [int(value.id) for value in output_values]
                if packed_outputs else None
            ),
            "component_abi": component_abi.to_mapping(),
        },
    )
    return WGSLModule(
        name, source, not shortfalls, tuple(shortfalls), api, launch_plan,
        io_layout, component_abi, identity_result.decisions,
    )


def webgpublas_gemm(
    m: int,
    n: int,
    k: int,
    *,
    variant: str = "webgpu_tiled_gemm",
    tile: int = 16,
    identity_decisions: Sequence[Any] = (),
    intrinsic_record: Mapping[str, Any] | None = None,
) -> WGSLModule:
    """Implement the backend-qualified faux intrinsic as custom WGSL.

    This function is the intrinsic named by the WebGPU backend identity.  It
    owns the custom WGSL kernel; it is not a second Python GEMM algorithm.
    Ordinary callers enter through repository SSA and ``emit_module``.
    """

    m, n, k, tile = map(int, (m, n, k, tile))
    if min(m, n, k) <= 0:
        raise ValueError("WebGPU GEMM dimensions must be positive")
    if variant not in {"source_algorithm", "webgpu_tiled_gemm"}:
        raise ValueError(f"unsupported WebGPU GEMM variant {variant!r}")
    if tile <= 0 or tile * tile > 256:
        raise ValueError("WebGPU GEMM tile must be positive and at most 256 lanes")

    from ..common.tensors.blas import blas_role
    from .compiled_program_api import CompiledProgramAPI, EntryPoint
    from .shader_component_abi import component_abi_from_layout
    from .shader_stages import COMPUTE, BufferBinding, ShaderIOLayout

    role = blas_role("gemm")
    bindings = """struct GemmScalars { alpha: f32, beta: f32 };
@group(0) @binding(0) var<storage, read> feed_A: array<f32>;
@group(0) @binding(1) var<storage, read> feed_B: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_C: array<f32>;
@group(0) @binding(3) var<uniform> gemm_scalars: GemmScalars;"""
    if variant == "source_algorithm":
        local = min(256, max(1, tile * tile))
        count = m * n
        launch_plan = plan_wgsl_launch(count, preferred_local_size=local)
        groups = launch_plan.groups
        source = f"""{bindings}

@compute @workgroup_size({launch_plan.workgroup_size[0]}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {{
  let linear_index = gid.x + gid.y * grid.x * {launch_plan.workgroup_size[0]}u;
  if (linear_index >= {count}u) {{ return; }}
  let row = linear_index / {n}u;
  let column = linear_index % {n}u;
  var sum = 0.0f;
  for (var p = 0u; p < {k}u; p += 1u) {{
    sum += feed_A[row * {k}u + p] * feed_B[p * {n}u + column];
  }}
  output_C[linear_index] = gemm_scalars.alpha * sum
                         + gemm_scalars.beta * output_C[linear_index];
}}
"""
        mapping = "one invocation per output element; source p-loop retained"
    else:
        groups = ((n + tile - 1) // tile, (m + tile - 1) // tile, 1)
        launch_plan = WGSLLaunchPlan(
            m * n, (tile, tile, 1), groups,
        )
        source = f"""{bindings}

var<workgroup> tile_A: array<f32, {tile * tile}>;
var<workgroup> tile_B: array<f32, {tile * tile}>;

@compute @workgroup_size({tile}, {tile}, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
  let row = wid.y * {tile}u + lid.y;
  let column = wid.x * {tile}u + lid.x;
  let lane = lid.y * {tile}u + lid.x;
  var sum = 0.0f;
  for (var base = 0u; base < {k}u; base += {tile}u) {{
    let a_column = base + lid.x;
    let b_row = base + lid.y;
    tile_A[lane] = 0.0f;
    tile_B[lane] = 0.0f;
    if (row < {m}u && a_column < {k}u) {{
      tile_A[lane] = feed_A[row * {k}u + a_column];
    }}
    if (b_row < {k}u && column < {n}u) {{
      tile_B[lane] = feed_B[b_row * {n}u + column];
    }}
    workgroupBarrier();
    for (var inner = 0u; inner < {tile}u; inner += 1u) {{
      sum += tile_A[lid.y * {tile}u + inner]
           * tile_B[inner * {tile}u + lid.x];
    }}
    workgroupBarrier();
  }}
  if (row < {m}u && column < {n}u) {{
    let index = row * {n}u + column;
    output_C[index] = gemm_scalars.alpha * sum
                    + gemm_scalars.beta * output_C[index];
  }}
}}
"""
        mapping = "one workgroup per output tile; A/B promoted through shared tiles"

    io_layout = ShaderIOLayout(
        COMPUTE.name,
        feeds=(
            BufferBinding("feed_A", "feed", "f32", 0),
            BufferBinding("feed_B", "feed", "f32", 1),
        ),
        outputs=(BufferBinding("output_C", "output", "f32", 2),),
        uniforms=(BufferBinding("gemm_scalars", "uniform", "f32x2", 3),),
    )
    name = f"blas_gemm_{variant}_{m}_{n}_{k}"
    component_abi = component_abi_from_layout(
        name, "wgsl", io_layout,
        decorations={
            "execution_model": "compute",
            "workgroup_size": launch_plan.workgroup_size,
            "sentinel_policy": "validate-before-dispatch/publish-after-dispatch",
        },
    )
    identity = {
        "identity": "webgpu_tiled_gemm",
        "applied": variant == "webgpu_tiled_gemm",
        "role": role.identity,
        "mapping": mapping,
    }
    metadata = {
        "execution_model": "compute",
        "storage": "WebGPU storage buffers",
        "workgroup_size": launch_plan.workgroup_size,
        "dispatch_workgroups": groups,
        "count": m * n,
        "stage": COMPUTE.name,
        "io_layout": io_layout.to_mapping(),
        "component_abi": component_abi.to_mapping(),
        "role": role.identity,
        "role_source_sha256": hashlib.sha256(role.source.encode("utf-8")).hexdigest(),
        "variant": variant,
        "problem_shape": {"m": m, "n": n, "k": k},
        "backend_identities": [
            decision.as_record() for decision in identity_decisions
        ],
        "backend_intrinsic": dict(intrinsic_record or {}),
    }
    api = CompiledProgramAPI(
        module=name, language="wgsl", entry="main",
        entry_points=(EntryPoint("main", "main", "numerical"),),
        metadata=metadata,
    )
    return WGSLModule(
        name, source, True, (), api, launch_plan,
        io_layout, component_abi, tuple(identity_decisions),
    )


def _gemm_semantic_ssa(
    m: int, n: int, k: int, *, variant: str,
) -> tuple[IRModule, dict[str, tuple[SSAValue, ...]]]:
    """Build the same canonical matmul SSA seam AST ingestion produces."""

    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from ..transmogrifier.graph.python_special_cases import (
        interpret_python_special_case,
    )
    from .tensor_ssa_lowering import lower_tensor_calls_to_repository_ssa

    call_node = ast.parse("left.matmul(right)", mode="eval").body
    call_node._extraction_contract = {
        "identity": "src.common.tensors.abstraction.AbstractTensor.matmul",
        "classification": "repository_python",
        "action": "intrinsic",
        "rule_id": "abstract-tensor-vocabulary-is-intrinsic",
        "parameters": {"lowering_namespace": "abstract_tensor"},
    }
    special = interpret_python_special_case(call_node)
    if special is None:
        raise WGSLEmissionError("AbstractTensor.matmul has no semantic identity")
    left = SSAValue(0, "float32", shape=(int(m), int(k)))
    right = SSAValue(1, "float32", shape=(int(k), int(n)))
    result = SSAValue(2, "float32", shape=(int(m), int(n)))
    function = Function("blas_gemm", [left, right], {
        "entry": BasicBlock("entry", [
            Instr(
                str(special.type), [left, right], result,
                attributes=dict(special.attributes),
            ),
            Instr("Ret", [result], None),
        ]),
    })
    module = IRModule({function.name: function})
    shortfalls = lower_tensor_calls_to_repository_ssa(
        module, c_backend_repository_ssa_reference(),
    )
    if shortfalls:
        raise WGSLEmissionError(
            "canonical GEMM tensor SSA lowering failed: "
            + "; ".join(str(item) for item in shortfalls)
        )
    candidate = next(
        instruction
        for block in module.functions[function.name].blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("backend_intrinsic_family") == "blas.gemm"
        and "backend_intrinsic_candidate" in instruction.attributes
    )
    receipt = dict(candidate.attributes["backend_intrinsic_candidate"])
    receipt["shader_variant"] = str(variant)
    candidate.attributes["backend_intrinsic_candidate"] = receipt
    return module, {function.name: (result,)}


def emit_gemm_module(
    m: int,
    n: int,
    k: int,
    *,
    variant: str = "webgpu_tiled_gemm",
    tile: int = 16,
) -> WGSLModule:
    """Compile canonical GEMM SSA through the WebGPU intrinsic identity."""

    if int(tile) != 16:
        raise ValueError(
            "the registered WebGPU GEMM intrinsic currently owns a 16x16 tile"
        )
    module, outputs = _gemm_semantic_ssa(m, n, k, variant=variant)
    return emit_module(module, name="blas.gemm", outputs=outputs)


def emit_blas_module(
    method: str,
    *,
    n: int,
    m: int | None = None,
    k: int | None = None,
) -> WGSLModule:
    """Emit a directly translated, size-prebaked WGSL BLAS method.

    GEMM retains its separate optimized/source identity pair.  The other
    methods deliberately mirror their humble authored loop topology: one
    invocation per independent output element, except ``dot`` whose carried
    reduction remains one invocation.  Faster forms belong to later backend
    identities, not to a fork of the mathematical role.
    """

    method = str(method)
    n = int(n)
    m = n if m is None else int(m)
    k = n if k is None else int(k)
    if min(n, m, k) <= 0:
        raise ValueError("WebGPU BLAS dimensions must be positive")
    if method == "gemm":
        return emit_gemm_module(m, n, k)
    if method not in {"scal", "axpy", "dot", "gemv", "rot"}:
        raise ValueError(f"unsupported WebGPU BLAS method {method!r}")

    from ..common.tensors.blas import blas_role
    from .compiled_program_api import CompiledProgramAPI, EntryPoint
    from .shader_component_abi import component_abi_from_layout
    from .shader_stages import COMPUTE, BufferBinding, ShaderIOLayout

    role = blas_role(method)
    if method == "scal":
        count = n
        bindings = """struct Scalars { alpha: f32 };
@group(0) @binding(0) var<storage, read> input_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_y: array<f32>;
@group(0) @binding(2) var<uniform> scalars: Scalars;"""
        body = "output_y[index] = scalars.alpha * input_x[index];"
        layout = ShaderIOLayout(
            COMPUTE.name,
            feeds=(BufferBinding("input_x", "feed", "f32", 0),),
            outputs=(BufferBinding("output_y", "output", "f32", 1),),
            uniforms=(BufferBinding("scalars", "uniform", "f32", 2),),
        )
        parameters = {"x": 0, "y": 1, "alpha": 2}
    elif method == "axpy":
        count = n
        bindings = """struct Scalars { alpha: f32 };
@group(0) @binding(0) var<storage, read> input_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_y: array<f32>;
@group(0) @binding(2) var<uniform> scalars: Scalars;"""
        body = "output_y[index] = scalars.alpha * input_x[index] + output_y[index];"
        layout = ShaderIOLayout(
            COMPUTE.name,
            feeds=(BufferBinding("input_x", "feed", "f32", 0),),
            outputs=(BufferBinding("output_y", "output", "f32", 1),),
            uniforms=(BufferBinding("scalars", "uniform", "f32", 2),),
        )
        parameters = {"x": 0, "y": 1, "alpha": 2}
    elif method == "dot":
        count = 1
        bindings = """@group(0) @binding(0) var<storage, read> input_x: array<f32>;
@group(0) @binding(1) var<storage, read> input_y: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_result: array<f32>;"""
        body = f"""var total = 0.0f;
  for (var i = 0u; i < {n}u; i += 1u) {{
    total += input_x[i] * input_y[i];
  }}
  output_result[0] = total;"""
        layout = ShaderIOLayout(
            COMPUTE.name,
            feeds=(
                BufferBinding("input_x", "feed", "f32", 0),
                BufferBinding("input_y", "feed", "f32", 1),
            ),
            outputs=(BufferBinding("output_result", "output", "f32", 2),),
        )
        parameters = {"x": 0, "y": 1, "return": 2}
    elif method == "gemv":
        count = m
        bindings = """struct Scalars { alpha: f32, beta: f32 };
@group(0) @binding(0) var<storage, read> input_A: array<f32>;
@group(0) @binding(1) var<storage, read> input_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_y: array<f32>;
@group(0) @binding(3) var<uniform> scalars: Scalars;"""
        body = f"""var total = 0.0f;
  for (var column = 0u; column < {n}u; column += 1u) {{
    total += input_A[index * {n}u + column] * input_x[column];
  }}
  output_y[index] = scalars.alpha * total + scalars.beta * output_y[index];"""
        layout = ShaderIOLayout(
            COMPUTE.name,
            feeds=(
                BufferBinding("input_A", "feed", "f32", 0),
                BufferBinding("input_x", "feed", "f32", 1),
            ),
            outputs=(BufferBinding("output_y", "output", "f32", 2),),
            uniforms=(BufferBinding("scalars", "uniform", "f32x2", 3),),
        )
        parameters = {"A": 0, "x": 1, "y": 2, "alpha_beta": 3}
    else:  # rot
        count = n
        bindings = """struct Scalars { c: f32, s: f32 };
@group(0) @binding(0) var<storage, read_write> output_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_y: array<f32>;
@group(0) @binding(2) var<uniform> scalars: Scalars;"""
        body = """let xi = output_x[index];
  let yi = output_y[index];
  output_x[index] = scalars.c * xi + scalars.s * yi;
  output_y[index] = scalars.c * yi - scalars.s * xi;"""
        layout = ShaderIOLayout(
            COMPUTE.name,
            outputs=(
                BufferBinding("output_x", "output", "f32", 0),
                BufferBinding("output_y", "output", "f32", 1),
            ),
            uniforms=(BufferBinding("scalars", "uniform", "f32x2", 2),),
        )
        parameters = {"x": 0, "y": 1, "c_s": 2}

    launch_plan = plan_wgsl_launch(count)
    local = launch_plan.workgroup_size[0]
    source = f"""{bindings}

@compute @workgroup_size({local}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {{
  let index = gid.x + gid.y * grid.x * {local}u;
  if (index >= {count}u) {{ return; }}
  {body}
}}
"""
    dimensions = {"n": n}
    if method == "gemv":
        dimensions = {"m": m, "n": n}
    name = "blas_" + method + "_source_" + "_".join(
        str(value) for value in dimensions.values()
    )
    component_abi = component_abi_from_layout(
        name, "wgsl", layout,
        decorations={
            "execution_model": "compute",
            "workgroup_size": launch_plan.workgroup_size,
            "sentinel_policy": "validate-before-dispatch/publish-after-dispatch",
        },
    )
    identity = {
        "identity": "webgpu_source_blas",
        "applied": True,
        "role": role.identity,
        "mapping": "authored loop topology with independent outputs preserved",
    }
    metadata = {
        "execution_model": "compute",
        "storage": "WebGPU storage buffers",
        "workgroup_size": launch_plan.workgroup_size,
        "dispatch_workgroups": launch_plan.groups,
        "count": count,
        "stage": COMPUTE.name,
        "io_layout": layout.to_mapping(),
        "component_abi": component_abi.to_mapping(),
        "role": role.identity,
        "role_source_sha256": hashlib.sha256(role.source.encode("utf-8")).hexdigest(),
        "variant": "source_algorithm",
        "problem_shape": dimensions,
        "parameter_bindings": parameters,
        "backend_identities": [identity],
    }
    api = CompiledProgramAPI(
        module=name, language="wgsl", entry="main",
        entry_points=(EntryPoint("main", "main", "numerical"),),
        metadata=metadata,
    )
    return WGSLModule(
        name, source, True, (), api, launch_plan,
        layout, component_abi, (identity,),
    )


def emit_operator_module(operation: str, count: int) -> WGSLModule:
    """Emit one benchmarkable AbstractTensor operation through shared SSA."""

    vocabulary = benchmarkable_tensor_operations()
    if operation not in vocabulary:
        raise ValueError(f"operation {operation!r} is not benchmarkable on WebGPU")
    count = int(count)
    if count <= 0:
        raise ValueError("WebGPU operator element count must be positive")
    arity = vocabulary[operation]
    args = [SSAValue(index + 1, "float32") for index in range(arity)]
    result = SSAValue(arity + 1, "float32")
    function = Function(
        operation,
        args,
        {"entry": BasicBlock("entry", [
            Instr(
                operation, args, result,
                attributes={"tensor_operation": operation},
            ),
            Instr("Ret", [result], None),
        ])},
    )
    return emit_module(
        IRModule({operation: function}),
        name=f"abstract_tensor_{operation}_{count}",
        outputs={operation: (result,)},
        count=count,
    )


__all__ = [
    "WGSLComputeLimits", "WGSLEmissionError", "WGSLLaunchPlan", "WGSLModule", "WGSLShortfall",
    "benchmarkable_tensor_operations", "emit_blas_module", "emit_gemm_module", "emit_module",
    "emit_operator_module", "plan_gemm_matrix_deployment", "plan_wgsl_launch",
    "supported_tensor_operations",
    "webgpublas_gemm",
    "emit_pairwise_reduce_module", "emit_tensor_program_module",
    "lower_elementwise_kernel_calls",
    "inline_region_calls", "lower_tensor_lane_kernel_calls", "emit_tensor_lane_module",
    "WGSLLaneFeed", "WGSLLaneOutput", "WGSLTensorLaneProgram", "MAX_LANE_COMPONENTS",
    "TENSOR_LANE_ABI_SCHEMA", "emit_tensor_lane_abi",
]


def emit_pairwise_reduce_module(
    pair: Function,
    pair_result: SSAValue,
    *,
    rows: int,
    cols: int,
    roles: Mapping[int, tuple[str, int]],
    reductions: Sequence[tuple[str, str, str]],
    row_count: int,
    col_count: int,
    uniform_count: int,
    name: str = "pairwise",
    preferred_local_size: int = 64,
) -> WGSLModule:
    """A rows x cols pairwise block reduced along its column axis.

    The per-pair arithmetic is emitted from repository SSA (``pair``, a
    scalar-in scalar-out function) as a WGSL helper through the same
    ``_FunctionEmitter`` the numerical-region helpers use.  One invocation
    owns one row and walks the columns, so the rows x cols intermediate is
    never stored, and the host sees only the row and column feeds going in
    and one value per row per reduction coming out.

    ``roles`` maps each formal of ``pair`` (by value id) to
    ``("row"|"col"|"uniform", index)`` -- the feed it reads.  Feeds are three
    packed spans (row feeds ``[k * rows + i]``, column feeds
    ``[k * cols + j]``, uniforms ``[k]``) and one packed output span
    (``[r * rows + i]``), four bindings in all, under the guaranteed
    eight.  ``reductions`` is ``(output_name, "sum"|"min"|"max",
    expression)``; the expression is WGSL over ``{gap}`` (the helper's
    result), ``{row<k>}``, ``{col<k>}`` and ``{u<k>}``.
    """

    shortfalls: list[WGSLShortfall] = []
    emitter = _FunctionEmitter(
        pair, outputs=(pair_result,), loop_records=(), store_outputs=False,
    )
    body, helper_shortfalls = emitter.emit()
    shortfalls.extend(helper_shortfalls)
    unmapped = [value.id for value in pair.args if value.id not in roles]
    if unmapped:
        shortfalls.append(WGSLShortfall(
            pair.name, "roles", f"formals {unmapped} have no declared feed role",
        ))
    helper_parameters = ", ".join(f"{_name(value)}: f32" for value in pair.args)
    spelled = {
        "row": lambda k: f"row{k}", "col": lambda k: f"col{k}",
        "uniform": lambda k: f"u{k}",
    }
    call_arguments = ", ".join(
        spelled[roles[value.id][0]](roles[value.id][1])
        for value in pair.args if value.id in roles
    )
    initial = {"sum": "0.0f", "min": "3.0e38f", "max": "-3.0e38f"}
    combine = {
        "sum": "{acc} = {acc} + {term};",
        "min": "{acc} = min({acc}, {term});",
        "max": "{acc} = max({acc}, {term});",
    }
    local = launch_plan = plan_wgsl_launch(rows, preferred_local_size=preferred_local_size)
    local_x = local.workgroup_size[0]
    lines = [
        "@group(0) @binding(0) var<storage, read> rows_in: array<f32>;",
        "@group(0) @binding(1) var<storage, read> cols_in: array<f32>;",
        "@group(0) @binding(2) var<storage, read> params: array<f32>;",
        "@group(0) @binding(3) var<storage, read_write> outputs: array<f32>;",
        "",
        f"fn pair_gap({helper_parameters}) -> f32 {{",
        body,
        "}",
        "",
        f"@compute @workgroup_size({local_x}, 1, 1)",
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {",
        f"  let i: u32 = gid.x;",
        f"  if (i >= {int(rows)}u) {{ return; }}",
    ]
    for k in range(row_count):
        lines.append(f"  let row{k}: f32 = rows_in[{k * int(rows)}u + i];")
    for k in range(uniform_count):
        lines.append(f"  let u{k}: f32 = params[{k}u];")
    for index, (_label, operation, _term) in enumerate(reductions):
        lines.append(f"  var acc{index}: f32 = {initial[operation]};")
    lines.append(f"  for (var j: u32 = 0u; j < {int(cols)}u; j = j + 1u) {{")
    for k in range(col_count):
        lines.append(f"    let col{k}: f32 = cols_in[{k * int(cols)}u + j];")
    lines.append(f"    let gap: f32 = pair_gap({call_arguments});")
    substitutions = {
        **{f"row{k}": f"row{k}" for k in range(row_count)},
        **{f"col{k}": f"col{k}" for k in range(col_count)},
        **{f"u{k}": f"u{k}" for k in range(uniform_count)},
        "gap": "gap",
    }
    for index, (_label, operation, term) in enumerate(reductions):
        lines.append("    " + combine[operation].format(
            acc=f"acc{index}", term=term.format(**substitutions),
        ))
    lines.append("  }")
    for index in range(len(reductions)):
        lines.append(f"  outputs[{index * int(rows)}u + i] = acc{index};")
    lines += ["}", ""]
    return WGSLModule(
        name, "\n".join(lines), not shortfalls, tuple(shortfalls), None, launch_plan,
    )


# ---------------------------------------------------------------------------
# The elementwise kernel-call form.
#
# A tensor law traced through ``SSATensorProgram`` (or lowered by the public
# entry) does not name scalar operations.  It names the repository's tensor
# KERNELS -- ``binary_double(a, b, out, count, opcode)``,
# ``binary_scalar_double(a, s, out, count, opcode, reverse)``,
# ``unary_double(a, out, count, opcode)``, ``where_double(c, a, b, out,
# count)`` -- with the operation as an integer opcode (the C backend's
# ``CTensorOp`` numbering, ``C_TENSOR_OPCODE_ORDER``) and an output buffer
# argument.  That is the form the wasm and native lanes consume, and the one
# ``_FunctionEmitter`` could not: it reads one scalar operation per
# instruction.  The function below closes that seam by REWRITING the
# elementwise kernels to the per-invocation scalar form (one invocation owns
# one element, so a ``(count,)`` tensor becomes the invocation's scalar and a
# rank-zero value stays the shared scalar), with every value keeping its id.
# Anything that is not elementwise over the lane extent (a reduction, a
# gather, a broadcast kernel, a matmul) is NOT rewritten: it is named as a
# shortfall, loudly.
# ---------------------------------------------------------------------------

#: Operations the repository defines on doubles that WGSL does not spell the
#: same way: ``mod`` is floored where WGSL ``%`` truncates, and the bit and
#: shift operations convert through ``long long`` where the f32 table
#: reinterprets bits.  They are refused rather than approximated.
_NOT_FAITHFUL_IN_WGSL = frozenset({
    "mod", "bitand", "bitor", "bitxor", "shl", "shr", "invert", "isfinite",
    "isnan", "isinf", "sigmoid",
})


def _opcode_operation_names() -> dict[tuple[str, int], str]:
    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_dispatch_operations, c_tensor_opcode,
    )

    names: dict[tuple[str, int], str] = {}
    for operation in sorted(c_dispatch_operations()):
        kind, opcode = c_tensor_opcode(operation)
        names.setdefault((kind, int(opcode)), operation)
    return names


def lower_elementwise_kernel_calls(
    module: IRModule,
    function_name: str,
    outputs: Sequence[SSAValue],
    *,
    count: int,
    allow_gather: bool = False,
) -> tuple[Function, tuple[SSAValue, ...], tuple[WGSLShortfall, ...]]:
    """Rewrite a function in the elementwise kernel-call form to the
    per-invocation scalar form ``emit_module`` consumes.

    ``count`` is the lane extent: every tensor value must be ``(count,)`` and
    every other value a single shared scalar.  Returns the rewritten function
    (same formals, same value ids), the output values, and the shortfalls
    (kernels that are not elementwise, operations WGSL cannot spell
    faithfully, shapes that are not the lane extent)."""

    source = module.functions[function_name]
    names = _opcode_operation_names()
    shortfalls: list[WGSLShortfall] = []
    lanes: dict[int, SSAValue] = {}
    constants: dict[int, Any] = {}
    instrs: list[Instr] = []

    def fail(operation: str, reason: str) -> None:
        item = WGSLShortfall(function_name, operation, reason)
        if item not in shortfalls:
            shortfalls.append(item)

    def lane(value: SSAValue) -> SSAValue:
        found = lanes.get(int(value.id))
        if found is None:
            elements = 1
            for extent in tuple(value.shape or ()):
                elements *= int(extent)
            if elements not in (1, int(count)):
                fail(f"value %{value.id}",
                     f"shape {tuple(value.shape)} is neither the lane extent "
                     f"({int(count)},) nor a shared scalar")
            found = SSAValue(int(value.id), value.dtype, ())
            lanes[int(value.id)] = found
        return found

    def emit(operation: str, args: Sequence[SSAValue], result: SSAValue) -> None:
        instrs.append(Instr(operation, [lane(item) for item in args], lane(result)))

    for block in source.blocks.values():
        for instr in block.instrs:
            operation = str(instr.op)
            result = instr.res
            if operation in {"Const", "const"}:
                value = instr.attributes.get("constant", instr.attributes.get("value"))
                constants[int(result.id)] = value
                # integer constants are kernel parameters (count, opcode,
                # reverse), consumed below; only data constants are emitted
                if str(result.dtype or "").startswith(("int", "uint")):
                    continue
                instrs.append(Instr("Const", [], lane(result), attributes=dict(instr.attributes)))
            elif operation in {"reshape", "view"}:
                emit("reshape", instr.args[:1], result)
            elif operation in {"Call", "call"}:
                callee = str(instr.attributes.get("callee", ""))
                args = list(instr.args)
                try:
                    if callee == "binary_double":
                        name = names[("binary", int(constants[int(args[4].id)]))]
                        operands = args[:2]
                    elif callee == "binary_scalar_double":
                        name = names[("binary", int(constants[int(args[4].id)]))]
                        operands = args[:2]
                        if int(constants[int(args[5].id)]):
                            operands = operands[::-1]
                    elif callee == "unary_double":
                        name = names[("unary", int(constants[int(args[3].id)]))]
                        operands = args[:1]
                    elif callee == "where_double":
                        name, operands = "where", args[:3]
                    elif callee == "fill_double":
                        name, operands = "copy", [args[1]]
                    elif callee == "gather_values_double" and allow_gather:
                        if (int(constants[int(args[3].id)]), int(constants[int(args[4].id)])) != (1, 0):
                            fail(callee, "only a gather along dim 0 of a rank-one value is spelled")
                            continue
                        # gather_values_double(input, OUTPUT, shape, ndim, dim, indices, count)
                        name, operands = "gather", [args[0], args[5]]
                    else:
                        fail(callee or operation,
                             "is not an elementwise repository kernel: a "
                             "per-invocation shader cannot express it "
                             "(reductions, gathers, broadcasts and matmuls "
                             "need their own region emitter)")
                        continue
                except (KeyError, IndexError, ValueError):
                    fail(callee, "opcode is not a compile-time constant of the repository table")
                    continue
                if name in _NOT_FAITHFUL_IN_WGSL:
                    fail(name, "the repository's definition differs from WGSL's spelling; refused rather than approximated")
                    continue
                emit(name, operands, result)
            else:
                fail(operation, "instruction is not in the elementwise kernel-call form")
    # the extent of every value in the SOURCE (a scalar broadcast by ``fill`` is
    # still a lane value), which the per-invocation form no longer carries
    extents: dict[int, int] = {}
    for value in [*source.args, *(i.res for b in source.blocks.values() for i in b.instrs if i.res is not None)]:
        elements = 1
        for extent in tuple(value.shape or ()):
            elements *= int(extent)
        extents[int(value.id)] = elements
    function = Function(
        function_name, [lane(item) for item in source.args],
        {"entry": BasicBlock("entry", instrs)}, metadata={"extents": extents},
    )
    return function, tuple(lane(item) for item in outputs), tuple(shortfalls)


def emit_tensor_program_module(
    module: IRModule,
    function_name: str,
    outputs: Sequence[SSAValue],
    *,
    count: int,
    name: str | None = None,
    preferred_local_size: int = 64,
) -> WGSLModule:
    """A compute shader from a tensor law in the elementwise kernel-call form.

    ``module`` is a traced or lowered module whose ``function_name`` holds the
    law as repository kernel calls over lanes of extent ``count``; ``outputs``
    are the values it publishes.  Rank-zero formals are shared scalars
    (uniforms); every other formal is one element per invocation.  Feeds and
    outputs are packed spans (formal ``k`` at ``[k * count, (k + 1) * count)``;
    a uniform's value is the first element of its slot), so the binding count
    stays at two.  The caller sets the work contract (float64 storage is
    legalized to f32 by the ``fast`` contract's backend identity)."""

    function, lowered_outputs, shortfalls = lower_elementwise_kernel_calls(
        module, function_name, outputs, count=count,
    )
    uniforms = [
        int(item.id) for item in module.functions[function_name].args
        if not tuple(item.shape or ())
    ]
    artifact = emit_module(
        IRModule({function_name: function}),
        name=name or function_name,
        outputs={function_name: lowered_outputs},
        count=count,
        preferred_local_size=preferred_local_size,
        packed_outputs=True,
        uniform_args=uniforms,
    )
    if shortfalls:
        artifact.shortfalls = tuple(shortfalls) + tuple(artifact.shortfalls)
        artifact.complete = False
    return artifact


# ---------------------------------------------------------------------------
# Tensor lanes: a LOWERED AbstractTensor program as one invocation per element
# of its leading axis.
#
# ``lower_ast_source_to_ssa`` plans a tensor program into a root function and
# ``planned_region_N`` functions of repository kernel Calls
# (binary/binary_scalar/unary/reduce_dim/broadcast ``_double``), threaded
# together by ``GetElementPtr``/``Load`` projections of each call's returned
# aggregate.  The elementwise lowering above refuses that form by name.  This
# lowering accepts it under three explicit decisions:
#
# 1. REGIONS ARE INLINED into the root first (``inline_region_calls``; the same
#    substitution as ``ssa_glsl_compute_backend._fuse_loop_body``: formals are
#    replaced by actuals and each projection is resolved to the value the
#    region returned), so one straight-line body remains.
# 2. LANES are the leading extent ``count``.  A value of shape ``(count, ...)``
#    is a LANE value: each trailing element (a "component", row-major over the
#    trailing extents, at most ``MAX_LANE_COMPONENTS``) becomes its own scalar
#    of the per-lane program, so ``P[N, 2]`` and ``H[N]`` share one lane space.
#    Any other array (``F[2]``) is SHARED: every element is a uniform scalar
#    every lane reads.  A rank-zero value is a uniform scalar.
# 3. ``broadcast_double`` and ``reduce_dim_double`` over trailing axes become
#    component selection / folds INSIDE a lane (no op is emitted for a
#    broadcast: the result aliases the source components).  A reduction over
#    the lane axis itself needs communication between invocations and is
#    refused by name.
#
# Feeds and outputs are COMPONENT-MAJOR: lane value ``P[N, 2]`` is fed as two
# formals ``P[:, 0]`` and ``P[:, 1]``; a published ``Q[N, 2]`` is two output
# slots.  ``WGSLLaneFeed``/``WGSLLaneOutput`` state that layout.
# ---------------------------------------------------------------------------

#: the most components one lane value may hold (they are unrolled in a lane)
MAX_LANE_COMPONENTS = 16

#: tensor-operation name -> the scalar SSA opcode both the WGSL and the LLVM
#: emitters spell (so the per-lane program can be run natively as well as
#: emitted); any other operation keeps its lowercase repository name.
_LANE_SCALAR_SPELLING = {
    "add": "Add", "sub": "Sub", "mul": "Mul", "truediv": "Div",
    "maximum": "Max", "minimum": "Min", "pow": "Pow", "floordiv": "FloorDiv",
    "neg": "Neg", "abs": "Abs", "sqrt": "Sqrt", "tanh": "Tanh",
}

#: ``reduce_dim_double`` op code -> the binary tensor operation folding it
_LANE_REDUCE_FOLD = {0: "add", 1: "mul", 2: "minimum", 3: "maximum"}


@dataclass(frozen=True)
class WGSLLaneFeed:
    """One scalar formal of the per-lane program: component ``component`` of
    source formal ``formal`` (shape ``shape``).  ``uniform`` formals are one
    value every lane reads (element 0 of their slot)."""

    formal: int
    component: int
    value: int
    shape: tuple
    uniform: bool


@dataclass(frozen=True)
class WGSLLaneOutput:
    """One output slot: component ``component`` of published value ``output``."""

    output: int
    component: int
    value: int
    shape: tuple


@dataclass
class WGSLTensorLaneProgram:
    """A WGSL compute shader for a lowered tensor program, with the per-lane
    scalar program it was emitted from (``function``/``outputs``) and the
    component-major feed and output layout."""

    module: WGSLModule
    function: Function
    outputs: tuple
    feeds: tuple
    published: tuple
    count: int

    @property
    def complete(self) -> bool:
        return self.module.complete

    @property
    def source(self) -> str:
        return self.module.source

    @property
    def shortfalls(self) -> tuple:
        return self.module.shortfalls


class _LaneRefusal(Exception):
    """A lowered instruction the lane form does not spell, with the reason."""


def inline_region_calls(
    module: IRModule,
    function_name: str,
    outputs: Sequence[SSAValue] = (),
) -> tuple[Function, tuple[SSAValue, ...], tuple[WGSLShortfall, ...]]:
    """One straight-line function equal to ``function_name`` with every
    planned-region call (``ssa.aggregate`` result) inlined.

    Each region's formals are substituted by its actuals, its ``Ret`` operands
    become the fields of the call's aggregate, and the root's
    ``GetElementPtr``/``Load`` projections resolve to those fields.  Returns
    the function (same formals), the resolved ``outputs`` (the root's ``Ret``
    operands when none are given) and the shortfalls (a region with control
    flow, a region called twice, a projection without a constant index)."""

    root = module.functions[function_name]
    shortfalls: list[WGSLShortfall] = []
    emitted: list[Instr] = []
    called: list[str] = []

    def fail(operation: str, reason: str) -> None:
        item = WGSLShortfall(function_name, operation, reason)
        if item not in shortfalls:
            shortfalls.append(item)

    def walk(function: Function, bindings: dict[int, SSAValue], depth: int):
        substitute = dict(bindings)
        returned: dict[int, tuple] = {}
        projection: dict[int, tuple[int, int]] = {}
        constants = {
            int(item.res.id): item.attributes.get("constant", item.attributes.get("value"))
            for block in function.blocks.values() for item in block.instrs
            if str(item.op) == "Const" and item.res is not None
        }
        result: tuple = ()

        def resolved(value: SSAValue) -> SSAValue:
            return substitute.get(int(value.id), value)

        if set(function.blocks) != {"entry"} or depth > 16:
            fail(function.name, "planned region is not one straight-line entry block")
            return result, substitute
        for item in function.blocks["entry"].instrs:
            operation = str(item.op)
            if operation in {"Ret", "ret"}:
                result = tuple(resolved(value) for value in item.args)
                continue
            if operation in {"Call", "call"}:
                callee = str(item.attributes.get("callee") or "")
                region = module.functions.get(callee)
                if region is not None and str(getattr(item.res, "dtype", "")) == "ssa.aggregate":
                    if callee in called:
                        fail(callee, "planned region is called twice; its values would collide")
                        continue
                    if len(region.args) != len(item.args):
                        fail(callee, f"called with {len(item.args)} actuals for {len(region.args)} formals")
                        continue
                    called.append(callee)
                    fields, _ = walk(
                        region,
                        {int(f.id): resolved(a) for f, a in zip(region.args, item.args)},
                        depth + 1,
                    )
                    returned[int(item.res.id)] = fields
                    continue
            if operation == "GetElementPtr" and item.args and int(item.args[0].id) in returned:
                index = constants.get(int(item.args[1].id)) if len(item.args) > 1 else None
                if index is None:
                    fail(operation, "projection of a region result has no constant field index")
                    continue
                projection[int(item.res.id)] = (int(item.args[0].id), int(index))
                continue
            if operation == "Load" and item.args and int(item.args[0].id) in projection:
                aggregate, index = projection[int(item.args[0].id)]
                fields = returned[aggregate]
                if not 0 <= index < len(fields):
                    fail(operation, f"projection of field {index} from a region returning {len(fields)}")
                    continue
                substitute[int(item.res.id)] = fields[index]
                continue
            emitted.append(Instr(
                item.op, [resolved(value) for value in item.args], item.res,
                arg_roles=list(item.arg_roles), attributes=dict(item.attributes),
            ))
        return result, substitute

    returned_values, substitute = walk(root, {}, 0)
    resolved_outputs = (
        tuple(substitute.get(int(value.id), value) for value in outputs)
        if outputs else tuple(returned_values)
    )
    flat = Function(
        function_name, list(root.args),
        {"entry": BasicBlock("entry", emitted)},
        metadata=dict(root.metadata),
    )
    return flat, resolved_outputs, tuple(shortfalls)


def lower_tensor_lane_kernel_calls(
    module: IRModule,
    function_name: str,
    outputs: Sequence[SSAValue],
    *,
    count: int,
) -> tuple[Function, tuple[SSAValue, ...], tuple[WGSLLaneFeed, ...],
           tuple[WGSLLaneOutput, ...], tuple[int, ...], tuple[WGSLShortfall, ...]]:
    """Lower a planned tensor program to the per-lane scalar form.

    Returns the per-lane function (scalar formals, scalar instructions), its
    lowered output scalars (component-major, in ``outputs`` order), the feed
    and output layouts, the ids of the uniform formals, and the shortfalls."""

    from itertools import product

    flat, flat_outputs, shortfalls_in = inline_region_calls(module, function_name, outputs)
    shortfalls: list[WGSLShortfall] = list(shortfalls_in)
    names = _opcode_operation_names()
    count = int(count)
    instrs_in = list(flat.blocks["entry"].instrs)

    def fail(operation: str, reason: str) -> None:
        item = WGSLShortfall(function_name, operation, reason)
        if item not in shortfalls:
            shortfalls.append(item)

    known = [int(value.id) for value in flat.args]
    for item in instrs_in:
        known.extend(int(value.id) for value in item.args)
        if item.res is not None:
            known.append(int(item.res.id))
    next_id = [max(known, default=0) + 1]

    def fresh(dtype: Any) -> SSAValue:
        value = SSAValue(next_id[0], dtype, ())
        next_id[0] += 1
        return value

    forms: dict[int, list[SSAValue]] = {}
    kinds: dict[int, str] = {}
    shapes: dict[int, tuple] = {}
    constants: dict[int, Any] = {}
    lane_instrs: list[Instr] = []

    def classify(shape: tuple) -> tuple[str, tuple]:
        if not shape:
            return "scalar", ()
        if int(shape[0]) == count:
            return "lane", tuple(shape[1:])
        return "shared", tuple(shape)

    def size(extents: Sequence[int]) -> int:
        total = 1
        for extent in extents:
            total *= int(extent)
        return total

    def define(value: SSAValue) -> list[SSAValue]:
        shape = tuple(int(e) for e in (value.shape or ()))
        kind, inner = classify(shape)
        components = size(inner) if kind == "lane" else size(shape)
        if components > MAX_LANE_COMPONENTS:
            raise _LaneRefusal(
                f"value %{value.id} of shape {shape} holds {components} components per lane; "
                f"at most {MAX_LANE_COMPONENTS} are unrolled")
        if components == 1:
            made = [SSAValue(int(value.id), value.dtype, ())]
        else:
            made = [fresh(value.dtype) for _ in range(components)]
        forms[int(value.id)], kinds[int(value.id)], shapes[int(value.id)] = made, kind, shape
        return made

    def form(value: SSAValue) -> list[SSAValue]:
        found = forms.get(int(value.id))
        if found is None:
            raise _LaneRefusal(f"operand %{value.id} is not a lane-form value defined earlier")
        return found

    def spell(name: str) -> str:
        return _LANE_SCALAR_SPELLING.get(name, name)

    def constant(value: SSAValue) -> Any:
        if int(value.id) not in constants:
            raise _LaneRefusal(f"operand %{value.id} is not a compile-time constant")
        return constants[int(value.id)]

    def same_layout(result: SSAValue, *operands: SSAValue) -> None:
        for operand in operands:
            if kinds[int(operand.id)] != kinds[int(result.id)] or \
                    len(forms[int(operand.id)]) != len(forms[int(result.id)]):
                raise _LaneRefusal(
                    f"operand %{operand.id} {shapes[int(operand.id)]} and result "
                    f"%{result.id} {shapes[int(result.id)]} differ in lane layout")

    def checked_name(table_kind: str, code: Any) -> str:
        try:
            name = names[(table_kind, int(code))]
        except (KeyError, ValueError, TypeError):
            raise _LaneRefusal("opcode is not a compile-time constant of the repository table")
        if name in _NOT_FAITHFUL_IN_WGSL:
            raise _LaneRefusal(
                f"{name}: the repository's definition differs from WGSL's spelling; "
                "refused rather than approximated")
        return name

    def kernel(callee: str, args: list[SSAValue], result: SSAValue) -> None:
        if callee == "binary_double":
            name = checked_name("binary", constant(args[4]))
            first, second, out = form(args[0]), form(args[1]), define(result)
            same_layout(result, args[0], args[1])
            for x, y, z in zip(first, second, out):
                lane_instrs.append(Instr(spell(name), [x, y], z))
        elif callee == "binary_scalar_double":
            name = checked_name("binary", constant(args[4]))
            tensor, scalar, out = form(args[0]), form(args[1]), define(result)
            if len(scalar) != 1 or shapes[int(args[1].id)]:
                raise _LaneRefusal("the scalar operand is not rank zero")
            same_layout(result, args[0])
            reverse = bool(int(constant(args[5])))
            for x, z in zip(tensor, out):
                operands = [scalar[0], x] if reverse else [x, scalar[0]]
                lane_instrs.append(Instr(spell(name), operands, z))
        elif callee == "unary_double":
            name = checked_name("unary", constant(args[3]))
            tensor, out = form(args[0]), define(result)
            same_layout(result, args[0])
            for x, z in zip(tensor, out):
                lane_instrs.append(Instr(spell(name), [x], z))
        elif callee == "where_double":
            condition, first, second, out = form(args[0]), form(args[1]), form(args[2]), define(result)
            same_layout(result, args[0], args[1], args[2])
            for c, x, y, z in zip(condition, first, second, out):
                lane_instrs.append(Instr("where", [c, x, y], z))
        elif callee == "broadcast_double":
            # broadcast_double(input, OUTPUT, input_shape, input_ndim, output_shape, output_ndim)
            in_shape = tuple(int(e) for e in constant(args[2]))[:int(constant(args[3]))]
            out_shape = tuple(int(e) for e in constant(args[4]))[:int(constant(args[5]))]
            source = form(args[0])
            if tuple(shapes[int(args[0].id)]) != in_shape or tuple(result.shape or ()) != out_shape:
                raise _LaneRefusal(
                    f"declared shapes {in_shape} -> {out_shape} differ from the values' "
                    f"{shapes[int(args[0].id)]} -> {tuple(result.shape or ())}")
            out = define(result)
            in_kind, in_inner = classify(in_shape)
            out_kind, out_inner = classify(out_shape)
            offset = len(out_shape) - len(in_shape)
            if in_kind == "lane" and (out_kind != "lane" or offset != 0):
                raise _LaneRefusal("a broadcast that moves the lane axis is not spelled")
            if out_kind == "scalar":
                raise _LaneRefusal("a broadcast to a rank-zero value")
            walk_axes = out_inner if out_kind == "lane" else out_shape
            picked: list[SSAValue] = []
            for coordinate in product(*(range(e) for e in walk_axes)):
                full = ((None,) + coordinate) if out_kind == "lane" else coordinate
                taken = []
                for in_axis in range(len(in_shape)):
                    at = full[in_axis + offset]
                    taken.append(0 if in_shape[in_axis] == 1 else at)
                if in_kind == "lane":
                    inside, extents = taken[1:], in_inner
                else:
                    if any(item is None for item in taken):
                        raise _LaneRefusal("a shared operand varies along the lane axis")
                    inside, extents = taken, in_shape
                flat_index = 0
                for at, extent in zip(inside, extents):
                    flat_index = flat_index * int(extent) + int(at)
                picked.append(source[flat_index])
            if len(picked) != len(out):
                raise _LaneRefusal("broadcast components do not match the result")
            forms[int(result.id)] = picked
        elif callee == "reduce_dim_double":
            # reduce_dim_double(input, OUTPUT, shape, ndim, dim, op)
            in_shape = tuple(int(e) for e in constant(args[2]))[:int(constant(args[3]))]
            dim, code = int(constant(args[4])), int(constant(args[5]))
            source = form(args[0])
            in_kind, in_inner = classify(in_shape)
            if in_kind != "lane" or dim == 0:
                raise _LaneRefusal(
                    "reduction across the lane axis needs communication between invocations "
                    f"(shape {in_shape}, dim {dim}); only reductions over trailing axes inside "
                    "a lane are spelled")
            if code not in _LANE_REDUCE_FOLD:
                raise _LaneRefusal(f"reduction op code {code} has no per-lane fold")
            fold = _LANE_REDUCE_FOLD[code]
            axis = dim - 1
            out = define(result)
            kept = [e for i, e in enumerate(in_inner) if i != axis]
            if size(kept) != len(out):
                raise _LaneRefusal("reduction components do not match the result")
            for index, rest in enumerate(product(*(range(e) for e in kept))):
                members = []
                for at in range(in_inner[axis]):
                    coordinate = list(rest)
                    coordinate.insert(axis, at)
                    flat_index = 0
                    for c, extent in zip(coordinate, in_inner):
                        flat_index = flat_index * int(extent) + c
                    members.append(source[flat_index])
                accumulator = members[0]
                for position, member in enumerate(members[1:], start=1):
                    last = position == len(members) - 1
                    target = out[index] if last else fresh(result.dtype)
                    lane_instrs.append(Instr(spell(fold), [accumulator, member], target))
                    accumulator = target
                if len(members) == 1:
                    out[index] = members[0]
            forms[int(result.id)] = out
        else:
            raise _LaneRefusal(
                "is not a kernel the tensor-lane form spells (elementwise, broadcast and "
                "trailing-axis reduce are; gathers, matmuls and fills are not)")

    lane_args: list[SSAValue] = []
    feeds: list[WGSLLaneFeed] = []
    uniform_ids: list[int] = []
    for formal in flat.args:
        try:
            made = define(formal)
        except _LaneRefusal as refusal:
            fail(f"formal %{formal.id}", str(refusal))
            continue
        uniform = kinds[int(formal.id)] != "lane"
        for position, item in enumerate(made):
            lane_args.append(item)
            feeds.append(WGSLLaneFeed(
                int(formal.id), position, int(item.id), shapes[int(formal.id)], uniform))
            if uniform:
                uniform_ids.append(int(item.id))
    for item in instrs_in:
        operation = str(item.op)
        result = item.res
        try:
            if operation in {"Const", "const"}:
                value = item.attributes.get("constant", item.attributes.get("value"))
                if "values" in item.attributes:
                    value = tuple(item.attributes["values"])
                constants[int(result.id)] = value
                if str(result.dtype or "").startswith(("int", "uint", "bool")):
                    continue
                if tuple(result.shape or ()):
                    raise _LaneRefusal("an array-valued float constant is not spelled")
                made = define(result)
                lane_instrs.append(Instr("Const", [], made[0], attributes=dict(item.attributes)))
            elif operation in {"reshape", "view"}:
                source = form(item.args[0])
                made = define(result)
                if len(made) != len(source) or kinds[int(result.id)] != kinds[int(item.args[0].id)]:
                    raise _LaneRefusal("a reshape that changes the lane layout is not spelled")
                forms[int(result.id)] = source
            elif operation in {"Call", "call"}:
                callee = str(item.attributes.get("callee", ""))
                try:
                    kernel(callee, list(item.args), result)
                except _LaneRefusal as refusal:
                    raise _LaneRefusal(f"{callee} {refusal}" if str(refusal).startswith("is not") else f"{callee}: {refusal}")
            elif result is not None and not tuple(result.shape or ()) and all(
                    int(a.id) in forms and not shapes[int(a.id)] for a in item.args):
                made = define(result)
                lane_instrs.append(Instr(
                    item.op, [forms[int(a.id)][0] for a in item.args], made[0],
                    attributes=dict(item.attributes)))
            else:
                raise _LaneRefusal("instruction is not in the tensor-lane kernel-call form")
        except _LaneRefusal as refusal:
            fail(operation, str(refusal))
    lowered_outputs: list[SSAValue] = []
    published: list[WGSLLaneOutput] = []
    for value in flat_outputs:
        made = forms.get(int(value.id))
        if made is None:
            fail(f"output %{value.id}", "is not a value of the lane form")
            continue
        for position, item in enumerate(made):
            lowered_outputs.append(item)
            published.append(WGSLLaneOutput(
                int(value.id), position, int(item.id), shapes[int(value.id)]))
    function = Function(
        function_name, lane_args, {"entry": BasicBlock("entry", lane_instrs)},
        metadata={"lane_count": count},
    )
    return (function, tuple(lowered_outputs), tuple(feeds), tuple(published),
            tuple(uniform_ids), tuple(shortfalls))


def emit_tensor_lane_module(
    module: IRModule,
    function_name: str,
    outputs: Sequence[SSAValue],
    *,
    count: int,
    name: str | None = None,
    preferred_local_size: int = 64,
) -> WGSLTensorLaneProgram:
    """A compute shader (one invocation per leading-axis element) from a
    lowered tensor program: planned regions inlined, trailing axes unrolled
    inside a lane, broadcasts and trailing-axis reductions resolved to
    component selection and folds.  Feeds are the component-major scalars of
    ``feeds`` (uniform ones are element 0 of their slot); the published
    scalars of ``published`` are the packed output slots, in order.  The
    caller sets the work contract (``fast``: float64 -> float32)."""

    function, lowered_outputs, feeds, published, uniforms, shortfalls = \
        lower_tensor_lane_kernel_calls(module, function_name, outputs, count=count)
    if shortfalls:
        # a half-lowered program would emit plausible WGSL that omits what was
        # refused: say what was refused and publish no shader text at all
        refused = WGSLModule(
            name or function_name, "", False, tuple(shortfalls), None,
            plan_wgsl_launch(int(count), preferred_local_size=preferred_local_size),
        )
        return WGSLTensorLaneProgram(
            refused, function, lowered_outputs, feeds, published, int(count),
        )
    artifact = emit_module(
        IRModule({function_name: function}),
        name=name or function_name,
        outputs={function_name: lowered_outputs},
        count=count,
        preferred_local_size=preferred_local_size,
        packed_outputs=True,
        uniform_args=uniforms,
    )
    return WGSLTensorLaneProgram(
        artifact, function, lowered_outputs, feeds, published, int(count),
    )



#: Schema id of the document written beside a tensor-lane WGSL file.
TENSOR_LANE_ABI_SCHEMA = "turing.wgsl-tensor-lane-abi.v1"


def emit_tensor_lane_abi(
    program: WGSLTensorLaneProgram,
    *,
    function: str,
    formal_names: Mapping[str, int],
    output_names: Sequence[str],
    outputs: Sequence[SSAValue],
    shader: str | None = None,
) -> dict:
    """The ABI document (``turing.wgsl-tensor-lane-abi.v1``) of a complete
    tensor-lane program, derived from ``program`` alone: nothing is spelled by
    hand.

    ``function`` is the source function's name; ``formal_names`` maps its
    formal names to formal value ids (``module.functions[entry].metadata
    ["parameter_names"]``); ``outputs`` are the source output values handed to
    ``emit_tensor_lane_module`` and ``output_names`` their names, in order;
    ``shader`` is the published file name of the WGSL.

    Layout (every float is ``scalar``; ``count`` is baked into the shader, it
    is not a runtime value): a lane-varying feed slot ``s`` of the packed
    ``feeds`` binding holds ``count`` floats at element ``s * count``; the
    value of lane ``i`` is element ``s * count + i`` and its component is the
    row-major flat index into the formal's trailing axes (``shape[1:]``).  A
    uniform slot reads element 0 of its slot only (the component is the
    row-major flat index into the whole ``shape``).  When the program has few
    enough feeds the shader instead binds one buffer per slot
    (``feed_layout`` ``separate``: slot ``s`` is binding ``s``, element ``i``
    / element 0).  Output slot ``s`` is ``count`` floats at element
    ``s * count`` of the ``outputs`` binding."""

    if not program.complete:
        raise WGSLEmissionError(
            "a tensor-lane ABI describes a complete program; shortfalls: "
            + "; ".join(item.format() for item in program.shortfalls)
        )
    layout = program.module.io_layout
    if layout is None or len(layout.outputs) != 1:
        raise WGSLEmissionError("tensor-lane program has no packed output binding")
    feed_bindings = tuple(layout.feeds)
    packed = len(feed_bindings) == 1 and feed_bindings[0].name == "feeds"
    if not packed and len(feed_bindings) != len(program.feeds):
        raise WGSLEmissionError("tensor-lane feed bindings do not match the feed slots")
    if len(program.function.args) != len(program.feeds):
        raise WGSLEmissionError("tensor-lane feed slots do not match the lane formals")
    by_id = {int(identity): str(name) for name, identity in formal_names.items()}
    if len(outputs) != len(output_names):
        raise WGSLEmissionError("one output name per output value")
    out_by_id = {int(value.id): str(name) for value, name in zip(outputs, output_names)}
    count = int(program.count)
    feed_slots = []
    for slot, feed in enumerate(program.feeds):
        if int(feed.formal) not in by_id:
            raise WGSLEmissionError(f"formal %{feed.formal} has no source name")
        binding = feed_bindings[0] if packed else feed_bindings[slot]
        feed_slots.append({
            "slot": slot, "name": by_id[int(feed.formal)], "formal": int(feed.formal),
            "component": int(feed.component), "shape": [int(e) for e in feed.shape],
            "uniform": bool(feed.uniform), "dtype": binding.dtype,
            "binding": int(binding.index),
            "offset_elements": slot * count if packed else 0,
            "length_elements": 1 if feed.uniform else count,
        })
    output_slots = []
    for slot, item in enumerate(program.published):
        if int(item.output) not in out_by_id:
            raise WGSLEmissionError(f"output %{item.output} has no source name")
        output_slots.append({
            "slot": slot, "name": out_by_id[int(item.output)], "output": int(item.output),
            "component": int(item.component), "shape": [int(e) for e in item.shape],
            "dtype": layout.outputs[0].dtype,
            "offset_elements": slot * count, "length_elements": count,
        })
    source = program.source
    return {
        "schema": TENSOR_LANE_ABI_SCHEMA,
        "function": str(function),
        "shader": shader or f"{program.module.name}.wgsl",
        "shader_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "entry": "main",
        "workgroup_size": [int(e) for e in program.module.launch_plan.workgroup_size],
        "count": count,
        "count_is_runtime": False,
        "scalar": layout.outputs[0].dtype,
        "bindings": {
            "group": 0,
            "feed_layout": "packed" if packed else "separate",
            "feeds": {"binding": int(feed_bindings[0].index), "access": "read"} if packed else
                     [{"binding": int(b.index), "access": "read"} for b in feed_bindings],
            "outputs": {"binding": int(layout.outputs[0].index), "access": "read_write"},
        },
        "feed_elements": count * len(program.feeds) if packed else None,
        "output_elements": count * len(program.published),
        "feed_slots": feed_slots,
        "output_slots": output_slots,
    }


# ---------------------------------------------------------------------------
# Multi-dispatch programs: elementwise kernels AND gathers.
#
# A gather reads ANOTHER invocation's element, so it can only read a value an
# earlier dispatch has finished writing.  The program is therefore cut into
# DISPATCHES: instructions are walked in order and a new dispatch starts at
# each gather whose source was produced in the current one.  A bitonic sort
# is exactly such a chain (one dispatch per compare-exchange stage); a binary
# search or a neighbour-contact loop gathers from values that already exist,
# so all of its steps fuse into one dispatch.  Every value that crosses a
# dispatch boundary (or is published) lives in one ARENA, a single storage
# buffer of ``slots * count`` floats, in a slot reused once its last reader's
# dispatch is past; scalars (rank-zero values) are recomputed where used.
# Within one compute pass WebGPU orders the dispatches' storage writes and
# reads, so nothing else synchronises them.
# ---------------------------------------------------------------------------


@dataclass
class WGSLPassProgram:
    """A sequence of compute dispatches over one arena buffer."""

    name: str
    source: str
    complete: bool
    shortfalls: tuple[WGSLShortfall, ...]
    count: int
    entries: tuple[str, ...]            # one entry point per dispatch, in order
    workgroup_size: tuple[int, int, int]
    groups: tuple[int, int, int]
    slots: int                          # arena slots (each ``count`` floats)
    feed_slots: dict[int, int]          # lane formal value id -> slot (element offset lane_base + slot * count)
    output_slots: dict[int, int]        # output value id -> slot
    uniform_feeds: tuple[int, ...]      # formal ids whose value is element 0 of its slot
    backend_identity_decisions: tuple[Any, ...] = ()
    launch_plan: Any = None
    api: Any = None                          # CompiledProgramAPI of the lowered Function, as ``WGSLModule.api``
    uniform_index: dict[int, int] = None     # uniform formal id -> element index in the arena's head
    lane_base: int = 0                       # unused: the uniform head is its own binding
    iota_ids: tuple[int, ...] = ()           # formals the shader derives from its invocation index
    bindings: int = 1                        # lane bindings ``lane0``..; the uniform ``head`` is binding ``bindings``
    slots_per_binding: int = 1               # slot s is in lane binding s // slots_per_binding at element (s % slots_per_binding) * count
    slot_report: tuple = ()                  # (slot, value id, producing op, dispatch defined, dispatch last read): the arena's occupancy
    entry_sources: tuple[str, ...] = ()      # identical dispatch bodies with their shared binding declarations

    @property
    def arena_elements(self) -> int:
        return self.slots * self.count + len(self.uniform_index or ())

    @property
    def dispatches(self) -> int:
        return len(self.entries)


#: the declared target device limit on storage bindings per shader stage (Apple's WebGPU
#: reports 8; the spec guarantees only 8 as well).  The arena's lanes plus its uniform ``head``
#: never exceed it in ANY pass (step, commit, pack), whatever the arena's size.
MAX_STORAGE_BINDINGS_PER_STAGE = 8

#: the most operations a rematerialised lane value may cost per use (counted as a tree)
REMAT_CONE_LIMIT = 96


def emit_tensor_program_passes(
    module: IRModule,
    function_name: str,
    outputs: Sequence[SSAValue],
    *,
    count: int,
    name: str | None = None,
    preferred_local_size: int = 64,
    iota_args: Sequence[int] = (),
    binding_bytes: int = 256 * 1024 * 1024,
    max_storage_bindings: int = MAX_STORAGE_BINDINGS_PER_STAGE,
    max_dispatch_instructions: int | None = None,
    emit_entry_modules: bool = False,
) -> WGSLPassProgram:
    """Compute dispatches for a tensor law in the elementwise + gather kernel-call
    form.  Rank-zero formals are uniforms (element 0 of their slot).  Anything
    the form cannot spell (a reduction, a scatter, a sort kernel) is named as a
    shortfall.  The caller sets the work contract (``fast``: f64 -> f32)."""

    from .backend_identities import apply_backend_identities

    if max_dispatch_instructions is not None and (
        type(max_dispatch_instructions) is not int or max_dispatch_instructions < 1
    ):
        raise ValueError("max_dispatch_instructions must be a positive integer or None")

    function, lowered_outputs, shortfalls = lower_elementwise_kernel_calls(
        module, function_name, outputs, count=count, allow_gather=True,
    )
    extents = dict(function.metadata["extents"])
    identity = apply_backend_identities(
        IRModule({function_name: function}), {function_name: lowered_outputs}, backend="webgpu",
    )
    function = identity.module.functions[function_name]
    lowered_outputs = tuple(identity.outputs[function_name])
    plan = plan_wgsl_launch(count, preferred_local_size=preferred_local_size)
    local_x = plan.workgroup_size[0]
    # lane-extent values: formals with extent > 1, and results with extent > 1
    instrs = [item for block in function.blocks.values() for item in block.instrs]
    formal_ids = [int(v.id) for v in function.args]
    uniform_ids = tuple(i for i in formal_ids if extents.get(i, 1) <= 1)
    lane_ids = {i for i in formal_ids if extents.get(i, 1) > 1}
    for item in instrs:
        if item.res is not None and extents.get(int(item.res.id), 1) > 1:
            lane_ids.add(int(item.res.id))
    formal_set = set(formal_ids)
    iota_set = {int(i) for i in iota_args}
    uniform_index = {i: k for k, i in enumerate(uniform_ids)}
    lane_base = 0
    # ---- cut into dispatches
    seg_of: dict[int, int] = {}              # instr index -> dispatch
    def_seg: dict[int, int] = {i: -1 for i in lane_ids if i in formal_set}
    seg = 0
    segment_size = 0
    for index, item in enumerate(instrs):
        # Bound driver-local SSA growth using the existing dispatch/arena
        # lifetime machinery. This adds a storage boundary, not a different
        # law or a new evaluator. Gather dependencies retain their barriers.
        if max_dispatch_instructions is not None and segment_size >= max_dispatch_instructions:
            seg += 1
            segment_size = 0
        if str(item.op) == "gather":
            source_id = int(item.args[0].id)
            if def_seg.get(source_id, -1) == seg:
                seg += 1
                segment_size = 0
        seg_of[index] = seg
        segment_size += 1
        if item.res is not None and int(item.res.id) in lane_ids:
            def_seg[int(item.res.id)] = seg
    dispatches = seg + 1
    # ---- which lane values cross a dispatch boundary
    last_use: dict[int, int] = {}
    gather_sources: set[int] = set()
    for index, item in enumerate(instrs):
        for argument in item.args:
            a = int(argument.id)
            if a in lane_ids:
                last_use[a] = max(last_use.get(a, -1), seg_of[index])
        if str(item.op) == "gather":
            gather_sources.add(int(item.args[0].id))
    output_ids = [int(v.id) for v in lowered_outputs]
    # REMATERIALISATION.  A lane value computed only from feeds, the iota, uniforms and other such
    # values (no gather in its cone) is a pure function of data that does not change during the program,
    # so a dispatch that needs it recomputes it instead of reading a stored copy: it holds no arena slot
    # (4 bytes per id) across the dispatches between its definition and its uses.  A sort stage's
    # ``partner``/``lower``/``upper`` are exactly this.  Values that are published, or that a gather
    # reads from memory, are stored as before.
    remat: dict[int, Instr] = {}
    cone: dict[int, int] = {}
    for item in instrs:
        if item.res is None:
            continue
        r = int(item.res.id)
        if r not in lane_ids or str(item.op) == "gather" or r in output_ids or r in gather_sources or r in formal_set:
            continue
        size, free = 1, True
        for argument in item.args:
            a = int(argument.id)
            if a in remat:
                size += cone[a]
            elif a in lane_ids and a not in formal_set:
                free = False
                break
        if free and size <= REMAT_CONE_LIMIT:
            remat[r] = item
            cone[r] = size
    slot_of: dict[int, int] = {}
    for i in formal_ids:
        if i in iota_set or i in uniform_index:
            continue                          # the iota is the invocation index; a uniform lives in the head
        slot_of[i] = len(slot_of)
    for i in output_ids:
        if i not in slot_of:
            slot_of[i] = len(slot_of)
    pool: list[list[int]] = []                # [slot, free_after_dispatch]
    next_slot = len(slot_of)
    for index, item in enumerate(instrs):
        if item.res is None:
            continue
        r = int(item.res.id)
        if r not in lane_ids or r in slot_of or r in remat:
            continue
        if last_use.get(r, -1) > seg_of[index] or r in gather_sources:
            for entry in pool:
                if entry[1] < seg_of[index]:
                    entry[1] = last_use.get(r, seg_of[index])
                    slot_of[r] = entry[0]
                    break
            else:
                slot_of[r] = next_slot
                pool.append([next_slot, last_use.get(r, seg_of[index])])
                next_slot += 1
    slots = next_slot
    # The arena is split across storage bindings of at most ``binding_bytes`` each, so no single
    # buffer limit caps the total, and the lane extent need not be a power of two or padded:
    # slot s is in ``lane{s // spb}`` at element (s % spb) * count.
    # Many logical slots are STACKED in one physical binding; a binding is split only where it would
    # exceed ``binding_bytes`` (the device's binding-size limit), and never into more lanes than the
    # declared budget leaves beside the ``head`` (the binding is then larger, and the runtime refuses
    # a device whose maxStorageBufferBindingSize cannot hold it, with the reason on screen).
    lane_budget = int(max_storage_bindings) - 1
    if lane_budget < 1:
        raise ValueError(f"max_storage_bindings={max_storage_bindings} leaves no lane beside the uniform head")
    spb = max(1, int(binding_bytes) // (4 * int(count)), -(-slots // lane_budget))
    bindings = -(-slots // spb)
    if bindings + 1 > int(max_storage_bindings):
        raise ValueError(f"arena needs {bindings + 1} storage bindings per stage; the declared target allows {max_storage_bindings}")

    ops_of = {int(item.res.id): str(item.op) for item in instrs if item.res is not None}
    report = tuple(sorted(
        (slot_of[v], v, ops_of.get(v, "formal"), def_seg.get(v, -1), last_use.get(v, -1)) for v in slot_of))

    def ref(slot: int) -> tuple[str, int]:
        return f"lane{slot // spb}", (slot % spb) * int(count)
    # ---- emit the dispatches
    scalar_defs: dict[int, Instr] = {}
    for item in instrs:
        if item.res is not None and int(item.res.id) not in lane_ids:
            scalar_defs[int(item.res.id)] = item
    entries: list[str] = []
    bodies: list[str] = []
    all_shortfalls: list[WGSLShortfall] = list(shortfalls)
    n = int(count)
    for s in range(dispatches):
        emitter = _FunctionEmitter(
            function, outputs=(), loop_records=(), store_outputs=False,
            invocation_count=n, gather_slots=slot_of, gather_base=lane_base, gather_iota=iota_set,
            gather_refs={v: ref(sl) for v, sl in slot_of.items()},
        )
        local = [(index, item) for index, item in enumerate(instrs)
                 if seg_of[index] == s and not (item.res is not None and int(item.res.id) in remat)]
        defined_here = {int(item.res.id) for _i, item in local if item.res is not None}
        emitted_scalars: set[int] = set()

        def need(value: SSAValue, emitter=emitter, defined_here=defined_here, emitted_scalars=emitted_scalars) -> None:
            v = int(value.id)
            if v in emitter.declared:
                return
            if v in remat:
                for argument in remat[v].args:
                    need(argument)
                emitter.emit_assignment(remat[v], "  ")
                emitter.declared.add(v)
                return
            if v in lane_ids:
                if v in defined_here:
                    return
                dtype = emitter.dtype(value) or "f32"
                if v in iota_set:
                    emitter.lines.append(f"  let v_{v}: {dtype} = f32(i);")
                else:
                    var, base = ref(slot_of[v])
                    emitter.lines.append(f"  let v_{v}: {dtype} = {var}[{base}u + i];")
                emitter.declared.add(v)
                return
            if v in formal_set:
                dtype = emitter.dtype(value) or "f32"
                emitter.lines.append(f"  let v_{v}: {dtype} = head[{uniform_index[v]}u];")
                emitter.declared.add(v)
                return
            definition = scalar_defs.get(v)
            if definition is None:
                emitter.fail("operand", f"value %{v} has no definition")
                return
            for argument in definition.args:
                need(argument)
            emitter.emit_assignment(definition, "  ")
            emitter.declared.add(v)

        for _index, item in local:
            for argument in item.args:
                need(argument)
            emitter.emit_assignment(item, "  ")
            if item.res is not None:
                emitter.declared.add(int(item.res.id))
        for _index, item in local:
            if item.res is None:
                continue
            r = int(item.res.id)
            if r in lane_ids and r in slot_of and (r in output_ids or last_use.get(r, -1) > s or r in gather_sources):
                var, base = ref(slot_of[r])
                emitter.lines.append(f"  {var}[{base}u + i] = v_{r};")
        all_shortfalls.extend(emitter.shortfalls)
        entry = f"p{s}"
        entries.append(entry)
        bodies.append("\n".join([
            f"@compute @workgroup_size({local_x}, 1, 1)",
            f"fn {entry}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {{",
            f"  let i: u32 = gid.x + gid.y * grid.x * {local_x}u;",
            f"  if (i >= {n}u) {{ return; }}",
            *emitter.lines,
            "}",
            "",
        ]))
    declarations = [f"@group(0) @binding({b}) var<storage, read_write> lane{b}: array<f32>;" for b in range(bindings)]
    declarations.append(f"@group(0) @binding({bindings}) var<storage, read_write> head: array<f32>;")
    source = "\n".join([*declarations, "", *bodies])
    # a 2D grid keeps each dimension under the device's workgroup limit (65535 by default)
    total_groups = -(-n // local_x)
    group_x = min(total_groups, 16384)
    groups = (group_x, -(-total_groups // group_x), 1)
    from .compiled_program_api import CompiledProgramAPI, EntryPoint

    api = CompiledProgramAPI(
        module=name or function_name,
        language="wgsl",
        entry=entries[0],
        entry_points=tuple(EntryPoint(entry, entry, "numerical") for entry in entries),
        metadata={
            "execution_model": "compute",
            "storage": "WebGPU storage buffers",
            "workgroup_size": plan.workgroup_size,
            "dispatch_workgroups": groups,
            "deployment": plan.deployment.as_record(),
            "backend_identities": [d.as_record() for d in identity.decisions],
            "count": n,
            "dispatches": len(entries),
            "max_dispatch_instructions": max_dispatch_instructions,
            "slots": slots,
            "bindings": bindings,
            "slots_per_binding": spb,
            # the formals in order, as the single-kernel module states them
            "feed_span": [int(value.id) for value in function.args],
            "uniform_feeds": sorted(int(i) for i in uniform_ids),
            "feed_slots": {int(i): int(slot_of[i]) for i in formal_ids if i in slot_of},
            "output_span": [int(i) for i in output_ids],
            "output_slots": {int(i): int(slot_of[i]) for i in output_ids},
        },
    )
    return WGSLPassProgram(
        name or function_name, source, not all_shortfalls, tuple(dict.fromkeys(all_shortfalls)), n,
        tuple(entries), (local_x, 1, 1), groups, slots,
        {i: slot_of[i] for i in formal_ids if i in slot_of}, {i: slot_of[i] for i in output_ids}, uniform_ids,
        identity.decisions, plan, api, uniform_index, lane_base, tuple(sorted(iota_set & formal_set)),
        bindings, spb,
        slot_report=report,
        entry_sources=tuple("\n".join([*declarations,"",body]) for body in bodies) if emit_entry_modules else (),
    )

class _CFGFunctionEmitter(_FunctionEmitter):
    """Existing scalar expressions plus exact CFG dispatch and typed storage."""
    def emit_assignment(self, instr, indent):
        op = str(instr.op)
        args = [self.operand(v) for v in instr.args]
        result = instr.res
        if op == 'GetElementPtr':
            if len(args) != 2 or instr.args[0].id not in self.storage_roots:
                self.fail(op, 'CFG address requires a declared typed array root'); return
            self.lines.append(f'{indent}index_{result.id} = u32({args[1]});')
            self.aliases[result.id] = f'{args[0]}[index_{result.id}]'
        elif op == 'Store':
            if len(args) != 2 or instr.args[1].id not in self.aliases:
                self.fail(op, 'CFG store has no declared address'); return
            self.lines.append(f'{indent}{args[1]} = {args[0]};')
        elif op == 'Cast':
            self.lines.append(f'{indent}{_name(result)} = {self.dtype(result)}({args[0]});')
        elif op == 'Const' and 'values' in instr.attributes:
            values = instr.attributes['values']; dtype = self.dtype(result)
            if tuple(result.shape) != (len(values),):
                self.fail(op, 'Local array has no exact flat layout'); return
            self.lines.append(f'{indent}{_name(result)} = array<{dtype}, {len(values)}>(' + ', '.join(_literal(v,dtype) for v in values) + ');')
        else:
            super().emit_assignment(instr, indent)


def emit_cfg_module(module, *, name, count, shared_args=(), preferred_local_size=64):
    """Emit an inlined source CFG, one complete invocation per GPU work item.

    Uses the same typed SSA operations as ordinary WGSL emission. CFG edges
    carry simultaneous Phi copies. No source-function names or traversal laws
    are recognized here. Geometry spans are shared, per-item scalars packed by
    dtype, and a runtime count is provided in the controls buffer at slot zero.
    """
    from .identity_concordance import CorrelationTable
    from .ir_identities import precision_backend_shortfalls
    from .shader_stages import COMPUTE, BufferBinding, ShaderIOLayout
    from .shader_component_abi import component_abi_from_layout
    from .compiled_program_api import CompiledProgramAPI, EntryPoint
    if CorrelationTable.build(module).findings(module):
        raise WGSLEmissionError('CFG module has unresolved identity findings')
    if precision_backend_shortfalls(module,'webgpu'):
        raise WGSLEmissionError('WebGPU cannot honor module precision obligations')
    f=module.functions[name]; shared=set(shared_args)
    if not shared <= {v.id for v in f.args}: raise ValueError('Unknown shared formal')
    returns=[i.args for b in f.blocks.values() for i in b.instrs if str(i.op)=='Ret']
    if len(returns)!=1: raise WGSLEmissionError('CFG emission requires one declared exit')
    outputs=returns[0]; launch=plan_wgsl_launch(count,preferred_local_size=preferred_local_size)
    emitter=_CFGFunctionEmitter(f,outputs=outputs,loop_records=())
    emitter.storage_roots=set(); bindings=[]; feed_bindings=[]; output_bindings=[]; layout=[]
    # Dynamic dispatch bound is separate from the fixed per-column capacity.
    bindings.append('@group(0) @binding(0) var<storage, read> controls: array<u32>;')
    feed_bindings.append(BufferBinding('controls','feed','u32',0,value_id=None))
    layout.append({'binding':0,'name':'controls','dtype':'uint32','role':'count','elements':1})
    grouped={}; spans=[]; uniforms=[]
    for v in f.args:
        dtype=emitter.dtype(v)
        if dtype not in {'f32','i32','u32'}: raise WGSLEmissionError('CFG formal requires a supported storage scalar')
        if v.shape:
            if v.id not in shared or len(v.shape)!=1: raise WGSLEmissionError('CFG spans must be flat shared arguments')
            spans.append(v)
        elif v.id in shared: uniforms.append(v)
        else: grouped.setdefault(dtype,[]).append(v)
    initial=[]
    for dtype,values in grouped.items():
        binding=len(bindings);buf=f'items_{binding}'
        bindings.append(f'@group(0) @binding({binding}) var<storage, read> {buf}: array<{dtype}>;')
        feed_bindings.append(BufferBinding(buf,'feed',dtype,binding,value_id=None))
        layout.append({'binding':binding,'name':buf,'dtype':{'f32':'float32','i32':'int32','u32':'uint32'}[dtype],'role':'items','value_ids':[v.id for v in values],'capacity':count})
        for offset,v in enumerate(values): initial.append(f'  {_name(v)} = {buf}[{offset*count}u + linear_index];')
    for v in [*uniforms,*spans]:
        dtype=emitter.dtype(v);binding=len(bindings);buf=f'feed_{v.id}'
        bindings.append(f'@group(0) @binding({binding}) var<storage, read> {buf}: array<{dtype}>;')
        feed_bindings.append(BufferBinding(buf,'feed',dtype,binding,value_id=v.id))
        layout.append({'binding':binding,'name':buf,'dtype':{'f32':'float32','i32':'int32','u32':'uint32'}[dtype],'role':'span' if v.shape else 'uniform','value_id':v.id,'elements':v.shape[0] if v.shape else 1})
        if v.shape: emitter.aliases[v.id]=buf;emitter.storage_roots.add(v.id)
        else: initial.append(f'  {_name(v)} = {buf}[0u];')
    for j,v in enumerate(outputs):
        dtype=emitter.dtype(v);dtype='u32' if dtype=='bool' else dtype;binding=len(bindings);buf=f'output_{j}'
        bindings.append(f'@group(0) @binding({binding}) var<storage, read_write> {buf}: array<{dtype}>;')
        output_bindings.append(BufferBinding(buf,'output',dtype,binding,value_id=v.id))
        layout.append({'binding':binding,'name':buf,'dtype':{'f32':'float32','i32':'int32','u32':'uint32'}[dtype],'role':'output','value_id':v.id,'elements':count})
    if len(bindings)>8: raise WGSLEmissionError('CFG bindings exceed WebGPU guaranteed eight storage slots')
    values={v.id:v for v in f.args}
    values.update({i.res.id:i.res for b in f.blocks.values() for i in b.instrs if i.res is not None})
    declarations=[]
    for v in values.values():
        if v.id in emitter.aliases: continue
        if str(v.dtype)=='ptr': declarations.append(f'  var index_{v.id}: u32;');continue
        dtype=emitter.dtype(v)
        if dtype is None: continue
        if v.shape:
            if len(v.shape)!=1: raise WGSLEmissionError('Local storage must be a flat array')
            dtype=f'array<{dtype}, {v.shape[0]}>';emitter.storage_roots.add(v.id)
        declarations.append(f'  var {_name(v)}: {dtype};');emitter.declared.add(v.id)
    labels={label:i for i,label in enumerate(f.blocks)}
    def edge(source,target,indent):
        if target not in labels: raise WGSLEmissionError('CFG branch target absent')
        phis=[i for i in f.blocks[target].instrs if str(i.op)=='Phi']
        for phi in phis:
            incoming=tuple(phi.attributes.get('incoming_blocks',()))
            if source not in incoming: raise WGSLEmissionError('CFG phi lacks predecessor')
            value=phi.args[incoming.index(source)]
            emitter.lines.append(f'{indent}let edge_{phi.res.id} = {emitter.operand(value)};')
        for phi in phis: emitter.lines.append(f'{indent}{_name(phi.res)} = edge_{phi.res.id};')
        emitter.lines.append(f'{indent}pc = {labels[target]}u;')
    emitter.lines=['  var pc: u32 = 0u;','  loop {','    switch pc {']
    for label,block in f.blocks.items():
        emitter.lines.append(f'      case {labels[label]}u: {{')
        for instruction in block.instrs:
            op=str(instruction.op)
            if op=='Phi':continue
            if op=='Br': edge(label,instruction.attributes['target'],'        ');emitter.lines.append('        continue;')
            elif op=='CondBr':
                emitter.lines.append(f'        if ({emitter.operand(instruction.args[0])}) {{');edge(label,instruction.attributes['true_target'],'          ')
                emitter.lines.append('        } else {');edge(label,instruction.attributes['false_target'],'          ')
                emitter.lines.extend(['        }','        continue;'])
            elif op=='Ret':
                for j,v in enumerate(instruction.args):
                    expression=emitter.operand(v)
                    if emitter.dtype(v)=='bool':expression=f'select(0u, 1u, {expression})'
                    emitter.lines.append(f'        output_{j}[linear_index] = {expression};')
                emitter.lines.append('        return;')
            else: emitter.emit_assignment(instruction,'        ')
        emitter.lines.append('      }')
    emitter.lines.extend(['      default: { return; }','    }','  }'])
    local=launch.workgroup_size
    source='\n'.join([*bindings,f'@compute @workgroup_size({local[0]}, {local[1]}, {local[2]})',
        'fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {',f'  let linear_index = gid.x + gid.y * grid.x * {local[0]}u + gid.z * grid.x * grid.y * {local[0]*local[1]}u;',
        f'  if (linear_index >= controls[0u] || linear_index >= {count}u) {{ return; }}',*declarations,*initial,*emitter.lines,'}',''])
    io=ShaderIOLayout(COMPUTE.name,feeds=tuple(feed_bindings),outputs=tuple(output_bindings))
    abi=component_abi_from_layout(name,'wgsl',io,decorations={'execution_model':'compute','workgroup_size':local})
    api=CompiledProgramAPI(module=name,language='wgsl',entry='main',entry_points=(EntryPoint('main','main','numerical'),),metadata={'count':count,'workgroup_size':local,'bindings':layout,'io_layout':io.to_mapping(),'execution_model':'compute','cfg_dispatch':True})
    result=WGSLModule(name,source,not emitter.shortfalls,tuple(emitter.shortfalls),api,launch,io,abi)
    if result.complete:
        from .concordance_declarations import Backend,ArtifactPart,EMISSION_WGSL,VALUE_WITHOUT_IDENTITY_CELL
        from .emission_concordance import emission_book,post_artifact_part,value_cell
        book=emission_book(module,'emit_cfg_module')
        post_artifact_part(book,name,Backend.WGSL,ArtifactPart.MODULE_TEXT,data=source,sources=tuple(value_cell(book,f,v.id) for v in values.values()),reason=VALUE_WITHOUT_IDENTITY_CELL,stage=EMISSION_WGSL,module=module,what='emit_cfg_module')
    return result
