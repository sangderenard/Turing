"""Repository-SSA precision cores as desktop-GLSL compute shaders.

This lane takes the module shape the microprecision benchmark builds -- a
five-block counted loop (the wrapper) calling a straight-line planned region
once per element -- and emits ONE compute shader in which each invocation IS
one loop iteration.  The wrapper's Phi/Lt/CondBr/Add loop machinery is not
translated at all: ``gl_GlobalInvocationID.x`` replaces the induction
variable, and the wrapper's count formal becomes the bounds guard.  Nothing
else of the wrapper survives, which is correct because nothing else of the
wrapper does arithmetic.

What makes this lane's row in the benchmark honest rather than decorative is
the precision contract:

* Limb data stays float64 end to end.  Every array formal becomes a std430
  SSBO of ``double``; there is no float32 narrowing anywhere, unlike the
  elementwise GLSL tensor backend, whose float32 staging is a documented
  contract of a different lane.
* Every temporary produced by an instruction carrying
  ``attributes["precision_section"] == True`` is declared ``precise``.  GLSL's
  ``precise`` qualifier is the shading-language spelling of SECTION_ISOLATION:
  it forbids the compiler from reassociating, distributing, or contracting
  the expressions that feed the variable, so an error-free-transformation
  residual cannot be optimised into exactly zero behind the author's back.
* ``Fma`` becomes the builtin ``fma()`` assigned into a ``precise`` variable.
  The GLSL 4.30 specification says fma() consumed by a precise variable is
  treated as a single operation, which is precisely (sic) the single-rounding
  obligation the precision pipeline records on those instructions.

The scalar feeds (the element count and the float64 coefficients) travel in
one dedicated std430 SSBO rather than uniforms, because PyOpenGL does not
reliably expose ``glUniform1d`` and a double cannot be smuggled through a
float uniform without a rounding the whole lane exists to avoid.  The layout
is documented on :class:`GLSLComputeArtifact`.

Refusals follow the house pattern of ``ssa_c_backend``: an operation this
emitter cannot spell is a recorded shortfall on the artifact, never a silent
substitution, and ``precision_backend_shortfalls`` is consulted up front so
the capability table's claim that GLSL can honour the obligations stays a
checked fact rather than an assumption.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..transmogrifier.ssa import Function, IRModule


def _settled_dtype(dtype, value_id, record):
    """Return a dtype the pipeline settled, or refuse by name."""

    if dtype is None or str(dtype) == "":
        raise ValueError(
            f"backend: value {value_id} has no settled dtype; missing "
            f"record: {record}"
        )
    return dtype


@dataclass(frozen=True, slots=True)
class GLSLComputeShortfall:
    """One operation this emitter refused, and why. Mirrors CEmissionShortfall."""

    operation: str
    reason: str


#: Integer-ish SSA dtypes. Index arithmetic uses GLSL ``int``: the indices
#: here multiply a loop counter against a limb stride, which for any real
#: dispatch fits 32 bits with room to spare, and 64-bit integers would drag
#: in GL_ARB_gpu_shader_int64, which is far less widely supported than fp64.
_INT_DTYPES = {"int", "int32", "i32", "int64", "i64", "long", "bool", "i1"}


def _is_int(dtype: Any) -> bool:
    return str(dtype or "").casefold() in _INT_DTYPES


def _double_literal(value: float) -> str:
    """A GLSL double literal that parses back to exactly ``value``.

    GLSL has no C99 hex-float literals, but Python's ``repr`` of a float is
    the shortest decimal that round-trips through binary64, and a conforming
    GLSL compiler converts a double literal to the nearest binary64 -- so the
    decimal spelling is exact. The ``lf`` suffix is what makes the literal a
    double instead of a float; without it the constant would round to
    float32 before the arithmetic ever ran.
    """

    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"non-finite constant {value!r} has no GLSL literal")
    return repr(float(value)) + "lf"


@dataclass(slots=True)
class GLSLComputeExecution:
    """Allocated GPU buffers plus host mirrors, ready to dispatch.

    ``buffers`` maps SSA value id -> the float64 numpy array mirroring that
    SSBO; after ``run()`` the arrays for written (output) buffers hold the
    GPU results, which is the whole read-side contract the benchmark uses.
    """

    artifact: "GLSLComputeArtifact"
    buffers: dict[int, Any]
    _buffer_names: dict[int, int] = field(default_factory=dict, repr=False)
    _scalar_name: int = 0
    _count: int = 0

    def run(self) -> "GLSLComputeExecution":
        """One dispatch, a full GPU sync, then output readback.

        The ``glFinish`` before the readback is deliberate timing honesty: a
        dispatch call alone returns as soon as the command is queued, so a
        run() that stopped there would time the driver's queueing, not the
        kernel. Finishing first makes run()'s wall time GPU-complete time,
        and the readback that follows is then a plain synchronous copy.
        """

        from OpenGL import GL

        artifact = self.artifact
        GL.glUseProgram(artifact._ensure_program())
        for binding, value_id in enumerate(artifact.buffer_order):
            GL.glBindBufferBase(
                GL.GL_SHADER_STORAGE_BUFFER, binding,
                self._buffer_names[int(value_id)],
            )
        GL.glBindBufferBase(
            GL.GL_SHADER_STORAGE_BUFFER, len(artifact.buffer_order),
            self._scalar_name,
        )
        groups = max(1, (self._count + artifact.local_size - 1)
                     // artifact.local_size)
        GL.glDispatchCompute(groups, 1, 1)
        GL.glMemoryBarrier(
            GL.GL_SHADER_STORAGE_BARRIER_BIT | GL.GL_BUFFER_UPDATE_BARRIER_BIT
        )
        GL.glFinish()
        for value_id in artifact.written_buffers:
            held = self.buffers[int(value_id)]
            GL.glBindBuffer(
                GL.GL_SHADER_STORAGE_BUFFER, self._buffer_names[int(value_id)]
            )
            GL.glGetBufferSubData(
                GL.GL_SHADER_STORAGE_BUFFER, 0, held.nbytes,
                held.ctypes.data_as(ctypes.c_void_p),
            )
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        return self

    def close(self) -> None:
        """Release the GL buffers. Safe to call more than once."""

        if not self._buffer_names and not self._scalar_name:
            return
        try:
            from OpenGL import GL

            names = list(self._buffer_names.values())
            if self._scalar_name:
                names.append(self._scalar_name)
            for name in names:
                GL.glDeleteBuffers(1, [int(name)])
        except Exception:
            pass  # context teardown races during shutdown are not errors
        self._buffer_names = {}
        self._scalar_name = 0


@dataclass(slots=True)
class GLSLComputeArtifact:
    """One precision-core module emitted as one desktop compute shader.

    Buffer ABI
    ----------
    ``buffer_order`` lists the SSA value ids of the ARRAY formals, and the
    position of an id in the tuple IS its SSBO binding point.  Each such
    SSBO is a bare ``double data[]`` in std430, fed with the float64 numpy
    bytes of the corresponding feed.

    Scalars SSBO layout (binding ``len(buffer_order)``), std430::

        uint   element_count;   // byte offset 0 -- the wrapper's count formal
        uint   _pad0;           // byte offset 4 -- pads the doubles to 8
        double scalars[];       // byte offset 8 -- one double per remaining
                                //   entry of scalar_order, in order

    ``scalar_order`` starts with the count's value id and then names, in
    layout order, the value id behind each element of ``scalars[]``.  The
    count travels as a uint because it guards the dispatch; every other
    scalar is a float64 coefficient and stays a double.  When the count is
    baked (``baked_count``) the block has no header: ``scalars[]`` starts at
    byte 0 and ``scalar_order`` holds only coefficients.

    ``component_abi``, ``deployment()`` and ``write()`` publish this layout
    as a ``turing.shader-component.v1`` record and a deployable product
    (``shader_deployment.precision_compute_deployment``).
    """

    name: str
    source: str
    buffer_order: tuple[int, ...]
    scalar_order: tuple[int, ...]
    shortfalls: tuple[GLSLComputeShortfall, ...]
    #: True when any emitted instruction belonged to a precision section --
    #: i.e. when the shader actually contains ``precise`` declarations and
    #: the claim in the module docstring is being exercised, not just made.
    precision_sections: bool = False
    #: Array formals whose SSBOs the shader stores into; these are what
    #: ``run()`` reads back into the host mirrors after the dispatch.
    written_buffers: tuple[int, ...] = ()
    #: The element count as a COMPILE-TIME literal, when the kernel was
    #: built with its trip count baked in. A tiling deployment wants
    #: exactly this: the workgroup count is then known at emission, the
    #: guard folds away, and no feed carries a size the code already
    #: knows. ``None`` means the count arrives at run time, in the
    #: scalars block, as the first entry of ``scalar_order``.
    baked_count: int | None = None
    local_size: int = 64
    _program: Any = field(default=None, repr=False)

    @property
    def complete(self) -> bool:
        return not self.shortfalls

    @property
    def coefficient_order(self) -> tuple[int, ...]:
        """The value ids behind ``scalars[]``, in layout order."""

        return (
            tuple(self.scalar_order) if self.baked_count is not None
            else tuple(self.scalar_order[1:])
        )

    @property
    def component_abi(self):
        """The logical ports: read buffers and coefficients, then written buffers.

        A written buffer is declared without ``readonly`` and is an output.
        Each coefficient is a feed carried in the scalars block, so its
        ``backend_binding`` is that block's binding. The element count is a
        launch control, not a port.
        """

        from .shader_component_abi import (
            ComponentPort,
            ComponentSentinels,
            ShaderComponentABI,
        )

        written = {int(value_id) for value_id in self.written_buffers}
        scalar_binding = len(self.buffer_order)
        rows = [
            (f"buffer_{slot}", "feed", "f64", int(value_id), slot)
            for slot, value_id in enumerate(self.buffer_order)
            if int(value_id) not in written
        ]
        rows += [
            (f"scalar_{index}", "feed", "f64", int(value_id), scalar_binding)
            for index, value_id in enumerate(self.coefficient_order)
        ]
        rows += [
            (f"buffer_{slot}", "output", "f64", int(value_id), slot)
            for slot, value_id in enumerate(self.buffer_order)
            if int(value_id) in written
        ]
        ports = tuple(
            ComponentPort(
                slot=index, name=name, role=role, dtype=dtype,
                value_id=value_id, backend_binding=binding,
                transport="storage-buffer",
            )
            for index, (name, role, dtype, value_id, binding) in enumerate(rows)
        )
        return ShaderComponentABI(
            component_id=self.name,
            language="glsl-430",
            stage="compute",
            entrypoint="main",
            ports=ports,
            sentinels=ComponentSentinels.for_ports(len(ports)),
            decorations={
                "execution_model": "compute",
                "workgroup_size": (int(self.local_size), 1, 1),
                "scalar_binding": scalar_binding,
                "precision_sections": bool(self.precision_sections),
            },
        )

    def deployment(self):
        from .shader_deployment import precision_compute_deployment
        return precision_compute_deployment(self)

    def write(self, directory: Any):
        """Publish source, API sidecar, request manifest and digests."""

        from .compiled_program_api import CompiledProgramAPI, EntryPoint
        from .shader_deployment import publish_shader_source

        if not self.complete:
            raise ValueError(
                "GLSL compute artifact has emission shortfalls and no source "
                "to publish: " + "; ".join(
                    f"{item.operation}: {item.reason}" for item in self.shortfalls[:8]
                )
            )
        api = CompiledProgramAPI(
            module=self.name,
            language="glsl-430",
            entry="main",
            entry_points=(EntryPoint("main", "main", "numerical"),),
            metadata={
                "stage": "compute",
                "component_abi": self.component_abi.to_mapping(),
            },
        )
        return publish_shader_source(
            directory, name=self.name, source=self.source, suffix=".comp",
            api=api, deployment=self.deployment(),
        ).source_path

    def _ensure_program(self) -> int:
        """Compile and link the shader once; reuse the program afterwards.

        The caller is responsible for having a current 4.3+ context (that is
        ``prepare_execution``'s job); this only turns source into a program
        and raises with the driver's own info log on failure, because a
        truncated or paraphrased log is useless against a 1200-line shader.
        """

        if self._program is not None:
            return int(self._program)
        from OpenGL import GL

        shader = GL.glCreateShader(GL.GL_COMPUTE_SHADER)
        GL.glShaderSource(shader, self.source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(shader)
            GL.glDeleteShader(shader)
            if isinstance(log, bytes):
                log = log.decode("utf-8", "replace")
            raise RuntimeError(
                f"GLSL compute shader for {self.name!r} failed to compile:\n"
                + str(log)
            )
        program = GL.glCreateProgram()
        GL.glAttachShader(program, shader)
        GL.glLinkProgram(program)
        GL.glDeleteShader(shader)
        if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(program)
            GL.glDeleteProgram(program)
            if isinstance(log, bytes):
                log = log.decode("utf-8", "replace")
            raise RuntimeError(
                f"GLSL compute program for {self.name!r} failed to link:\n"
                + str(log)
            )
        self._program = int(program)
        return self._program

    def prepare_execution(
        self, feeds: Mapping[int, Any]
    ) -> GLSLComputeExecution:
        """Allocate GPU buffers from real feed values and bind the program.

        Mirrors the C module lane's ``prepare_execution``: buffer sizes come
        from the feeds, not from declared shapes, because a region formal's
        declared shape is ``()`` whether it is a scalar or the base of a
        million-element array.  Acquiring the context happens here, not at
        import, so merely emitting a shader never opens a window.
        """

        import numpy as np
        from src.common.tensors.accelerator_backends.gl_context import (
            require_gl_context,
        )

        if not self.complete:
            raise ValueError(
                "GLSL compute artifact has emission shortfalls: "
                + "; ".join(
                    f"{item.operation}: {item.reason}"
                    for item in self.shortfalls[:8]
                )
            )
        require_gl_context(min_version=(4, 3))
        from OpenGL import GL

        self._ensure_program()

        buffers: dict[int, Any] = {}
        buffer_names: dict[int, int] = {}
        for value_id in self.buffer_order:
            fed = feeds.get(int(value_id))
            held = np.ascontiguousarray(
                np.atleast_1d(np.asarray(0.0 if fed is None else fed)),
                dtype=np.float64,
            )
            buffers[int(value_id)] = held
            name = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, name)
            GL.glBufferData(
                GL.GL_SHADER_STORAGE_BUFFER, held.nbytes, held,
                GL.GL_DYNAMIC_COPY,
            )
            buffer_names[int(value_id)] = name

        # Scalars are ALSO published in ``buffers``, keyed by their value
        # id, even though they live in the packed block rather than an
        # SSBO of their own. The shared execution face promises that a
        # value fed by id can be read back by that id, and a reader
        # checking every declared parameter -- which is what the kernel
        # bank's verification does -- must not fault on a coefficient
        # merely because this lane packs it differently.
        for value_id in self.scalar_order:
            fed = feeds.get(int(value_id))
            if fed is None:
                continue
            buffers.setdefault(int(value_id), np.ascontiguousarray(
                np.atleast_1d(np.asarray(fed)), dtype=np.float64,
            ))

        # The scalars block: pack exactly the layout the artifact documents.
        # The count is uint32 at offset 0, four bytes of padding align the
        # doubles to their std430 base alignment of 8, then one double per
        # remaining scalar_order entry in order. Missing coefficient feeds
        # become 0.0, which is the exact-zero appended-limb convention the
        # feed builders already use.
        if self.baked_count is not None:
            count = int(self.baked_count)
        else:
            count_id = int(self.scalar_order[0])
            count = int(np.asarray(feeds[count_id]).reshape(-1)[0])
        # When the count is baked the shader declares no count field, so
        # the block must not carry one either -- the doubles start at
        # offset zero and every std430 offset downstream shifts with them.
        scalar_values = (
            self.scalar_order if self.baked_count is not None
            else self.scalar_order[1:]
        )
        coefficients = np.asarray(
            [
                float(np.asarray(feeds.get(int(value_id), 0.0)).reshape(-1)[0])
                for value_id in scalar_values
            ],
            dtype=np.float64,
        )
        if self.baked_count is None:
            header = np.zeros(2, dtype=np.uint32)
            header[0] = count
            block = header.tobytes() + coefficients.tobytes()
        else:
            block = coefficients.tobytes()
        scalar_name = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, scalar_name)
        GL.glBufferData(
            GL.GL_SHADER_STORAGE_BUFFER, len(block), block, GL.GL_STATIC_DRAW,
        )
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

        return GLSLComputeExecution(
            artifact=self,
            buffers=buffers,
            _buffer_names=buffer_names,
            _scalar_name=scalar_name,
            _count=count,
        )


def _find_region_call(wrapper: Function, module: IRModule):
    """The wrapper's one Call into a function this module defines, or None."""

    for block in wrapper.blocks.values():
        for instruction in block.instrs:
            if str(instruction.op) in ("Call", "call"):
                callee = str(instruction.attributes.get("callee") or "")
                if callee in module.functions:
                    return instruction, callee
    return None


def emit_ssa_scalar_to_glsl_compute(
    function: Function, *, name: str | None = None, local_size: int = 64,
    feed_reads: Mapping[int, str] | None = None,
    control_fields: tuple[str, ...] = (),
) -> str:
    """Emit a straight-line f64 scalar SSA function as one element per lane.

    Feed, output and control bindings match the deployable SPIR-V scalar ABI.
    This is a direct SSA lowering: no SPIR-V to GLSL decompilation occurs.
    Unsupported instructions refuse emission rather than changing the law.
    """
    from .runtime_indexed_shader import indexed_glsl_source, runtime_indexed_plan
    returned = tuple(arg for block in function.blocks.values() for instruction in block.instrs
                     if instruction.op == "Ret" for arg in instruction.args)
    indexed = runtime_indexed_plan(function, returned)
    if indexed is not None:
        if feed_reads or control_fields or local_size < 1:
            raise ValueError("runtime indexed GLSL requires its recorded port and control layout")
        return indexed_glsl_source(function, returned[0], indexed, local_size)
    if set(function.blocks) != {"entry"} or local_size < 1:
        raise ValueError("direct scalar GLSL requires one straight-line entry block")
    feed_reads = dict(feed_reads or {})
    if any(slot < 0 or slot >= len(function.args) for slot in feed_reads):
        raise ValueError("direct scalar GLSL feed read names an absent slot")
    lines = ["#version 450", "#extension GL_ARB_gpu_shader_fp64 : require",
             f"// {name or function.name}: direct repository SSA scalar lowering",
             f"layout(local_size_x = {local_size}, local_size_y = 1, local_size_z = 1) in;"]
    for slot, argument in enumerate(function.args):
        if str(argument.dtype) != "float64" or tuple(argument.shape or ()):
            raise ValueError(f"scalar GLSL feed %{argument.id} is not f64 scalar")
        lines.append(
            f"layout(set = 0, binding = {slot}, std430) readonly buffer Feed{slot} "
            f"{{ double data[]; }} feed{slot};")
    returned = [item for item in function.blocks["entry"].instrs
                if str(item.op) == "Ret"]
    if len(returned) != 1 or not returned[0].args:
        raise ValueError("scalar GLSL requires one return with outputs")
    results = returned[0].args
    for slot, result in enumerate(results):
        if str(result.dtype) != "float64" or tuple(result.shape or ()):
            raise ValueError(f"scalar GLSL output %{result.id} is not f64 scalar")
        binding = len(function.args) + slot
        lines.append(
            f"layout(set = 0, binding = {binding}, std430) writeonly buffer Output{slot} "
            f"{{ double data[]; }} output{slot};")
    fields = " ".join(("uint element_count;", *control_fields))
    lines.append(
        f"layout(set = 0, binding = {len(function.args) + len(results)}, std430) "
        f"readonly buffer Control {{ {fields} }} control;")
    lines.extend(("void main() {", "    uint element = gl_GlobalInvocationID.x;",
                  "    if (element >= control.element_count) return;"))
    known = {int(argument.id) for argument in function.args}
    for slot, argument in enumerate(function.args):
        source = feed_reads.get(slot, f"feed{slot}.data[element]")
        lines.append(f"    precise double t{argument.id} = {source};")
    for instruction in function.blocks["entry"].instrs:
        op = str(instruction.op)
        if op == "Ret":
            continue
        if instruction.res is None or str(instruction.res.dtype) != "float64":
            raise ValueError(f"scalar GLSL cannot lower {op} without f64 result")
        result_id = int(instruction.res.id)
        if op == "Const":
            held = instruction.attributes.get("constant", instruction.attributes.get("value"))
            expression = _double_literal(float(held))
        else:
            args = [int(value.id) for value in instruction.args]
            if any(value_id not in known for value_id in args):
                raise ValueError(f"scalar GLSL {op} has undefined operand")
            values = [f"t{value_id}" for value_id in args]
            if op in ("Add", "Mul", "Div") and len(values) == 2:
                symbol = {"Add": "+", "Mul": "*", "Div": "/"}[op]
                expression = f"({values[0]} {symbol} {values[1]})"
            elif op == "maximum" and len(values) == 2:
                expression = f"max({values[0]}, {values[1]})"
            else:
                raise ValueError(f"scalar GLSL has no spelling for {op}")
        lines.append(f"    precise double t{result_id} = {expression};")
        known.add(result_id)
    for slot, result in enumerate(results):
        if int(result.id) not in known:
            raise ValueError(f"scalar GLSL output %{result.id} is undefined")
        lines.append(f"    output{slot}.data[element] = t{result.id};")
    lines.extend(("}", ""))
    return "\n".join(lines)


#: A scalar SSA operation's name in the GLSL expression tables (glsl_backend: the one place its spelling is).
_SCALAR_OPERATIONS = {
    "Add": "add", "Sub": "sub", "Mul": "mul", "Div": "truediv", "Pow": "pow", "Neg": "neg", "Abs": "abs",
    "Exp": "exp", "Log": "log", "Sqrt": "sqrt", "Sin": "sin", "Cos": "cos", "Tan": "tan", "Tanh": "tanh",
    "Lt": "less", "Le": "less_equal", "Gt": "greater", "Ge": "greater_equal", "Eq": "equal", "Ne": "not_equal",
    "And": "logical_and", "Or": "logical_or", "Not": "logical_not", "Max": "maximum", "Min": "minimum",
    "maximum": "maximum", "minimum": "minimum",
}


def emit_ssa_scalar_to_glsl_function(
    function: Function, arguments: tuple[str, ...], results: tuple[str, ...], *, name: str | None = None,
) -> str:
    """A straight-line scalar SSA law as a GLSL function a shader calls: ``void name(float a, .., out float r, ..)``.

    Single precision, for a stage that is drawn (a phosphor's texel): the f64 lane is
    ``emit_ssa_scalar_to_glsl_compute``. ``arguments`` name the function's arguments and ``results`` the
    values it returns, in order; a caller passes them by these names' positions. An operation outside
    the expression tables refuses emission.
    """
    from src.common.tensors.accelerator_backends.glsl_backend import emit_scalar_expression

    if set(function.blocks) != {"entry"}:
        raise ValueError("a GLSL function requires one straight-line entry block")
    instructions = function.blocks["entry"].instrs
    returned, = (item.args for item in instructions if str(item.op) == "Ret")
    if len(arguments) != len(function.args) or len(results) != len(returned):
        raise ValueError(f"{function.name}: {len(function.args)} arguments and {len(returned)} results to name")
    spelled = {int(value.id): argument for value, argument in zip(function.args, arguments)}
    lines = []
    for item in instructions:
        op = str(item.op)
        if op == "Ret":
            continue
        kind = "bool" if str(item.res.dtype) == "bool" else "float"
        if op == "Const":
            held = item.attributes.get("constant", item.attributes.get("value"))
            spelled[int(item.res.id)] = str(bool(held)).lower() if kind == "bool" else _single_literal(float(held))
            continue
        if op == "Pi":
            spelled[int(item.res.id)] = _single_literal(3.141592653589793)
            continue
        values = [spelled[int(value.id)] for value in item.args]
        if op == "Select":
            expression = "{} ? {} : {}".format(*values)
        elif op in _SCALAR_OPERATIONS and 1 <= len(values) <= 2:
            expression = emit_scalar_expression(_SCALAR_OPERATIONS[op], *values, out_type=kind)
        else:
            raise ValueError(f"{function.name}: no GLSL spelling for {op} of {len(values)} operands")
        # A name of its own: the arguments' names are the caller's.
        spelled[int(item.res.id)] = f"v_{int(item.res.id)}"
        lines.append(f"    {kind} v_{int(item.res.id)} = {expression};")
    lines += [f"    {result} = {spelled[int(value.id)]};" for result, value in zip(results, returned)]
    formals = ", ".join((*(f"float {a}" for a in arguments), *(f"out float {r}" for r in results)))
    return "\n".join((f"void {name or function.name}({formals}) {{", *lines, "}", ""))


def _single_literal(value: float) -> str:
    """The nearest single, spelled as GLSL reads one: 0 for what is under the smallest normal one, which a GPU may flush."""
    import numpy as np

    single = np.float32(value)
    if not np.isfinite(single):
        raise ValueError(f"{value!r} has no single-precision literal")
    if abs(single) < np.finfo(np.float32).tiny:
        return "0.0"
    text = np.format_float_scientific(single, unique=True, trim="0")
    return f"({text})" if value < 0 else text


def _region_calls(block) -> list:
    return [
        instruction for instruction in block.instrs
        if str(instruction.op) in ("Call", "call")
    ]


def _straight_line_region(region: Function) -> Function | None:
    """The region as one entry block, when its blocks form one straight chain.

    An outlined deployment lane (``deployment_outlining``) keeps its body
    block and ends in a return block reached by an unconditional ``Br``.
    Control there has exactly one path, so it is the same per-invocation body
    as a single entry block. Anything else -- a conditional branch, a Phi, a
    block reached twice or never, a return before the end -- gives ``None``,
    and the caller refuses with its named shortfall.
    """

    from ..transmogrifier.ssa import BasicBlock

    if set(region.blocks) == {"entry"}:
        return region
    ordered: list[str] = []
    name = next(iter(region.blocks), None)
    while name is not None:
        if name in ordered or name not in region.blocks:
            return None
        ordered.append(name)
        block = region.blocks[name]
        name = None
        for position, instruction in enumerate(block.instrs):
            op = str(instruction.op)
            if op in ("Br", "br"):
                if position != len(block.instrs) - 1:
                    return None
                name = str(instruction.attributes.get("target") or "")
            elif op in ("CondBr", "Switch", "Phi"):
                return None
    if len(ordered) != len(region.blocks):
        return None
    instructions = [
        instruction
        for block_name in ordered
        for instruction in region.blocks[block_name].instrs
        if str(instruction.op) not in ("Br", "br")
    ]
    returns = [item for item in instructions if str(item.op) == "Ret"]
    if len(returns) != 1 or instructions[-1] is not returns[0]:
        return None
    return Function(
        region.name, list(region.args),
        {"entry": BasicBlock("entry", instructions)},
        metadata=dict(region.metadata),
    )


def _fuse_loop_body(wrapper: Function, module: IRModule):
    """One straight-line region equal to the wrapper's whole loop body.

    The lowering plans a pack core's body as several regions: one loads
    ``x[i]``, one computes, one stores ``y[i]``, and the wrapper threads
    their results through ``GetElementPtr``/``Load`` projections of each
    call's returned aggregate (field ``k`` of a call is its region's ``k``-th
    ``Ret`` operand). This inlines every call in body order, substitutes
    each formal by its actual, and resolves each projection to the value the
    region returned, so the one-region emitter below reads the result
    unchanged. Returns ``(call, region, callee_names)`` with a synthesized
    call whose actuals are exactly the outside values the body reads, or a
    reason string when the body holds anything else.
    """

    from ..transmogrifier.ssa import BasicBlock, Instr

    bodies = [
        block for block in wrapper.blocks.values()
        if any(
            str(call.attributes.get("callee") or "") in module.functions
            for call in _region_calls(block)
        )
    ]
    if len(bodies) != 1:
        return f"region calls sit in {len(bodies)} wrapper blocks, not one loop body"
    body = bodies[0]
    substitute: dict[int, Any] = {}
    returned: dict[int, list] = {}
    projection: dict[int, tuple[int, int]] = {}
    constants: dict[int, Any] = {}
    for block in wrapper.blocks.values():
        for instruction in block.instrs:
            if str(instruction.op) == "Const" and instruction.res is not None:
                constants[int(instruction.res.id)] = instruction.attributes.get(
                    "constant", instruction.attributes.get("value")
                )
    fused: list = []
    defined: set[int] = set()
    callees: list[str] = []

    def resolved(value):
        return substitute.get(int(value.id), value)

    for instruction in body.instrs:
        op = str(instruction.op)
        if op in ("Br", "br"):
            continue
        if op == "Const":
            fused.append(instruction)
            defined.add(int(instruction.res.id))
            continue
        if op in ("Call", "call"):
            callee = str(instruction.attributes.get("callee") or "")
            region = module.functions.get(callee)
            if region is None:
                return f"loop body calls {callee!r}, which this module does not define"
            if callee in callees:
                return f"loop body calls {callee!r} twice; its values would collide"
            region = _straight_line_region(region)
            if region is None:
                return f"planned region {callee!r} is not one straight-line entry block"
            if len(region.args) != len(instruction.args):
                return (
                    f"loop body passes {len(instruction.args)} actuals but region "
                    f"{callee!r} declares {len(region.args)} formals"
                )
            callees.append(callee)
            for formal, actual in zip(region.args, instruction.args):
                substitute[int(formal.id)] = resolved(actual)
            for inner in region.blocks["entry"].instrs:
                if str(inner.op) == "Ret":
                    if instruction.res is not None:
                        returned[int(instruction.res.id)] = [
                            resolved(value) for value in inner.args
                        ]
                    continue
                fused.append(Instr(
                    inner.op, [resolved(value) for value in inner.args], inner.res,
                    arg_roles=list(inner.arg_roles),
                    attributes=dict(inner.attributes),
                ))
                if inner.res is not None:
                    defined.add(int(inner.res.id))
            continue
        if op == "GetElementPtr" and instruction.args and int(instruction.args[0].id) in returned:
            index = constants.get(int(instruction.args[1].id)) if len(instruction.args) > 1 else None
            if index is None:
                return "a projection of a region result has no constant field index"
            projection[int(instruction.res.id)] = (int(instruction.args[0].id), int(index))
            continue
        if op == "Load" and instruction.args and int(instruction.args[0].id) in projection:
            aggregate, index = projection[int(instruction.args[0].id)]
            fields = returned[aggregate]
            if not 0 <= index < len(fields):
                return f"projection of field {index} from a region returning {len(fields)}"
            substitute[int(instruction.res.id)] = fields[index]
            continue
        return f"loop body holds {op}, which is neither a region call nor a projection of one"

    outside: dict[int, Any] = {}
    for instruction in fused:
        for value in instruction.args:
            if int(value.id) not in defined:
                outside.setdefault(int(value.id), value)
    name = f"{wrapper.name}__fused_body"
    region = Function(
        name, list(outside.values()),
        {"entry": BasicBlock("entry", [*fused, Instr("Ret", [], None)])},
    )
    call = Instr("Call", list(outside.values()), None, attributes={"callee": name})
    return call, region, tuple(callees)


def _through_casts(wrapper: Function, value_id: int) -> int:
    """Follow ``Cast`` results back to the value they convert."""

    casts = {
        int(instruction.res.id): int(instruction.args[0].id)
        for block in wrapper.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "Cast" and instruction.res is not None and instruction.args
    }
    seen = set()
    while value_id in casts and value_id not in seen:
        seen.add(value_id)
        value_id = casts[value_id]
    return value_id


def emit_ssa_module_to_glsl_compute(
    module: IRModule, function_name: str, *, entry_name: str | None = None,
) -> GLSLComputeArtifact:
    """Emit a wrapper-plus-region precision core as one compute shader.

    ``function_name`` names the WRAPPER (the counted loop).  The loop itself
    is discarded: the Call in its body tells us, positionally, which wrapper
    value feeds each region formal, and the one actual that is the loop Phi's
    result marks the region's element-index formal.  That formal becomes
    ``int(gl_GlobalInvocationID.x)`` and everything else becomes buffer or
    scalar traffic, so the region body inlines into ``main()`` unchanged.
    """

    from .ir_identities import precision_backend_shortfalls

    name = str(entry_name or function_name)
    shortfalls: list[GLSLComputeShortfall] = []

    def refuse(operation: str, reason: str) -> GLSLComputeArtifact:
        shortfalls.append(GLSLComputeShortfall(operation, reason))
        return GLSLComputeArtifact(
            name, "", (), (), tuple(shortfalls), precision_sections=False,
        )

    wrapper = module.functions.get(function_name)
    if wrapper is None:
        return refuse("module", f"no function named {function_name!r}")

    # -- wrapper anatomy: the call, the induction Phi, the count ------------
    found = _find_region_call(wrapper, module)
    if found is None:
        return refuse(
            "Call", "wrapper has no call into a function of this module, so "
            "there is no planned region to turn into a kernel",
        )
    call, region_name = found
    region: Function = module.functions[region_name]
    checked_functions: tuple[str, ...] = (function_name, region_name)
    body_calls = [
        instruction
        for block in wrapper.blocks.values()
        for instruction in _region_calls(block)
        if str(instruction.attributes.get("callee") or "") in module.functions
    ]
    if len(body_calls) > 1:
        fused = _fuse_loop_body(wrapper, module)
        if isinstance(fused, str):
            return refuse("Call", fused)
        call, region, callees = fused
        region_name = region.name
        checked_functions = (function_name, *callees)

    # The capability table declares GLSL able to honour both precision
    # obligations; this consult is what keeps that a checked fact. Any miss
    # recorded by the pipeline for either reachable function becomes a loud
    # shortfall before a single line of shader text exists.
    shortfalls.extend(
        GLSLComputeShortfall(
            "precision_section",
            "backend cannot honour precision obligations "
            + repr(item["missing"]) + f" in {item['function']}",
        )
        for item in precision_backend_shortfalls(
            module, "glsl", checked_functions,
        )
    )

    straight = _straight_line_region(region)
    if straight is None:
        return refuse(
            "control",
            f"planned region {region_name!r} is not one straight-line entry "
            "block; per-invocation inlining requires exactly that shape",
        )
    region = straight
    if len(call.args) != len(region.args):
        return refuse(
            "Call",
            f"wrapper passes {len(call.args)} actuals but region "
            f"{region_name!r} declares {len(region.args)} formals",
        )

    phi_results = {
        int(instruction.res.id)
        for block in wrapper.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "Phi" and instruction.res is not None
    }
    index_positions = [
        position for position, actual in enumerate(call.args)
        if int(actual.id) in phi_results
    ]
    if len(index_positions) != 1:
        return refuse(
            "Phi",
            f"expected exactly one loop-Phi actual in the region call, found "
            f"{len(index_positions)}; cannot identify the element index",
        )
    index_formal_id = int(region.args[index_positions[0]].id)
    phi_id = int(call.args[index_positions[0]].id)

    # The count is whatever the loop condition compares the Phi against.
    count_id = None
    for block in wrapper.blocks.values():
        for instruction in block.instrs:
            if str(instruction.op) == "Lt" and len(instruction.args) == 2:
                ids = [int(value.id) for value in instruction.args]
                if phi_id in ids:
                    others = [held for held in ids if held != phi_id]
                    if others:
                        # The lowering widens the bound to the induction's
                        # int64 with a Cast; the count is what it converts.
                        count_id = _through_casts(wrapper, others[0])
    if count_id is None:
        return refuse(
            "Lt", "wrapper has no Lt comparing the loop Phi against a bound; "
            "cannot identify the element count for the dispatch guard",
        )

    # A bound that is a CONSTANT is a specialized kernel's baked trip
    # count. Taking it as a literal is the point of specializing for a
    # tiling deployment: the guard folds, the workgroup count is known
    # before the shader is compiled, and nothing has to feed a size the
    # emitted code already contains. A bound that is a formal keeps the
    # run-time path, where the count rides in the scalars block.
    baked_count = None
    wrapper_formals = {int(value.id) for value in wrapper.args}
    if count_id not in wrapper_formals:
        for block in wrapper.blocks.values():
            for instruction in block.instrs:
                if (
                    str(instruction.op) == "Const"
                    and instruction.res is not None
                    and int(instruction.res.id) == int(count_id)
                ):
                    held = instruction.attributes.get(
                        "constant", instruction.attributes.get("value")
                    )
                    if held is not None:
                        baked_count = int(held)
        if baked_count is None:
            return refuse(
                "Lt", f"loop bound %t{count_id} is neither a wrapper formal "
                "nor a constant; the dispatch guard needs one or the other",
            )

    # -- region formal classification: buffers vs scalars -------------------
    #
    # An array base is told apart by what is done THROUGH it: it appears as
    # GetElementPtr's first argument, or as the pointer a Store writes when
    # no GetElementPtr intervenes. Everything else is a by-value scalar.
    # This is the same derived-not-assumed rule _roles() uses, because
    # guessing formal layout is what made earlier readings of these kernels
    # wrong.
    formal_ids = [int(value.id) for value in region.args]
    gep_bases: set[int] = set()
    written_bases: set[int] = set()
    gep_base_of: dict[int, int] = {}
    for block in region.blocks.values():
        for instruction in block.instrs:
            op = str(instruction.op)
            if op == "GetElementPtr" and instruction.args:
                base = int(instruction.args[0].id)
                gep_bases.add(base)
                if instruction.res is not None:
                    gep_base_of[int(instruction.res.id)] = base
            elif op == "Store" and len(instruction.args) >= 2:
                pointer = int(instruction.args[1].id)
                written_bases.add(gep_base_of.get(pointer, pointer))
                if pointer in formal_ids:
                    gep_bases.add(pointer)

    actual_of = {
        int(formal.id): int(actual.id)
        for formal, actual in zip(region.args, call.args)
    }
    array_formals = [
        held for held in formal_ids
        if held in gep_bases and held != index_formal_id
    ]
    scalar_formals = [
        held for held in formal_ids
        if held not in gep_bases and held != index_formal_id
    ]
    # A scalar formal whose actual is a wrapper CONSTANT is baked as a
    # literal, by the same rule as a constant trip count: the value is in
    # the program, so nothing has to feed it. Left as a scalar feed it would
    # read whatever the host packs -- 0.0 when the host, rightly, feeds only
    # the wrapper's formals -- and change the result without a shortfall.
    wrapper_constants: dict[int, Any] = {}
    for block in wrapper.blocks.values():
        for instruction in block.instrs:
            if str(instruction.op) == "Const" and instruction.res is not None:
                held = instruction.attributes.get(
                    "constant", instruction.attributes.get("value")
                )
                if isinstance(held, (int, float)) and not isinstance(held, bool):
                    wrapper_constants[int(instruction.res.id)] = held
    formal_actuals = {
        int(formal.id): (formal, int(actual.id))
        for formal, actual in zip(region.args, call.args)
    }
    baked_formals: dict[int, str] = {}
    for held in scalar_formals:
        formal, actual_id = formal_actuals[held]
        constant = wrapper_constants.get(actual_id)
        if constant is None:
            continue
        baked_formals[held] = (
            str(int(constant)) if _is_int(formal.dtype)
            else _double_literal(float(constant))
        )
    scalar_formals = [held for held in scalar_formals if held not in baked_formals]
    for held in array_formals:
        formal = next(v for v in region.args if int(v.id) == held)
        if str(_settled_dtype(formal.dtype, formal.id, "array formal dtype")).casefold() not in ("float64", "double"):
            shortfalls.append(GLSLComputeShortfall(
                "buffer",
                f"array formal %t{held} has dtype {formal.dtype!r}; this "
                "lane's SSBOs are float64 only, by the precision contract",
            ))

    buffer_order = tuple(actual_of[held] for held in array_formals)
    # A baked count is in the code, not in the block: leaving its id at
    # the head of scalar_order would make every reader look for a feed
    # that does not exist (and fault on it).
    scalar_order = (
        () if baked_count is not None else (int(count_id),)
    ) + tuple(actual_of[held] for held in scalar_formals)
    written_buffers = tuple(
        actual_of[held] for held in array_formals if held in written_bases
    )
    buffer_slot = {held: slot for slot, held in enumerate(array_formals)}
    scalar_slot = {held: slot for slot, held in enumerate(scalar_formals)}

    # -- region body emission -----------------------------------------------
    #
    # Everything lands in a named local ``t<id>`` (or a literal, for Const)
    # so that the emitted text reads in the same order as the SSA and every
    # precision-section value is visibly its own ``precise`` declaration.
    # ``precise`` deliberately does NOT combine with ``const`` here: some
    # compilers reject ``precise const``, and const adds nothing the shader
    # needs, so precision-section locals are plain ``precise <type>``.
    expressions: dict[int, str] = {index_formal_id: "element"}
    expressions.update(baked_formals)
    for held in scalar_formals:
        expressions[held] = f"feed.scalars[{scalar_slot[held]}]"
    # GEP results are not values, they are (buffer, flat index) bindings;
    # this map is how Load/Store find their way back to the right SSBO.
    gep_pointer: dict[int, tuple[int, str]] = {}
    body: list[str] = []
    precision_present = False

    def operand(value) -> str | None:
        held = expressions.get(int(value.id))
        if held is None:
            shortfalls.append(GLSLComputeShortfall(
                "operand",
                f"%t{value.id} is unavailable in {region_name}",
            ))
        return held

    from .ssa_llvm_backend import INT32_EXACT, python_int_unchecked_refusal

    for instruction in region.blocks["entry"].instrs:
        op = str(instruction.op)
        unchecked = python_int_unchecked_refusal(
            instruction, "GLSL int", INT32_EXACT,
        )
        if unchecked is not None:
            shortfalls.append(GLSLComputeShortfall(op, unchecked))
            continue
        section = bool(instruction.attributes.get("precision_section"))
        if section:
            precision_present = True
        qualifier = "precise " if section else "const "
        if op in {"NoneValue", "nonevalue"}:
            shortfalls.append(GLSLComputeShortfall(
                op,
                "GLSL has no absence value; lower an optional to explicit "
                "presence and payload values before shader emission",
            ))
            continue
        if op == "Const":
            held = instruction.attributes.get(
                "constant", instruction.attributes.get("value")
            )
            if instruction.res is None:
                shortfalls.append(GLSLComputeShortfall(op, "Const without result"))
                continue
            if _is_int(instruction.res.dtype) or isinstance(held, int):
                expressions[int(instruction.res.id)] = str(int(held))
            else:
                try:
                    expressions[int(instruction.res.id)] = _double_literal(
                        float(held)
                    )
                except ValueError as error:
                    shortfalls.append(GLSLComputeShortfall(op, str(error)))
            continue
        if op == "Ret":
            # Region outputs live in the SSBOs already; nothing to return.
            continue
        if op == "Store":
            if len(instruction.args) < 2:
                shortfalls.append(GLSLComputeShortfall(op, "Store without operands"))
                continue
            value = operand(instruction.args[0])
            pointer = gep_pointer.get(int(instruction.args[1].id))
            if pointer is None:
                shortfalls.append(GLSLComputeShortfall(
                    op,
                    f"store through %t{instruction.args[1].id}, which is not "
                    "a GetElementPtr result; only addressed stores are spelt",
                ))
                continue
            if value is None:
                continue
            slot, index_expr = pointer
            if _is_int(instruction.args[0].dtype):
                value = f"double({value})"
            body.append(f"    b{slot}.data[{index_expr}] = {value};")
            continue
        if instruction.res is None:
            shortfalls.append(GLSLComputeShortfall(op, "instruction has no result"))
            continue
        result_id = int(instruction.res.id)
        if op == "GetElementPtr":
            if len(instruction.args) < 2:
                shortfalls.append(GLSLComputeShortfall(op, "GEP without base+index"))
                continue
            base = int(instruction.args[0].id)
            slot = buffer_slot.get(base)
            if slot is None:
                shortfalls.append(GLSLComputeShortfall(
                    op,
                    f"GetElementPtr base %t{base} is not an array formal of "
                    f"{region_name}; computed bases have no SSBO to bind",
                ))
                continue
            index_value = operand(instruction.args[1])
            if index_value is None:
                continue
            # An address is an (SSBO, int index) pair here. The index local
            # is int arithmetic and exact, but it still respects the section
            # qualifier so the emitted text tells the truth about which
            # instructions the pipeline marked.
            body.append(f"    {qualifier}int a{result_id} = {index_value};")
            gep_pointer[result_id] = (slot, f"a{result_id}")
            continue
        if op == "Load":
            # A Load's operand is a GetElementPtr result, which is not a
            # value in ``expressions`` -- it is an (SSBO, index) binding --
            # so it must never pass through the generic operand renderer.
            pointer = gep_pointer.get(int(instruction.args[0].id)) if (
                instruction.args
            ) else None
            if pointer is None:
                shortfalls.append(GLSLComputeShortfall(
                    op,
                    f"load through %t{instruction.args[0].id if instruction.args else '?'},"
                    " which is not a GetElementPtr result",
                ))
                continue
            slot, index_expr = pointer
            expressions[result_id] = f"t{result_id}"
            body.append(
                f"    {qualifier}double t{result_id} = "
                f"b{slot}.data[{index_expr}];"
            )
            continue
        args = [operand(value) for value in instruction.args]
        if any(value is None for value in args):
            continue
        kind = "int" if _is_int(instruction.res.dtype) else "double"
        rendered = None
        if op == "Fma" and len(args) == 3:
            # The builtin, never the spelled-out multiply-add: consumed by a
            # precise variable, GLSL guarantees fma() is a single operation,
            # which is the whole FMA_MANDATORY obligation.
            kind = "double"
            rendered = f"fma({args[0]}, {args[1]}, {args[2]})"
        elif op in _GLSL_BINARY and len(args) == 2:
            rendered = f"({args[0]} {_GLSL_BINARY[op]} {args[1]})"
        elif op == "Neg" and len(args) == 1:
            rendered = f"(-{args[0]})"
        if rendered is None:
            shortfalls.append(GLSLComputeShortfall(
                op, f"no GLSL compute spelling in {region_name}",
            ))
            continue
        expressions[result_id] = f"t{result_id}"
        body.append(f"    {qualifier}{kind} t{result_id} = {rendered};")

    # -- shader assembly -----------------------------------------------------
    interface: list[str] = []
    for slot, formal_id in enumerate(array_formals):
        writable = formal_id in written_bases
        access = "" if writable else "readonly "
        interface.append(
            f"layout(std430, binding = {slot}) {access}buffer "
            f"Buffer{slot} {{ double data[]; }} b{slot};  "
            f"// SSA value %t{actual_of[formal_id]}"
        )
    interface.append(
        f"layout(std430, binding = {len(array_formals)}) readonly buffer "
        "ScalarFeed {"
    )
    if baked_count is None:
        interface.append(
            "    uint element_count;  // the wrapper's loop bound"
        )
        interface.append("    uint _pad0;          // aligns the doubles to 8")
    # With the count baked there is no header: the doubles start at byte 0,
    # which is where prepare_execution packs them. A lone _pad0 here would
    # shift every coefficient by one slot.
    interface.append("    double scalars[];    // coefficients, layout order")
    interface.append("} feed;")

    source = "\n".join((
        "#version 430",
        "#extension GL_ARB_gpu_shader5 : require",
        "#extension GL_ARB_gpu_shader_fp64 : require",
        f"// {name}: one invocation computes one element of the precision",
        "// core; the CPU wrapper's counted loop is replaced by the dispatch",
        "// grid itself, which is why no loop appears below.",
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;",
        *interface,
        "void main() {",
        "    uint invocation = gl_GlobalInvocationID.x;",
        (
            "    if (invocation >= feed.element_count) { return; }"
            if baked_count is None else
            f"    if (invocation >= {int(baked_count)}u) {{ return; }}"
            "  // trip count baked at specialization"
        ),
        "    // The region's element-index formal, standing in for the loop",
        "    // Phi. Signed int on purpose: the SSA index arithmetic is",
        "    // signed and the strides are tiny, so int is both faithful",
        "    // and universally supported.",
        "    const int element = int(invocation);",
        *body,
        "}",
        "",
    ))

    return GLSLComputeArtifact(
        name=name,
        source=source,
        buffer_order=buffer_order,
        scalar_order=scalar_order,
        baked_count=baked_count,
        shortfalls=tuple(shortfalls),
        precision_sections=precision_present,
        written_buffers=written_buffers,
    )


_GLSL_BINARY = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/"}


__all__ = [
    "GLSLComputeShortfall",
    "GLSLComputeArtifact",
    "GLSLComputeExecution",
    "emit_ssa_module_to_glsl_compute",
    "emit_ssa_scalar_to_glsl_compute",
    "emit_ssa_scalar_to_glsl_function",
]
