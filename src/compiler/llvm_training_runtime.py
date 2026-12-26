"""Thin runtime coordination for graph-autograd LLVM training motions.

This module does not introduce a compiler or an optimizer IR.  It packages
the existing ProcessGraph reverse pass, repository SSA lowering, LLVM emitter,
and native SGD loop behind named parameter groups.  Each group receives its
own native entry point over the same complete forward/loss/backward motion;
selecting a group therefore changes only which declared parameters are stepped.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, MutableMapping, Sequence


@dataclass(frozen=True)
class NativeParameterGroup:
    name: str
    parameter_ids: tuple[int, ...]
    learning_rate: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("native parameter group requires a name")
        if not self.parameter_ids:
            raise ValueError(f"parameter group {self.name!r} is empty")
        if len(set(map(int, self.parameter_ids))) != len(self.parameter_ids):
            raise ValueError(f"parameter group {self.name!r} repeats a parameter")
        if self.learning_rate <= 0:
            raise ValueError(f"parameter group {self.name!r} learning rate must be positive")


@dataclass(frozen=True)
class NativeTrainingSchedule:
    name: str
    outputs: Mapping[str, int]
    groups: tuple[NativeParameterGroup, ...]
    artifacts: Mapping[str, Any]
    saved_binding_count: int

    def group(self, name: str) -> NativeParameterGroup:
        selected = next(
            (group for group in self.groups if group.name == str(name)), None,
        )
        if selected is None:
            available = tuple(group.name for group in self.groups)
            raise KeyError(
                f"unknown parameter group {name!r}; available={available!r}"
            )
        return selected


@dataclass(frozen=True)
class NativeGraphReverse:
    """One fully compiled forward/VJP artifact with an explicit seed ABI.

    This is the publication unit for a method reverse.  ``artifact`` is a
    loaded-library-capable LLVM artifact, not a serialized ProcessGraph and
    not a Python backward callback.  The value-id maps are retained so an
    outer object bundle can expose a stable binding contract without learning
    details of repository SSA or the LLVM emitter.
    """

    name: str
    input_value_ids: Mapping[str, int]
    output_value_ids: tuple[int, ...]
    gradient_value_ids: Mapping[int, int]
    seed_value_ids: Mapping[int, int]
    artifact: Any
    saved_binding_count: int


@dataclass(frozen=True)
class NativeGraphForward:
    """An existing AbstractTensor method graph compiled without rewriting it."""

    name: str
    key: str
    source_sha256: str
    input_value_ids: Mapping[str, int]
    output_value_ids: tuple[int, ...]
    artifact: Any


def _forward_graph_module(output: Any, *, build_target: Any = None):
    """The traced AbstractTensor graph as one returning SSA module.

    Shared by the native and the browser forward so both emit the same graph;
    ``build_target`` (a registry name) is the module's declared target.
    """

    from ..transmogrifier.ssa import IRModule, Instr
    from ..transmogrifier.ssa_registry import Handler

    output_items = tuple(output) if isinstance(output, (tuple, list)) else (output,)
    if not output_items:
        raise ValueError("compiled graph forward requires at least one output")
    values = tuple(getattr(item, "data", item) for item in output_items)
    program = getattr(values[0], "program", None)
    if program is None or not hasattr(program, "function"):
        raise TypeError("compiled graph forward requires SSATensorProgram outputs")
    if any(getattr(value, "program", None) is not program for value in values):
        raise TypeError("compiled graph forward outputs must share one program")
    function = program.function
    has_return = any(
        instruction.op in {"Ret", "ret", "Return", "return"}
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    if not has_return:
        block = function.blocks.get("entry") or next(iter(function.blocks.values()))
        block.instrs.append(Instr(
            Handler.Ret.value,
            [value.value for value in values],
            None,
        ))
        function.metadata["named_outputs"] = tuple(
            (f"result_{index}", int(value.value.id))
            for index, value in enumerate(values)
        )
    module = IRModule({function.name: function})
    if build_target is not None:
        from .native_code_retention import resolve_build_target

        module.metadata["build_target"] = resolve_build_target(
            build_target).to_mapping()
    return module, values


def compile_native_graph_forward(
    output: Any,
    *,
    bindings: Mapping[str, Any],
    source: str,
    name: str,
    directory: Path,
) -> NativeGraphForward:
    """Compile the SSA graph produced by an existing AbstractTensor method."""

    from .ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm

    ir_module, values = _forward_graph_module(output)
    function = next(iter(ir_module.functions.values()))
    emitted = emit_ssa_function_to_llvm(
        ir_module,
        function.name,
        entry_name=str(name),
    )
    if emitted.shortfalls:
        raise RuntimeError(f"{name} forward LLVM shortfalls: {emitted.shortfalls!r}")
    artifact = compile_artifact(emitted, directory=Path(directory))
    if artifact.library_path is None:
        raise RuntimeError(f"{name} forward compilation produced no native library")
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    # Every module of the product: a divided graph's text is its entry and
    # its parts (an undivided one is its single module, as before).
    key = hashlib.sha256(
        (source_sha + "\0" + "\0".join(
            text for _symbol, text in artifact.module_texts()
        )).encode("utf-8")
    ).hexdigest()[:16]
    return NativeGraphForward(
        name=str(name),
        key=key,
        source_sha256=source_sha,
        input_value_ids={
            str(binding_name): int(
                getattr(getattr(value, "data", value), "value").id
            )
            for binding_name, value in bindings.items()
        },
        output_value_ids=tuple(int(value.value.id) for value in values),
        artifact=artifact,
    )


@dataclass(frozen=True)
class BrowserGraphReverse:
    """The same lowered graph reverse compiled for wasm32-freestanding."""

    name: str
    wasm_path: Path
    buffer_order: tuple[int, ...]
    buffer_shapes: tuple[tuple[Any, ...], ...]
    buffer_dtypes: tuple[str, ...]
    extent_order: tuple[tuple[int, str, int | None], ...]


def _compile_artifact_to_wasm(artifact: Any, *, directory: Path, what: str) -> Path:
    """Compile one emitted LLVM artifact to wasm32-freestanding.

    The single route for every graph product (forward and reverse).  The
    artifact's own LLVM IR is the input; a forward emitted for the
    ``wasm32-freestanding`` build target already declares its libm calls as
    imports from the host ``math`` module.
    """

    if artifact.shortfalls:
        raise ValueError(f"cannot compile an incomplete {what} to WASM")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # A divided product (``linked_llvm``: the bounded parts of a long
    # straight-line graph) is several modules; each is one more input of the
    # same compile, named relative to the build directory.
    linked_sources = []
    if getattr(artifact, "linked_llvm", ()):
        directory = directory.resolve()
        for symbol, part_ir in artifact.linked_llvm:
            part_source = directory / f"{symbol}.ll"
            part_source.write_text(part_ir, encoding="utf-8")
            linked_sources.append(part_source)
    source = directory / f"{artifact.name}.ll"
    wasm = directory / f"{artifact.name}.wasm"
    source.write_text(artifact.llvm_ir, encoding="utf-8")
    # Zig 0.16 on Windows rejects verified LLVM .ll inputs with Unexpected.
    # An explicitly selected installed clang consumes the SAME emitted IR and
    # ABI; no fallback source, second emitter, or modified graph is introduced.
    configured_clang = os.environ.get("TURING_WASM_CLANG")
    if configured_clang and not Path(configured_clang).is_file():
        raise ValueError("TURING_WASM_CLANG must name an existing clang executable")
    driver = [sys.executable, "-m", "ziglang", "cc"]
    command = driver + [
        "--target=wasm32-freestanding", "-nostdlib", "-O2",
        "-Wl,--no-entry", f"-Wl,--export={artifact.name}",
        "-Wl,--export=__heap_base", "-Wl,--export-memory",
        "-o", str(wasm), str(source),
        *(part_source.name for part_source in linked_sources),
    ]
    if configured_clang:
        # Clang consumes LLVM IR; Zig still links its own target compiler-rt.
        # Linking directly with a bare Windows clang installation left
        # checked i64 multiply's __multi3 unresolved on wasm32. Do not drop
        # the overflow check or change the source integer contract to wrap.
        object_path = directory / f"{artifact.name}.o"
        compiled = subprocess.run([
            configured_clang, "--target=wasm32-unknown-unknown", "-O2", "-c",
            str(source), "-o", str(object_path),
        ], capture_output=True, text=True, check=False)
        if compiled.returncode != 0 or not object_path.is_file():
            raise RuntimeError(f"{what} WASM object compile failed ({compiled.returncode}):\n" + compiled.stderr[-2000:])
        linked_objects = []
        for part_source in linked_sources:
            part_object = part_source.with_suffix(".o")
            compiled = subprocess.run([
                configured_clang, "--target=wasm32-unknown-unknown", "-O2", "-c",
                str(part_source), "-o", str(part_object),
            ], capture_output=True, text=True, check=False)
            if compiled.returncode != 0 or not part_object.is_file():
                raise RuntimeError(f"{what} WASM object compile failed ({compiled.returncode}):\n" + compiled.stderr[-2000:])
            linked_objects.append(part_object.name)
        command = [sys.executable, "-m", "ziglang", "build-exe", str(object_path), *linked_objects,
                   "-target", "wasm32-freestanding", "-O", "ReleaseFast", "-fno-entry", "-fcompiler-rt",
                   f"--export={artifact.name}", "--export=__heap_base", "--export-memory", f"-femit-bin={wasm}"]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False,
        cwd=str(directory) if linked_sources else None,
    )
    if completed.returncode != 0 or not wasm.is_file():
        raise RuntimeError(
            f"{what} WASM compile failed ({completed.returncode}):\n"
            + completed.stderr[-2000:]
        )
    return wasm


def _browser_abi_fields(artifact: Any, wasm: Path) -> dict[str, Any]:
    return dict(
        name=str(artifact.name),
        wasm_path=wasm,
        buffer_order=tuple(map(int, artifact.buffer_order)),
        buffer_shapes=tuple(tuple(shape) for shape in artifact.buffer_shapes),
        buffer_dtypes=tuple(artifact.buffer_dtypes),
        extent_order=tuple(tuple(item) for item in artifact.extent_order),
    )


def compile_graph_reverse_to_wasm(
    reverse: NativeGraphReverse,
    *,
    directory: Path,
) -> BrowserGraphReverse:
    """Compile the already-emitted LLVM VJP to standalone WebAssembly."""

    wasm = _compile_artifact_to_wasm(
        reverse.artifact, directory=directory, what="graph reverse")
    return BrowserGraphReverse(**_browser_abi_fields(reverse.artifact, wasm))


@dataclass(frozen=True)
class BrowserGraphForward:
    """The same traced graph forward compiled for wasm32-freestanding."""

    name: str
    wasm_path: Path
    buffer_order: tuple[int, ...]
    buffer_shapes: tuple[tuple[Any, ...], ...]
    buffer_dtypes: tuple[str, ...]
    extent_order: tuple[tuple[int, str, int | None], ...]


def compile_graph_forward_to_wasm(
    output: Any,
    *,
    name: str,
    directory: Path,
) -> BrowserGraphForward:
    """Emit the traced forward for the ``wasm32-freestanding`` target and
    compile it to standalone WebAssembly.

    ``output`` is the same traced AbstractTensor output
    ``compile_native_graph_forward`` takes; the graph is emitted again for the
    wasm target (its libm calls become host ``math`` imports) rather than the
    native artifact's IR text being rewritten.  Buffer value ids match the
    native forward's.
    """

    from .ssa_llvm_backend import emit_ssa_function_to_llvm

    ir_module, _values = _forward_graph_module(
        output, build_target="wasm32-freestanding")
    function = next(iter(ir_module.functions.values()))
    emitted = emit_ssa_function_to_llvm(
        ir_module, function.name, entry_name=str(name))
    if emitted.shortfalls:
        raise RuntimeError(f"{name} wasm forward LLVM shortfalls: {emitted.shortfalls!r}")
    wasm = _compile_artifact_to_wasm(
        emitted, directory=directory, what="graph forward")
    return BrowserGraphForward(**_browser_abi_fields(emitted, wasm))


def _one_reverse_compile_book(function):
    """Run one public reverse-compile entry inside its own identity book
    (``process_graph_autograd.reverse_compile_book``): ingest, differentiate,
    fuse and lower are one program's compile and share one complete book."""

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        from .process_graph_autograd import reverse_compile_book

        with reverse_compile_book():
            return function(*args, **kwargs)

    return wrapped


@_one_reverse_compile_book
def compile_native_graph_reverse(
    output: Any,
    *,
    bindings: Mapping[str, Any],
    wrt_value_ids: Sequence[int],
    name: str,
    directory: Path,
    unit_output_seed: bool = False,
) -> NativeGraphReverse:
    """Graph-invert and natively compile an AbstractTensor method.

    By default each forward output receives a runtime upstream-gradient
    parameter, making the product a genuine parametric VJP.  Scalar loss
    callers may request ``unit_output_seed=True``; standard-object publication
    should keep the default so the reverse ABI remains generally reusable.
    """

    from .process_graph_autograd import (
        lower_training_motion_to_repository_ssa,
        obtain_graph_reverse,
    )
    from .ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm

    wrt = tuple(map(int, wrt_value_ids))
    if len(set(wrt)) != len(wrt):
        raise ValueError(f"compiled graph reverse repeats wrt values: {wrt!r}")

    product = obtain_graph_reverse(
        output,
        bindings=bindings,
        wrt=wrt,
        packaging="combined",
        unit_output_seed=bool(unit_output_seed),
    )
    if product.motion is None:
        raise RuntimeError("combined graph-autograd request produced no motion")
    lowering = lower_training_motion_to_repository_ssa(
        product.motion,
        function_name=str(name),
    )
    if lowering.shortfalls:
        raise RuntimeError(
            f"{name} repository-SSA shortfalls: {lowering.shortfalls!r}"
        )
    emitted = emit_ssa_function_to_llvm(
        lowering.module,
        lowering.function_name,
        entry_name=lowering.function_name,
    )
    if emitted.shortfalls:
        raise RuntimeError(f"{name} LLVM shortfalls: {emitted.shortfalls!r}")
    artifact = compile_artifact(emitted, directory=Path(directory))
    if artifact.library_path is None:
        raise RuntimeError(f"{name} reverse compilation produced no native library")
    return NativeGraphReverse(
        name=str(name),
        input_value_ids={
            str(binding_name): int(
                getattr(getattr(value, "data", value), "value").id
            )
            for binding_name, value in bindings.items()
        },
        output_value_ids=tuple(map(int, product.adjoint.output_value_ids)),
        gradient_value_ids=dict(product.motion.gradient_value_ids),
        seed_value_ids=dict(product.motion.seed_value_ids),
        artifact=artifact,
        saved_binding_count=len(product.adjoint.saved_value_contracts),
    )


@_one_reverse_compile_book
def compile_native_training_schedule(
    output: Any,
    *,
    bindings: Mapping[str, Any],
    parameter_groups: Sequence[NativeParameterGroup],
    name: str,
    directory: Path,
    observed_outputs: Mapping[str, int] | None = None,
) -> NativeTrainingSchedule:
    """Compile one complete motion and one native stepping entry per group."""

    from .process_graph_autograd import (
        lower_training_motion_to_repository_ssa,
        obtain_graph_reverse,
    )
    from .ssa_llvm_backend import (
        compile_artifact,
        emit_ssa_function_to_llvm,
        with_native_sgd_loop,
    )

    groups = tuple(parameter_groups)
    names = tuple(group.name for group in groups)
    if len(set(names)) != len(names):
        raise ValueError(f"parameter group names must be unique: {names!r}")
    parameter_ids = tuple(dict.fromkeys(
        int(parameter_id)
        for group in groups
        for parameter_id in group.parameter_ids
    ))
    product = obtain_graph_reverse(
        output, bindings=bindings, wrt=parameter_ids, packaging="combined",
    )
    if product.motion is None:
        raise RuntimeError("combined graph-autograd request produced no motion")
    lowering = lower_training_motion_to_repository_ssa(
        product.motion,
        function_name=str(name),
        observed_outputs=observed_outputs,
    )
    if lowering.shortfalls:
        raise RuntimeError(
            f"{name} repository-SSA shortfalls: {lowering.shortfalls!r}"
        )
    base = emit_ssa_function_to_llvm(
        lowering.module,
        lowering.function_name,
        entry_name=lowering.function_name,
    )
    if base.shortfalls:
        raise RuntimeError(f"{name} LLVM shortfalls: {base.shortfalls!r}")

    artifacts = {}
    directory = Path(directory)
    for group in groups:
        stepped = with_native_sgd_loop(
            base,
            parameter_gradient_pairs=tuple(
                (
                    int(parameter_id),
                    int(lowering.outputs[f"grad_{int(parameter_id)}"]),
                )
                for parameter_id in group.parameter_ids
            ),
            entry_name=f"{name}__step__{group.name}",
        )
        artifacts[group.name] = compile_artifact(
            stepped, directory=directory / group.name,
        )
    return NativeTrainingSchedule(
        name=str(name),
        outputs=dict(lowering.outputs),
        groups=groups,
        artifacts=artifacts,
        saved_binding_count=len(product.adjoint.saved_value_contracts),
    )


def run_parameter_group(
    schedule: NativeTrainingSchedule,
    group_name: str,
    buffers: MutableMapping[int, Any],
    *,
    steps: int = 1,
    learning_rate: float | None = None,
):
    """Run a selected native group and carry its parameter state forward."""

    from .ssa_llvm_backend import prepare_artifact_execution

    group = schedule.group(group_name)
    artifact = schedule.artifacts[group.name]
    execution = prepare_artifact_execution(artifact, {
        **dict(buffers),
        artifact.training_steps_value_id: int(steps),
        artifact.learning_rate_value_id: float(
            group.learning_rate if learning_rate is None else learning_rate
        ),
    }).run()
    for parameter_id in group.parameter_ids:
        buffers[int(parameter_id)] = execution.buffers[int(parameter_id)].copy()
    return execution


def native_artifact_record(artifact: Any) -> dict[str, Any]:
    if artifact.library_path is None:
        raise RuntimeError("cannot manifest an uncompiled LLVM artifact")
    return {
        "name": artifact.name,
        "library_path": str(Path(artifact.library_path).resolve()),
        "buffer_order": list(artifact.buffer_order),
        "buffer_shapes": [list(shape) for shape in artifact.buffer_shapes],
        "buffer_dtypes": list(artifact.buffer_dtypes),
        "extent_order": [list(item) for item in artifact.extent_order],
        "needs_text_sink": bool(artifact.needs_text_sink),
        "training_steps_value_id": artifact.training_steps_value_id,
        "learning_rate_value_id": artifact.learning_rate_value_id,
    }


def save_training_schedule(schedule: NativeTrainingSchedule, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "name": schedule.name,
        "outputs": dict(schedule.outputs),
        "saved_binding_count": int(schedule.saved_binding_count),
        "groups": [
            {
                "name": group.name,
                "parameter_ids": list(group.parameter_ids),
                "learning_rate": group.learning_rate,
                "artifact": native_artifact_record(schedule.artifacts[group.name]),
            }
            for group in schedule.groups
        ],
    }, indent=2, sort_keys=True), encoding="utf-8")


def load_training_schedule(path: Path) -> NativeTrainingSchedule:
    from .ssa_llvm_backend import LLVMFunctionArtifact

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = tuple(
        NativeParameterGroup(
            str(record["name"]),
            tuple(map(int, record["parameter_ids"])),
            float(record["learning_rate"]),
        )
        for record in payload["groups"]
    )
    artifacts = {}
    for record in payload["groups"]:
        data = record["artifact"]
        artifacts[str(record["name"])] = LLVMFunctionArtifact(
            name=str(data["name"]),
            llvm_ir="",
            buffer_order=tuple(map(int, data["buffer_order"])),
            buffer_shapes=tuple(
                tuple(shape) for shape in data["buffer_shapes"]
            ),
            extent_order=tuple(tuple(item) for item in data["extent_order"]),
            shortfalls=(),
            buffer_dtypes=tuple(map(str, data["buffer_dtypes"])),
            needs_text_sink=bool(data["needs_text_sink"]),
            library_path=Path(data["library_path"]),
            training_steps_value_id=data["training_steps_value_id"],
            learning_rate_value_id=data["learning_rate_value_id"],
        )
    return NativeTrainingSchedule(
        name=str(payload["name"]),
        outputs={str(key): int(value) for key, value in payload["outputs"].items()},
        groups=groups,
        artifacts=artifacts,
        saved_binding_count=int(payload["saved_binding_count"]),
    )


__all__ = [
    "NativeParameterGroup",
    "NativeTrainingSchedule",
    "compile_native_training_schedule",
    "load_training_schedule",
    "run_parameter_group",
    "save_training_schedule",
]
