"""Deploy repository SSA on CUDA using the compiler's C lowering.

The pointwise launch ABI takes input buffers followed by output buffers and a
CUDA stream. The caller provides separate, device-resident f64 arrays of the
declared extent. It retains responsibility for transfers and completion.
"""

from dataclasses import dataclass

from .ssa_c_backend import emit_ssa_function_to_c


@dataclass(frozen=True)
class CudaScalarArtifact:
    source: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    compile_flags: tuple[str, ...] = ("--fmad=false",)


def _pointwise_region(module, entry_name: str) -> str:
    """Recognize a planned call whose sole result is the wrapper's return."""
    wrapper = module.functions[entry_name]
    if set(wrapper.blocks) != {"entry"}:
        raise ValueError("CUDA pointwise deployment requires one entry block")
    instructions = wrapper.blocks["entry"].instrs
    if all(str(i.op) not in {"GetElementPtr", "Load", "Call"} for i in instructions):
        return entry_name
    if [str(i.op) for i in instructions] != ["Const", "Call", "GetElementPtr", "Load", "Ret"]:
        raise ValueError("CUDA pointwise deployment cannot prove the wrapper is a pass-through")
    index, call, pointer, load, ret = instructions
    if any(i.attributes.get("precision_section") for i in instructions):
        raise ValueError("CUDA pointwise wrapper has an unqualified precision section")
    callee = call.attributes.get("callee")
    region = module.functions.get(callee)
    if region is None or "region_index" not in call.attributes:
        raise ValueError("CUDA pointwise wrapper must call a compiler-planned region")
    region_results = [
        arg for block in region.blocks.values() for i in block.instrs
        if str(i.op) == "Ret" for arg in i.args
    ]
    def ids(values):
        return tuple(value.id for value in values)

    valid = (
        index.attributes.get("value", index.attributes.get("constant")) == 0
        and ids(call.args) == ids(wrapper.args)
        and len(call.args) == len(region.args)
        and all(str(a.dtype) == str(b.dtype) == "float64"
                and not a.shape and not b.shape for a, b in zip(call.args, region.args))
        and len(region_results) == 1
        and tuple(call.attributes.get("output_ids", ())) == ids(region_results)
        and call.attributes.get("result_convention") == "ssa.aggregate"
        and all(i.res is not None for i in (call, index, pointer, load))
        and ids(pointer.args) == (call.res.id, index.res.id)
        and pointer.attributes.get("aggregate_index") == 0
        and ids(load.args) == (pointer.res.id,)
        and ids(ret.args) == (load.res.id,)
        and str(load.res.dtype) == str(region_results[0].dtype) == "float64"
    )
    if not valid:
        raise ValueError("CUDA pointwise wrapper does not forward one scalar return unchanged")
    return callee


def emit_ssa_scalar_to_cuda(module, function_name: str, *, threads: int = 128) -> CudaScalarArtifact:
    """Use the C emitter's own scalar body, with a generated CUDA launch ABI."""
    if type(threads) is not int or not 1 <= threads <= 1024:
        raise ValueError("CUDA block size must be an integer in [1, 1024]")
    function_name = _pointwise_region(module, function_name)
    function = module.functions[function_name]
    if set(function.blocks) != {"entry"}:
        raise ValueError("CUDA scalar probe requires one straight-line SSA block")

    # Only admit operations whose scalar C spelling is valid CUDA device C++
    # with these types. Precision obligations need a separate CUDA qualification.
    supported = {"Const", "Add", "Sub", "Mul", "Div", "Neg", "Ret"}
    for instruction in function.blocks["entry"].instrs:
        if str(instruction.op) not in supported or instruction.attributes.get("precision_section"):
            raise ValueError(f"CUDA scalar probe cannot lower {instruction.op}")
        values = [*instruction.args, instruction.res]
        if any(v is not None and (str(v.dtype) != "float64" or tuple(v.shape or ())) for v in values):
            raise ValueError(f"CUDA scalar probe requires scalar f64 at {instruction.op}")

    body = emit_ssa_function_to_c(module, function_name, entry_name="nodus_cuda_scalar")
    if body.shortfalls:
        raise ValueError(f"Scalar C body unavailable for CUDA: {body.shortfalls}")
    inputs, outputs = body.input_names, body.output_names
    if not inputs or not outputs:
        raise ValueError("CUDA scalar probe requires input and output buffers")

    input_declarations = [f"const double* in{i}" for i in range(len(inputs))]
    output_declarations = [f"double* out{i}" for i in range(len(outputs))]
    arguments = [f"static_cast<const double*>(buffers[{i}])" for i in range(len(inputs))]
    arguments.extend(f"static_cast<double*>(buffers[{len(inputs) + i}])" for i in range(len(outputs)))
    parameters = ", ".join([*input_declarations, *output_declarations, "uint32_t extent"])
    initializers = ", ".join(f"in{i}[element]" for i in range(len(inputs)))
    stores = "\n".join(f"    out{i}[element] = out[{i}];" for i in range(len(outputs)))
    source = f"""#include <cuda_runtime.h>
#include <stdint.h>
#define TURING_EXPORT static __device__
{body.source}
#undef TURING_EXPORT
__global__ void nodus_cuda_pointwise({parameters}) {{
    const uint32_t element = blockIdx.x * blockDim.x + threadIdx.x;
    if (element >= extent) return;
    const double in[] = {{{initializers}}};
    double out[{len(outputs)}];
    nodus_cuda_scalar(in, out);
{stores}
}}

#ifdef _WIN32
#define NODUS_CUDA_EXPORT __declspec(dllexport)
#else
#define NODUS_CUDA_EXPORT __attribute__((visibility("default")))
#endif
extern "C" NODUS_CUDA_EXPORT int nodus_cuda_launch(
        void* const* buffers, unsigned count, uint32_t extent, cudaStream_t stream) {{
    if (!extent) return cudaSuccess;
    if (!buffers || count != {len(arguments)}u) return cudaErrorInvalidValue;
    for (unsigned i = 0; i < count; ++i)
        if (!buffers[i]) return cudaErrorInvalidValue;
    const unsigned blocks = 1u + (extent - 1u) / {threads}u;
    nodus_cuda_pointwise<<<blocks, {threads}u, 0, stream>>>({", ".join(arguments)}, extent);
    return cudaGetLastError();
}}
"""
    return CudaScalarArtifact(source, inputs, outputs)


@dataclass(frozen=True)
class CudaComputeArtifact:
    """Generated device code and the resource order expected by its kernel."""

    source: str
    entry: str
    resource_names: tuple[str, ...]
    resource_dtypes: tuple[str, ...]
    resource_ranks: tuple[int, ...]
    extent_order: tuple[tuple[int, str, int | None], ...]
    compile_flags: tuple[str, ...] = (
        "-std=c++17", "-O2", "-DNDEBUG", "-ffp-contract=off",
        "-fms-extensions", "-Wno-microsoft-goto",
    )


def _cuda_device_module_prelude(floored_helpers, heap_helpers):
    """Reuse the C numeric helpers that fit the device scalar domain."""
    helpers = []
    excluded = False
    for line in (*floored_helpers, *heap_helpers):
        if line.startswith("static "):
            excluded = "__int128" in line
            line = line.replace("static ", "static __device__ ", 1)
        if not excluded:
            helpers.append(line)
    return (
        "#ifndef NOMINMAX",
        "#define NOMINMAX",
        "#endif",
        "#include <cuda/atomic>",
        # A checked fault aborts the dispatch through the CUDA runtime.
        "static __device__ void turing_validation_error(uint32_t) { __trap(); }",
        *helpers,
    )


def _validate_cuda_device_closure(module, reachable, *, trace, native_sections):
    if trace or native_sections:
        raise ValueError("CUDA device C emission requires a self-contained, untraced closure")
    rejected = []
    for name in reachable:
        function = module.functions[name]
        if function.metadata.get("llvm_piece"):
            rejected.append((name, "host-linked LLVM piece"))
        for block in function.blocks.values():
            for ins in block.instrs:
                if (str(ins.op).startswith(("Thread", "Exception", "Sync"))
                        or ins.attributes.get("precision_section")
                        or ins.attributes.get("ssa_heap_allocation")
                        or any(v.dtype in {"int128", "uint128"}
                               for v in (*ins.args, ins.res) if v is not None)):
                    rejected.append((name, str(ins.op)))
    if rejected:
        raise ValueError(f"CUDA device closure has unsupported operations: {tuple(rejected[:8])!r}")


def _shader_float_division(module, function, instruction):
    """Identify a typed shader division from its exact authored document."""
    if (instruction.op != "Div" or instruction.res.dtype not in {"float32", "float64"}
            or any(arg.dtype != instruction.res.dtype for arg in instruction.args)):
        return False
    from .concordance_declarations import CANONICAL_VALUE, INGESTION_VALUE, SOURCE_SPAN, SSA_VALUE
    from .ssa_record_return_state import ssa_value_identity_cell

    book = module.metadata["identity_book"]
    digest = module.metadata.get("glsl_source_ingestion", {}).get("source_sha256")
    if not digest:
        return False
    value = ssa_value_identity_cell(function, instruction.res.id, book=book)
    if value is None:
        return False
    document = (f"glsl:{digest}", "document", ())
    pending = [value]
    visited = set()
    while pending:
        cell = pending.pop()
        if cell in visited:
            continue
        visited.add(cell)
        for cause, _stage in book.edges_into(cell):
            if cause.page == SOURCE_SPAN and cause.row[0] == document[0]:
                fact = book.page(SOURCE_SPAN).cell(cause.row, cause.column)
                if (fact.kind == "GLSLToken"
                        or (cause.row == document and fact.kind == "GLSLDocument"
                            and fact.dump_sha256 == digest)):
                    return True
                pending.append(cause)
            elif cause.page == INGESTION_VALUE and cell.page == CANONICAL_VALUE:
                pending.append(cause)
            elif ((cause.page == SSA_VALUE and cause.row == value.row)
                  or (cause.page == CANONICAL_VALUE
                      and int(cause.row[-1]) == int(instruction.res.id))):
                pending.append(cause)
    return False


def _concorded_device_atomics(module, function):
    """Select the indivisible, typed update proved by the source atomic-site row."""
    from collections import Counter
    from .concordance_declarations import SOURCE_ATOMIC_SITE

    book = module.metadata["identity_book"]
    page = book.page(SOURCE_ATOMIC_SITE)
    consumers = Counter(arg.id for block in function.blocks.values()
                        for ins in block.instrs for arg in ins.args)
    loads = {}
    suppressed = set()
    for block in function.blocks.values():
        sites = {}
        for position, ins in enumerate(block.instrs):
            row = ins.attributes.get("source_atomic_site")
            if row is not None:
                sites.setdefault(row, []).append((position, ins))
        for row, members in sites.items():
            fact = page.latest(row)
            positions, instructions = zip(*members)
            if (not isinstance(fact, tuple) or len(fact) != 5
                    or fact[0] not in {"add", "or"}
                    or fact[-1] != "sequentially-consistent"
                    or positions != tuple(range(positions[0], positions[0] + 5))):
                raise ValueError(f"CUDA cannot prove atomic region in {function.name}: {row!r}")
            first, load, combine, second, store = instructions
            arithmetic, method = ("Add", "fetch_add") if fact[0] == "add" else ("BitOr", "fetch_or")
            if tuple(str(ins.op) for ins in instructions) != (
                "GetElementPtr", "Load", arithmetic, "GetElementPtr", "Store",
            ):
                raise ValueError(f"CUDA atomic region has unexpected operations in {function.name}: {row!r}")
            if (tuple(arg.id for arg in first.args) != tuple(arg.id for arg in second.args)
                    or load.res.id != fact[2]
                    or len(load.args) != 1 or load.args[0].id != first.res.id
                    or len(combine.args) != 2 or combine.args[0].id != load.res.id
                    or tuple(a.id for a in store.args) != (combine.res.id, second.res.id)
                    or consumers[combine.res.id] != 1 or consumers[second.res.id] != 1
                    or load.res.dtype not in {"int32", "uint32"}
                    or any(value.dtype != load.res.dtype for value in (
                        first.args[0], combine.args[1], combine.res, store.args[0],
                    ))):
                raise ValueError(f"CUDA atomic region has inconsistent storage in {function.name}: {row!r}")
            loads[id(load)] = (method, combine.args[1])
            suppressed.update(id(ins) for ins in (load, combine, second, store))
    return loads, suppressed


def emit_ssa_compute_to_cuda(module, function_name: str) -> CudaComputeArtifact:
    """Emit a GLSL compute closure through the full C emitter's device target.

    The kernel receives a device-resident array of resource pointers and the
    C layout's device-resident extent array. Scalars are addresses of scalar
    cells just like the C ABI. The invocation inputs are supplied by the
    launch coordinates and therefore never occupy caller resource slots.
    """
    from .shader_stages import COMPUTE
    from .ssa_c_backend import emit_ssa_module_to_c

    receipt = module.metadata.get("glsl_source_ingestion")
    if receipt is None:
        raise ValueError("CUDA compute emission requires a GLSL source receipt")
    role_by_name = {}
    for name, builtin, component, dtype in receipt.get("builtin_inputs", ()):
        if (builtin != COMPUTE.builtin_input or component not in ("x", "y", "z")
                or dtype != "uint32"):
            raise ValueError(f"unsupported CUDA compute launch input {name!r}")
        role_by_name[name] = component
    function = module.functions[function_name]
    names = {int(value_id): name for name, value_id in function.metadata["parameter_names"]}
    c = emit_ssa_module_to_c(module, function_name, entry_name="turing_compute_body",
                            cuda_device=True)
    if c.shortfalls:
        raise ValueError(f"CUDA device C emission failed: {c.shortfalls!r}")
    if c.pool_required or c.thread_runtime_required or c.external_slots or c.release_entry_name:
        raise ValueError("CUDA compute emission requires device-owned, bounded private storage")
    if any(value_id not in names for value_id in c.buffer_order):
        raise ValueError("CUDA compute ABI requires named resource slots")
    entries = []
    invocation_locals = []
    resource_names, resource_dtypes, resource_ranks = [], [], []
    for value_id, dtype, rank in zip(c.buffer_order, c.buffer_dtypes, c.buffer_ranks, strict=True):
        name = names[value_id]
        component = role_by_name.get(name)
        if component is None:
            entries.append(f"resources[{len(resource_names)}]")
            resource_names.append(name)
            resource_dtypes.append(dtype)
            resource_ranks.append(rank)
            continue
        if dtype != "uint32" or rank != 0:
            raise ValueError(f"CUDA invocation input {name!r} has an incompatible C layout")
        local = f"invocation_{component}"
        invocation_locals.append(
            f"    uint32_t {local} = blockIdx.{component} * blockDim.{component} + threadIdx.{component};"
        )
        entries.append(f"&{local}")
    declaration = f"    void *buffers[{max(1, len(entries))}] = {{{', '.join(entries)}}};"
    kernel = "nodus_cuda_compute"
    wrapper = "\n".join((
        f'extern "C" __global__ void {kernel}(void **resources, long long *extents) {{',
        *invocation_locals, declaration, "    turing_compute_body(buffers, extents);",
        "}", "",
    ))
    return CudaComputeArtifact(c.source + "\n" + wrapper, kernel, tuple(resource_names),
                               tuple(resource_dtypes), tuple(resource_ranks), c.extent_order)
