"""Deploy a straight-line f64 scalar C lowering as a pointwise CUDA job.

The exported launch ABI takes input buffers followed by output buffers and a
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
