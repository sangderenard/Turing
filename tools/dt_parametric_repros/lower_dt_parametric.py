"""Lower the dt system with no laws, every extent parametric (batch, participants).

Same request lowered_system builds (module source + generated source, same
extraction contract, same options), with pieces=[] -- so the controller,
Targets, STController and PieceState all stay parametric inputs.  Lowering
only: no C emission, no native build.
"""
import faulthandler
import inspect
import sys
import time

# no watchdog: the run gets all the time it needs

sys.path.insert(0, ".")
import examples.llvm_dt_system as dts  # noqa: E402
from src.common.tensors import AbstractTensor  # noqa: E402
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (  # noqa: E402
    c_backend_repository_ssa_reference,
)

T0 = time.perf_counter()


def progress(message):
    print(f"[{time.perf_counter() - T0:8.1f}s] {message}", flush=True)


pieces = []
channel_names = tuple(dts.DT_CHANNEL_NAMES)
bindings = dts.bind_pieces(pieces, channel_names=channel_names)
generated = dts.generated_source(pieces, channel_names=channel_names)
print("---- generated source (the no-law step) ----")
print(generated)
print("--------------------------------------------", flush=True)

entry = "dt_system_over"
batch = None  # parametric: the state columns are runtime-length spans
source = inspect.getsource(dts) + "\n\n" + generated
request_options = dict(
    python_bindings={"AbstractTensor": AbstractTensor, **bindings},
    tensor_ssa_reference=c_backend_repository_ssa_reference(),
    runtime_closure_only=True, name="llvm_dt_system_parametric",
    extraction_contract=dts.dt_system_contract(entry, (), batch, None,  # participants parametric
                                               channel_names=channel_names),
    progress=progress,
    retain_linked_piece_bodies=False,
)

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa  # noqa: E402

progress("lowering dt_system_over (no laws) to repository SSA")
module, _outputs, exports = lower_ast_source_to_ssa(
    [{"label": entry, "source": source, "entrypoint": entry, "options": request_options}],
    source_compilation="parallel", partitioned_options={},
)[0]
progress(f"LOWERED: exports={exports} functions={len(module.functions)}")
for name, function in sorted(module.functions.items()):
    blocks = getattr(function, "blocks", ())
    ninstr = sum(len(getattr(b, "instructions", ())) for b in blocks)
    print(f"  {name}: blocks={len(blocks)} instructions={ninstr}")
