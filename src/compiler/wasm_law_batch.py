"""A scalar law as one WebAssembly batch kernel, with a manifest a page can load.

The web standard for hot loops over a compiled law. Nothing here is a new
lowering; it is the order the existing pieces must run in, and the record a
host needs to drive the result without calling Wasm once per row:

1. the work contract's exp/log signal cores, as ``emit_ssa_function_to_wasm``
   applies them under ``trig_solver="continuous"`` (``_exp_log_signal_cores``);
2. ``ssa_scalar_batch.add_scalar_batch``: a compiler-owned counted loop that
   calls the law once per row through its declared results, reading and
   writing typed column spans (the Studio candidate batches use it too);
3. ``emit_ssa_module_to_wasm_core``: the loop and the law as one module.

The manifest (``SCHEMA``) names every column, so a host binds by name, not by
position:

- ``entry``: the exported function. It takes ``count`` (i32), then each
  ``parameters`` entry in order: ``["buffer", id]`` is the byte offset of a
  column the host allocated in ``memory``; ``["f64", id]`` is a shared scalar
  passed by value.
- ``columns``: ``{"name", "id", "dtype", "role"}``; role is ``input``,
  ``shared`` (one value for the whole batch) or ``output``.
- ``capacity``: the most rows one call may take; ``count`` above it is refused
  by the kernel's own guard.
- ``reserved_bytes``: memory the module uses itself; columns go above it.
- ``imports``: ``[module, field, arity]``. ``turing.turing_validation_error``
  receives a signal core's fault code, after which the call traps, so a batch
  that faulted throws and publishes nothing.
"""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

SCHEMA = "turing.wasm-law-batch.v1"


def build_wasm_law_batch(module: Any, function_name: str, *, capacity: int,
                         shared: Sequence[str] = (), contract: Any = None,
                         trig_solver: str = "continuous") -> tuple[bytes, dict]:
    """``function_name`` in ``module`` (a compiled scalar law: argument and
    output names in its metadata) as a batch kernel of ``capacity`` rows.
    ``shared`` names the arguments that take one value per batch.

    Returns ``(binary, manifest)``. Raises ``ValueError`` with the emitter's
    shortfalls when the module lane cannot spell the law."""

    from .identity_concordance import _ACTIVE_IDENTITY_BOOK
    from .ssa_scalar_batch import add_scalar_batch
    from .ssa_wasm_backend import _exp_log_signal_cores, emit_ssa_module_to_wasm_core
    from .work_contract import active_contract

    contract = contract or active_contract()
    law = module.functions[function_name]
    names = tuple(str(n) for n in law.metadata.get("argument_names") or ())
    outputs = tuple(str(n) for n in law.metadata.get("output_names") or ())
    if len(names) != len(law.args):
        raise ValueError(f"{function_name}: argument names do not cover its formals")
    unknown = set(shared) - set(names)
    if unknown:
        raise ValueError(f"{function_name}: no argument named {sorted(unknown)}")
    if str(trig_solver) == "continuous" and any(
            str(i.op) in {"Exp", "Log"} for b in law.blocks.values() for i in b.instrs):
        module = _exp_log_signal_cores(module, function_name, contract)
        law = module.functions[function_name]

    book = module.metadata["identity_book"]
    token = _ACTIVE_IDENTITY_BOOK.set(book)
    try:
        shared_ids = tuple(law.args[names.index(n)].id for n in shared)
        wrapper, input_ids, output_ids = add_scalar_batch(
            module, function_name, capacity=capacity, shared_argument_ids=shared_ids)
        artifact = emit_ssa_module_to_wasm_core(module, wrapper.name)
    finally:
        _ACTIVE_IDENTITY_BOOK.reset(token)
    if not artifact.complete:
        raise ValueError(f"{function_name}: " + "; ".join(s.reason for s in artifact.shortfalls))

    dtype = dict(zip(artifact.buffer_order, artifact.buffer_dtypes))
    columns = []
    for name, value_id in zip(names, input_ids):
        role = "shared" if name in shared else "input"
        columns.append({"name": name, "id": int(value_id), "role": role,
                        "dtype": dtype.get(value_id, "float64")})
    if len(outputs) != len(output_ids):
        outputs = tuple(f"output_{k}" for k in range(len(output_ids)))
    for name, value_id in zip(outputs, output_ids):
        columns.append({"name": name, "id": int(value_id), "role": "output",
                        "dtype": dtype.get(value_id, "float64")})
    manifest = {
        "schema": SCHEMA,
        "law": function_name,
        "entry": artifact.name,
        "capacity": int(capacity),
        "contract": getattr(contract, "name", str(contract)),
        "trig_solver": str(trig_solver),
        "parameters": [list(p) for p in artifact.parameters],
        "columns": columns,
        "reserved_bytes": int(artifact.reserved_bytes),
        "imports": [list(i) for i in artifact.imports],
        "bytes": len(artifact.binary),
        "sha256": hashlib.sha256(artifact.binary).hexdigest(),
    }
    return artifact.binary, manifest
