"""Compile a SymPy law into the LLVM product of a Nodus CPU law row, with its layout manifest.

The law is lowered once through the public piece schedule
(``native_package.pieces_from_equations``, batch = instances, usually 1) and
its DLL is copied beside a manifest the Nodus row reads
(``nodus/include/cpu_fabric_dispatch_tool.h``: the law layout of the CPU law
row; ``nodus/tests/law_row_canvas_test.cpp`` reads it):

    nodus.cpu-law-row.v1
    law <name>
    dll <path>
    entry <symbol>
    batch <instances>
    input <buffer> <feed> <column> sample|state|parameter
    output <buffer> <feed> <column> sample
    state <output feed> <state input feed>
    value <column> <float64, repr>

Buffers are the law's public ABI in order -- its arguments, then its
outputs -- and the feed of buffer ``i`` is ``i`` (feed = library address
``base + i``). Per-sample columns (the signal inputs and every output) hold
``steps * batch`` values in the library; state and parameter columns hold
``batch``. ``state`` pairs carry a next-state output back into its state
input after every step. ``value`` lines give the initial state and the
parameter constants.

The ABI is checked, not assumed: positional float64 buffers of shape
(batch,), no runtime extents, no constant (bufferless) outputs, the buffer
order equal to the arguments' then the outputs' value ids.

    python tools/build_law_nodus_row.py --board <file.py>:<BOARD> --output <dir> \
        [--value name=value ...] [--batch 1]

A board is an object with ``key``, ``law()`` (the equations), ``state``
({state column: next-state column}), ``signal_input`` and ``parameters``
({column: default}); ``--value`` adds or overrides values.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCHEMA = "nodus.cpu-law-row.v1"


def build(name: str, equations: Sequence[Any], state: Mapping[str, str], sample_inputs: Sequence[str],
          values: Mapping[str, float], directory: Path, batch: int = 1) -> dict[str, Any]:
    """Lower ``equations`` as law ``name`` and stage its row product and manifest in ``directory``."""

    from src.compiler.native_package import pieces_from_equations

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    piece = pieces_from_equations({name: tuple(equations)}, int(batch), directory=directory / "pieces")[name]
    artifact = piece.artifact
    arguments, outputs = tuple(piece.argument_names), tuple(piece.output_names)
    if piece.constant_outputs:
        raise RuntimeError(f"{name}: outputs {sorted(piece.constant_outputs)} reduce to constants and have no buffer")
    ids = tuple(piece.argument_ids) + tuple(piece.output_ids[output] for output in outputs)
    if tuple(artifact.buffer_order) != ids or len(set(ids)) != len(ids):
        raise RuntimeError(f"{name}: buffer ABI is not the arguments then the outputs: {artifact.buffer_order} vs {ids}")
    if artifact.extent_order:
        raise RuntimeError(f"{name}: the product reads runtime extents {artifact.extent_order}; the row passes none")
    if any(tuple(shape) != (int(batch),) for shape in artifact.buffer_shapes):
        raise RuntimeError(f"{name}: buffer shapes {artifact.buffer_shapes} are not ({batch},)")
    if any(dtype != "double" for dtype in artifact.buffer_dtypes):
        raise RuntimeError(f"{name}: buffer dtypes {artifact.buffer_dtypes} are not double")
    if artifact.library_path is None:
        raise RuntimeError(f"{name}: the law was not linked")
    unknown = [column for column in (*state, *sample_inputs) if column not in arguments]
    unknown += [column for column in state.values() if column not in outputs]
    if unknown:
        raise RuntimeError(f"{name}: columns {unknown} are not in the law's ABI")
    role = {column: "sample" if column in sample_inputs else "state" if column in state else "parameter"
            for column in arguments}
    missing = [column for column in arguments if role[column] != "sample" and column not in values]
    if missing:
        raise RuntimeError(f"{name}: no value for state/parameter columns {missing}")
    feed = {column: index for index, column in enumerate(arguments)}
    feed.update({column: len(arguments) + index for index, column in enumerate(outputs)})

    dll = directory / Path(artifact.library_path).name
    shutil.copy2(artifact.library_path, dll)
    lines = [SCHEMA, f"law {name}", f"dll {dll}", f"entry {artifact.name}", f"batch {int(batch)}"]
    lines += [f"input {feed[c]} {feed[c]} {c} {role[c]}" for c in arguments]
    lines += [f"output {feed[c]} {feed[c]} {c} sample" for c in outputs]
    lines += [f"state {feed[nxt]} {feed[column]}" for column, nxt in state.items()]
    lines += [f"value {c} {float(values[c])!r}" for c in arguments if role[c] != "sample"]
    manifest = directory / f"{name}.law-row.txt"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"schema": SCHEMA, "manifest": str(manifest), "dll": str(dll), "entry": artifact.name,
            "batch": int(batch), "inputs": list(arguments), "outputs": list(outputs),
            "roles": role, "state": dict(state)}


def _board(spec: str):
    path, _, attribute = spec.rpartition(":")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return getattr(module, attribute)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", required=True, help="<file.py>:<BOARD>")
    parser.add_argument("--output", required=True, type=Path, help="user-owned product directory")
    parser.add_argument("--value", action="append", default=[], help="column=value (adds or overrides a value)")
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    board = _board(args.board)
    values = {str(k): float(v) for k, v in dict(board.parameters).items()}
    for item in args.value:
        column, _, text = item.partition("=")
        values[column] = float(text)
    receipt = build(board.key, board.law(), dict(board.state), (board.signal_input,), values, args.output, args.batch)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
