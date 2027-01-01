"""One compile attempt of the authored YoungMan algorithm, through the public entry.

Usage (system Python 3.11, from the turing root; TMP/TEMP off C:)::

    py -3.11 -u tools/youngman_compile_attempt.py geometry float64 OUT_DIR
    py -3.11 -u tools/youngman_compile_attempt.py constructor float64 OUT_DIR

``geometry`` wraps ``CompositeGeometry(...).configure_geometry(...)``;
``constructor`` wraps the full ``YoungManAlgorithm(...)`` constructor and
returns its maps.  Either wrapper is the one global-scope function that the
public entry ``lower_ast_source_to_ssa`` accepts; ``young_man_algorithm.py``
itself is never edited to suit the compiler.

The attempt writes, under OUT_DIR:

* ``phases.log``: timestamped phase lines from the first second;
* ``stacks.log``: the main thread's stack every 60 s (a watchdog thread, not a
  faulthandler timer), so a long phase shows where it is;
* ``traceback.txt`` and a ``STOP`` phase line at the first refusal;
* ``accepted-ssa.pkl`` once SSA is accepted, then ``llvm/`` and a
  ``LLVM RAN`` phase line once the native artifact has run.

"Compiled" means the LLVM artifact was emitted, built and ran.  SSA alone is
not compiled.  See docs/YOUNGMAN_COMPILE.md for the stop table.
"""
from __future__ import annotations

import os
import pickle
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ENTRIES = {
    "geometry": (
        "geometry_entry",
        '''from src.common.tensors.youngman.young_man_algorithm import CompositeGeometry
def geometry_entry():
    geometry = CompositeGeometry(geometry="tetrahedron", precision={precision!r}, device="cpu")
    return geometry.configure_geometry("tetrahedron", 1.0, False)
''',
    ),
    "constructor": (
        "ym_entry",
        '''from src.common.tensors.youngman.young_man_algorithm import YoungManAlgorithm
def ym_entry():
    algorithm = YoungManAlgorithm(geometry="tetrahedron", density=1.0, save_dir={maps!r}, device="cpu", precision={precision!r})
    return (algorithm.vertex_offsets, algorithm.edge_pairs, algorithm.edge_lengths,
            algorithm.active_vertex_map, algorithm.triangle_map, algorithm.triangle_mask,
            algorithm.force_map, algorithm.torque_map, algorithm.centroids)
''',
    ),
}


def _observe(out: Path, interval: float = 60.0):
    log = open(out / "phases.log", "a", encoding="utf-8", buffering=1)
    started = time.monotonic()

    def phase(message: str) -> None:
        log.write(f"[{time.monotonic() - started:9.1f}s] {message}\n")

    _start_watchdog(out, started, interval)
    phase(f"pid {os.getpid()} started")
    return phase


def _start_watchdog(out: Path, started: float, interval: float = 60.0):
    def watchdog() -> None:
        main = threading.main_thread().ident
        while True:
            time.sleep(interval)
            frame = sys._current_frames().get(main)
            with open(out / "stacks.log", "a", encoding="utf-8") as stream:
                stream.write(f"===== {time.monotonic() - started:9.1f}s\n")
                if frame is not None:
                    stream.write("".join(traceback.format_stack(frame)[-25:]))

    threading.Thread(target=watchdog, daemon=True).start()


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[0] not in ENTRIES:
        print(__doc__)
        return 2
    kind, precision, out = argv[0], argv[1], Path(argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    phase = _observe(out)
    os.chdir(ROOT)

    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.common.tensors.linalg import norm

    entry, template = ENTRIES[kind]
    source = template.format(precision=precision, maps=str(out / "maps"))
    contract = ExtractionContract(ROOT / "extraction_contracts" / "program_extraction.yaml")
    try:
        module, outputs, exports = lower_ast_source_to_ssa(
            source, entry, extraction_contract=contract,
            tensor_code_references={"norm": norm},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=phase, progress_bars=False,
        )
        with (out / "accepted-ssa.pkl").open("wb") as stream:
            pickle.dump((module, outputs, exports), stream)
        phase("SSA accepted and saved")
        name, = exports
        artifact = emit_ssa_function_to_llvm(module, name, entry_name=entry)
        if not artifact.complete:
            for item in artifact.shortfalls:
                phase(f"SHORTFALL {item}")
            phase("STOP llvm-emission")
            return 1
        native = compile_artifact(artifact, directory=out / "llvm")
        prepare_artifact_execution(native, {}).run()
        phase("LLVM RAN " + repr([(v.dtype, tuple(v.shape)) for v in outputs[name]]))
        return 0
    except BaseException as error:
        phase("STOP " + type(error).__name__ + ": " + str(error)[:2000])
        (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
