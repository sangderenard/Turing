"""Exercise the YoungMan PRNG paths through the public source entry.

Run one case at a time, for example from the Turing root with
py -3.11 -u tools/youngman_prng_attempt.py native F:/scratch/me/prng-native
py -3.11 -u tools/youngman_prng_attempt.py authored_full F:/scratch/me/prng-draw
py -3.11 -u tools/youngman_prng_attempt.py authored F:/scratch/me/prng-authored

The authored case isolates the seed producer. A refusal here precludes
a source-seeded fill. Never report a seed-only run as an entire draw.
"""

import argparse
import json
import os
import pickle
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SOURCES = {
    "native": """from src.common.tensors import AbstractTensor
from src.common.tensors.abstraction_methods.random import RANDOM_KIND

def root():
    return AbstractTensor.random_tensor((3,), device="cpu", kind=RANDOM_KIND.PRNG)
""",
    "authored": """from src.common.tensors.abstraction_methods.random import (
    CSPRNG_ALGO, SplitMix64, make_csprng,
)

def root():
    cs = make_csprng(CSPRNG_ALGO.CHACHA20)
    seed = int.from_bytes(cs.random_bytes(8), "little")
    sm = SplitMix64(seed)
    return sm.next_u64(), sm.next_u64()
""",
}
SOURCES["authored_full"] = SOURCES["native"]


def authored_draw_policy(sheet, directory):
    """Use the exact creation definition for the public tensor operation."""
    import yaml

    from src.common.tensors.abstraction_methods.creation import random_tensor
    from src.common.tensors.operator_catalog import canonical_operator_name

    policy = yaml.safe_load(sheet.read_text(encoding="utf8"))
    policy["roots"] = {
        key: [str((sheet.parent / path).resolve()) for path in paths]
        for key, paths in policy["roots"].items()
    }
    policy["rules"].insert(0, {
        "id": "authored-draw-source",
        "match": {"identity": "src.common.tensors.abstraction_methods.creation.random_tensor"},
        "action": "ingest_python",
        "parameters": {"follow_reachable_calls": True},
    })
    authored_sheet = directory / "authored_extraction.yaml"
    authored_sheet.write_text(yaml.safe_dump(policy), encoding="utf8")
    return authored_sheet, {canonical_operator_name("random_tensor"): random_tensor}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=SOURCES)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    from tools.youngman_compile_attempt import _start_watchdog
    _start_watchdog(out, time.monotonic())

    import numpy as np
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.identity_concordance import concordance_report
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    sheet = ROOT / "extraction_contracts/program_extraction.yaml"
    source_references = {}
    if args.case == "authored_full":
        sheet, source_references = authored_draw_policy(sheet, out)

    start = time.perf_counter()
    record = {"case": args.case, "stage": "lower", "runtime_us": None}
    with (out / "phases.log").open("w", encoding="utf8") as phases:
        def report(message):
            print(f"{time.perf_counter()-start:.3f} {message}", file=phases, flush=True)

        try:
            module, outputs, exports = lower_ast_source_to_ssa(
                SOURCES[args.case], "root", name="youngman_prng_" + args.case,
                extraction_contract=ExtractionContract(sheet),
                tensor_ssa_reference=c_backend_repository_ssa_reference(),
                tensor_code_references=source_references,
                progress=report, progress_bars=False, identity_log_level="summary",
            )
            lowered = time.perf_counter()
            record["lower_s"] = lowered - start
            record["stage"] = "emit"
            with (out / "accepted-ssa.pkl").open("wb") as snapshot:
                pickle.dump((module, outputs, exports), snapshot)
            for name in exports:
                for block in module.functions[name].blocks.values():
                    for instr in block.instrs:
                        report((instr.op, instr.attributes.get("callee"),
                                instr.attributes.get("tensor_candidate"),
                                tuple(v.id for v in instr.args),
                                None if instr.res is None else
                                (instr.res.id, instr.res.dtype, instr.res.shape)))
            emit_start = time.perf_counter()
            audit = concordance_report(module).splitlines()[0]
            record["audit"] = audit
            if not audit.endswith(", 0 finding(s)"):
                raise ValueError(audit)
            entry, = exports
            artifact = emit_ssa_function_to_llvm(module, entry)
            if not artifact.complete:
                raise ValueError(artifact.shortfalls)
            if artifact.external_slots:
                raise ValueError("unexpected external-function slots")
            if args.case == "authored_full" and artifact.needs_prng_runtime:
                raise ValueError("the authored draw selected the native PRNG takeover")
            record["native_calls"] = [
                plan["identity"] for plan in artifact.external_reference_thunks
            ]
            emitted = time.perf_counter()
            record.update(stage="build", emit_s=emitted - emit_start)
            native = compile_artifact(artifact, directory=out / "llvm")
            built = time.perf_counter()
            record.update(stage="execute", build_s=built - emitted,
                          total_build_s=built - emit_start + lowered - start)
            prepared = prepare_artifact_execution(native, {})
            results = outputs[entry]

            def read():
                return [prepared.buffers[item.id].copy() for item in results]

            first = time.perf_counter_ns()
            prepared.run()
            record["first_run_us"] = (time.perf_counter_ns() - first) / 1000
            a = read()
            prepared.run()
            b = read()
            if args.case in {"native", "authored_full"}:
                for sample, in (a, b):
                    if sample.shape != (3,) or sample.dtype != np.float64 or not np.all(
                            (0 <= sample) & (sample < 1)):
                        raise ValueError("invalid three-element draw")
            if all(np.array_equal(x, y) for x, y in zip(a, b)):
                raise ValueError("repeated draws with unset module seed")
            for _ in range(50):
                prepared.run()
            batch, samples = 250, []
            for _ in range(21):
                before = time.perf_counter_ns()
                for _ in range(batch):
                    prepared.run()
                samples.append((time.perf_counter_ns() - before) / (1000 * batch))
            record.update(stage="ran", batch=batch, batches=len(samples),
                          runtime_us=statistics.median(samples),
                          p95_batch_us=sorted(samples)[19], batch_means_us=samples)
            report("LLVM ran")
        except Exception as error:
            record.update(stop_s=time.perf_counter()-start, error=type(error).__name__,
                          detail=str(error)[:2000])
            (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf8")
            report(f"STOP {type(error).__name__} {error}")
            raise
        finally:
            text = json.dumps(record, indent=2)
            (out / "metrics.json").write_text(text + "\n", encoding="utf8")
            print(text)


if __name__ == "__main__":
    main()
