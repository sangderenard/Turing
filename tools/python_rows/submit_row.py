"""submit_row.py PYABI [name[=path],...] [extra,import,roots]: submit one row descriptor's callable to the compiler as written.

The submitted text is the one-function wrapper (`from <module> import <callable>` / `def row(ports): return callable(ports)`);
the row's SOURCE file is admitted under its module name, other named modules by path (default engine_toy/<name>.py).
Ports come from the descriptor: float64 -> float scalar; int32/int64/uint8 -> int scalar of that dtype; bytes -> int64 rank-1 span
declared builtins.bytes. The process samples its own stack at 45, 75 and 105 s and stops itself at 118 s."""
import sys, os, pathlib, time, traceback, threading
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import probe
ROOT = pathlib.Path.cwd(); sys.path.insert(0, str(ROOT))
E = pathlib.Path("C:/dev/Powershell/engine_toy"); sys.path.insert(1, str(E))
began = time.time(); phases = []
def _watch(main=threading.main_thread().ident):
    for mark in (45, 30, 30, 13):
        time.sleep(mark)
        frames = traceback.extract_stack(sys._current_frames()[main])
        print(f"WATCH +{time.time()-began:.0f}s: " + " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(frames[-10:])), flush=True)
    print(f"STOPPED BY LIMIT ({time.process_time():.0f} processor seconds) at {time.time()-began:.0f}s; phases so far: {phases[-6:]}", flush=True); os._exit(3)
threading.Thread(target=_watch, daemon=True).start()
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.extraction_contract import ExtractionContract
abi = probe.read_pyabi(sys.argv[1]); source = pathlib.Path(abi["source"]); callee = abi["callable"]
values = [{"function": "row", "parameter": name, **({"storage": "span", "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"} if kind == "bytes" else
           {"storage": "scalar", "dtype": kind, "rank": 0, "python_type": "builtins.float" if kind == "float64" else "builtins.int"})} for name, kind in abi["inputs"]]
sources = [(abi["module"], source)]
for item in filter(None, (sys.argv[2].split(",") if len(sys.argv) > 2 else [])):
    name, _, path = item.partition("="); sources.append((name, pathlib.Path(path) if path else E / f"{name}.py"))
sys.path.insert(1, str(source.parent))
for extra_root in filter(None, (sys.argv[3].split(",") if len(sys.argv) > 3 else [])): sys.path.insert(1, extra_root)
contract = ExtractionContract(ROOT / "extraction_contracts" / "program_extraction.yaml").with_sources(sources).with_program_abi({"records": {}, "bindings": [], "values": values})
params = ", ".join(v["parameter"] for v in values)
text = f"from {abi['module']} import {callee}\n\ndef row({params}):\n    return {callee}({params})\n"
def progress(event):
    label = str(event)[:70]
    if not phases or phases[-1][1] != label: phases.append((round(time.time() - began, 1), label))
started = time.time()
try:
    module, outputs, exports = lower_ast_source_to_ssa(text, "row", name=abi["module"] + "_row", source_module=abi["module"] + "_row",
                                                       extraction_contract=contract, progress=progress, progress_bars=False)
    print(f"LOWERED {abi['module']}.{callee} in {time.time()-started:.1f}s; functions {len(module.functions)}; exports {exports}", flush=True)
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    print(f"EMITTED complete={artifact.complete} shortfalls={artifact.shortfalls!r:.400} dtypes={artifact.buffer_dtypes}", flush=True)
except BaseException as error:
    tb = traceback.extract_tb(error.__traceback__)
    print(f"STOP {abi['module']}.{callee} {time.time()-started:.1f}s (imports {started-began:.1f}s) {type(error).__name__}: {str(error)[:2200]}", flush=True)
    print("  at " + " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(tb[-7:])), flush=True)
    print(f"  processor seconds {time.process_time():.0f}")
    print("  last phases:", phases[-4:], flush=True)
