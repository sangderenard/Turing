"""build_row.py PYABI TARGET: lower the row's module as written for TARGET, emit LLVM, link, and print the library and its buffer ABI."""
import sys, pathlib, time, shutil, json
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import parity, probe
abi = probe.read_pyabi(sys.argv[1]); target = sys.argv[2]
text = pathlib.Path(abi["source"]).read_text(encoding="utf-8")
if "--def" in sys.argv:   # submit only the callable's own def text (a large module reduces every function in it)
    import ast
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == abi["callable"])
    text = "\n".join(text.splitlines()[node.lineno - 1:node.end_lineno]) + "\n"
began = time.time()
module, outputs, exports = parity.lower(text, abi["callable"], dict(abi["inputs"]), abi["module"], target=target)
from src.compiler.ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm
artifact = emit_ssa_function_to_llvm(module, exports[0])
if not artifact.complete:
    sys.exit("LLVM shortfalls: " + "; ".join(f"{s.function}: {s.operation}: {s.reason}" for s in artifact.shortfalls[:6]))
folder = pathlib.Path(__import__("os").environ.get("PYTHON_ROWS_OUT") or __import__("tempfile").gettempdir()) / "python_rows" / "build" / (f"{abi['module']}.{abi['callable']}" + (".bytes" if any(k == "bytes" for _, k in abi["inputs"]) else "")) / target
built = compile_artifact(artifact, directory=folder / "work", optimization="O3")
library = folder / f"{abi['module']}_{abi['callable']}{'.dll' if target.startswith('windows') else '.so'}"
shutil.copyfile(built.library_path, library)
root = module.functions[exports[0]]
names = {int(v): k for k, v in dict(root.metadata["parameter_names"]).items()}
results = [int(v.id) for v in outputs[exports[0]]]
record = {"target": target, "library": library.name, "bytes": library.stat().st_size, "entry": artifact.name,
          "buffers": [names.get(int(i), f"result[{results.index(int(i))}]" if int(i) in results else f"?{i}") for i in artifact.buffer_order],
          "buffer_dtypes": [str(d) for d in getattr(artifact, "buffer_dtypes", ())],
          "extents": list(artifact.extent_order), "needs_validation_runtime": bool(artifact.needs_validation_runtime)}
(folder / "row.program.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
shutil.rmtree(folder / "work", ignore_errors=True)
print(f"{target}: {library} {record['bytes']} bytes in {time.time()-began:.0f}s\n{json.dumps(record)}", flush=True)
