"""repros.py [--md OUT.md] CASE...: lower each small program in repro_cases.json once and print LOWERED or the exact stop.

Run from a Turing checkout with the system python 3.11:  python <this folder>/repros.py bytes_length
A case is {"source": text, "ports": {parameter: kind}}; the entry is `root`. Kinds: float64 / int64 / int32 / uint8 are scalars;
bytes is an int64 rank-1 span declared builtins.bytes (one element per byte); ndarray and list are float64 rank-1 spans.
One compile at a time; the process stops itself if one case passes 115 s."""
import sys, os, json, time, pathlib, threading, traceback
sys.path.insert(0, str(pathlib.Path.cwd()))
HERE = pathlib.Path(__file__).parent; CASES = json.loads((HERE / "repro_cases.json").read_text(encoding="utf-8"))
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.extraction_contract import ExtractionContract
SPAN = {"bytes": ("int64", "builtins.bytes"), "ndarray": ("float64", "numpy.ndarray"), "list": ("float64", "builtins.list")}
mark = [time.time(), ""]
def _limit(main=threading.main_thread().ident):
    while True:
        time.sleep(5)
        if time.time() - mark[0] > 115:
            frames = traceback.extract_stack(sys._current_frames()[main])
            print(f"{mark[1]}: STOPPED BY LIMIT at 115 s in " + " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(frames[-8:])), flush=True); os._exit(3)
threading.Thread(target=_limit, daemon=True).start()
args = sys.argv[1:]; md = None
if args[:1] == ["--md"]: md = pathlib.Path(args[1]); args = args[2:]
lines = []
for name in (args or CASES):
    case = CASES[name]
    values = [{"function": "root", "parameter": p, **({"storage": "span", "dtype": SPAN[k][0], "rank": 1, "python_type": SPAN[k][1]} if k in SPAN else
               {"storage": "scalar", "dtype": k, "rank": 0, "python_type": "builtins.float" if k == "float64" else "builtins.int"})} for p, k in case["ports"].items()]
    contract = ExtractionContract(pathlib.Path.cwd() / "extraction_contracts" / "program_extraction.yaml").with_program_abi({"records": {}, "bindings": [], "values": values})
    mark[:] = [time.time(), name]
    try:
        lower_ast_source_to_ssa(case["source"], "root", name="repro", source_module="repro", extraction_contract=contract, progress=lambda _: None, progress_bars=False)
        result = f"LOWERED in {time.time()-mark[0]:.0f} s"
    except Exception as error:
        tb = traceback.extract_tb(error.__traceback__)
        result = f"STOP at {time.time()-mark[0]:.0f} s, {type(error).__name__}: {str(error)[:900]}\n  raised at " + " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(tb[-4:]))
    print(f"{name}: {result}", flush=True)
    lines.append(f"### {name}\n\nPorts: `{json.dumps(case['ports'])}`. Command: `python repros.py {name}`\n\n```python\n{case['source'].rstrip()}\n```\n\nNow:\n\n```\n{result}\n```\n")
    if md: md.write_text("\n".join(lines), encoding="utf-8")
