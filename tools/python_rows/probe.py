"""Lower one Python row callable as written, from its .pyabi, and report the stop or the SSA."""
import sys, time, faulthandler; faulthandler.enable()
import sys, time, faulthandler, traceback, pathlib, re
ROOT = pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))

def read_pyabi(path):
    abi = {"inputs": [], "outputs": []}
    for line in pathlib.Path(path).read_text().splitlines():
        m = re.match(r'(\w+)\s+"([^"]*)"(?:\s+(\w+))?', line)
        if not m:
            continue
        key, text, kind = m.groups()
        if key == "INPUT": abi["inputs"].append((text, kind))
        elif key == "OUTPUT": abi["outputs"].append((text, kind))
        else: abi[key.lower()] = text
    return abi

def lower(pyabi, target=None, values_extra=()):
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    abi = read_pyabi(pyabi)
    source = pathlib.Path(abi["source"]).read_text(encoding="utf-8")
    entry = abi["callable"]
    values = [{"function": entry, "parameter": name, "storage": "scalar", "dtype": kind, "rank": 0,
               "python_type": "builtins.float" if kind == "float64" else "builtins.int"}
              for name, kind in abi["inputs"] if kind != "bytes"]
    values += list(values_extra)
    contract = ExtractionContract(ROOT / "extraction_contracts" / "program_extraction.yaml").with_program_abi(
        {"records": {}, "bindings": [], "values": values})
    began = time.time()
    module, outputs, exports = lower_ast_source_to_ssa(
        source, entry, name=abi["module"], source_module=abi["module"], runtime_closure_only=True,
        extraction_contract=contract, build_target=target, progress_bars=False,
        progress=(lambda line, t0=time.time(): print(f'[{time.time()-t0:6.1f}] {str(line)[:230]}', flush=True)))
    print(f"lowered {entry} in {time.time()-began:.1f} s; exports {exports}", flush=True)
    return abi, module, outputs, exports

if __name__ == "__main__":
    try:
        abi, module, outputs, exports = lower(sys.argv[1])
        root = module.functions[exports[0]]
        print("args", [(v.id, getattr(v, 'dtype', None)) for v in root.args])
        print("outputs", [(v.id, getattr(v, 'dtype', None)) for v in outputs[exports[0]]])
        print("parameter_names", root.metadata.get("parameter_names"))
        ops = {}
        for f in module.functions.values():
            for b in f.blocks.values():
                for i in b.instrs:
                    ops[i.op] = ops.get(i.op, 0) + 1
        print("functions", len(module.functions), "ops", ops)
    except BaseException as error:
        traceback.print_exc(limit=12)
        print("STOP", type(error).__name__, str(error)[:1500])
        sys.exit(1)
