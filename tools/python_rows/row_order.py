"""row_order.py PYABI OUT [name[=path],...] [extra,import,roots] [--limit=S] [--list]: one Python row in the owner's order.

1. The row's callable as written, native only.
2. If that stops, the same text with the call-out contract: the sheet's own `cpython-c-api` rule for each callable the row
   calls, so those calls stay calls into Python. The list is read from the row's source and the live objects, never written
   by hand:  `leaving`  every call that leaves the row's own module, from anything the callable reaches in that module;
             `direct`   every call the callable's own body makes, its own module's functions included.
3. If neither works it stays the Python call it is; the record keeps what stopped each try.

Each try is a process of its own with a time limit, one after another. The Turing used is the checkout this file stands in. The record is
OUT/<module>.<callable>[.bytes].json; libraries go in OUT beside it. `--list` prints the call-out lists and submits nothing."""
import ast, importlib, inspect, json, os, pathlib, subprocess, sys, textwrap, threading, time, traceback, typing

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENGINE = pathlib.Path(os.environ.get("ENGINE_TOY", "C:/dev/Powershell/engine_toy"))
SHEET = ROOT / "extraction_contracts" / "program_extraction.yaml"
NATIVE_ALREADY = {"builtins", "math"}          # the compiler's own vocabulary; never a call-out
sys.path[:0] = [str(HERE), str(ROOT)]
sys.path.insert(2, str(ENGINE))
import probe  # noqa: E402


def row_of(arguments):
    abi = probe.read_pyabi(arguments[0])
    source = pathlib.Path(abi["source"])
    for extra in (str(source.parent), *filter(None, (arguments[3].split(",") if len(arguments) > 3 else []))):
        sys.path.insert(1, extra)
    sources = [(abi["module"], source)]
    for item in filter(None, (arguments[2].split(",") if len(arguments) > 2 else [])):
        name, _, path = item.partition("=")
        sources.append((name, pathlib.Path(path) if path else ENGINE / f"{name}.py"))
    return abi, sources


def _resolve(node, names):
    """The live object a call's function expression names, or None when only a running program knows it."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _resolve(node.value, names)
        return getattr(owner, node.attr, None) if inspect.ismodule(owner) or inspect.isclass(owner) else None
    return None


def call_outs(module, name, depth):
    """({identity: result dtype}, [calls on a value, which no rule can name])."""
    found, on_values, waiting, seen = {}, [], [getattr(module, name)], set()
    while waiting:
        function = waiting.pop()
        if function in seen:
            continue
        seen.add(function)
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        names = dict(vars(module))
        for node in ast.walk(tree):                               # imports written inside the body
            if isinstance(node, ast.Import):
                for item in node.names:
                    whole = importlib.import_module(item.name)
                    names[item.asname or item.name.split(".")[0]] = whole if item.asname else sys.modules[item.name.split(".")[0]]
            elif isinstance(node, ast.ImportFrom) and node.module:
                for item in node.names:
                    names[item.asname or item.name] = getattr(importlib.import_module(node.module), item.name, None)
        inner = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)} - {function.__name__}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = None if isinstance(node.func, ast.Name) and node.func.id in inner else _resolve(node.func, names)
            if target is None:
                if isinstance(node.func, ast.Attribute):
                    on_values.append(ast.unparse(node.func))
                continue
            home = str(getattr(target, "__module__", None) or "")
            if home.split(".")[0] in NATIVE_ALREADY:
                continue
            if home == module.__name__ and depth == "leaving" and inspect.isfunction(target):
                waiting.append(target)
                continue
            try:
                returned = typing.get_type_hints(target).get("return") if inspect.isfunction(target) else None
            except Exception:
                returned = None
            found[(home, getattr(target, "__qualname__", ""))] = {float: "float64", int: "int64", bool: "bool"}.get(returned, "opaque_ref")
    return found, sorted(set(on_values))


def call_out_sheet(found, out, stem):
    """The repository's sheet with one of its own cpython-c-api rules per callable, after the rules it already has: a callable
    the sheet names keeps the result it states (time.perf_counter is a float64)."""
    import yaml
    raw = yaml.safe_load(SHEET.read_text(encoding="utf-8"))
    pattern = next(rule for rule in raw["rules"] if rule["id"] == "native-performance-counter-scalar-result")
    raw["rules"] += [{"id": f"row-call-out-{n}", "match": {"module": home, "qualname": qualname, "occurrence": "definition"},
                     "action": pattern["action"], "parameters": {**pattern["parameters"], "result_dtype": dtype}}
                    for n, ((home, qualname), dtype) in enumerate(sorted(found.items()))]
    raw["roots"] = {group: [str((SHEET.parent / path).resolve()) for path in paths] for group, paths in raw["roots"].items()}
    path = out / f"{stem}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def attempt(arguments, out, stem, try_name, limit):
    """One submission, in this process. The last line printed is its record."""
    began, phases, record = time.time(), [], {"try": try_name}

    def say(**more):
        record.update(more, seconds=round(time.time() - began, 1), processor_seconds=round(time.process_time()))
        print("RECORD " + json.dumps(record), flush=True)

    def watch(main=threading.main_thread().ident):
        time.sleep(limit)
        frames = traceback.extract_stack(sys._current_frames()[main])
        say(outcome="limit", stopped=f"not finished in {limit} s", where=[f"{f.name}:{f.lineno}" for f in reversed(frames[-8:])], phases=phases[-4:])
        os._exit(3)
    threading.Thread(target=watch, daemon=True).start()

    def progress(event):
        label = str(event)[:90]
        if not phases or phases[-1][1] != label:
            phases.append((round(time.time() - began, 1), label))

    try:
        from src.compiler.extraction_contract import ExtractionContract
        from src.compiler.fortran_c_shell import compile_fortran_module_c_shell, lower_ast_source_to_ssa
        abi, sources = row_of(arguments)
        sheet = SHEET
        if try_name not in ("native", "module"):
            found, on_values = call_outs(importlib.import_module(abi["module"]), abi["callable"], try_name)
            record.update(call_outs={".".join(key): dtype for key, dtype in sorted(found.items())}, calls_on_values=on_values)
            if not found:
                say(outcome="none", stopped="no call a call-out rule can name")
                return
            sheet = call_out_sheet(found, out, f"{stem}.{try_name}")
        entry = abi["callable"] if try_name == "module" else "row"
        values = [{"function": entry, "parameter": name, **(
            {"storage": "span", "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"} if kind == "bytes" else
            {"storage": "scalar", "dtype": kind, "rank": 0, "python_type": "builtins.float" if kind.startswith("float") else "builtins.int"})}
            for name, kind in abi["inputs"]]
        contract = ExtractionContract(sheet).with_sources(sources).with_program_abi({"records": {}, "bindings": [], "values": values})
        ports = ", ".join(value["parameter"] for value in values)
        text = f"from {abi['module']} import {abi['callable']}\n\ndef row({ports}):\n    return {abi['callable']}({ports})\n"
        name = source_module = abi["module"].strip("_") + "_row"
        if try_name == "module":                                  # the module's whole text, the callable itself the entry
            text, source_module = pathlib.Path(abi["source"]).read_text(encoding="utf-8"), abi["module"]
        module, outputs, exports = lower_ast_source_to_ssa(text, entry, name=name, source_module=source_module, extraction_contract=contract,
                                                           progress=progress, progress_bars=False)
        record["lowered_seconds"] = round(time.time() - began, 1)
        folder = out / f"{stem}.{try_name}"
        folder.mkdir(parents=True, exist_ok=True)
        if try_name in ("native", "module"):
            from src.compiler.ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm
            artifact = emit_ssa_function_to_llvm(module, exports[0])
            if not artifact.complete:
                say(outcome="stop", stopped="LLVM: " + "; ".join(f"{s.function}: {s.operation}: {s.reason}" for s in artifact.shortfalls[:4]))
                return
            library = pathlib.Path(compile_artifact(artifact, directory=folder, optimization="O3").library_path)
            record.update(entry=artifact.name, buffers=len(artifact.buffer_order), dtypes=[str(d) for d in artifact.buffer_dtypes])
        else:
            from src.compiler.ssa_fortran_backend import emit_module
            emitted = emit_module(module, name=name, outputs=outputs, extra_roots=exports, progress=lambda _message: None)
            library = pathlib.Path(compile_fortran_module_c_shell(emitted, {}, folder, entrypoint=exports[0], name=name, library=True).executable_path)
        say(outcome="built", library=str(library), library_bytes=library.stat().st_size)
    except BaseException as error:
        frames = traceback.extract_tb(error.__traceback__)
        say(outcome="stop", stopped=f"{type(error).__name__}: {str(error)[:1500]}",
            where=[f"{f.name}:{f.lineno}" for f in reversed(frames[-7:])], phases=phases[-4:])


def main():
    options = [a for a in sys.argv[1:] if a.startswith("--")]
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(next((o.split("=")[1] for o in options if o.startswith("--limit=")), 240))
    abi, _sources = row_of(arguments)
    out = pathlib.Path(arguments[1])
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{abi['module']}.{abi['callable']}" + (".bytes" if any(k == "bytes" for _, k in abi["inputs"]) else "")
    if "--list" in options:
        for depth in ("leaving", "direct"):
            found, on_values = call_outs(importlib.import_module(abi["module"]), abi["callable"], depth)
            print(f"{stem} {depth}: " + ", ".join(f"{'.'.join(k)} -> {d}" for k, d in sorted(found.items())), "| on values:", ", ".join(on_values))
        return
    chosen = next((o.split("=")[1] for o in options if o.startswith("--try=")), None)
    if chosen:
        attempt(arguments, out, stem, chosen, limit)
        return
    tries = []
    for name in ("native", "leaving", "direct"):
        done = subprocess.run([sys.executable, "-u", __file__, *arguments, f"--try={name}", f"--limit={limit}"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = next((l for l in reversed(done.stdout.splitlines()) if l.startswith("RECORD ")), None)
        tries.append(json.loads(line[7:]) if line else {"try": name, "outcome": "crash", "stopped": f"exit {done.returncode}: {done.stderr[-600:]}"})
        print(f"{stem} {name}: {tries[-1]['outcome']} {tries[-1].get('seconds')} s {tries[-1].get('stopped', tries[-1].get('library_bytes'))}"[:900], flush=True)
        if tries[-1]["outcome"] == "built":
            break
    record = {"row": abi["tool_id"], "callable": stem, "tries": tries,
              "result": {"native": "native", "leaving": "with call-outs", "direct": "with call-outs"}[tries[-1]["try"]]
              if tries[-1]["outcome"] == "built" else "stays Python"}
    (out / f"{stem}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
