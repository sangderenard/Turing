"""route2.py ROW [--child MODE OUT]: prove a file list for one Python row by running it.

Parent: (1) runs the row's callable in a fresh interpreter with this PC's paths, on fixed inputs with state fed back, and records
every workspace file that was loaded by the end of the calls (imports inside function bodies included) and the results;
(2) copies exactly those files into $PYTHON_ROWS_OUT/python_rows/route2/<row>/files, laid out by module name; (3) runs the same calls in a second
fresh interpreter (-s -P: no user site, no script or current folder; PYTHON*, NODUS*, TURING* variables removed) whose path
holds only that copy, and compares. Both runs use PYTHONHASHSEED=0: the generator row's state order follows string hashing.
It then lists every file the second run loaded that is neither in the copy nor in the standard library, by package."""
import sys, os, json, pickle, pathlib, subprocess, shutil, struct, sysconfig
HERE = pathlib.Path(__import__("os").environ.get("PYTHON_ROWS_OUT") or __import__("tempfile").gettempdir()) / "python_rows"; WS = ("c:/dev/powershell/", "f:/nogodsnomasters/")   # C:/dev/Powershell is a link to F:/nogodsnomasters
def in_ws(f): g = f.lower(); return g.startswith(WS) and "site-packages" not in g and "/srv/python/" not in g
T = "C:/dev/Powershell/nodus/module_library/source/tools"; H = "C:/dev/Powershell/nodus/module_library/products/house"
ROWS = {  # row -> (source file, callable, extra import roots on this PC)
 "slime": (f"{T}/_nodus_slime_stage.py", "stage", []),
 "print_packet": (f"{H}/printer-wifi/paper/module_library/chip.office-laser.laser.pyrow/source/tools/office_printer.py", "print_packet", ["C:/dev/Powershell/engine_toy"]),
 "sheet_cycle": (f"{H}/sheet-motion/2/module_library/source/tools/fab_chips.py", "sheet_cycle", ["C:/dev/Powershell/engine_toy"]),
 "sheet_cutter_cycle": (f"{H}/sheet-motion/1/module_library/source/tools/fab_chips.py", "sheet_cutter_cycle", ["C:/dev/Powershell/engine_toy"]),
 "printer_cycle": (f"{H}/sheet-motion/0/module_library/source/tools/fab_chips.py", "printer_cycle", ["C:/dev/Powershell/engine_toy"]),
 "freight": (f"{H}/freight-lift/module_library/source/tools/freight_lift_control.py", "step", ["C:/dev/Powershell/engine_toy"]),
 "dt_policy": (f"{T}/_nodus_dt_policy.py", "steer", ["C:/dev/Powershell/turing"]),
 "generator": (f"{T}/generator_engine_chip.py", "three_phase_plant", ["C:/dev/Powershell/engine_toy"]),
}
def drive(name, fn, mod):
    """Fixed calls with state fed back; returns the list of results."""
    out = []
    if name == "slime":
        lanes = 4; f = lambda vs: struct.pack(f"<{len(vs)}d", *vs)
        state = f([.1 * i - .7 for i in range(20)]); rk_x = bytes(160); rk_acc = bytes(160); stage = 0
        for tick in range(10):
            rk_d = f([.01 * ((7 * i + tick) % 13) - .05 for i in range(20)])
            r = fn(state, rk_x, rk_d, rk_acc, lanes, stage, .004); out.append(r); state, rk_x, rk_acc, stage = r[0], r[1], r[2], r[3]
    elif name == "print_packet":
        import pcb
        packet = pcb.pack((1, 3, 0, 0, 0, 0), "i64")
        for order in (0, 1, 1, 1, 1, -1, 7):
            values = pcb.unpack(packet, "i64"); values[0] = order; r = fn(pcb.pack(values, "i64")); out.append(r); packet = r
        out.append(fn(pcb.pack((2, 5), "i64")))
    elif name in ("sheet_cycle", "sheet_cutter_cycle", "printer_cycle"):
        import fab_kpath as kp, pcb
        def tape(serial, x):
            t = kp.Tape(("hx", "hz"), [0., 0.], serial=serial); t.move({"hx": x, "hz": .5 * x}, .2, 1.); t.move({"hx": 0., "hz": 0.}, .2, 1.)
            t.event(1); return t
        mk = lambda serial, x: bytes(tape(serial, x).pack())
        a, b = mk(3, .05), mk(4, .03); base = pcb.pack([0., 0.], "f64")
        if name == "sheet_cycle":
            st = dict(cursor=0, t_in=0., base=base, serial=0, hold=0, phase=0, started=0., completed=0.)
            for tick in range(40):
                r = fn(a, b, .05, 2., st["cursor"], st["t_in"], st["base"], st["serial"], int(tick in (0, 20)), int(tick == 5 or tick == 6), st["hold"], st["phase"], st["started"], st["completed"])
                out.append(r); st.update(cursor=r[8], t_in=r[9], base=r[10], serial=r[11], hold=r[14], phase=r[15], started=r[16], completed=r[17])
        else:
            lanes = lambda v: pcb.pack(v, "f64")
            st = dict(cursor=0, t_in=0., base=base, serial=0, hold=0, phase=0, started=lanes([0., 0., 0.]), completed=lanes([0., 0., 0.]), recipe=0, filament=5)
            for tick in range(40):
                args = [a, b, .05, lanes([2., 1., 0.]) if name == "sheet_cutter_cycle" else lanes([1., 2., 9.]), st["cursor"], st["t_in"], st["base"], st["serial"],
                        int(tick in (1, 22)), int(tick == 6 or tick == 7), st["hold"], st["phase"], st["started"], st["completed"], int(tick == 0), st["recipe"]]
                if name == "printer_cycle": args.append(st["filament"])
                r = fn(*args); out.append(r)
                st.update(cursor=r[8], t_in=r[9], base=r[10], serial=r[11], hold=r[14], phase=r[15], started=r[16], completed=r[17], recipe=r[19])
                if name == "printer_cycle": st["filament"] = r[20]
    elif name == "freight":
        import inspect
        names = list(inspect.signature(fn).parameters); st = dict.fromkeys(names, 0.); st.update(dt_s=.05, keyed=1., oil_temp_k=300.)
        outs = [l.split('"')[1] for l in open(ROWS[name][0][:-3] + ".pyabi") if l.startswith("OUTPUT")]
        for tick in range(60):
            st["command"] = 1. if tick < 30 else -1.; r = fn(*[st[n] for n in names]); out.append(r)
            for key, value in zip(outs, r):
                if key in st and key not in ("dt_s", "command", "occupied", "keyed"): st[key] = value
    elif name == "dt_policy":
        dt = .01
        for tick in range(30):
            dt = fn(dt, 1. + .2 * (tick % 7), .02, int(tick == 0)); out.append(dt)
    elif name == "generator":
        engine = bytes(8 * mod.state_doubles(mod.PLANT_ENGINE)); seen = 0
        for tick in range(25):
            r = fn(.02, int(tick > 1), 20000., 5000., engine, seen); out.append(r); engine, seen = r[9], r[10]
    return out
def child(name, mode, outpath):
    opened, started = set(), []
    def hook(event, args):   # data files a module reads beside itself, and programs it starts, are needs too
        if event == "open" and isinstance(args[0], (str, bytes)):
            f = os.fsdecode(args[0]); writes = isinstance(args[1], str) and any(c in args[1] for c in "wax+")
            if not writes: opened.add(os.path.abspath(f).replace("\\", "/"))
        elif event == "ctypes.dlopen" and args[0]: opened.add(str(args[0]).replace("\\", "/"))
        elif event == "subprocess.Popen": started.append(str(args[1])[:200])
    sys.addaudithook(hook)
    source, call, roots = ROWS[name]
    if mode == "full": sys.path[:0] = [str(pathlib.Path(source).parent), *roots]
    else: sys.path.insert(0, str(HERE / "route2" / name / "files"))
    import importlib
    mod = importlib.import_module(pathlib.Path(source).stem); results = drive(name, getattr(mod, call), mod)
    std = sysconfig.get_paths()["stdlib"].replace("\\", "/").lower()
    loaded = {m: str(getattr(v, "__file__", "") or "").replace("\\", "/") for m, v in list(sys.modules.items()) if getattr(v, "__file__", None) and m != "__main__"}
    pickle.dump({"results": results, "loaded": loaded, "stdlib": std, "opened": sorted(opened), "started": started}, open(outpath, "wb"))
if "--child" in sys.argv:
    child(sys.argv[1], sys.argv[3], sys.argv[4]); sys.exit(0)
name = sys.argv[1]; work = HERE / "route2" / name; shutil.rmtree(work, ignore_errors=True); (work / "files").mkdir(parents=True)
def run(mode, flags):
    out = work / f"{mode}.pkl"
    done = subprocess.run([sys.executable, *flags, __file__, name, "--child", mode, str(out)], capture_output=True, text=True, timeout=110,
        env={**{k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "NODUS", "TURING"))}, "PYTHONHASHSEED": "0"}, cwd=str(work))
    if done.returncode: print(f"{name} {mode} run FAILED:", done.stderr.strip().splitlines()[-1][:400]); sys.exit(1)
    return pickle.load(open(out, "rb"))
full = run("full", [])
site = [p.replace("\\", "/").lower() for p in sys.path if "site-packages" in p]
local = {m: f for m, f in full["loaded"].items() if in_ws(f)}
total = 0
for module, file in local.items():
    rel = module.replace(".", "/") + ("/__init__.py" if file.endswith("__init__.py") else pathlib.Path(file).suffix if not file.endswith(".py") else ".py")
    (work / "files" / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(file, work / "files" / rel); total += os.path.getsize(file)
norm = lambda f: f.lower().replace("f:/nogodsnomasters/", "c:/dev/powershell/")
roots = set()   # the import root of each loaded module: its file with the module's own path taken off
for module, file in local.items():
    tail = module.replace(".", "/") + ("/__init__.py" if file.endswith("__init__.py") else pathlib.Path(file).suffix)
    if norm(file).endswith("/" + tail.lower()): roots.add(norm(file)[:-len(tail)])
code = {norm(f) for f in local.values()}
data = [f for f in full["opened"] if in_ws(f) and norm(f) not in code and "__pycache__" not in f and "/.git/" not in f and not f.endswith((".pyc", ".pyabi")) and os.path.isfile(f)]
unplaced = []
for file in data:
    root = max((r for r in roots if norm(file).startswith(r)), key=len, default=None)
    if root is None: unplaced.append(file); continue
    to = work / "files" / file[len(file) - len(norm(file)[len(root):]):]
    to.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(file, to); total += os.path.getsize(file)
print(f"{name}: data files read beside the code: {data}; not under an import root: {unplaced}; programs started: {full['started'][:6]}")
alone = run("alone", ["-s", "-P"])
reached_back = [f for f in alone["opened"] if in_ws(f) and os.path.exists(f)]
def third(loaded, std):
    packages = set()
    for m, f in loaded.items():
        g = f.lower()
        if "site-packages/" in g: packages.add(g.split("site-packages/")[1].split("/")[0].split(".")[0])
        elif not g.startswith(std) and not g.startswith(str(work).replace("\\", "/").lower()) and "/dlls/" not in g and "/lib/" not in g: packages.add("LEAK:" + f)
    return sorted(packages)
same = pickle.dumps(full["results"]) == pickle.dumps(alone["results"])
binaries = sorted(pathlib.Path(f).name for f in local.values() if not f.endswith(".py"))
print(json.dumps({"row": name, "calls": len(full["results"]), "files": len(local), "bytes": total, "non_python_files": binaries, "third_party": third(alone["loaded"], alone["stdlib"]), "copy_only_run_equals_this_pc": same, "data_files": len(data), "copy_only_run_opened_workspace_files": reached_back}))
(work / "files.txt").write_text("\n".join(sorted([*local.values(), *data])), encoding="utf-8")
