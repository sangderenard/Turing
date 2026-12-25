"""Call a built row library through its buffer entry (void entry(void** buffers, int32_t* extents)) and compare with the Python callable."""
import sys, json, ctypes, pathlib, random, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import probe
folder = pathlib.Path(sys.argv[1]); abi = probe.read_pyabi(sys.argv[2])
record = json.loads((folder / "row.program.json").read_text())
lib = ctypes.CDLL(str(folder / record["library"])); entry = getattr(lib, record["entry"]); entry.restype = None
ctype = {"double": ctypes.c_double, "i8": ctypes.c_uint8, "i64": ctypes.c_int64, "i32": ctypes.c_int32}
cells = [ctype[d]() for d in record["buffer_dtypes"]]
buffers = (ctypes.c_void_p * len(cells))(*[ctypes.cast(ctypes.pointer(c), ctypes.c_void_p) for c in cells])
sys.path[:0] = ["C:/dev/Powershell/engine_toy", str(pathlib.Path(abi["source"]).parent)]
spec = importlib.util.spec_from_file_location(abi["module"], abi["source"]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
py = getattr(mod, abi["callable"]); names = [n for n, _ in abi["inputs"]]; n_in = len(names)
rng = random.Random(7); bad = 0; N = 2000
for trial in range(N):
    args = [rng.choice((0, 1)) if k == "uint8" else (rng.choice((0., 1., 2.)) if n == "mode" else rng.uniform(-50., 400.) if n in ("load_w", "delivered_l") else rng.uniform(0., 300.) if n in ("fuel_l", "refill_l", "plant_kw", "offer_kw", "burned_l", "assumed_l", "assumed_cost") else rng.uniform(0., 2.)) for n, k in abi["inputs"]]
    if names.count("load_w"): args[names.index("load_w")] *= 1e3
    for cell, value in zip(cells, args): cell.value = value
    entry(buffers, None)
    got = [c.value for c in cells[n_in:]]; want = py(*args)
    if [float(x) for x in got] != [float(x) for x in want]:
        bad += 1
        if bad <= 3: print("MISMATCH", args, want, got)
print(f"{record['target']} {record['library']}: {N} random single ticks x {len(cells)-n_in} outputs through the buffer entry, {bad} mismatches")
