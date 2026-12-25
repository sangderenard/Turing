"""Compute literal expected values for the built row libraries from the Python callables, check the windows-amd64
libraries against them through the buffer entry, and write a stdlib-only runner for the linux-arm64 libraries."""
import sys, json, ctypes, pathlib, importlib.util
here = pathlib.Path(__file__).parent; build = pathlib.Path(__import__("os").environ.get("PYTHON_ROWS_OUT") or __import__("tempfile").gettempdir()) / "python_rows" / "build"
src = "C:/dev/Powershell/nodus/module_library/source/tools/energy_strategy.py"
sys.path[:0] = ["C:/dev/Powershell/engine_toy", str(pathlib.Path(src).parent)]
spec = importlib.util.spec_from_file_location("energy_strategy", src); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
NAMES = "period_s service_rate fuel_price l_per_kwh plant_kw offer_rate offer_kw load_w fuel_l refill_l resupply_answered market_price delivered_l mode assumed_l assumed_cost burned_l error_sum answered_seen".split()
base = dict(period_s=60., service_rate=.12, fuel_price=1.5, l_per_kwh=.3, plant_kw=10., offer_rate=.10, offer_kw=30., load_w=5000., fuel_l=180.5, refill_l=200.,
            resupply_answered=0, market_price=1.25, delivered_l=0., mode=0., assumed_l=0., assumed_cost=0., burned_l=0., error_sum=0., answered_seen=0)
TICKS = {"grid": dict(base),
         "island": dict(base, fuel_price=.2, mode=0.),
         "parallel": dict(base, fuel_price=.2, load_w=20000.25, mode=2., assumed_l=3.5, assumed_cost=.7, burned_l=3.5),
         "island_delivery": dict(base, fuel_price=.2, mode=2., assumed_l=12.75, assumed_cost=2.55, burned_l=12.75, error_sum=-1.5, resupply_answered=1, market_price=.26, delivered_l=400.)}
record = json.loads((build / "energy_strategy.strategy" / "windows-amd64" / "row.program.json").read_text())
dtypes = record["buffer_dtypes"]; ctype = {"double": ctypes.c_double, "i8": ctypes.c_uint8, "i64": ctypes.c_int64}
lib = ctypes.CDLL(str(build / "energy_strategy.strategy" / "windows-amd64" / record["library"])); entry = getattr(lib, record["entry"]); entry.restype = None
cases = []
for name, tick in TICKS.items():
    args = [tick[n] for n in NAMES]; want = list(mod.strategy(*args))
    cells = [ctype[d]() for d in dtypes]
    for cell, value in zip(cells, args): cell.value = value
    entry((ctypes.c_void_p * len(cells))(*[ctypes.cast(ctypes.pointer(c), ctypes.c_void_p) for c in cells]), None)
    got = [c.value for c in cells[19:]]
    same = all((float(g).hex() == float(w).hex()) for g, w in zip(got, want))
    print(f"energy_strategy {name}: mode_out={want[0]} windows-amd64 library equals Python on 15 results: {same}")
    cases.append({"name": name, "inputs": [a if isinstance(a, int) else float(a).hex() for a in args], "inputs_decimal": args,
                  "expected": [w if d == "i64" else float(w).hex() for w, d in zip(want, dtypes[19:])], "expected_decimal": want})
# the two printer_wifi_frame libraries: one int64 buffer, result is the same buffer unchanged
frames = {"fab_chips.printer_wifi_frame": [[0], [-7], [9007199254740993]], "fab_chips.printer_wifi_frame.bytes": [[0, 255, 1, 128, 7, 200, 13, 99], [42], list(range(256))]}
for folder, payloads in frames.items():
    rec = json.loads((build / folder / "windows-amd64" / "row.program.json").read_text())
    flib = ctypes.CDLL(str(build / folder / "windows-amd64" / rec["library"])); fentry = getattr(flib, rec["entry"]); fentry.restype = None
    for payload in payloads:
        array = (ctypes.c_int64 * len(payload))(*payload)
        fentry((ctypes.c_void_p * 1)(ctypes.cast(array, ctypes.c_void_p)), None)
        print(f"{folder} windows-amd64 {len(payload)} element(s): buffer unchanged: {list(array) == payload}")
data = {"energy": {"library": "energy_strategy_strategy.so", "entry": record["entry"], "names": record["buffers"], "dtypes": dtypes, "cases": cases},
        "frames": {folder: {"library": "fab_chips_printer_wifi_frame.so", "entry": "fab_chips__printer_wifi_frame", "payloads": payloads} for folder, payloads in frames.items()}}
runner = '''"""Run the three linux-arm64 row libraries against literal expected values. Python standard library only.

    python3 run_rows_arm.py <folder holding energy_strategy.strategy/, fab_chips.printer_wifi_frame/, fab_chips.printer_wifi_frame.bytes/>

Each of those holds linux-arm64/<library>.so as built. Entry: void entry(void** buffers, int32_t* extents); extents is NULL.
energy_strategy: 34 one-element buffers, the 19 inputs in descriptor order and then the 15 results.
printer_wifi_frame: one int64 buffer (one element per value, or per byte for the bytes row); the result is that buffer, unchanged.
Expected values are the Python callables' own answers, computed on the Windows PC; floats are compared bit for bit."""
import sys, ctypes, pathlib
DATA = %s
root = pathlib.Path(sys.argv[1]); failures = 0
ctype = {"double": ctypes.c_double, "i8": ctypes.c_uint8, "i64": ctypes.c_int64}
energy = DATA["energy"]
lib = ctypes.CDLL(str(root / "energy_strategy.strategy" / "linux-arm64" / energy["library"])); entry = getattr(lib, energy["entry"]); entry.restype = None
for case in energy["cases"]:
    cells = [ctype[d]() for d in energy["dtypes"]]
    for cell, value in zip(cells, case["inputs"]): cell.value = float.fromhex(value) if isinstance(value, str) else value
    entry((ctypes.c_void_p * len(cells))(*[ctypes.cast(ctypes.pointer(c), ctypes.c_void_p) for c in cells]), None)
    bad = [(energy["names"][19 + i], cell.value, want) for i, (cell, want) in enumerate(zip(cells[19:], case["expected"]))
           if (float(cell.value).hex() != want if isinstance(want, str) else cell.value != want)]
    failures += len(bad); print("energy_strategy", case["name"], "15 results,", len(bad), "wrong", bad)
for folder, frame in DATA["frames"].items():
    lib = ctypes.CDLL(str(root / folder / "linux-arm64" / frame["library"])); entry = getattr(lib, frame["entry"]); entry.restype = None
    for payload in frame["payloads"]:
        array = (ctypes.c_int64 * len(payload))(*payload)
        entry((ctypes.c_void_p * 1)(ctypes.cast(array, ctypes.c_void_p)), None)
        wrong = list(array) != payload; failures += wrong; print(folder, len(payload), "element(s):", "WRONG" if wrong else "unchanged")
print("failures:", failures); sys.exit(1 if failures else 0)
''' % json.dumps(data, indent=1)
(build / "run_rows_arm.py").write_text(runner, encoding="utf-8")
(build / "arm_expected.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
for case in cases: print(case["name"], "IN", case["inputs_decimal"], "\n   OUT", case["expected_decimal"])
