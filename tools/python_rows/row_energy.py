"""energy_strategy.strategy: lower the module as written, build for the host, run ticks of fed-back state against Python."""
import sys, pathlib, time, random, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import parity, probe
PYABI = "C:/dev/Powershell/nodus/module_library/source/tools/energy_strategy.pyabi"
abi = probe.read_pyabi(PYABI)
text = pathlib.Path(abi["source"]).read_text(encoding="utf-8")
kinds = dict(abi["inputs"])
began = time.time()
module, outputs, exports = parity.lower(text, abi["callable"], kinds, abi["module"])
print(f"lowered in {time.time()-began:.1f}s", flush=True)
out_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__import__("os").environ.get("PYTHON_ROWS_OUT") or __import__("tempfile").gettempdir()) / "python_rows" / "build" / "energy_host"
built = parity.build(module, exports, outputs, out_dir)
call = parity.runner(module, exports, outputs, built)
print(f"built in {time.time()-began:.1f}s; params {call.params}; outputs {call.outs}", flush=True)
sys.path[:0] = ["C:/dev/Powershell/engine_toy", str(pathlib.Path(abi["source"]).parent)]
spec = importlib.util.spec_from_file_location(abi["module"], abi["source"]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
py = getattr(mod, abi["callable"])
in_names = [n for n, _ in abi["inputs"]]; out_names = [n for n, _ in abi["outputs"]]
rng = random.Random(20261224)
state_py = dict(mode=0., assumed_l=0., assumed_cost=0., burned_l=0., error_sum=0., answered_seen=0)
state_nat = dict(state_py); fuel_py = fuel_nat = 400.
mismatches = 0; worst = 0.; modes = {0: 0, 1: 0, 2: 0}; answered = 0; pending = 0; edges = 0
TICKS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
for tick in range(TICKS):
    phase = tick // 250
    drive = dict(period_s=60., service_rate=rng.choice((.08, .14, .22, .35)) if tick % 40 == 0 else None,
                 fuel_price=1.1 + .4 * ((phase % 3) - 1), l_per_kwh=.27 + .01 * (phase % 2), plant_kw=(0., 120., 250.)[phase % 3 if phase % 5 else 1],
                 offer_rate=(0., .11, .19)[(tick // 90) % 3], offer_kw=150., load_w=1e3 * max(-5., rng.gauss(140., 90.)),
                 refill_l=330., market_price=1.0 + rng.random(), delivered_l=rng.choice((300., 500., -1.)))
    if drive["service_rate"] is None: drive["service_rate"] = last_rate
    last_rate = drive["service_rate"]
    def run(fn, state, fuel, need_flag):
        args = dict(drive, fuel_l=fuel, resupply_answered=need_flag, **state)
        return fn(*(args[n] for n in in_names)) if fn is py else fn(**args)
    flag = 1 if pending and pending <= tick < pending + 3 else 0  # held three ticks: only the first is the edge
    got_py = run(py, state_py, fuel_py, flag); got_nat = run(call, state_nat, fuel_nat, flag)
    for name, a, b in zip(out_names, got_py, got_nat):
        if float(a) != float(b):
            mismatches += 1; worst = max(worst, abs(float(a) - float(b)))
            if mismatches <= 5: print(f"  MISMATCH tick {tick} {name}: python {a!r} native {b!r}")
    o_py = dict(zip(out_names, got_py)); o_nat = dict(zip(out_names, got_nat))
    modes[int(o_py["mode_out"])] += 1
    edges += int(bool(flag) and o_py['last_error'] != 0.)
    if flag:
        answered += 1
        if tick >= pending + 2: pending = 0
    elif o_py["resupply_needed"] and not pending: pending = tick + 7
    state_py = {k: o_py[k] for k in state_py}; state_nat = {k: o_nat[k] for k in state_nat}
    fuel_py, fuel_nat = o_py["fuel_left_l"], o_nat["fuel_left_l"]
print(f"energy_strategy.strategy: {TICKS} ticks x {len(out_names)} outputs, {mismatches} mismatches, worst abs diff {worst}; "
      f"modes grid/parallel/island {modes[0]}/{modes[1]}/{modes[2]}, answered-flag ticks {answered}, ticks with a nonzero last_error {edges}, final error_sum python {state_py['error_sum']!r} native {state_nat['error_sum']!r}", flush=True)
