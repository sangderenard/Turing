"""time_rows.py ROW: seconds a call of one Python row's callable on this PC, on the inputs route2.py proves
it with (state fed back). Prints the median of nine passes and their range. Nodus's own cost around a Python row (0.3 to 0.5
microseconds a call, measured 2026-12-24) is not in it. Run it with nothing else on the processor."""
import importlib, pathlib, statistics, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
source = (pathlib.Path(__file__).resolve().parent / "route2.py").read_text(encoding="utf-8").split('if "--child" in sys.argv:')[0]
space = {"__file__": str(pathlib.Path(__file__).resolve().parent / "route2.py"), "__name__": "route2_part"}
exec(compile(source, "route2.py", "exec"), space)              # its row table and its fixed calls, not its two runs
name = sys.argv[1]
path, call, roots = space["ROWS"][name]
sys.path[:0] = [str(pathlib.Path(path).parent), *roots]
module = importlib.import_module(pathlib.Path(path).stem)
function, spent, calls = getattr(module, call), 0.0, 0


def timed(*values):
    global spent, calls
    began = time.perf_counter()
    result = function(*values)
    spent += time.perf_counter() - began
    calls += 1
    return result


timed.__wrapped__ = function                                   # inspect.signature reads the row's own parameters
passes = []
for _ in range(9):
    spent, calls = 0.0, 0
    space["drive"](name, timed, module)
    passes.append(spent / calls * 1e6)
print(f"{name}: {statistics.median(passes):.2f} us a call ({min(passes):.2f} to {max(passes):.2f}), {calls} calls a pass")
