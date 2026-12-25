"""Hand the plant engine's state pin to a new process. `make OUT`: 25 calls, save the pin after 12 and the next 13 results.
`take IN`: continue from that pin and compare the 13 results. A stateless-by-pins row must agree."""
import sys, pickle, math
sys.path[:0] = ["C:/dev/Powershell/nodus/module_library/source/tools", "C:/dev/Powershell/engine_toy"]
import generator_engine_chip as g
def go(engine, seen, ticks):
    out = []
    for t in ticks:
        r = g.three_phase_plant(.02, int(t > 1), 20000., 5000., engine, seen); out.append(r[:9]); engine, seen = r[9], r[10]
    return out, engine, seen
if sys.argv[1] == "make":
    _, e, s = go(bytes(8 * g.state_doubles(g.PLANT_ENGINE)), 0, range(12)); rest, *_ = go(e, s, range(12, 25)); pickle.dump((e, s, rest), open(sys.argv[2], "wb"))
else:
    e, s, want = pickle.load(open(sys.argv[2], "rb")); got, *_ = go(e, s, range(12, 25))
    print(sys.argv[3], "equal calls", sum(a == b for a, b in zip(got, want)), "of 13; first rpm", got[0][0], "want", want[0][0], "; last rpm", got[-1][0], "want", want[-1][0], "; running", got[-1][2], want[-1][2])
