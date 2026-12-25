"""Which spans of the plant engine's state pin change slot order between processes? Prints span names with differing slots, or this process's layout digest."""
import sys, pickle, struct, pathlib, hashlib
sys.path[:0] = ["C:/dev/Powershell/nodus/module_library/source/tools", "C:/dev/Powershell/engine_toy"]
import generator_engine_chip as g
sim, abi = g._sim(g.PLANT_ENGINE); names = abi.state_names
print("layout digest", hashlib.sha1("\n".join(names).encode()).hexdigest()[:12], "stride", abi.state_stride)
w = pathlib.Path(__import__("os").environ.get("PYTHON_ROWS_OUT") or __import__("tempfile").gettempdir()) / "python_rows" / "route2" / "generator"
a, b = (pickle.load(open(w / f"{m}.pkl", "rb"))["results"][-1][9] for m in ("full", "full2")); n = len(a) // 8
P, Q = struct.unpack(f"<{n}d", a), struct.unpack(f"<{n}d", b)
hit = {}
for s in abi.spans:
    d = [j - s.slot for j in range(s.slot, s.slot + s.count) if P[j] != Q[j] and not (P[j] != P[j] and Q[j] != Q[j])]
    if d: hit[s.name] = (s.count, d[:8], sorted(round(P[s.slot + i], 9) for i in range(s.count)) == sorted(round(Q[s.slot + i], 9) for i in range(s.count)))
for k, v in hit.items(): print(k, "count", v[0], "differing", v[1], "same values in another order:", v[2])
