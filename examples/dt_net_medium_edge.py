"""Three simultaneous simulations under one dt system, compiled whole: a net, a medium and an edge reacting to data.

    python -X faulthandler examples/dt_net_medium_edge.py [OUT_DIR] [--batch 64] [--eager-only]

Each simulation is a law (SymPy, pure math) compiled into its own LLVM piece; the dt system steps all three over one
shared state, cell by cell (one cell per batch lane), in causal order:

    net     n' = n + dt * a * (d - n)                    a node relaxing toward the data d arriving at it
    medium  m' = m + dt * (b * (n - m) - c * m)           a field soaking up from the node and decaying
    edge    e' = e + dt * (g * (n - m) - h * e)           a flow driven by the node-to-medium difference, damped

Every law publishes its own causal ceiling ``dt_limit`` (half its fastest rate's period) and ``max_vel``, so the dt
system schedules the three together. ``d`` is a data column the host rewrites between rounds: a step in the data
travels net -> medium -> edge.

Run lanes:
- eager: ``llvm_dt_system.dt_system`` (the pieces' LLVM called from Python; the reference);
- compiled: ``llvm_dt_system.lowered_system(piece_mode="inline")`` lowers ``dt_system_over`` and the three laws as
  ONE program -- the whole dt system compiled all the way down, nothing prebuilt linked in -- driven through
  ``NativeSystem.prepare``. The system declares no rollback, so it is the dt system's
  no-save, in-place, no-retry lane (``rollback=False``).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from src.compiler.native_package import piece_from_law  # noqa: E402
from src.compiler.symbolic_equation_compiler import compile_sympy_equations  # noqa: E402
from llvm_dt_system import dt_system, lowered_system  # noqa: E402

A, B, C, G, H = 4.0, 2.0, 0.5, 3.0, 1.0           # net, medium soak, medium decay, edge drive, edge damping


def laws():
    d, n, m, e, dt = sp.symbols("d n m e dt")
    net = compile_sympy_equations([
        sp.Eq(sp.Symbol("n_next"), n + dt * A * (d - n), evaluate=False),
        sp.Eq(sp.Symbol("dt_limit"), sp.Float(0.5 / A) + 0 * n, evaluate=False),
        sp.Eq(sp.Symbol("max_vel"), sp.sqrt((A * (d - n)) ** 2), evaluate=False),
    ], name="net")
    medium = compile_sympy_equations([
        sp.Eq(sp.Symbol("m_next"), m + dt * (B * (n - m) - C * m), evaluate=False),
        sp.Eq(sp.Symbol("dt_limit"), sp.Float(0.5 / (B + C)) + 0 * m, evaluate=False),
        sp.Eq(sp.Symbol("max_vel"), sp.sqrt((B * (n - m) - C * m) ** 2), evaluate=False),
    ], name="medium")
    edge = compile_sympy_equations([
        sp.Eq(sp.Symbol("e_next"), e + dt * (G * (n - m) - H * e), evaluate=False),
        sp.Eq(sp.Symbol("dt_limit"), sp.Float(0.5 / H) + 0 * e, evaluate=False),
        sp.Eq(sp.Symbol("max_vel"), sp.sqrt((G * (n - m) - H * e) ** 2), evaluate=False),
    ], name="edge")
    return [("net", net), ("medium", medium), ("edge", edge)]


def build_pieces(out, batch):
    files = []
    for name, law in laws():
        path = out / f"{name}.piece"
        piece_from_law(law, name, batch, directory=out).save(path)
        files.append(path)
    return files


def columns_for(batch):
    rng = np.random.default_rng(11)
    return {"d": rng.uniform(0.0, 1.0, batch), "n": np.zeros(batch), "m": np.zeros(batch), "e": np.zeros(batch)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(ROOT / "build" / "dt_net_medium_edge"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--round-dt", type=float, default=0.05)
    ap.add_argument("--eager-only", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    files = build_pieces(out, args.batch)
    print(f"[net/medium/edge] built 3 law pieces at batch {args.batch} in {time.time() - started:.1f}s", flush=True)

    # Eager reference: four rounds; the data steps up for every cell after round 2.
    columns = columns_for(args.batch)
    state = controller = None
    trace = []
    for round_index in range(4):
        if round_index == 2:
            columns["d"][:] = columns["d"] + 1.0
        state, controller, results = dt_system(files, columns, rounds=1, round_dt=args.round_dt, dx=1.0,
                                               state=state, controller=controller)
        trace.append((round_index, float(columns["n"].mean()), float(columns["m"].mean()), float(columns["e"].mean())))
        print(f"[eager] round {round_index}: mean n={trace[-1][1]:.5f} m={trace[-1][2]:.5f} e={trace[-1][3]:.5f}",
              flush=True)
    if args.eager_only:
        return 0

    # Compiled: the dt system's window with the three pieces linked, one native program.
    t0 = time.time()
    # Inline: every law's own AbstractTensor source becomes part of this one program and is lowered with the dt system
    # itself -- compiled all the way down, nothing prebuilt linked in.
    system = lowered_system(files, directory=out / "native", piece_mode="inline")
    print(f"[compiled] lowered_system finished in {time.time() - t0:.1f}s complete={system.artifact.complete}", flush=True)
    reference = columns_for(args.batch)
    eager_state, eager_controller, _ = dt_system(files, reference, rounds=1, round_dt=args.round_dt, dx=1.0)
    native_cols = columns_for(args.batch)
    state0, ctrl0, _nothing = dt_system(files, native_cols, rounds=0, round_dt=args.round_dt, dx=1.0)
    execution = system.prepare(state0, state0.targets, ctrl0, args.round_dt, args.round_dt, 1.0)
    try:
        execution.run()
        ids = system.state_field_ids()
        worst = 0.0
        for name in ("n", "m", "e"):
            native = np.asarray(execution.buffers[ids[name]], dtype=np.float64)
            diff = float(np.max(np.abs(native - reference[name])))
            worst = max(worst, diff)
            print(f"[compiled] {name}: max |native - eager| = {diff:.3e}", flush=True)
    finally:
        execution.close()
    print(f"[compiled] {'MATCH' if worst <= 1e-12 else 'DIFFER'} (worst {worst:.3e}); total {time.time() - started:.1f}s",
          flush=True)
    return 0 if worst <= 1e-12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
