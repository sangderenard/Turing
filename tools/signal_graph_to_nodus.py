"""Topology and source fixtures for Spectral's complex signal graph demo."""

import numpy as np


def receiver(g, n, transforms):
    """Three sources, two echoes, a ring of three that feeds itself, detectors and a spectrum."""
    T, E = g.TensorNode, g.TensorEdge
    nodes = [T(key=k, layer="signal", transform=transforms.get(k)) for k in (
        "radio", "voice", "oscillator", "antenna", "echo_short", "echo_long", "room", "shelf", "wall",
        "mixer", "detector", "limiter", "loudspeaker", "spectrum")]
    turn = lambda size, angle: size * complex(np.cos(angle), np.sin(angle))
    edges = [E(a, b, w, **more) for a, b, w, more in (
        ("radio", "antenna", turn(.8, .4), {}),
        ("voice", "antenna", .7, {}),
        ("antenna", "echo_short", turn(.6, -1.1), {"delay_samples": 17}),
        ("antenna", "echo_long", turn(.45, 2.2), {"delay_samples": 61}),
        ("antenna", "room", 1., {}),
        ("echo_short", "room", 1., {}),
        ("echo_long", "room", 1., {}),
        # Each answers the others within the same sample: the solver works the ring out exactly.
        ("room", "shelf", turn(.5, .7), {}),
        ("shelf", "wall", turn(.6, -.5), {}),
        ("wall", "room", turn(.4, 1.9), {}),
        ("shelf", "mixer", .9, {}),
        ("oscillator", "mixer", turn(1., .25), {}),
        ("mixer", "detector", 1., {}),
        ("wall", "limiter", 1.4, {}),
        ("detector", "loudspeaker", .5, {}),
        ("limiter", "loudspeaker", turn(.8, -.3), {}),
        ("loudspeaker", "spectrum", 1., {}),
    )]
    return g.GraphSolver(nodes, edges)


def tones(n, rate=48000.):
    """What each source is a sum of: (frequency, strength, phase)."""
    return {
        "radio": [(1970., .50, .2), (-3110., .30, 1.1), (5230., .20, 2.4)],
        "voice": [(k * 173., .55 / k, .6 * k) for k in range(1, 7)],
        "oscillator": [(-2200., .8, 0.)],
    }, 2 * np.pi / rate


# WARNING: DEGENERATIVE TRASH. Keep this forward-capture experiment commented out.
#
# The retired `rp.record()` calls Turing's internal compiler-tracing hook
# `autograd.forward_capture()` and misuses it to export Nodus rows directly.
# This bypasses Turing's source ingestion and control planning.
#
# This cheapens the repo by using the most brute-force possible way to make
# Nodus fluff out of Python crap: run Python once, tape the tensor operations,
# and inflate that tape into rows. It discards the source process graph, control
# flow, and any path the sample never took. The topology above is still the
# demo's authored fixture.
#
# Imports used by the retired builder:
# import argparse
# import os
# import sys
# import time
# from pathlib import Path
#
# def add_sources(rows, sources, step):
#     """Each source a table that turns its tones on by one window, so the signal has no seams.
#
#     A source's state is one row: every tone's cosine, then every tone's sine.
#     """
#     n = rows.length
#     up, down = rows.constant("as_complex", [[1], [0]]), rows.constant("as_imaginary", [[0], [1]])
#     for feed, (name, sums) in zip(rows.feeds, sources.items()):
#         turn, size, phase = (np.array(x) for x in zip(*((f * step, a, p) for f, a, p in sums)))
#         held, k = f"{name}_phase", len(sums)
#         cos, sin = np.diag(np.cos(turn * n)), np.diag(np.sin(turn * n))
#         on = rows.constant(f"{name}_on", np.block([[cos, sin], [-sin, cos]]))
#         rows.holds.append((held, f"{name}_next", np.array([np.concatenate([np.cos(phase), np.sin(phase)])])))
#         rows.tables.append((f"{name}_turn", f"{held}! {on} @"))
#         # A turn's rounding would grow or fade over hours: bring each tone back to its strength.
#         whole = rows.constant(f"{name}_whole", np.full((1, 2 * k), 1.5))
#         pairs = rows.constant(f"{name}_pairs", .5 * np.block([[np.eye(k), np.eye(k)], [np.eye(k), np.eye(k)]]))
#         rows.tables.append((f"{name}_next", f"{name}_turn {whole} {name}_turn {name}_turn * {pairs} @ - *"))
#         c = size[:, None] * np.cos(np.outer(turn, np.arange(n)))
#         s = size[:, None] * np.sin(np.outer(turn, np.arange(n)))
#         real, imaginary = rows.constant(f"{name}_wave", np.vstack([c, -s])), rows.constant(f"{name}_wave_i", np.vstack([s, c]))
#         rows.tables.append((feed, f"{up} {name}_next {real} @ @ {down} {name}_next {imaginary} @ @ +"))
#
#
# def main():
#     parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
#     parser.add_argument("--spectral-root", required=True)
#     parser.add_argument("--output-dir", required=True)
#     parser.add_argument("--samples", type=int, default=512)
#     args = parser.parse_args()
#     os.environ["SPECTRAL_TENSOR_BACKEND"] = "abstract"
#     sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(args.spectral_root).resolve())]
#     import graph_solver as g
#     from src.common.tensors import AbstractTensor as A
#     from src.compiler import nodus_row_program as rp
#
#     g.PROFILE_TIMING = g.TRACE_EVENTS = False
#     n = args.samples
#     window = .5 - .5 * np.cos(2 * np.pi * np.arange(n) / n)
#     fourier = A.tensor(window[:, None] * np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n) - n // 2) / n) * 2 / n)
#     solver = receiver(g, n, {
#         "detector": lambda x: x * x / (1 + x.abs()),
#         "limiter": lambda x: x / (1 + x.abs()),
#         "spectrum": lambda x: (x.reshape(1, n) @ fourier).reshape(1, n, 1),
#     })
#     sources, step = tones(n)
#     feeds = {name: sum(a * np.exp(1j * (f * step * np.arange(n) + p)) for f, a, p in sums) for name, sums in sources.items()}
#     run = lambda given: solver.run_schedule(dict(given), n_frames=n)
#     began = time.perf_counter()
#     program, values = rp.record(run, {name: A.tensor(v) for name, v in feeds.items()})
#     recorded = time.perf_counter()
#     rows = rp.write(program, values, {name: 0 for name in feeds})
#     wrote = time.perf_counter()
#
#     pair = lambda v: np.array([v.real, v.imag])
#     given = {word: pair(v) for word, v in zip(rows.feeds, feeds.values())}
#     got = rp.run_with_numpy(rows, given)
#     fresh = run({name: A.tensor(v) for name, v in feeds.items()})
#     worst = 0.
#     for name, word in rows.outputs.items():
#         want = np.asarray(fresh[name].data).reshape(-1)
#         have = got[word][0] + 1j * got[word][1] if len(got[word]) == 2 else got[word][0]
#         worst = max(worst, float(np.max(np.abs(have - want))))
#     print(f"{rows.counts}, recorded in {recorded - began:.2f} s, written in {wrote - recorded:.2f} s, "
#           f"furthest from the solver {worst:.2e}")
#     for name, text in rows.tables:
#         print("  ", name, ":", text)
#     if worst > 1e-5:
#         raise SystemExit("the tables do not do what the solver does")
#
#     out = Path(args.output_dir)
#     out.mkdir(parents=True, exist_ok=True)
#     answers = {word: pair(np.asarray(fresh[name].data).reshape(-1)) if not rows_real(got[word]) else np.asarray(fresh[name].data).real.reshape(1, -1)
#                for name, word in rows.outputs.items()}
#     line = lambda kind, name, v: f"{kind} {name} {v.shape[0]} {v.shape[1]} " + " ".join(repr(float(np.float32(x))) for x in v.reshape(-1))
#     body = rows.text()
#     check = "\n".join([line("constant", f"given_{w}", v) for w, v in given.items()] + [f"table {w} #given_{w}" for w in given]
#                       + [line("answer", w, v) for w, v in answers.items()])
#     (out / "signal_graph_check.txt").write_text(body + check + "\n", encoding="utf-8", newline="\n")
#     add_sources(rows, sources, step)
#     (out / "signal_graph.txt").write_text(rows.text(), encoding="utf-8", newline="\n")
#
#
# def rows_real(value):
#     return value.shape[0] == 1

def main():
    raise SystemExit(
        "The forward-capture signal demo is retired. It requires a native "
        "Nodus row for the solved signal program."
    )


if __name__ == "__main__":
    main()
