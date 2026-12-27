"""Compile the solved Spectral signal graph as one native Nodus row."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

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

FEEDS = ("radio", "voice", "oscillator")
LINEAR_OUTPUTS = ("antenna", "echo_short", "echo_long", "room", "shelf", "wall", "mixer")
NONLINEAR_NODES = ("detector", "limiter")
OUTPUTS = (*LINEAR_OUTPUTS, *NONLINEAR_NODES, "loudspeaker", "spectrum")


def pair_names(name):
    return f"{name}_re", f"{name}_im"


def signal_source(solved, samples):
    """Turn the solver's transfer coefficients into the source of one tensor law."""
    args = [column for name in (*FEEDS, "fourier") for column in pair_names(name)]
    lines = ["from src.common.tensors.abstraction import AbstractTensor as A", "",
             f"def signal_graph_native({', '.join(args)}):"]
    shifts = set()

    def add(line):
        lines.append("    " + line)

    def transfer(target, sources):
        real, imag = [], []
        for feed in sources:
            taps = solved[feed][target]
            for delay in np.flatnonzero(taps):
                coefficient = complex(taps[delay])
                a, b = pair_names(feed)
                if delay:
                    for column in (a, b):
                        key = column, int(delay)
                        if key not in shifts:
                            add(f"{column}_d{delay} = A.cat([A.zeros_like({column}[:{delay}]), "
                                f"{column}[:-{delay}]], dim=0)")
                            shifts.add(key)
                    a, b = f"{a}_d{delay}", f"{b}_d{delay}"
                real.append(f"({a} * {coefficient.real!r} - {b} * {coefficient.imag!r})")
                imag.append(f"({a} * {coefficient.imag!r} + {b} * {coefficient.real!r})")
        re, im = pair_names(target)
        add(f"{re} = " + (" + ".join(real) if real else "A.zeros_like(radio_re)"))
        add(f"{im} = " + (" + ".join(imag) if imag else "A.zeros_like(radio_im)"))

    for target in (*LINEAR_OUTPUTS, *NONLINEAR_NODES):
        transfer(target, FEEDS)
    # The authored nonlinear transforms, expressed in real and imaginary columns.
    add("detector_den = 1.0 + (detector_re * detector_re + detector_im * detector_im).sqrt()")
    add("detector_real = (detector_re * detector_re - detector_im * detector_im) / detector_den")
    add("detector_im = (2.0 * detector_re * detector_im) / detector_den")
    add("detector_re = detector_real")
    add("limiter_den = 1.0 + (limiter_re * limiter_re + limiter_im * limiter_im).sqrt()")
    add("limiter_re = limiter_re / limiter_den")
    add("limiter_im = limiter_im / limiter_den")
    transfer("loudspeaker", NONLINEAR_NODES)
    add(f"loud_r = loudspeaker_re.reshape(1, {samples})")
    add(f"loud_i = loudspeaker_im.reshape(1, {samples})")
    add("spectrum_re = loud_r @ fourier_re - loud_i @ fourier_im")
    add("spectrum_im = loud_r @ fourier_im + loud_i @ fourier_re")
    add("return (" + ", ".join(column for name in OUTPUTS for column in pair_names(name)) + ")")
    return "\n".join(lines) + "\n"


def prepare_signal_row(graph, samples):
    """Solve the fixed linear transfers, keeping live feeds and nonlinear math in the law."""
    def array(value):
        return np.asarray(value.data).reshape(-1)

    linear = receiver(graph, samples, {})
    if linear._schedule_has_delayed_feedback:
        raise ValueError("this demo row requires feedforward delay paths")
    targets = (*LINEAR_OUTPUTS, *NONLINEAR_NODES, "loudspeaker")
    solved = {}
    # Unit impulses recover the already-solved linear transfer coefficients.
    # This uses GraphSolver's own SCC solve and delay handling.
    for feed in (*FEEDS, *NONLINEAR_NODES):
        linear.reset()
        impulse = np.zeros(samples, dtype=np.complex128)
        impulse[0] = 1.
        responses = linear.run_schedule({feed: graph.torch.tensor(impulse)}, n_frames=samples)
        solved[feed] = {name: array(responses[name]) for name in targets}
    for cut in NONLINEAR_NODES:
        earlier = (*LINEAR_OUTPUTS, *(name for name in NONLINEAR_NODES if name != cut))
        if any(np.any(solved[cut][name]) for name in earlier):
            raise ValueError(f"{cut} feeds back into the linear part of the demo")

    x = np.arange(samples)
    window = .5 - .5 * np.cos(2 * np.pi * x / samples)
    fourier = window[:, None] * np.exp(
        -2j * np.pi * np.outer(x, x - samples // 2) / samples
    ) * 2 / samples
    spectrum_matrix = graph.torch.tensor(fourier)
    reference = receiver(graph, samples, {
        "detector": lambda x: x * x / (1 + x.abs()),
        "limiter": lambda x: x / (1 + x.abs()),
        "spectrum": lambda x: (x.reshape(1, samples) @ spectrum_matrix).reshape(1, samples, 1),
    })
    source = signal_source(solved, samples)
    rng = np.random.default_rng(23)
    cases = []
    for _ in range(3):
        reference.reset()
        source_values = {name: .2 * (rng.standard_normal(samples) + 1j * rng.standard_normal(samples))
                         for name in FEEDS}
        expected = reference.run_schedule(
            {name: graph.torch.tensor(value) for name, value in source_values.items()}, n_frames=samples,
        )
        inputs = {
            column: np.ascontiguousarray(value)
            for name, data in (*source_values.items(), ("fourier", fourier))
            for column, value in zip(pair_names(name), (data.real, data.imag))
        }
        outputs = {}
        for name in OUTPUTS:
            values = array(expected[name])
            outputs.update(zip(pair_names(name), (values.real, values.imag)))
        cases.append((inputs, outputs))
    return source, cases


def verify_row(graph, definition, cases):
    """Feed fresh windows through the installed native row's normal Nodus ports."""
    from nodus_graph import pack_tensor_handle, unpack_tensor_handle

    tensor_f64 = 2  # Nodus TensorDType::F64
    contracts = {connector.reference: connector.tensor for connector in definition.connectors}
    worst = 0.
    for inputs, outputs in cases:
        sent = []
        try:
            for port in definition.inputs:
                values = np.ascontiguousarray(inputs[port.name], dtype=np.float64)
                handle = graph.create_tensor(tensor_f64, values.shape, values.tobytes())
                sent.append(handle)
                graph.push_bytes(port.name, pack_tensor_handle(handle))
            graph.step()
            for port in definition.outputs:
                raw = graph.pull_bytes(port.name, 8)
                if raw is None:
                    raise RuntimeError(f"native signal row did not produce {port.name}")
                handle = unpack_tensor_handle(raw)
                try:
                    actual = np.frombuffer(graph.read_tensor(handle), dtype=np.float64)
                    expected_shape = contracts[port.connector].shape
                    desc = graph.describe_tensor(handle)
                    if desc["dtype"] != tensor_f64 or desc["shape"] != expected_shape:
                        raise RuntimeError(f"native signal row produced the wrong shape for {port.name}")
                    expected = outputs[port.name]
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12,
                                               err_msg=port.name)
                    worst = max(worst, float(np.max(np.abs(actual - expected))))
                finally:
                    graph.destroy_tensor(handle)
        finally:
            for handle in sent:
                graph.destroy_tensor(handle)
    print(f"One native Nodus row, {len(cases)} signal windows, "
          f"{len(definition.outputs)} real/imaginary output columns, max absolute error {worst:.3g}")


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectral-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--nodus-root", type=Path)
    parser.add_argument("--headless-library", type=Path, help="Also load and verify the row in this Nodus runtime.")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    turing = Path(__file__).resolve().parents[1]
    spectral = args.spectral_root.resolve()
    nodus = (args.nodus_root or spectral.parent / "nodus").resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["SPECTRAL_TENSOR_BACKEND"] = "abstract"
    sys.path[:0] = [str(turing), str(spectral)]
    import graph_solver

    graph_solver.PROFILE_TIMING = graph_solver.TRACE_EVENTS = False
    source, cases = prepare_signal_row(graph_solver, args.samples)
    inputs = cases[0][0]
    source_path = out / "signal_graph_native.py"
    source_path.write_text(source, encoding="utf-8")
    contract = yaml.safe_load((turing / "extraction_contracts/program_extraction.yaml").read_text(encoding="utf-8"))
    entry = "signal_graph_native"
    contract["program_abi"] = {"records": {}, "bindings": [], "values": [
        {"function": entry, "parameter": key, "storage": "span", "dtype": "float64",
         "rank": value.ndim, "shape": list(value.shape),
         "python_type": "src.common.tensors.abstraction.AbstractTensor"}
        for key, value in inputs.items()
    ]}
    contract_path = out / "row.contract.yaml"
    contract_path.write_text(yaml.safe_dump(contract), encoding="utf-8")
    columns = [
        {"name": name, "role": "input", "dtype": "f64", "shape": list(value.shape)}
        for name, value in inputs.items()
    ]
    columns.extend(
        {"name": column, "role": "output", "dtype": "f64",
         "shape": [1, args.samples] if name == "spectrum" else [args.samples]}
        for name in OUTPUTS for column in pair_names(name)
    )
    product = out / "product"
    request = {"source_path": str(source_path), "row_entry": entry, "columns": columns,
               "backend": "llvm", "output_dir": str(product), "turing_root": str(turing),
               "extraction_contract": str(contract_path), "allow_uncompiled": False}
    request_path = out / "row.request.json"
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")

    if args.headless_library:
        sys.path.insert(0, str(nodus))
        from nodus_graph import Graph, compile_row_product_graph

        with Graph(str(args.headless_library.resolve())) as graph:
            definition, _ = compile_row_product_graph(
                graph, request_path, stable_id=0x5349474E414C, python_executable=sys.executable,
                turing_root=turing, product_dir=product, nodus_root=nodus,
                module_library_root=out / "module_library",
            )
            verify_row(graph, definition, cases)
    else:
        subprocess.run([sys.executable, "-B", str(nodus / "tools/turing_row_tool_compiler.py"),
                        "--request", str(request_path)], cwd=turing, check=True)


if __name__ == "__main__":
    main()
