"""A machine origin's whole bench as stateful Nodus tables: every kind's table, every machine, every cable.

Each kind the bench uses is lowered once by ``tools/build_machine_table.build`` (its class, its table, its
stages' CPU law rows) into ``<output>/<kind>/``. The bench file names every machine, its settings and the cables
between them (``nodus.machine-bench.v1``)::

    nodus.machine-bench.v1
    bench <identity>
    frame <S>
    rate <samples per second>
    machine <placement> <kind> <machine table>    in the origin's order
    value <placement> <field> <float64 repr>      the instance's settings (a field no stage reads is skipped)
    medium <placement> <field> <kind> <file>      a medium the bench starts with (image or audio), loaded whole
    cable <placement> <socket> <placement> <socket>   output socket to input socket, an edge between the tables

A host (``nodus/include/machine_table.h``, ``add_machine_bench``) adds every machine as one table on its own,
connects the cables as lossless edges, and gives every input no cable reaches a port of its own (silence until
the host feeds it). The cables are the origin's network canvas edges between two law columns, output to input,
as the web's ``bench_core.network`` takes them. A cable into a delayed input (its socket's ``delay_frames``, a
tape monitor's return) starts with that many silent packets, which the host primes from the machine table's
``delayed`` line; only such a cable may close a loop, and the builder refuses a loop without one.

    python tools/build_machine_bench.py <origin> <output dir> [--rate 48000]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BENCH_SCHEMA = "nodus.machine-bench.v1"


def cables(origin: Path, record: dict[str, Any], canvas: str = "bench") -> list[tuple[str, str, str, str]]:
    """The origin canvas's edges between two law columns, output to input: (placement, socket) pairs."""
    from src.compiler.machine_product import network

    net = network(record, canvas)
    at = {tuple(v): k for k, v in net["contacts"].items()}
    text = (origin / net["canvas"]["path"]).read_text(encoding="utf-8")
    out = []
    for line in text.splitlines():
        if not line.startswith("EDGE "):
            continue
        a_mod, a_contact, b_mod, b_contact = (int(x) for x in line.split()[1:5])
        ends = []
        for key in (at.get((a_mod, a_contact)), at.get((b_mod, b_contact))):
            if key is None:
                break
            placement, socket = key.split("/", 1)
            spec = record["kinds"][record["instances"][placement]]["sockets"].get(socket) or {}
            if not spec.get("column"):
                break
            ends.append((placement, socket, spec["flow"]))
        if len(ends) == 2:
            (pa, sa, fa), (pb, sb, fb) = ends
            if (fa, fb) == ("in", "out"):
                (pa, sa, fa), (pb, sb, fb) = (pb, sb, fb), (pa, sa, fa)
            if (fa, fb) == ("out", "in"):
                out.append((pa, sa, pb, sb))
    return out


def loops(placements: list[str], edges: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]:
    after = {p: [e for e in edges if e[0] == p] for p in placements}
    state: dict[str, int] = {}
    closing = []

    def visit(p: str) -> None:
        state[p] = 1
        for e in after[p]:
            if state.get(e[2]) == 1:
                closing.append(e)
            elif e[2] not in state:
                visit(e[2])
        state[p] = 2

    for p in placements:
        if p not in state:
            visit(p)
    return closing


def build(origin: str | Path, directory: str | Path, *, rate: float = 48000.0,
          canvas: str = "bench") -> dict[str, Any]:
    """The bench file of one canvas of the origin: "bench" (the signals, a frame of samples a tick) or another
    network (the rack's power: its own canvas, run on its own at its own speed, one sample a tick)."""
    from src.compiler.machine_product import load_machine_origin, network
    from tools.build_machine_table import build as build_table

    origin, directory = Path(origin), Path(directory).resolve()
    record = load_machine_origin(origin)
    instances: dict[str, str] = {p: record["instances"][p] for p in network(record, canvas)["modules"]}
    where = directory if canvas == "bench" else directory / canvas
    tables = {}
    for kind in dict.fromkeys(instances.values()):
        tables[kind] = build_table(origin, kind, where / kind, rate=rate, canvas=canvas)["table"]
    edges = cables(origin, record, canvas)
    delayed = {(p, sb) for p, kind in instances.items()
               for sb, spec in record["kinds"][kind]["sockets"].items() if spec.get("delay_frames")}
    closing = loops(list(instances), [e for e in edges if (e[2], e[3]) not in delayed])
    if closing:
        raise RuntimeError(f"cables {closing} close a loop with no delayed input")
    frame = int(record["frame"]) if canvas == "bench" else 1
    lines = [BENCH_SCHEMA, f"bench {record['identity']}", f"frame {frame}", f"rate {float(rate)!r}"]
    lines += [f"machine {p} {k} {tables[k]}" for p, k in instances.items()]
    for name, value in record["settings"].items():
        if "/" not in name or not isinstance(value, (int, float)):
            continue
        placement, column = name.split("/", 1)
        if column != "power" and placement in instances:
            lines.append(f"value {placement} {column} {float(value)!r}")
    for placement, kind in (instances.items() if canvas == "bench" else ()):
        for medium, spec in (record["kinds"][kind].get("media") or {}).items():
            start = (spec.get("start") or {}).get("path")
            if start:
                lines.append(f"medium {placement} {medium} {spec['kind']} {(origin / start).resolve()}")
    lines += [f"cable {a} {sa} {b} {sb}" for a, sa, b, sb in edges]
    path = directory / (f"{record['identity']}.machine-bench.txt" if canvas == "bench"
                        else f"{record['identity']}.{canvas}.machine-bench.txt")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"bench": str(path), "machines": len(instances), "cables": len(edges), "kinds": sorted(tables)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("origin")
    parser.add_argument("output")
    parser.add_argument("--rate", type=float, default=48000.0)
    args = parser.parse_args()
    print(build(args.origin, args.output, rate=args.rate))


if __name__ == "__main__":
    main()
