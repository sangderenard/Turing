"""One kind of a machine origin as one stateful Nodus table: its stages' CPU law rows, its class, its table.

A machine is one table whose representative class holds every column of the machine
(``nodus/include/table_object.h``); all its rows share that object. This tool reads the kind from a machine
origin (``src.compiler.machine_product``), lowers every stage the machine runs itself as a CPU law row
(``tools/build_law_nodus_row.build``) and prints two files beside them:

``<kind>.table-class.txt`` -- the class (``nodus.table-class.v1``)::

    nodus.table-class.v1
    class <kind>
    field <name> <storage> <count>

Every field's storage is the C lane storage class of the compiled buffer (``dtype_layout``'s layout
``name``, the build receipt's ``storage``), and every column is a field once. Its count is what the
rows that read and write it need, in a frame of ``S`` samples:

* a column that changes within a frame (an input socket, an output of any stage, a column every sample of a
  frame stage reads) holds ``S`` values, one per sample;
* a previous-sample column holds ``S + 1``: its ``S`` values, then the value it carries into the next frame;
* a stage's state input holds 1 (its next-state output, per sample, is carried into it after every step);
* a parameter holds 1, or ``S`` when a frame stage reads it (a frame stage reads every column ``S`` wide): the
  host writes a setting into all of its values;
* a lookup's medium (``uint64``) holds 1: the handle of a Nodus tensor the host loads the whole medium into
  (image ``[channels, height, width]``, its channels R, G, B and alpha, 0 .. 1; audio
  ``[channels, samples]``), 0 for none; an audio medium's sample
  rate is the field ``<medium>_rate``. A lookup's target holds ``S``: the row writes it before each step.

``<kind>.machine-table.txt`` -- the table (``nodus.machine-table.v1``)::

    nodus.machine-table.v1
    machine <kind>
    frame <S>
    rate <samples per second>
    class <class file>
    stage <run> <steps> <batch> <manifest>        in the order the table runs them
    bind <stage> <column> <field>                 a stage column read from another field
    input <socket> <field>                        one Input row each, in this order
    delayed <socket> <frames>                     an input that reads its cable that many frames late (a tape
                                                  monitor's return): its edge starts with that many silent packets
    previous <field> <of>                         field[k] = of[k - 1], field[S] the carry
    lookup <stage> image <target> <medium> <channel> <pixel> <line> <pixels> <lines>
    lookup <stage> audio <target> <medium> <channel> <time> <rate field>
                                                  read before each step of the stage (the first sample stage)
    output <name> <field>                         sockets, then "screen.<column>" for each landing column, then
                                                  "audio.<column>" for each column the speakers play
    value <field> <float64 repr>                  the initial value of every field not computed per sample

The table runs the stages as the web's process does (``bench_core.Process.frame``): every sample stage over
the whole frame, in the kind's order, then every frame stage once on the frame. A sample stage runs ``S``
steps of one sample; a frame stage one step of ``S``. A sample stage reads what earlier sample stages wrote at
the same sample: a column that is an earlier stage's state input is read from that stage's next-state field
(the web's store holds the next state as soon as the stage ran), and an output that is one of its law's
inputs unchanged (``passthrough``) is read from that input's field. Texel stages are the screen's: the
display draws them, not the machine.

    python tools/build_machine_table.py <origin> <kind> <output dir> [--rate 48000]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLASS_SCHEMA = "nodus.table-class.v1"
TABLE_SCHEMA = "nodus.machine-table.v1"


def build(origin: str | Path, kind: str, directory: str | Path, *, rate: float = 48000.0,
          canvas: str = "bench") -> dict[str, Any]:
    """`kind`'s table on `canvas`: its stages and sockets there. The bench canvas (the signals) runs a frame of the
    origin's samples a tick; any other (the rack's power) runs on its own at its own speed, one sample a tick."""
    from src.compiler.machine_product import law_equations, load_machine_origin
    from tools.build_law_nodus_row import build as build_row

    origin, directory = Path(origin), Path(directory).resolve()
    record = load_machine_origin(origin)
    spec = dict(record["kinds"][kind])
    on = lambda item: item.get("canvas", "bench") == canvas
    spec["stages"] = [s for s in spec["stages"] if on(s)]
    spec["sockets"] = {n: s for n, s in spec["sockets"].items() if on(s)}
    if canvas != "bench":
        spec.update(screen=None, audio=[], lookups={}, previous={})
    S = int(record["frame"]) if canvas == "bench" else 1
    dt = 1.0 / float(rate)
    stages = [s for s in spec["stages"] if s["run"] == "sample"] + [s for s in spec["stages"] if s["run"] == "frame"]
    others = sorted({s["run"] for s in spec["stages"]} - {"sample", "frame", "texel"})
    if others:
        raise RuntimeError(f"{kind}: stage runs {others} are not a machine's")
    inputs = [(name, s["column"]) for name, s in spec["sockets"].items() if s["flow"] == "in" and s["column"]]
    outputs = [(name, s["column"]) for name, s in spec["sockets"].items() if s["flow"] == "out" and s["column"]]
    previous = dict(spec.get("previous") or {})
    lookups = dict(spec.get("lookups") or {})
    state = dict(spec["state"])
    parameters = {c: float(v) for c, v in spec["parameters"].items()}
    clock = dict((spec.get("screen") or {}).get("clock") or {})
    values = dict(parameters)
    values["dt"] = dt
    for what, column in clock.items():
        values[column] = S * dt if what == "frame_interval" else dt

    per_sample = {column for _, column in inputs} | set(previous) | set(lookups)   # fields that change within a frame
    next_field: dict[str, str] = {}                                    # an earlier stage's state input -> its next field
    alias: dict[str, str] = {}                                         # a passthrough output -> its input's field
    storage: dict[str, str] = {}
    count: dict[str, int] = {}
    lines_stage, lines_bind = [], []
    receipts = []

    def field_of(column: str) -> str:
        while column in alias:
            column = alias[column]
        return next_field.get(column, column)

    def need(field: str, n: int, store: str) -> None:
        if storage.setdefault(field, store) != store:
            raise RuntimeError(f"{kind}: field {field} is {storage[field]} in one stage and {store} in another")
        count[field] = max(count.get(field, 0), n)

    for stage in stages:
        name = stage["stage"].replace(".", "__")
        equations = law_equations(origin, record, kind, stage["stage"])
        arguments = sorted({str(symbol) for e in equations for symbol in e.rhs.free_symbols})
        frame = stage["run"] == "frame"
        sample = [c for c in arguments if field_of(c) in per_sample or c in next_field]
        own_state = {c: n for c, n in state.items() if c in arguments and n in {str(e.lhs) for e in equations}}
        if frame and own_state:
            raise RuntimeError(f"{kind}: frame stage {stage['stage']} carries state {sorted(own_state)}")
        missing = [c for c in arguments if c not in sample and c not in values]
        if missing:
            raise RuntimeError(f"{kind}: {stage['stage']} reads {missing}, which nothing gives a value")
        steps, batch = (1, S) if frame else (S, 1)
        receipt = build_row(name, equations, own_state, sample,
                            {c: values[c] for c in arguments if c not in sample}, directory / "stages" / name, batch)
        receipts.append(receipt)
        lines_stage.append(f"stage {stage['run']} {steps} {batch} {receipt['manifest']}")
        dtypes = receipt["storage"]
        for column in receipt["inputs"]:
            field = field_of(column)
            if field != column:
                lines_bind.append(f"bind {name} {column} {field}")
            if column in own_state:
                need(field, 1, dtypes[column])
            elif column in sample:
                need(field, S + 1 if field in previous else S, dtypes[column])
            else:
                need(field, S if frame else 1, dtypes[column])
        for column in receipt["outputs"]:
            need(column, S, dtypes[column])
            per_sample.add(column)
        for column, argument in receipt["passthrough"].items():
            alias[column] = argument
        for column, nxt in own_state.items():
            next_field[column] = nxt
        for column, physical in receipt["output_aliases"].items():
            alias[column] = physical
    # A state column no law reads still takes its next state after every sample (the web's store): read as an output,
    # it is its next-state field.
    for column, nxt in state.items():
        if column not in next_field and nxt in storage:
            next_field[column] = nxt
    for column, of in previous.items():
        need(column, S + 1, storage.get(field_of(of), "float64"))
    # A lookup reads its medium, loaded whole into a tensor whose handle is the medium's field, at the start of every
    # sample, before the first sample stage, at the positions the store holds then: a state input's own field.
    lines_lookup = []
    if lookups and not any(st["run"] == "sample" for st in stages):
        raise RuntimeError(f"{kind}: lookups {sorted(lookups)} but no sample stage")
    first = stages[0]["stage"].replace(".", "__") if lookups else ""
    for target, lk in lookups.items():
        if target not in storage:
            raise RuntimeError(f"{kind}: no stage reads lookup {target}")
        medium = lk["media"]
        need(medium, 1, "uint64")
        at = [alias.get(c, c) for c in lk["at"]]
        if lk["kind"] == "image":
            grid = [alias.get(c, c) for c in lk["grid"]]
            for column in (*at, *grid):
                need(column, 1, "float64")
            lines_lookup.append(f"lookup {first} image {target} {medium} {int(lk.get('channel', 0))} "
                                f"{' '.join(at)} {' '.join(grid)}")
        elif lk["kind"] == "audio":
            rate_field = f"{medium}_rate"
            for column in (*at, rate_field):
                need(column, 1, "float64")
            values.setdefault(rate_field, 0.0)
            lines_lookup.append(f"lookup {first} audio {target} {medium} {int(lk.get('channel', 0))} {at[0]} {rate_field}")
        else:
            raise RuntimeError(f"{kind}: lookup {target} reads a {lk['kind']} medium")
        for column in (*at, *lk.get("grid", ())):
            if column not in values and column not in state and column not in per_sample:
                raise RuntimeError(f"{kind}: lookup {target} reads {column}, which nothing gives a value")
    for _, column in inputs:
        if column not in storage:
            raise RuntimeError(f"{kind}: no stage reads input {column}")
    screen = list((spec.get("screen") or {}).get("landing") or ())
    out_lines = [f"output {socket} {field_of(column)}" for socket, column in outputs]
    out_lines += [f"output screen.{column} {field_of(column)}" for column in screen]
    out_lines += [f"output audio.{column} {field_of(column)}" for column in spec.get("audio") or ()]
    for line in out_lines:
        if line.split()[-1] not in storage:
            raise RuntimeError(f"{kind}: {line}: no stage writes it")

    directory.mkdir(parents=True, exist_ok=True)
    class_path = directory / f"{kind}.table-class.txt"
    # A kind's table on another canvas (the rack's power) is a different table -- other columns, other rows -- so it
    # has an identity of its own: Nodus names its rows and its class by it, and both canvases unite into one graph.
    identity = kind if canvas == "bench" else f"{kind}.{canvas}"
    class_path.write_text("\n".join([CLASS_SCHEMA, f"class {identity}",
                                      *(f"field {f} {storage[f]} {count[f]}" for f in storage)]) + "\n", encoding="utf-8")
    table = [TABLE_SCHEMA, f"machine {identity}", f"frame {S}", f"rate {float(rate)!r}", f"class {class_path}",
             *lines_stage, *lines_bind, *lines_lookup,
             *(f"input {socket} {field_of(column)}" for socket, column in inputs),
             *(f"delayed {socket} {int(s['delay_frames'])}" for socket, s in spec["sockets"].items()
               if s["flow"] == "in" and s["column"] and s.get("delay_frames")),
             *(f"previous {column} {field_of(of)}" for column, of in previous.items()),
             *out_lines,
             *(f"value {f} {float(values[f])!r}" for f in storage if f in values)]
    table_path = directory / f"{kind}.machine-table.txt"
    table_path.write_text("\n".join(table) + "\n", encoding="utf-8")
    return {"class": str(class_path), "table": str(table_path), "fields": len(storage),
            "stages": [r["manifest"] for r in receipts]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("origin")
    parser.add_argument("kind")
    parser.add_argument("output")
    parser.add_argument("--rate", type=float, default=48000.0)
    args = parser.parse_args()
    print(build(args.origin, args.kind, args.output, rate=args.rate))


if __name__ == "__main__":
    main()
