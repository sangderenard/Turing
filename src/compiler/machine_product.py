"""A machine product: one origin for a machine, read by every target.

`docs/MACHINE_PRODUCT_CONTRACT.md` is the contract. This module writes an
origin from target-neutral parts, verifies one, and records a target's
realization in it. It extends `application_product`: files are
`ProductFile`s (contained path + SHA-256) and targets are `TargetProduct`s.

    write_machine_origin(root, ...)   -> the origin record (also written)
    load_machine_origin(root)         -> the record, every file verified
    law_equations(root, kind, stage)  -> the stage's SymPy equations
    add_machine_target(root, name, target)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .application_product import ProductFile, TargetProduct
from .shell_io import ShellIOCapability

SCHEMA = "turing.machine-product.v1"
ORIGIN = "machine-product.json"
RUNS = ("sample", "frame", "texel")
ROW_HOSTS = ("tool", "law")
SCHEDULE_CLASSES = ("realtime", "normal", "background")


def _file(root: Path, relative: str, data: bytes | str) -> dict[str, str]:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return ProductFile.from_root(root, relative).to_mapping()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def _check_kind(kind: str, contract: Mapping[str, Any]) -> None:
    for stage in contract["stages"]:
        if stage["run"] not in RUNS:
            raise ValueError(f"{kind}/{stage['stage']}: run {stage['run']!r} is not one of {RUNS}")
    if any(s["run"] == "texel" for s in contract["stages"]) and not contract.get("screen"):
        raise ValueError(f"{kind}: texel stages without a screen declaration")
    for stage in contract["stages"]:
        if stage["run"] == "texel" and not stage.get("batch"):
            raise ValueError(f"{kind}/{stage['stage']}: a texel stage declares its batch rows")
    for stage in contract["stages"]:
        row = stage.get("row")
        if row is None:
            continue
        # A row stage: an AbstractTensor row function, compiled to a Nodus row tool (ROW_ROW), run once a tick on
        # its lanes. Hosted as an adopted tool of the machine's own table, or in a CPU law row (a batched state
        # library that matching rows of other machines may join).
        if stage["run"] != "frame":
            raise ValueError(f"{kind}/{stage['stage']}: a row stage runs once a tick (run 'frame')")
        if stage.get("host", "tool") not in ROW_HOSTS:
            raise ValueError(f"{kind}/{stage['stage']}: host {stage.get('host')!r} is not one of {ROW_HOSTS}")
        missing = [k for k in ("entry", "inputs", "outputs", "lanes") if not row.get(k)]
        if missing:
            raise ValueError(f"{kind}/{stage['stage']}: a row stage declares {missing}")
        bad = {c: n for c, n in (row.get("state") or {}).items() if c not in row["inputs"] or n not in row["outputs"]}
        if bad:
            raise ValueError(f"{kind}/{stage['stage']}: state pairs {bad} are not an input and an output of the row")
    schedule = contract.get("schedule")
    if schedule is not None:
        # The table's scheduling contract (engine_toy pcb.plan: class, period, deadline), carried to its table.
        if schedule.get("class") not in SCHEDULE_CLASSES:
            raise ValueError(f"{kind}: schedule class {schedule.get('class')!r} is not one of {SCHEDULE_CLASSES}")
        if not float(schedule.get("period_s", -1)) >= 0 or not float(schedule.get("deadline_s", -1)) >= 0:
            raise ValueError(f"{kind}: a schedule declares period_s and deadline_s, both >= 0 (inf for none)")
    for socket, s in contract["sockets"].items():
        if s["flow"] not in ("in", "out"):
            raise ValueError(f"{kind}: socket {socket} flow {s['flow']!r}")


def io_requests(kinds: Mapping[str, Any], instances: Mapping[str, str], views: Sequence[Mapping[str, Any]],
                frame: int, audio: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    """The shell IO a host must supply for these kinds, placed as `instances`,
    their audio routed as `audio` [{placement, column, channel}]."""
    files, channels = [], [dict(a) for a in audio]
    for placement, kind in instances.items():
        contract = kinds[kind]
        for name, medium in sorted(contract.get("media", {}).items()):
            files.append({"placement": placement, "media": name, "kind": medium["kind"]})
    requests = [{"capability": ShellIOCapability.POINTER.value},
                {"capability": ShellIOCapability.KEYBOARD.value},
                {"capability": ShellIOCapability.DISPLAY.value,
                 "views": [{"name": v["name"], "width": v["width"], "height": v["height"]} for v in views]}]
    if files:
        requests.append({"capability": ShellIOCapability.FILES.value, "ports": files})
    if channels:
        requests.append({"capability": ShellIOCapability.AUDIO.value, "channels": channels,
                         "rate": "host", "frame": frame})
    return requests


def write_machine_origin(root: str | Path, *, identity: str, label: str, frame: int, canvas: str,
                         contacts: Mapping[str, Sequence[int]], modules: Sequence[str], kinds: Mapping[str, Mapping[str, Any]],
                         laws: Mapping[tuple[str, str], Sequence[Any]], instances: Mapping[str, str],
                         settings: Mapping[str, Any], model: Mapping[str, Any],
                         views: Sequence[Mapping[str, Any]],
                         audio: Sequence[Mapping[str, Any]] = (),
                         media_start: Mapping[tuple[str, str], tuple[str, bytes]] = {},
                         networks: Mapping[str, Mapping[str, Any]] = {},
                         crossings: Sequence[Mapping[str, str]] = ()) -> dict[str, Any]:
    """Write a machine's origin under `root` and return its record.

    `kinds` are KindContracts without their law files; `laws` gives each
    (kind, stage)'s equations, or, for a row stage (its "row" names the
    entry, inputs, outputs, lanes and state pairs), the row function's
    source text; `views` are {name, width, height, image: bytes
    (JPEG or PNG), regions: list}; `audio` [{placement, column, channel}]
    routes a placement's audio column to a channel of the host's device
    (a kind declares which columns it plays; where they play is the
    instance's); `media_start` gives a medium's starting
    content as (file name, bytes) by (kind, media)."""
    import sympy as sp

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    unknown = sorted(set(instances.values()) - set(kinds))
    if unknown:
        raise ValueError(f"instances of kinds with no contract: {unknown}")
    out_kinds = {}
    for kind, contract in kinds.items():
        _check_kind(kind, contract)
        stages = []
        for stage in contract["stages"]:
            body = laws[(kind, stage["stage"])]
            if stage.get("row") is not None:
                stages.append({**stage, "row": {**stage["row"], "source": _file(
                    root, f"rows/{_safe(kind)}/{_safe(stage['stage'])}.py", str(body))}})
                continue
            stages.append({**stage, "law": _file(root, f"laws/{_safe(kind)}/{_safe(stage['stage'])}.srepr",
                                                 sp.srepr(list(body)))})
        media = {}
        for name, medium in contract.get("media", {}).items():
            start = media_start.get((kind, name))
            media[name] = {**medium, **({"start": _file(root, f"media/{_safe(kind)}/{_safe(start[0])}", start[1])}
                                        if start else {})}
        screen = contract.get("screen")
        if screen:
            screen = {**screen, "draw": {target: _file(root, f"hosts/{_safe(kind)}/{target}/{_safe(file)}", data)
                                         for target, (file, data) in screen["draw"].items()}}
        out_kinds[kind] = {**contract, "stages": stages, "media": media, "screen": screen}
    # "<placement>/<column>", or a column every instrument shares ("dt")
    bad = [name for name in settings if "/" in name and name.split("/", 1)[0] not in instances]
    if bad:
        raise ValueError(f"settings of no placement: {bad[:5]}")
    for a in audio:
        if a["column"] not in kinds[instances[a["placement"]]].get("audio", ()):
            raise ValueError(f"{a['placement']}: {a['column']} is not an audio column of its kind")
    # The bench canvas (the signals) and every other network (the rack's power): each a canvas of its own,
    # run on its own at its own speed; every placement is a module of at least one of them.
    every = {"bench": {"canvas": canvas, "contacts": contacts, "modules": modules}, **dict(networks)}
    placed = set()
    for name, net in every.items():
        if not set(net["modules"]) <= set(instances):
            raise ValueError(f"{name} canvas modules {list(net['modules'])} are not placements")
        for socket, where in net["contacts"].items():
            if len(where) != 2 or not 0 <= where[0] < len(net["modules"]):
                raise ValueError(f"{name} contact {socket}: {where}")
        placed |= set(net["modules"])
    # a machine with no law (a cabinet: its door is a setting, nothing runs) is a module of no canvas
    running = {p for p, k in instances.items() if kinds[k].get("stages")}
    if not running <= placed:
        raise ValueError(f"placements {sorted(running - placed)} are on no canvas")
    for c in crossings:
        if c["from"] not in every or c["to"] not in every or c["placement"] not in instances:
            raise ValueError(f"crossing {c}: no such canvas or placement")
    out_views = []
    for view in views:
        suffix = ".jpg" if view["image"][:2] == b"\xff\xd8" else ".png"
        out_views.append({"name": view["name"], "width": view["width"], "height": view["height"],
                          **({"scroll": True} if view.get("scroll") else {}),
                          "image": _file(root, f"views/{_safe(view['name'])}{suffix}", view["image"]),
                          "regions": _file(root, f"views/{_safe(view['name'])}.regions.json",
                                           json.dumps(view["regions"], indent=1))})
    record = {
        "schema": SCHEMA, "identity": identity, "label": label, "frame": int(frame),
        "network": {"canvas": _file(root, "network/bench.canvas", canvas),
                    "contacts": {k: list(v) for k, v in sorted(contacts.items())},
                    "modules": list(modules)},
        "networks": {name: {"canvas": _file(root, f"network/{_safe(name)}.canvas", net["canvas"]),
                            "contacts": {k: list(v) for k, v in sorted(net["contacts"].items())},
                            "modules": list(net["modules"])}
                     for name, net in networks.items()},
        "crossings": [dict(c) for c in crossings],
        "kinds": out_kinds, "instances": dict(instances), "settings": dict(settings),
        "presentation": {"model": _file(root, "presentation/model.json", json.dumps(model, indent=1)),
                         "views": out_views},
        "audio": [dict(a) for a in audio],
        "io": io_requests(out_kinds, instances, views, frame, audio),
        "targets": {},
    }
    (root / ORIGIN).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def _verify(root: Path, entry: Mapping[str, str]) -> None:
    expected = ProductFile(entry["path"], entry["sha256"])
    if ProductFile.from_root(root, expected.path) != expected:
        raise ValueError(f"{expected.path}: its content does not match the origin's hash")


def _files(record: Mapping[str, Any]):
    yield record["network"]["canvas"]
    for net in (record.get("networks") or {}).values():
        yield net["canvas"]
    yield record["presentation"]["model"]
    for view in record["presentation"]["views"]:
        yield view["image"]
        yield view["regions"]
    for contract in record["kinds"].values():
        for stage in contract["stages"]:
            yield stage["row"]["source"] if stage.get("row") is not None else stage["law"]
        for medium in contract.get("media", {}).values():
            if "start" in medium:
                yield medium["start"]
        if contract.get("screen"):
            yield from contract["screen"]["draw"].values()


def load_machine_origin(root: str | Path) -> dict[str, Any]:
    """The origin under `root`, every file it names checked against its hash."""
    root = Path(root)
    record = json.loads((root / ORIGIN).read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA:
        raise ValueError(f"{root / ORIGIN}: schema {record.get('schema')!r}, not {SCHEMA}")
    for entry in _files(record):
        _verify(root, entry)
    return record


def law_equations(root: str | Path, record: Mapping[str, Any], kind: str, stage: str) -> tuple[Any, ...]:
    """A stage's equations, read back from the origin's law file."""
    import sympy as sp

    entry = next(s for s in record["kinds"][kind]["stages"] if s["stage"] == stage)
    text = (Path(root) / entry["law"]["path"]).read_text(encoding="utf-8")
    # srepr is SymPy's exact spelling: read back with every SymPy class by name
    return tuple(eval(text, _sympy_names()))


def _sympy_names() -> dict[str, Any]:
    import sympy as sp

    # the law vocabulary beyond SymPy's own: the declared AbstractTensor linear
    # algebra a law may hold (a power strip's nodal solve), read back by name
    from ..common.tensors import symbolic_linalg  # noqa: F401

    names = {name: getattr(sp, name) for name in dir(sp)}
    seen, stack = set(), [sp.Basic]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            if sub not in seen:
                seen.add(sub)
                names.setdefault(sub.__name__, sub)
                stack.append(sub)
    return names


LAW_ROW = "turing.law."
ROW_ROW = "turing.row."   # a row stage's row in the origin's canvas: an AbstractTensor row compiled to a row tool


def row_source(root: str | Path, record: Mapping[str, Any], kind: str, stage: str) -> str:
    """A row stage's row function source, as the origin holds it."""
    entry = next(s for s in record["kinds"][kind]["stages"] if s["stage"] == stage)
    return (Path(root) / entry["row"]["source"]["path"]).read_text(encoding="utf-8")


def network(record: Mapping[str, Any], name: str = "bench") -> Mapping[str, Any]:
    """A network of the origin: "bench" (the signals) or another canvas (the rack's power)."""
    return record["network"] if name == "bench" else record["networks"][name]


def canvas_processes(root: str | Path, record: Mapping[str, Any], name: str = "bench") -> dict[str, list[str]]:
    """{placement: [stage key, ...]}: what each process of canvas `name` runs,
    in order, read from the canvas's law rows (the only place that says so)."""
    from .nodus_canvas_kpn import ROW_TOOL, parse_canvas

    net = network(record, name)
    doc = parse_canvas((Path(root) / net["canvas"]["path"]).read_text(encoding="utf-8"))
    out = {}
    for index, module in enumerate(doc.modules):
        placement = net["modules"][index]
        keys = []
        for row in module.rows:
            if row.kind != ROW_TOOL:
                continue
            stages = {s["stage"]: s for s in record["kinds"][record["instances"][placement]]["stages"]}
            prefix = next((p for p in (LAW_ROW, ROW_ROW) if row.plugin_id.startswith(p)), None)
            if prefix is None:
                raise ValueError(f"{placement}: tool row {row.plugin_id!r} is neither a law row nor a row stage's")
            key = row.plugin_id[len(prefix):]
            if key not in stages or (stages[key].get("row") is not None) != (prefix == ROW_ROW):
                raise ValueError(f"{placement}: {row.plugin_id} is not one of its kind's stages")
            keys.append(key)
        out[placement] = keys
    return out


def add_machine_target(root: str | Path, name: str, target: TargetProduct) -> dict[str, Any]:
    """Record a target's realization in the origin (its files already written)."""
    root = Path(root)
    record = load_machine_origin(root)
    for entry in (target.execution.artifact, target.execution.manifest):
        if entry is not None:
            _verify(root, entry.to_mapping())
    record["targets"][name] = target.to_mapping()
    (root / ORIGIN).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


__all__ = ["LAW_ROW", "ROW_HOSTS", "SCHEDULE_CLASSES", "ROW_ROW", "row_source", "ORIGIN", "SCHEMA", "add_machine_target", "canvas_processes", "io_requests", "law_equations",
           "load_machine_origin", "network", "write_machine_origin"]
