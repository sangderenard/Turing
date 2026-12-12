"""The web target of a machine product (docs/MACHINE_PRODUCT_CONTRACT.md 2.1).

Reads an origin and nothing else, and writes the page that runs it: every
kind's stages compiled to Wasm from the origin's law files
(`machine_law_wasm`), each compiled once however many placements share it and
kept in a cache keyed by its law file, the compiler revision and its batch;
the runtime manifest (`bench.json`); the AbstractUI machine page over the
origin's views; and the runtime modules (`machine_web_runtime/`). Then it
records the target in the origin.

    python -m src.compiler.machine_web_target <origin> <page folder> <revision> <cache>
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

from .application_product import ExecutionProduct, ProductFile, TargetProduct
from .machine_product import add_machine_target, law_equations, load_machine_origin

RUNTIME = Path(__file__).resolve().parent / "machine_web_runtime"
RUNTIME_FILES = ("bench_page.js", "bench_worker.js", "bench_core.js", "bench_host.js", "bench_audio.js")
PACKAGE_SCHEMA = "engine-toy.bench-package.v1"


def _batch(stage: Mapping[str, Any], frame: int) -> int | None:
    # A frame stage of another canvas (the rack's power) runs at that canvas's own rate, one sample a tick: one row.
    if stage["run"] == "frame" and stage.get("canvas", "bench") != "bench":
        return 1
    return stage.get("batch") if stage["run"] == "texel" else frame if stage["run"] == "frame" else None


def compile_kinds(origin: Path, record: Mapping[str, Any], out: Path, revision: str, cache: Path) -> dict:
    """Each kind's stages once, from the cache or compiled into it."""
    from .machine_law_wasm import compile_law_wasm

    compiled = {}
    for kind, contract in record["kinds"].items():
        for stage in contract["stages"]:
            if stage.get("row") is not None:
                # A row stage is a Nodus row tool; its WebAssembly lowering is not written yet, so the page cannot
                # run it. Refused by name rather than run without it.
                raise NotImplementedError(f"{kind}/{stage['stage']}: a row stage has no web lowering yet")
            key, batch = stage["stage"], _batch(stage, record["frame"])
            if key in compiled:
                continue
            digest = hashlib.sha256(f"{stage['law']['sha256']}|{revision}|{batch}".encode()).hexdigest()[:16]
            cached = cache / f"{key}.{digest}"
            if not (cached / "entry.json").exists():
                entry = compile_law_wasm(
                    law_equations(origin, record, kind, key), key,
                    rows="texel" if stage["run"] == "texel" else "sample",
                    recurrence=stage["run"] == "sample", batch_rows=batch, out=cached,
                    name=key.rsplit(".", 1)[-1])
                entry["law"] = stage["law"]["path"]
                (cached / "entry.json").write_text(json.dumps(entry, indent=1))
            entry = json.loads((cached / "entry.json").read_text())
            for f in (cached / "stages").iterdir():
                shutil.copyfile(f, out / "stages" / f.name)
            compiled[key] = entry
    return compiled


def runtime_package(record: Mapping[str, Any]) -> dict[str, Any]:
    """The web runtime's manifest (without compiled code), from an origin."""
    kinds, instances = record["kinds"], record["instances"]
    stages, columns, sockets, lookups, media, previous, displays, screens = {}, {}, {}, [], {}, [], [], []
    for p, kind in instances.items():
        k = kinds[kind]
        for s in k["stages"]:
            module, stage = s["stage"].rsplit(".", 1)
            stages[s["stage"]] = {"module": module, "stage": stage, "run": s["run"]}
        columns[p] = dict(k["parameters"])
        for socket, s in k["sockets"].items():
            sockets[f"{p}/{socket}"] = {"placement": p, **s}
        lookups += [{"placement": p, "column": c, **spec} for c, spec in k["lookups"].items()]
        for name, m in k["media"].items():
            media[f"{p}/{name}"] = {"placement": p, "setting": name, "kind": m["kind"], "sets": m["sets"],
                                    **({"start": m["start"]} if "start" in m else {})}
        previous += [{"placement": p, "column": c, "of": of} for c, of in k["previous"].items()]
        displays += [{"column": f"{p}__{d['column']}", "setting": f"{p}/{d['column']}"} for d in k["displays"]]
        if k["screen"]:
            screens.append({"placement": p, **k["screen"]})
    shared = {k: v for k, v in record["settings"].items() if "/" not in k}
    return {"schema": PACKAGE_SCHEMA, "identity": record["identity"], "instances": dict(instances),
            "frame": record["frame"], "shared": sorted(shared), "shared_values": shared,
            # which laws a process runs, and in what order, is the canvas's
            # (each module's law rows, bench_core.canvasSteps)
            "stages": stages, "columns": columns, "sockets": sockets, "lookups": lookups, "media": media,
            "previous": previous,
            "audio": [{"column": f"{a['placement']}__{a['column']}", "channel": a["channel"]}
                      for a in record["audio"]],
            "displays": displays, "screens": screens}


def instances_kind(record: Mapping[str, Any], placement: str) -> str:
    return record["instances"][placement]


def build_web_target(origin: str | Path, out: str | Path, revision: str, cache: str | Path) -> dict[str, Any]:
    """Write the origin's web page under `out` and record it as the origin's
    `web` target. Returns the runtime manifest."""
    from .abstract_ui_machine_page import project_machine_page
    from .wasm_core_product import shell_source

    origin, out, cache = Path(origin), Path(out), Path(cache)
    record = load_machine_origin(origin)
    for folder in ("stages", "media", "views"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    package = runtime_package(record)
    package["compiled"] = compile_kinds(origin, record, out, revision, cache)
    for screen in package["screens"]:
        p = screen["placement"]
        screen["manifest"] = {"stages": [{**package["compiled"][s["stage"]],
                                          "stage": s["stage"].rsplit(".", 1)[1]}
                                         for s in record["kinds"][instances_kind(record, p)]["stages"]]}
        screen["panel"] = {"samples": screen["samples"], "grid": screen["grid"], "span": screen["span"],
                           "params": {**package["shared_values"], **package["columns"][p]},
                           "controls": []}
        draw = screen["draw"]["web"]
        shutil.copyfile(origin / draw["path"], out / Path(draw["path"]).name)
        screen["draw"] = Path(draw["path"]).name
    package["initial_media"] = {}
    for name, spec in package["media"].items():
        if spec.get("start"):
            file = Path(spec["start"]["path"]).name
            shutil.copyfile(origin / spec["start"]["path"], out / "media" / file)
            package["initial_media"][name] = f"media/{file}"
            del spec["start"]
    package["compiler"] = {"repository": "turing", "revision": revision,
                           "entry": "compile_sympy_equations -> emit_ssa_function_to_wasm",
                           "work_contract": "deploy", "trig_solver": "continuous"}
    shutil.copyfile(origin / record["network"]["canvas"]["path"], out / "bench.canvas")
    package["kpn"] = {"canvas": "bench.canvas", "contacts": record["network"]["contacts"],
                      "modules": record["network"]["modules"]}
    # every other canvas (the rack's power): its own canvas file, contacts and modules, one sample a tick
    package["kpns"] = {}
    for name, net in (record.get("networks") or {}).items():
        file = f"{name}.canvas"
        shutil.copyfile(origin / net["canvas"]["path"], out / file)
        package["kpns"][name] = {"canvas": file, "contacts": net["contacts"], "modules": net["modules"], "frame": 1}
    package["crossings"] = [dict(c) for c in record.get("crossings") or ()]
    (out / "bench.json").write_text(json.dumps(package, indent=1))

    views = []
    for view in record["presentation"]["views"]:
        image = Path(view["image"]["path"]).name
        shutil.copyfile(origin / view["image"]["path"], out / "views" / image)
        views.append({"name": view["name"], "width": view["width"], "height": view["height"],
                      "scroll": bool(view.get("scroll")), "image": f"views/{image}",
                      "regions": json.loads((origin / view["regions"]["path"]).read_text(encoding="utf-8"))})
    model = json.loads((origin / record["presentation"]["model"]["path"]).read_text(encoding="utf-8"))
    project_machine_page(model, views, runtime="bench_page.js").write(out / "index.html")
    for f in RUNTIME_FILES:
        shutil.copyfile(RUNTIME / f, out / f)
    (out / "turing-wasm-shell.js").write_text(shell_source(), encoding="utf-8")

    # the target, recorded in the origin: its files under the origin's root
    target_dir = origin / "targets" / "web"
    if target_dir.resolve() != out.resolve():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(out, target_dir)
    add_machine_target(origin, "web", TargetProduct(ExecutionProduct(
        "machine-web-runtime", ProductFile.from_root(origin, "targets/web/index.html"),
        ProductFile.from_root(origin, "targets/web/bench.json"))))
    print(f"wrote {out}: {len(package['compiled'])} compiled stages, "
          f"{sum(e.get('bytes', 0) + e.get('batch', {}).get('bytes', 0) for e in package['compiled'].values())} B",
          flush=True)
    return package


if __name__ == "__main__":
    build_web_target(*sys.argv[1:5])
