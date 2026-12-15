"""Build the placed Studio map's Nodus canvas and authored transition row."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

from .machine_product import write_machine_origin
from .nodus_canvas_kpn import CanvasDocument, CanvasEdge, CanvasModule, CanvasNode, serialize_canvas


def write_map_origin(model: dict, destination: Path) -> Path:
    places = {region["identity"]: index for index, region in enumerate(model["regions"])}
    incoming = Counter(edge["target"] for edge in model["tracks"])
    outgoing = Counter(edge["source"] for edge in model["tracks"])
    canvas = CanvasDocument()
    for place, index in places.items():
        inputs, outputs = incoming[place], outgoing[place]
        canvas.modules.append(CanvasModule(x=40 + index % 5 * 460, y=80 + index // 5 * 360,
                                          label=place, in_count=inputs, out_count=outputs))
        canvas.nodes.append(CanvasNode(index, index, [0] * inputs, [0] * outputs))
    used_in, used_out = defaultdict(int), defaultdict(int)
    for edge in model["tracks"]:
        source, target = edge["source"], edge["target"]
        canvas.edges.append(CanvasEdge(places[source], incoming[source] + used_out[source],
                                       places[target], used_in[target]))
        used_in[target] += 1
        used_out[source] += 1
    write_machine_origin(destination, identity=model["identity"], label="Studio property map", frame=1,
                         canvas=serialize_canvas(canvas), contacts={}, modules=list(places),
                         kinds={"place": {"stages": [], "sockets": {}}}, laws={},
                         instances=dict.fromkeys(places, "place"), settings={}, model=model, views=[])
    return destination


def compile_map_product(chip: dict, destination: Path) -> Path:
    import yaml

    turing = Path(__file__).resolve().parents[2]
    nodus = Path(os.environ.get("NODUS_ROOT", turing.parent / "nodus")).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    compiler = nodus / "tools" / "turing_row_tool_compiler.py"
    if not compiler.is_file():
        raise FileNotFoundError("Nodus is required to compile the Studio map. Set NODUS_ROOT or supply --map-product.")
    source = turing / "examples" / "meowdoku" / "living_data_navigation.py"
    inputs = ("at", "revision", "target", "relationship", "outgoing", "expected_revision", "sources",
              "targets", "relationships", "edge_count", "node_count")
    outputs = ("next_at", "next_revision", "accepted")
    work_fields = (*inputs, "step_pending", "idle", "accepted")
    widths = {pin["name"]: pin["signal"]["lanes"] * pin["signal"]["frame"] for pin in chip["pins"]}
    entry = "map_move_row"
    contract = yaml.safe_load((turing / "extraction_contracts" / "program_extraction.yaml").read_text(encoding="utf-8"))
    contract["program_abi"] = {"records": {}, "bindings": [], "values": [
        {"function": entry, "parameter": field, "storage": "span", "dtype": "int64", "rank": 1,
         "shape": [widths[field]], "python_type": "src.common.tensors.abstraction.AbstractTensor"}
        for field in inputs]}
    abi_path = destination / "map-move.contract.yaml"
    abi_path.write_text(yaml.safe_dump(contract), encoding="utf-8")
    row = destination / "map-move"
    request = {"source_path": str(source), "row_entry": entry, "backend": "llvm", "output_dir": str(row),
               "turing_root": str(turing), "extraction_contract": str(abi_path), "allow_uncompiled": False,
               "columns": [{"name": name, "role": "input", "dtype": "i64", "shape": [widths[name]]} for name in inputs]
               + [{"name": name, "role": "output", "dtype": "i64", "shape": [1]} for name in outputs]}
    request_path = destination / "map-move.request.json"
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, str(compiler), "--request", str(request_path)], cwd=destination, check=True)
    table = chip["settings"]["table"]
    program = {"table": table, "turing_root": str(turing), "module_library_root": str(destination),
               "fields": [{"name": name, "dtype": "i64", "shape": [widths[name]]} for name in work_fields],
               "rows": [{"flow": "if", "condition": "step_pending"},
                        {"product": str(row), "bind": {"next_at": "at", "next_revision": "revision"}},
                        {"flow": "end", "commits": [[['step_pending', 'idle']], []]}]}
    table_path = destination / "map-state.table.json"
    table_path.write_text(json.dumps(program, indent=2), encoding="utf-8")
    result = subprocess.run([sys.executable, str(nodus / "tools" / "compile_row_table.py"), str(table_path)],
                            cwd=destination, check=True, stdout=subprocess.PIPE, text=True)
    return Path(json.loads(result.stdout.splitlines()[-1])["product_dir"])
