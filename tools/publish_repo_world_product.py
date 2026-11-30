"""Package one creator-selected, already produced Repo World map for an authored page."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.compiler.site_bundle import publish_prebuilt_program_bundle
from tools.compile_repo_world_map import MAP_SCHEMA


WEB = Path(__file__).resolve().parents[1] / "examples" / "meowdoku" / "web"


def publish(map_path, destination, slug):
    data = Path(map_path).read_bytes()
    record = json.loads(data)
    if record.get("schema") != MAP_SCHEMA or not all(isinstance(record.get(k), list) for k in ("regions", "rooms", "portals")):
        raise ValueError("select a generated repo-world-map.v1 map.json")
    title = f"Repo World · {record['repo']}"
    source = (WEB / "worldmap.js").read_bytes()
    html = (WEB / "worldmap.html").read_text(encoding="utf-8").replace('<html lang="en">', '<html lang="en" data-published-map>')
    return publish_prebuilt_program_bundle(
        destination=destination, slug=slug, title=title, entrypoint="worldmap.js", html=html,
        source_filename="worldmap.js", source=source,
        artifacts={"worldmap.js": source, "map.json": data, "agent-presence.js": (WEB / "agent-presence.js").read_bytes(),
                   "agent-presence.css": (WEB / "agent-presence.css").read_bytes()},
        runtime={"map_schema": MAP_SCHEMA, "repository": record["repo"], "commit": record["commit"]},
        page_contract={"schema": "meowdoku.page.v1", "presentation": {"title": title,
                       "summary": "Explore the published repository snapshot.", "poster": None, "surface": "mixed"},
                       "execution": {"standalone": "unknown", "network": "none", "compute": [], "site_endpoints": []},
                       "access": {"required_capabilities": []}, "controls": {"local": None, "server": None}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True, help="the map.json selected for this public product")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--slug", required=True)
    args = parser.parse_args()
    print(publish(args.map, args.destination, args.slug).directory)
