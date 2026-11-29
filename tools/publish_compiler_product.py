"""Package the existing compiler workbench and retained Math lab product without submitting a job."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.compiler.site_bundle import publish_prebuilt_program_bundle


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "examples" / "meowdoku" / "web"
SAMPLE = ROOT / "tests" / "data" / "mathlab_wgsl_sample.json"


def publish(destination):
    return publish_prebuilt_program_bundle(
        destination=destination, slug="turing-compiler", title="Turing compiler", entrypoint="compiler.js",
        html=(WEB / "compiler.html").read_text(encoding="utf-8"), source_filename="compiler.js",
        source=(WEB / "compiler.js").read_bytes(),
        artifacts={"compiler.js": (WEB / "compiler.js").read_bytes(),
                   "mathlab_wgsl_timing.js": (WEB / "mathlab_wgsl_timing.js").read_bytes(),
                   "product-frame-client.js": (WEB / "product-frame-client.js").read_bytes(),
                   SAMPLE.name: SAMPLE.read_bytes()},
        page_contract={"schema": "meowdoku.page.v1",
                       "presentation": {"title": "Turing compiler", "summary": "Inspect and run a prepared Math lab product.",
                                        "poster": None, "surface": "dom"},
                       "execution": {"standalone": "unknown", "network": "none", "compute": ["webgpu"], "site_endpoints": []},
                       "access": {"required_capabilities": []}, "controls": {"local": None, "server": None}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True, help="account workspace or local staging tree")
    print(publish(parser.parse_args().destination).directory)
