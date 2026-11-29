"""The public compiler product uses retained bytes and the ordinary authored-page inventory."""
import json

from meowdoku import authored_pages, page_abi
from tools.publish_compiler_product import SAMPLE, publish


def test_prepared_compiler_product_matches_the_retained_law(tmp_path):
    bundle = publish(tmp_path)
    _, _, files, manifest = authored_pages._bundle_inventory(bundle.directory)
    assert page_abi.from_manifest(manifest, files)["access"]["required_capabilities"] == []
    assert manifest["compiler"]["backend"] == "prebuilt-program-interior"
    assert (bundle.directory / SAMPLE.name).read_bytes() == SAMPLE.read_bytes()
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert sample["abi"]["outputs"] == ["r"] and sample["abi"]["count"] == 1024
    assert set(files) == {"index.html", "compiler.js", "mathlab_wgsl_timing.js", SAMPLE.name, "source/compiler.js", "product-frame-client.js"}
