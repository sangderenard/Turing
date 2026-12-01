"""Bring every marked compiled region to a current, durable product.

    python tools/compile_regions.py              # every region
    python tools/compile_regions.py --jobs 1 octet-lz-encode  # one project worker
    python tools/compile_regions.py --list       # versions and states, no build
    python tools/compile_regions.py --retry-refused

A region is compiled only when its source changed since its last product or
refusal (src/compiler/compiled_region_products.py).  Current products are
pinned in the bootstrap registry that every compile activates at start.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--retry-refused", action="store_true")
    parser.add_argument("--jobs", type=int, help="maximum concurrent project compiler workers")
    arguments = parser.parse_args(argv)
    if arguments.jobs is not None and arguments.jobs < 1:
        parser.error("--jobs must be positive")

    from src.compiler.compiled_region_products import (
        PRODUCTS, build_compiled_regions, region_version,
    )
    from src.compiler.whole_program_compiler_bootstrap import collected_boundaries

    boundaries = collected_boundaries()
    unknown = set(arguments.names) - {boundary.name for boundary in boundaries}
    if unknown:
        parser.error("unknown region(s): " + ", ".join(sorted(unknown)) + "; see --list")

    if arguments.list:
        for boundary in boundaries:
            if arguments.names and boundary.name not in arguments.names:
                continue
            version = region_version(boundary)
            receipt = PRODUCTS / boundary.name / version / "region.json"
            state = "has receipt" if receipt.is_file() else "no product"
            print(f"{boundary.name:32} {boundary.kind:20} {version[:12]} {state}")
        return 0

    statuses = build_compiled_regions(arguments.names or None,
                                      retry_refused=arguments.retry_refused,
                                      jobs=arguments.jobs, progress=print)
    for status in statuses:
        print(f"{status.name:32} {status.status:20} {status.version[:12]} {status.detail}")
    return 1 if any(status.status == "refused" for status in statuses) else 0


if __name__ == "__main__":
    raise SystemExit(main())
