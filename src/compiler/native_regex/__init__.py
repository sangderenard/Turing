"""Build the declared native regex dependency with the artifact's C compiler."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping


MATCH_MODES = {
    "re.search": "0",
    "re.match": "PCRE2_ANCHORED",
    "re.fullmatch": "PCRE2_ANCHORED | PCRE2_ENDANCHORED",
}


def emit_call(
    record: Mapping[str, Any], sequences: dict[int, str], dtypes: tuple[str, ...],
    result_dtype: str,
) -> str:
    """Use only the extraction receipt's resolved identity and physical ABI."""
    identity = record["identity"]
    keywords = tuple(record.get("keyword_names") or ())
    if identity == "re.escape":
        if (sequences != {0: "utf8"} or len(dtypes) != 1 or keywords
                or result_dtype != "utf8_sequence"):
            raise ValueError("re.escape requires one text input and a text result")
        return ("    turing_re_escape(a0_data, *a0_length, result_data, "
                "result_length, *result_capacity, result_status);")
    compile_only = identity == "re.compile"
    count = 1 if compile_only else 2
    has_flags = len(dtypes) == count + 1
    if (not (compile_only or identity in MATCH_MODES)
            or result_dtype != "opaque_ref"
            or sequences != {i: "utf8" for i in range(count)}
            or (len(dtypes) != count and not has_flags)
            or (has_flags and dtypes[-1] != "int64")
            or (keywords and not (has_flags and keywords == ("flags",)))):
        raise ValueError(f"unsupported native regex signature: {identity} {dtypes} {keywords}")
    flags = f"*a{count}" if has_flags else "0"
    subject = "NULL, 0" if compile_only else "a1_data, *a1_length"
    mode = "0" if compile_only else MATCH_MODES[identity]
    return (f"    *result = turing_re_run(a0_data, *a0_length, {subject}, "
            f"{flags}, {mode}, {int(compile_only)});")


def build_pcre2(directory: Path, gcc: str) -> tuple[Path, tuple[str, ...]]:
    source = Path(__file__).resolve().parent
    build = directory.resolve() / "native-regex"
    configure = [
        "cmake", "-S", str(source), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_C_COMPILER={gcc}",
    ]
    if os.name == "nt":
        configure.extend(("-G", "MinGW Makefiles"))
    for command in (configure, [
        "cmake", "--build", str(build), "--config", "Release",
        "--target", "pcre2-8-static", "--parallel", "3",
    ]):
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(
                "PCRE2 build failed: " + proc.stdout.decode(errors="replace")[-4000:]
            )
    archive = Path((build / "pcre2-Release.path").read_text(encoding="utf8"))
    if not archive.is_file():
        raise FileNotFoundError(archive)
    shutil.copyfile(source.parent / "vendor/pcre2/LICENCE.md", directory / "PCRE2-LICENCE.md")
    return archive, (
        "-DPCRE2_STATIC", f"-I{source}", f"-I{build / 'pcre2' / 'interface'}",
    )
