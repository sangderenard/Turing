"""Native regex receipts and execution through the public source entry."""
import json
from pathlib import Path
import re
import shutil
import struct

import pytest

from src.compiler.extraction_contract import ExtractionAction, ExtractionContract
from src.compiler.fortran_c_shell import (
    compile_fortran_module_c_shell, lower_ast_source_to_ssa,
)
from src.compiler.ssa_fortran_backend import emit_module, fortran_compiler

CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"


def test_only_declared_regex_definitions_are_native():
    contract = ExtractionContract(CONTRACT)
    for target in (re.compile, re.escape, re.search, re.match, re.fullmatch):
        decision = contract.decide(target)
        assert decision.action is ExtractionAction.USE_NATIVE
        assert decision.parameters["native_abi"] == "turing-pcre2-v1"
        assert decision.parameters["shell_profiles"] == ["c", "fortran"]
    assert contract.decide(re.split).parameters.get("native_abi") != "turing-pcre2-v1"

    def search(pattern, text):
        return 42

    assert contract.decide(search).parameters.get("native_abi") != "turing-pcre2-v1"


def _emit(source, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="native_re", extraction_contract=ExtractionContract(CONTRACT),
        progress=lambda _: None, progress_bars=False,
    )
    artifact = emit_module(module, name="native_re", outputs=outputs, extra_roots=exports)
    assert artifact.complete, artifact.shortfalls
    thunks = artifact.api.metadata["external_reference_thunks"]
    assert thunks and all(t["native_abi"] == "turing-pcre2-v1" for t in thunks)
    return artifact, exports[0]


def test_native_regex_search_executes(tmp_path, monkeypatch):
    if not fortran_compiler() or not shutil.which("cmake"):
        pytest.skip("requires CMake and a Fortran toolchain")
    artifact, entry = _emit(
        'import re as rx\n'
        'def root(subject: str):\n'
        '    if rx.search(r"\\bfoo\\b(?!\\.shape)", subject) is not None:\n'
        '        return 17\n'
        '    return 6\n',
        tmp_path, monkeypatch,
    )
    extents = {
        p.extent: 64 for p in artifact.api.entry_point(entry).parameters
        if p.source_name == "subject" and p.extent and p.extent.startswith("extent_dynamic")
    }
    for text, expected in (("foo.shape + foo", 17), ("foo.shape + foobar", 6),
                           ("éfoo", 6), ("foo.shape\0foo", 17)):
        program = compile_fortran_module_c_shell(
            artifact, {"subject": text}, tmp_path / "build",
            entrypoint=entry, name="native_re", extent_overrides=extents,
        )
        run = program.run()
        assert run.returncode == 0, run.stderr
        (result,) = json.loads(run.stdout)["outputs"].values()
        assert result["first"] == expected


def test_escape_preserves_resident_result_across_another_native_call(tmp_path, monkeypatch):
    if not fortran_compiler() or not shutil.which("cmake"):
        pytest.skip("requires CMake and a Fortran toolchain")
    artifact, entry = _emit(
        "import re\n"
        "def root(p: str, subject: str):\n"
        "    if re.search(re.escape(p), subject):\n"
        "        return 17\n"
        "    return 6\n",
        tmp_path, monkeypatch,
    )
    extents = {
        p.name: 64 for p in artifact.api.entry_point(entry).parameters
        if p.role == "extent" and p.name.startswith("extent_dynamic")
    }
    for subject, expected in (("xa.by", 17), ("xaXby", 6)):
        program = compile_fortran_module_c_shell(
            artifact, {"p": "a.b", "subject": subject}, tmp_path / "build",
            entrypoint=entry, name="native_re", extent_overrides=extents,
        )
        run = program.run()
        assert run.returncode == 0, run.stderr
        (result,) = json.loads(run.stdout)["outputs"].values()
        assert result["first"] == expected

    # A returned resident column is a destination, with no initial feed.
    artifact, entry = _emit(
        'import re\ndef root():\n    return re.escape("a.b")\n',
        tmp_path, monkeypatch,
    )
    extents = {
        p.name: 4 for p in artifact.api.entry_point(entry).parameters
        if p.role == "extent" and p.name.startswith("extent_dynamic")
    }
    program = compile_fortran_module_c_shell(
        artifact, {}, tmp_path / "build",
        entrypoint=entry, name="native_re", extent_overrides=extents,
    )
    run = program.run()
    assert run.returncode == 0, run.stderr
    data = (tmp_path / "build/final-outputs.bin").read_bytes()
    assert struct.unpack("=4q", data) == (97, 92, 46, 98)
