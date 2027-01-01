"""Native regex receipts and execution through the public source entry."""
import json
from pathlib import Path
import re
import shutil
import struct

import pytest

from src.compiler.concordance_declarations import SOURCE_GLYPH_SEQUENCE, SOURCE_LITERAL_VALUE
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


def _emit(source, tmp_path, monkeypatch, *, text_receipts=None):
    monkeypatch.chdir(tmp_path)
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="native_re", extraction_contract=ExtractionContract(CONTRACT),
        progress=lambda _: None, progress_bars=False,
    )
    if text_receipts is not None:
        book = module.metadata["identity_book"]
        for function in module.functions.values():
            for block in function.blocks.values():
                for instr in block.instrs:
                    sequences = (instr.attributes or {}).get("external_argument_sequences", ())
                    for receipt in sequences:
                        cell = receipt.get("source_glyph_cell")
                        if cell is not None:
                            assert cell.page == SOURCE_GLYPH_SEQUENCE
                            assert cell.row[1] == receipt["sequence_id"]
                            fact = book.page(cell.page).cell(cell.row, cell.column)
                            text_receipts.append((receipt, fact, book))
    artifact = emit_module(module, name="native_re", outputs=outputs, extra_roots=exports)
    assert artifact.complete, artifact.shortfalls
    thunks = artifact.api.metadata["external_reference_thunks"]
    assert thunks and all(t["native_abi"] == "turing-pcre2-v1" for t in thunks)
    return artifact, exports[0]


def test_native_regex_search_executes(tmp_path, monkeypatch):
    if not fortran_compiler() or not shutil.which("cmake"):
        pytest.skip("requires CMake and a Fortran toolchain")
    receipts = []
    artifact, entry = _emit(
        'import re as rx\n'
        'def root(subject: str):\n'
        '    if rx.search(r"\\bfoo\\b(?!\\.shape)", subject) is not None:\n'
        '        return 17\n'
        '    return 6\n',
        tmp_path, monkeypatch, text_receipts=receipts,
    )
    ((receipt, fact, _),) = receipts
    assert not receipt.get("resident_utf8")
    assert receipt["literal_glyphs"] == fact.components[0].glyph_tokens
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


def test_joined_native_text_keeps_its_utf8_producer(tmp_path, monkeypatch):
    """The pattern used by Autograd.required_cache, including its lookahead."""
    if not fortran_compiler() or not shutil.which("cmake"):
        pytest.skip("requires CMake and a Fortran toolchain")
    receipts = []
    artifact, entry = _emit(
        'import re\n'
        'def root(param: str, body: str):\n'
        '    if not re.search(rf"\\b{re.escape(param)}\\b(?!\\.shape)", body):\n'
        '        return 6\n'
        '    return 17\n',
        tmp_path, monkeypatch, text_receipts=receipts,
    )
    ((receipt, fact, book),) = receipts
    assert receipt["resident_utf8"] and fact.is_utf8_composition
    prefix, escaped, suffix = fact.components
    assert escaped.formatted_sequence_value_id == escaped.operand_value_id
    assert escaped.projection_kind == "utf8_sequence"
    for part, text in ((prefix, r"\b"), (suffix, r"\b(?!\.shape)")):
        cell = part.literal_value_cell
        assert cell.page == SOURCE_LITERAL_VALUE
        assert cell.row[1] == part.component_value_id
        assert book.page(cell.page).cell(cell.row, cell.column) == text
    extents = {
        p.name: 64 for p in artifact.api.entry_point(entry).parameters
        if p.role == "extent" and p.name.startswith("extent_dynamic")
    }
    for param, body, expected in (
        ("foo", "foo.shape + foo", 17), ("foo", "foo.shape", 6),
        ("foo", "foo.shape + foobar", 6),
        ("a.b", "aXb", 6), ("é.b", "é.b.shape + é.b", 17),
    ):
        program = compile_fortran_module_c_shell(
            artifact, {"param": param, "body": body}, tmp_path / "build",
            entrypoint=entry, name="native_re", extent_overrides=extents,
        )
        run = program.run()
        assert run.returncode == 0, run.stderr
        (result,) = json.loads(run.stdout)["outputs"].values()
        assert result["first"] == expected
