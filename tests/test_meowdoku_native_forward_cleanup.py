import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from examples.meowdoku import native_forward
from src.compiler import llvm_training_runtime
from src.compiler.build_product_retention import transient_native_compiler_product


def test_evaluator_discards_link_sidecars_and_releases_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup = []
    monkeypatch.setattr(native_forward, "atexit", SimpleNamespace(register=cleanup.append))
    monkeypatch.setattr(native_forward, "_trace", lambda *args: ([], {}, {}))

    def compile_forward(*args, name, directory, **kwargs):
        for suffix in (".dll", ".ll", ".def", ".lib", ".pdb"):
            (directory / f"{name}{suffix}").write_bytes(b"product")
        return SimpleNamespace(
            artifact=SimpleNamespace(library_path=directory / f"{name}.dll"),
            input_value_ids={}, output_value_ids=(1, 2),
        )

    monkeypatch.setattr(llvm_training_runtime, "compile_native_graph_forward", compile_forward)
    net = SimpleNamespace(channels=32, hidden=128)
    first = native_forward.NativeEvaluator(net, directory=tmp_path)
    second = native_forward.NativeEvaluator(net, directory=tmp_path)
    first_library = first.forward.artifact.library_path
    second_library = second.forward.artifact.library_path
    assert first_library != second_library
    for library in (first_library, second_library):
        assert {file.suffix for file in library.parent.iterdir()} == {".dll", ".ll", ".def"}

    for close in reversed(cleanup):
        close()
    assert list(tmp_path.iterdir()) == []


def test_failed_compile_removes_private_partial_products(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native_forward, "_trace", lambda *args: ([], {}, {}))

    def compile_forward(*args, name, directory, **kwargs):
        (directory / f"{name}.ll").write_bytes(b"partial")
        raise RuntimeError("test compile refusal")

    monkeypatch.setattr(llvm_training_runtime, "compile_native_graph_forward", compile_forward)
    net = SimpleNamespace(channels=32, hidden=128)
    with pytest.raises(RuntimeError, match="test compile refusal"):
        native_forward.NativeEvaluator(net, directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_next_build_reaps_abandoned_products_after_os_lease_ends(tmp_path: Path) -> None:
    legacy = tmp_path / "chess_eval_c32_h128_b1_eigen" / "p123"
    legacy.mkdir(parents=True)
    (legacy / "keep.dll").write_bytes(b"unknown owner")
    unrelated = tmp_path / "native-run-1-aaaaaaaa" / "native"
    unrelated.mkdir(parents=True)
    (unrelated / "keep.dll").write_bytes(b"unrelated")
    script = """
import os
import sys
from src.compiler.build_product_retention import transient_native_compiler_product

with transient_native_compiler_product(sys.argv[1]) as directory:
    (directory / "chess.dll").write_bytes(b"native image")
    print(directory, flush=True)
    sys.stdin.readline()
    os._exit(0)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=native_forward.ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as child:
        try:
            abandoned = Path(child.stdout.readline().strip())
            library = abandoned / "chess.dll"
            with transient_native_compiler_product(tmp_path):
                assert library.is_file()
        finally:
            child.communicate("\n", timeout=15)
        assert child.returncode == 0

    assert library.is_file()
    with transient_native_compiler_product(tmp_path):
        assert not abandoned.parent.exists()
        assert (legacy / "keep.dll").is_file()
        assert (unrelated / "keep.dll").is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing rejects deletion")
def test_locked_windows_image_leaves_retryable_directory(tmp_path: Path) -> None:
    with transient_native_compiler_product(tmp_path) as scratch:
        library = scratch / "chess.dll"
        library.write_bytes(b"native image")
        handle = library.open("rb")
    try:
        assert library.is_file()
        with transient_native_compiler_product(tmp_path):
            assert library.is_file()
    finally:
        handle.close()
    with transient_native_compiler_product(tmp_path):
        assert not scratch.parent.exists()
