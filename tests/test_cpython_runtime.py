import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

from src.compiler.cpython_runtime import (
    discover_cpython_runtime, stage_cpython_runtime,
)


def test_active_cpython_can_be_discovered_without_install_assumption():
    runtime = discover_cpython_runtime(environment={"PATH": ""})

    assert runtime.executable == Path(sys.executable).resolve()
    assert runtime.dll.is_file()
    assert runtime.stdlib.is_dir()
    assert runtime.provenance == "active-interpreter"


def test_private_runtime_is_staged_with_manifest_and_no_site_packages(tmp_path):
    runtime = discover_cpython_runtime(supplied=sys.executable)

    staged = stage_cpython_runtime(
        runtime,
        tmp_path / "runtime",
        module_identities=("_pickle.loads", "yaml.safe_load"),
    )

    manifest = json.loads(staged.manifest_path.read_text(encoding="utf-8"))
    assert (staged.directory / runtime.dll.name).is_file()
    stdlib, library_directory, _extensions = runtime.staged_layout(staged.directory)
    with zipfile.ZipFile(stdlib) as archive:
        assert "encodings/__init__.py" in archive.namelist()
        assert not any("site-packages" in name for name in archive.namelist())
    assert manifest["requested_modules"] == ["_pickle", "yaml"]
    assert any(name.casefold() == "pyyaml" for name in manifest["installed_distributions"])
    assert (library_directory / "yaml" / "__init__.py").is_file()
    assert manifest["provenance"] == "supplied"


@pytest.mark.skipif(sys.platform != "win32", reason="PE dependency harvest is Windows-only")
def test_unreadable_path_directory_is_skipped_and_later_roots_are_searched(
    tmp_path, monkeypatch,
):
    # Issue ee5a06ff / case 792eeb0b: a PATH entry whose stat raises
    # PermissionError (another user's profile) aborted runtime staging. The
    # denied entry must be skipped AND the PATH entries after it must still be
    # search roots: the staged extension's only dependency lives in the
    # readable directory that follows the denied one.
    from types import SimpleNamespace

    from src.compiler import binary_ingestion
    from src.compiler.cpython_runtime import _stage_pe_dependency_closure

    runtime = discover_cpython_runtime(supplied=sys.executable)
    denied = tmp_path / "denied"
    readable = tmp_path / "readable"
    staged_directory = tmp_path / "staged"
    target = tmp_path / "target"
    readable.mkdir()
    staged_directory.mkdir()
    dependency_name = "ee5a06ff_path_root_dependency.dll"
    (readable / dependency_name).write_bytes(b"dependency")
    extension = staged_directory / "ee5a06ff_extension.pyd"
    extension.write_bytes(b"extension")

    def parse_pe_image(encoded, *, maximum_file_size):
        libraries = (dependency_name,) if encoded == b"extension" else ()
        image = SimpleNamespace(
            imports=tuple(SimpleNamespace(library=name) for name in libraries),
            delay_imports=(),
        )
        return image, None

    original_is_dir = Path.is_dir
    probed = []

    def is_dir(self):
        if self in (denied, readable):
            probed.append(self)
        if self == denied:
            raise PermissionError(13, "Access is denied", str(self))
        return original_is_dir(self)

    monkeypatch.setattr(binary_ingestion, "parse_pe_image", parse_pe_image)
    monkeypatch.setattr(Path, "is_dir", is_dir)
    monkeypatch.setenv("PATH", os.pathsep.join((str(denied), str(readable))))

    harvested = _stage_pe_dependency_closure(runtime, target, [extension])

    assert probed[:2] == [denied, readable]
    assert probed.count(denied) == 1
    assert harvested == (dependency_name,)
    assert (target / dependency_name).read_bytes() == b"dependency"


def test_private_cpython_adapter_is_headerless_and_owns_object_handles():
    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    source = emit_private_cpython_adapter(({
        "symbol": "pickle_thunk",
        "identity": "_pickle.loads",
        "argument_dtypes": ["opaque_ref"],
        "result_dtype": "opaque_ref",
    },), runtime_dll="python311.dll")

    assert "Python.h" not in source
    assert 'LoadLibraryW(L"python311.dll")' in source
    assert "void pickle_thunk(int64_t *a0, int64_t *result)" in source
    assert "turing_cpython_retain_bytes" in source


def test_compiled_program_api_uses_integer_transport_for_opaque_refs():
    from src.compiler.compiled_program_api import _c_type_for

    assert _c_type_for("opaque_ref") == ("int64_t", "c_int64")


def test_standalone_fortran_c_shell_calls_private_cpython_runtime(tmp_path):
    from src.compiler.fortran_c_shell import (
        compile_fortran_module_c_shell, lower_ast_source_to_ssa,
    )
    from src.compiler.ssa_fortran_backend import emit_module, fortran_compiler

    if fortran_compiler() is None:
        pytest.skip("no Fortran compiler installed")
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"
    module, outputs, exports = lower_ast_source_to_ssa(
        "import time\ndef root():\n    time.perf_counter()\n    return 1\n",
        "root",
        name="private_cpython_test",
        extraction_contract=contract,
    )
    emitted = emit_module(
        module,
        name="private_cpython_test",
        outputs=outputs,
        extra_roots=exports,
        progress=lambda _message: None,
    )

    artifact = compile_fortran_module_c_shell(
        emitted,
        {},
        tmp_path,
        entrypoint="private_cpython_test__root",
        name="private_cpython_test",
    )
    completed = artifact.run()
    published = artifact.api_path.read_text(encoding="utf-8")

    assert completed.returncode == 0, completed.stderr
    assert '"status":1' in completed.stdout
    assert (tmp_path / "cpython-runtime.json").is_file()
    assert "private_cpython_runtime:" in published
    assert "Py_Initialize" in artifact.c_source_path.read_text(encoding="utf-8")

    # The same program with its Python taken away: it ran to the end, printed
    # "status":1 and left with 0.
    staged = tmp_path / discover_cpython_runtime().dll.name
    staged.rename(tmp_path / "python-taken-away")
    system = {
        key: value for key, value in os.environ.items()
        if key.upper() not in {"PATH", "PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH"}
    }
    system["PATH"] = (
        str(Path(os.environ["SystemRoot"]) / "System32") if os.name == "nt"
        else "/usr/bin:/bin"
    )
    stopped = subprocess.run(
        [str(artifact.executable_path), "1"], cwd=tmp_path, env=system,
        capture_output=True, text=True, timeout=60,
    )

    assert stopped.returncode != 0, stopped.stdout
    assert "Python did not start for the call-out time.perf_counter" in stopped.stderr
    assert '"status":1' not in stopped.stdout


def test_call_out_without_a_python_reports_the_failure(tmp_path):
    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    compiler = shutil.which("gcc")
    if compiler is None:
        pytest.skip("needs gcc")
    source = tmp_path / "harness.c"
    source.write_text(
        '#include "turing_validation_runtime.h"\n'
        + emit_private_cpython_adapter(({
            "symbol": "clock_thunk", "identity": "time.perf_counter",
            "argument_dtypes": [], "result_dtype": "float64",
        },), runtime_dll="no-such-python.dll")
        + r'''
int main(void) {
    turing_error_packet packet; double result = -1.0;
    clock_thunk(&result);
    if (!turing_validation_error_take_packet(&packet)) return 1;
    printf("%u|%s|%s|%g\n", (unsigned)packet.code, packet.exception_type, packet.message, result);
    return 0;
}
''',
        encoding="utf-8",
    )
    completed = _run_adapter_harness(compiler, source, tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == (
        "100|builtins.RuntimeError|"
        "Python did not start for the call-out time.perf_counter|0"
    )


_TEXT_THUNKS = (
    {
        "symbol": "len_thunk", "identity": "builtins.len",
        "argument_dtypes": ["int64"],
        "argument_sequences": [{"position": 0, "encoding": "unicode-codepoints"}],
        "result_dtype": "int64",
    },
    {
        "symbol": "count_thunk", "identity": "builtins.str.count",
        "argument_dtypes": ["int64", "int64", "int64"],
        "argument_sequences": [
            {"position": 0, "encoding": "unicode-codepoints"},
            {"position": 1, "encoding": "unicode-codepoints"},
        ],
        "result_dtype": "int64",
    },
)


def test_private_cpython_adapter_takes_declared_text_as_data_and_length():
    # Case 9b4f2402: the Fortran caller passes a declared sequence argument
    # as (data, length); the thunk must take the same pair, not one scalar.
    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    source = emit_private_cpython_adapter(_TEXT_THUNKS, runtime_dll="python311.dll")

    assert (
        "void len_thunk(const int64_t *a0_data, const int64_t *a0_length, "
        "int64_t *result)"
    ) in source
    assert (
        "void count_thunk(const int64_t *a0_data, const int64_t *a0_length, "
        "const int64_t *a1_data, const int64_t *a1_length, int64_t *a2, "
        "int64_t *result)"
    ) in source
    assert "turing_python_text(a0_data, a0_length)" in source
    assert "turing_python_int(*a2)" in source


def test_private_cpython_adapter_refuses_a_sequence_encoding_it_cannot_carry():
    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    with pytest.raises(ValueError, match="no carrier for sequence argument 1 encoded 'tensor-region'"):
        emit_private_cpython_adapter(({
            "symbol": "save_thunk",
            "identity": "src.common.tensors.compression.tensor_payload.save",
            "argument_dtypes": ["int64", "int64"],
            "argument_sequences": [
                {"position": 0, "encoding": "unicode-codepoints"},
                {"position": 1, "encoding": "tensor-region"},
            ],
            "result_dtype": "int64",
        },), runtime_dll="python311.dll")


def _run_adapter_harness(compiler, source, directory):
    """Build an adapter with the error-packet runtime it raises through."""

    home = (
        Path(__file__).resolve().parents[1]
        / "src/common/tensors/accelerator_backends/c_backend"
    )
    executable = directory / "harness.exe"
    subprocess.run([
        compiler, "-O0", "-I", str(home), "-o", str(executable), str(source),
        str(home / "turing_validation_runtime.c"),
        *(() if os.name == "nt" else ("-ldl",)),
    ], check=True)
    return subprocess.run(
        [str(executable)], capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONHOME": "", "PYTHONPATH": ""},
    )


def test_compiled_cpython_adapter_reads_codepoint_arguments(tmp_path):
    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    compiler = shutil.which("gcc")
    if compiler is None or os.name != "nt":
        pytest.skip("needs gcc on Windows to load the active python DLL")
    runtime = discover_cpython_runtime(environment={"PATH": ""})
    harness = r'''
void len_thunk(const int64_t *a0_data, const int64_t *a0_length, int64_t *result);
void count_thunk(const int64_t *a0_data, const int64_t *a0_length,
                 const int64_t *a1_data, const int64_t *a1_length,
                 int64_t *a2, int64_t *result);
uint32_t turing_validation_error_take(void);
int main(void) {
    int64_t text[] = {0x68, 0xE9, 0x6C, 0x6C, 0x6F, 0x2713, 0x1F600}, n = 7, r = -1;
    int64_t hay[] = {0x61, 0x62, 0x61, 0x62}, hn = 4, sub[] = {0x61, 0x62}, sn = 2, start = 1;
    int64_t bad[] = {0x110000}, bn = 1, huge = (int64_t)1 << 62;
    len_thunk(text, &n, &r); printf("len=%lld\n", (long long)r);
    count_thunk(hay, &hn, sub, &sn, &start, &r); printf("count=%lld\n", (long long)r);
    printf("code=%u\n", (unsigned)turing_validation_error_take());
    r = -1; len_thunk(bad, &bn, &r); printf("bad=%lld\n", (long long)r);
    printf("code=%u\n", (unsigned)turing_validation_error_take());
    /* A length whose uint32_t allocation overflows size_t is refused before
       any cast, multiplication or read of data: data is a no-access page,
       so reading it at all ends the process. */
    int64_t *guard = (int64_t *)VirtualAlloc(NULL, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
    if (guard == NULL) return 3;
    r = -1; len_thunk(guard, &huge, &r); printf("huge=%lld\n", (long long)r);
    printf("code=%u\n", (unsigned)turing_validation_error_take());
    return 0;
}
'''
    source = tmp_path / "harness.c"
    source.write_text(
        emit_private_cpython_adapter(_TEXT_THUNKS, runtime_dll=str(runtime.dll)) + harness,
        encoding="utf-8",
    )
    completed = _run_adapter_harness(compiler, source, tmp_path)

    assert completed.returncode == 0, completed.stderr
    # Seven codepoints, one outside the BMP; the int after two texts is not
    # shifted; an out-of-range codepoint and a length that cannot be
    # allocated take the failed path, which says so.
    assert completed.stdout.split() == [
        "len=7", "count=1", "code=0", "bad=0", "code=100", "huge=0", "code=100",
    ]


_CLOCK_THUNK = ({
    "symbol": "clock_thunk", "identity": "time.perf_counter",
    "argument_dtypes": [], "result_dtype": "float64",
},)


def test_call_out_takes_the_lock_of_a_python_that_is_already_running(tmp_path):
    """A host that runs Python beside native code gives the lock up between its Python calls (``ctypes.CDLL`` does)."""
    import sys

    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    compiler = shutil.which("gcc")
    if compiler is None or os.name != "nt":
        pytest.skip("needs gcc on Windows to load the active python DLL")
    source, library = tmp_path / "callout.c", tmp_path / "callout.dll"
    source.write_text(
        '#include "turing_validation_runtime.h"\n'
        + emit_private_cpython_adapter(_CLOCK_THUNK, runtime_dll=discover_cpython_runtime().dll.name).replace(
            "void clock_thunk(", "TURING_PY_EXPORT void clock_thunk("),
        encoding="utf-8",
    )
    home = Path(__file__).resolve().parents[1] / "src/common/tensors/accelerator_backends/c_backend"
    subprocess.run([compiler, "-O2", "-shared", "-static", "-I", str(home), "-o", str(library), str(source),
                    str(home / "turing_validation_runtime.c")], check=True)
    completed = subprocess.run([sys.executable, "-c", f"""
import ctypes, threading, time
thunk = ctypes.CDLL({str(library)!r}).clock_thunk
thunk.restype, right = None, []
def work():
    result, good = ctypes.c_double(), 0
    for _ in range(3000):
        before = time.perf_counter(); thunk(ctypes.byref(result)); good += before <= result.value <= time.perf_counter()
    right.append(good)
threads = [threading.Thread(target=work) for _ in range(4)]
[t.start() for t in threads]; [t.join() for t in threads]
print(right)
"""], capture_output=True, text=True, timeout=120)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[3000, 3000, 3000, 3000]"


def test_call_outs_of_several_threads_start_one_python(tmp_path):
    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    compiler = shutil.which("gcc")
    if compiler is None or os.name != "nt":
        pytest.skip("needs gcc on Windows to load the active python DLL")
    source = tmp_path / "harness.c"
    source.write_text(
        emit_private_cpython_adapter(_CLOCK_THUNK, runtime_dll=str(discover_cpython_runtime(environment={"PATH": ""}).dll))
        + r'''
uint32_t turing_validation_error_take(void);
static DWORD WINAPI work(void *good) {
    double last = 0.0, now;
    for (int i = 0; i < 3000; ++i) { clock_thunk(&now); if (now >= last && now > 0.0) ++*(int *)good; last = now; }
    return 0;
}
int main(void) {
    HANDLE threads[4]; int good[4] = {0};
    for (int i = 0; i < 4; ++i) threads[i] = CreateThread(NULL, 0, work, &good[i], 0, NULL);
    WaitForMultipleObjects(4, threads, TRUE, INFINITE);
    printf("%d %d %d %d\n", good[0], good[1], good[2], good[3]);
    return 0;
}
''',
        encoding="utf-8",
    )
    completed = _run_adapter_harness(compiler, source, tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "3000 3000 3000 3000"


def test_private_cpython_adapter_refuses_a_tensor_region_result_without_a_carrier():
    # Case 9b4f2402: the scalar fall-through would read the returned tensor
    # with PyLong_AsLongLong; a tensor_region result is refused by name.
    from src.compiler.cpython_runtime import emit_private_cpython_adapter

    with pytest.raises(ValueError, match="no carrier for a tensor_region result yet"):
        emit_private_cpython_adapter(({
            "symbol": "load_thunk",
            "identity": "src.common.tensors.compression.tensor_payload.load",
            "argument_dtypes": ["int64"],
            "argument_sequences": [{"position": 0, "encoding": "unicode-codepoints"}],
            "result_dtype": "tensor_region",
            "result_element_dtype": "float64",
        },), runtime_dll="python311.dll")


def test_compiled_tensor_region_handle_reads_load_into_handles(tmp_path):
    # Case 9b4f2402 piece 1b-ii: the handle load_into writes
    # (rank, *extents, *c_strides(extents)) becomes (shape, element_count)
    # only when it matches the stated rank, the C order and the capacity.
    from src.common.tensors.compression.tensor_payload import c_strides, region_length
    from src.compiler.cpython_runtime import tensor_region_handle_c

    compiler = shutil.which("gcc")
    if compiler is None:
        pytest.skip("needs gcc")
    big = 1 << 62
    accepted = [(3, 4), (0, 5), (2, 1, 3), (), (7,), (1, 1, 1, 1)]
    cases = [
        # (label, stated rank, handle, capacity)
        *(
            (f"ok{index}", len(shape), [len(shape), *shape, *c_strides(shape)],
             region_length(shape))
            for index, shape in enumerate(accepted)
        ),
        ("rank", 2, [3, 3, 4, 1, 4, 4, 1], 48),
        ("fortran", 2, [2, 3, 4, 1, 3], 12),
        ("capacity", 2, [2, 3, 4, 4, 1], 11),
        ("negative", 2, [2, -3, 4, 4, 1], 12),
        ("overflow", 2, [2, big, 4, 4, 1], big),
        ("stride0", 2, [2, 0, 5, 0, 1], 0),
    ]
    lines = []
    for label, rank, handle, capacity in cases:
        values = ", ".join(f"{int(value)}LL" for value in handle)
        lines.append(
            "    { int64_t h[] = {" + values + "}; int64_t s[8] = {-7,-7,-7,-7,-7,-7,-7,-7}; int64_t n = -1;\n"
            f"      int64_t st = turing_tensor_region_handle(h, {rank}, {capacity}LL, s, &n);\n"
            f"      printf(\"{label} %lld %lld\", (long long)st, (long long)n);\n"
            f"      for (int i = 0; i < {max(rank, 1)}; ++i) printf(\" %lld\", (long long)s[i]);\n"
            "      printf(\"\\n\"); }"
        )
    source = tmp_path / "handle.c"
    source.write_text(
        "#include <stdint.h>\n#include <stdio.h>\n"
        + tensor_region_handle_c()
        + "\nint main(void) {\n" + "\n".join(lines) + "\n    return 0;\n}\n",
        encoding="utf-8",
    )
    executable = tmp_path / "handle.exe"
    subprocess.run(
        [compiler, "-std=c11", "-Wall", "-Werror", "-O0", "-o", str(executable), str(source)],
        check=True,
    )
    completed = subprocess.run([str(executable)], capture_output=True, text=True, timeout=60)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        "ok0 1 12 3 4",
        "ok1 1 0 0 5",
        "ok2 1 6 2 1 3",
        "ok3 1 1 -7",
        "ok4 1 7 7",
        "ok5 1 1 1 1 1 1",
        # Refused: shape untouched (-7), count 0.
        "rank 3 0 -7 -7",
        "fortran 3 0 -7 -7",
        "capacity 3 0 -7 -7",
        "negative 3 0 -7 -7",
        "overflow 3 0 -7 -7",
        "stride0 3 0 -7 -7",
    ]
