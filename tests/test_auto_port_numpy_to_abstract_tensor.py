"""Auto-porting numpy source into AbstractTensor Python, through the compiler.

This is the round trip used as a *translator* rather than as a diagnostic:
authored numpy goes in, ``lower_ast_source_to_ssa`` normalises it into the
canonical tensor vocabulary, and ``ssa_python_materializer`` spells that
vocabulary back out as AbstractTensor Python.  Nothing here is hand-ported --
the emitted source is whatever the compiler produced, and the assertions run
it and compare against the numpy original.

The material is real: these are the constant-Q filterbank primitives from the
sibling ``spectral-analyzer`` repository (``torch_cqt_new._cqt_frequencies``
and ``_wavelet_lengths``, themselves clones of librosa's), written in the
plain numpy the math is actually expressed in.
"""
from __future__ import annotations

import ast
import warnings

import numpy as np
import pytest

from src.common.tensors import AbstractTensor
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_python_materializer import materialize_ir_module
from pathlib import Path


#: The repository's program extraction contract; the compiler refuses
#: to lower without one.
CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "extraction_contracts"
    / "program_extraction.yaml"
)


def _auto_port(
    source: str, entrypoint: str, name: str, *, tensor_vocabulary: bool = False
):
    """Compile ``source`` and return (emitted_python, namespace, skipped)."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module, outputs, _exports = lower_ast_source_to_ssa(
            source, entrypoint, name=name, extraction_contract=CONTRACT
        )
    assert outputs.get(f"{name}__{entrypoint}"), (
        f"{entrypoint} lowered to no outputs at all -- the statement was "
        "dropped rather than compiled"
    )
    emitted, skipped = materialize_ir_module(
        module, tensor_vocabulary=tensor_vocabulary
    )
    code = ast.unparse(emitted)
    namespace = {"AbstractTensor": AbstractTensor}
    exec(compile(code, f"<auto-ported {name}>", "exec"), namespace)
    return code, namespace, skipped


def _np(value):
    return np.asarray(value.data if hasattr(value, "data") else value)


CQT_FREQUENCIES = """
import numpy as np
def cqt_frequencies(n_bins, fmin, bins_per_octave):
    return fmin * (2.0 ** (np.arange(n_bins) / bins_per_octave))
"""

WAVELET_LENGTHS = """
import numpy as np
def wavelet_lengths(freqs, sr, filter_scale, alpha):
    Q = filter_scale / alpha
    return Q * sr / freqs
"""


def test_binary_ufunc_aliases_use_existing_tensor_ops(tmp_path):
    from src.common.tensors.numpy_backend import NumPyTensorOperations
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.identity_concordance import concordance_report
    from tests.test_runtime_sized_spans import _run

    source = """import numpy as arrays
def f(x, y, a, b):
    return arrays.subtract(x, y), arrays.multiply(x, y), arrays.divide(x, y), arrays.bitwise_and(a, b)
"""
    x = np.arange(-64., 64.)
    y = np.arange(1., 129.)
    data = dict(x=x, y=y, a=x > 0, b=y % 2 == 0)
    contract = ExtractionContract(CONTRACT).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "f", "parameter": name, "storage": "span",
             "rank": 1, "dtype": str(value.dtype), "shape": list(value.shape),
             "python_type": "numpy.ndarray"}
            for name, value in data.items()
        ],
    })
    module, outputs, (entry,) = lower_ast_source_to_ssa(
        source, "f", name="binary_ufunc", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    assert "0 finding(s)" in concordance_report(module)
    original = {}
    exec(source, original)
    expected = original["f"](**data)
    tree, skipped = materialize_ir_module(module, tensor_vocabulary=True)
    assert not skipped
    ns = {"AbstractTensor": AbstractTensor}
    exec(compile(tree, "<binary ufuncs>", "exec"), ns)
    got = ns[entry](**{k: NumPyTensorOperations.tensor(v) for k, v in data.items()})
    for value, reference in zip(got, expected, strict=True):
        assert isinstance(value, AbstractTensor)
        np.testing.assert_array_equal(value.data, reference, strict=True)
    parameters = dict(module.functions[entry].metadata["parameter_names"])
    _, execution = _run("llvm", module, entry, {
        parameters[k]: v for k, v in data.items()
    }, tmp_path)
    for output, reference in zip(outputs[entry], expected, strict=True):
        np.testing.assert_array_equal(execution.buffers[output.id], reference, strict=True)


def test_binary_ufunc_aliases_require_numpy_and_two_plain_operands():
    from src.compiler.ast_control_normalization import _filter_torch_device_placement

    tree = ast.parse("""import numpy as arrays
import numpy as hidden
def f(x, y, hidden):
    arrays.multiply(x, y)
    arrays.multiply(x, y, x)
    arrays.multiply(x, y, where=x)
    arrays.multiply(*x, y)
    hidden.multiply(x, y)
    x.multiply(x, y)
""")
    _filter_torch_device_placement(tree)
    converted, *untouched = [s.value for s in tree.body[-1].body]
    assert converted._abstract_tensor_frontend_reference == "mul"
    assert all(not hasattr(c, "_abstract_tensor_frontend_reference") for c in untouched)


@pytest.mark.parametrize("target", ["abstract_tensor", "llvm"])
def test_cross_and_trailing_contraction_regions_keep_the_batch(target, tmp_path):
    from src.common.tensors.numpy_backend import NumPyTensorOperations
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.identity_concordance import concordance_report

    source = """import numpy as arrays
def f(x, y):
    return arrays.cross(x, y), arrays.einsum("j,ij->i", x, y), arrays.einsum("ij,ij->i", y, y)
"""
    data = {"x": np.array([3., 4., 5.]), "y": np.arange(384.).reshape(128, 3)}
    contract = ExtractionContract(CONTRACT).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "f", "parameter": name, "storage": "span",
             "rank": value.ndim, "dtype": str(value.dtype), "shape": list(value.shape),
             "python_type": "numpy.ndarray"}
            for name, value in data.items()
        ],
    })
    module, outputs, (entry,) = lower_ast_source_to_ssa(
        source, "f", name="tensor_geometry", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
        tensor_ssa_reference=c_backend_repository_ssa_reference() if target == "llvm" else None,
    )
    assert "0 finding(s)" in concordance_report(module)
    original = {}
    exec(source, original)
    expected = original["f"](**data)
    parameters = dict(module.functions[entry].metadata["parameter_names"])
    if target == "llvm":
        # Exercise the complete entry, including the equation strings' storage,
        # component selections and final stack. Keep the inputs exactly
        # representable so this tests address and shape handling independently
        # of the floating-point reduction order.
        from src.compiler.ssa_llvm_backend import (
            compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
        )
        artifact = emit_ssa_function_to_llvm(module, entry)
        assert artifact.complete, artifact.shortfalls
        compiled = compile_artifact(artifact, directory=tmp_path)
        run = prepare_artifact_execution(
            compiled, {parameters[k]: v for k, v in data.items()},
        ).run()
        for output, reference in zip(outputs[entry], expected, strict=True):
            np.testing.assert_array_equal(run.buffers[output.id], reference, strict=True)
        return
    tree, skipped = materialize_ir_module(module, tensor_vocabulary=True)
    # The Python materializer handles the numerical regions separately.
    assert not (set(skipped) - {entry})
    assert all(
        not (isinstance(node, ast.Name) and node.id in {"arrays", "numpy"})
        for node in ast.walk(tree)
    )
    ns = {"AbstractTensor": AbstractTensor}
    exec(compile(tree, "<tensor geometry>", "exec"), ns)
    values = {parameters[k]: NumPyTensorOperations.tensor(v) for k, v in data.items()}
    actual = {}
    for block in module.functions[entry].blocks.values():
        for call in block.instrs:
            if call.op != "Call":
                continue
            result = ns[call.attributes["callee"]](*(values[arg.id] for arg in call.args))
            actual.update(zip(call.attributes["output_ids"], result, strict=True))
    for output, reference in zip(outputs[entry], expected, strict=True):
        np.testing.assert_array_equal(actual[output.id].data, reference, strict=True)


def test_numpy_arange_is_emitted_as_an_abstract_tensor_call():
    """The whole point: numpy went in, AbstractTensor came out."""

    code, _namespace, skipped = _auto_port(
        CQT_FREQUENCIES, "cqt_frequencies", "sa"
    )
    assert skipped == {}, f"materializer refused part of the program: {skipped}"
    assert "AbstractTensor.arange(" in code
    assert "np." not in code and "numpy" not in code


def test_auto_ported_cqt_ladder_matches_numpy():
    _code, namespace, skipped = _auto_port(
        CQT_FREQUENCIES, "cqt_frequencies", "sa2"
    )
    assert skipped == {}
    got = namespace["sa2__cqt_frequencies"](12, 32.7, 12)
    expected = 32.7 * (2.0 ** (np.arange(12) / 12))
    assert np.allclose(_np(got), expected)


def test_auto_ported_wavelet_lengths_matches_numpy():
    _code, namespace, skipped = _auto_port(
        WAVELET_LENGTHS, "wavelet_lengths", "wl"
    )
    assert skipped == {}
    freqs = np.array([32.7, 65.4, 130.8])
    alpha = np.array([0.1, 0.2, 0.4])
    got = namespace["wl__wavelet_lengths"](
        AbstractTensor.get_tensor(freqs), 44100.0, 1.0,
        AbstractTensor.get_tensor(alpha),
    )
    expected = (1.0 / alpha) * 44100.0 / freqs
    assert np.allclose(_np(got), expected)


def test_tensor_call_forms_are_read_from_the_class_not_invented():
    """Static-vs-method is derived, so it cannot drift from AbstractTensor."""

    from src.compiler.ssa_python_materializer import TENSOR_CALL_FORMS

    assert TENSOR_CALL_FORMS["arange"] is True        # AbstractTensor.arange(...)
    assert TENSOR_CALL_FORMS["where"] is True
    assert TENSOR_CALL_FORMS["clip"] is False         # x.clip(...)
    assert TENSOR_CALL_FORMS["index_select"] is False


ELEMENT_INDEX = """
import numpy as np
def logf_step(freqs):
    logf = np.log(freqs)
    return logf[1] - logf[0]
"""

SLICED_BANDWIDTH = """
import numpy as np
def interior_bandwidth(logf):
    return 2.0 / (logf[2:] - logf[:-2])
"""


def test_unary_math_is_emitted_as_a_tensor_method_under_tensor_vocabulary():
    """``np.log`` on an array must not come back as ``math.log``.

    The elementwise unary opcodes are shared between scalar and tensor
    programs -- both spell ``Log`` -- and the SSA carries nothing that
    separates them (a real array arrives with ``shape=()`` exactly like a
    scalar). So the caller declares which vocabulary it wants.
    """

    code, _namespace, skipped = _auto_port(
        ELEMENT_INDEX, "logf_step", "tv", tensor_vocabulary=True
    )
    assert skipped == {}
    assert ".log()" in code
    assert "math.log(" not in code


def test_element_indexing_round_trips_and_matches_numpy():
    _code, namespace, skipped = _auto_port(
        ELEMENT_INDEX, "logf_step", "ei", tensor_vocabulary=True
    )
    assert skipped == {}
    values = np.array([1.0, 4.0, 9.0])
    got = namespace["ei__logf_step"](AbstractTensor.get_tensor(values))
    expected = np.log(values)[1] - np.log(values)[0]
    assert np.isclose(float(_np(got)), expected)


def test_a_slice_becomes_a_real_parameter_of_the_emitted_program():
    """A slice is parameterised, not lost.

    ``logf[2:]`` does not fold away at lowering: its bound arrives as a value
    the block does not compute, so the emitted function takes the slice as an
    argument and its signature is wider than the authored one.  That is the
    program *parameterised*, and the assertions below are what make that a
    finding rather than an assumption -- the slice is passed in, the result
    matches numpy on irregularly-spaced input (uniform input would agree even
    if the slices were wrong), and a different slice provably changes the
    answer, so the parameter is load-bearing.
    """

    _code, namespace, skipped = _auto_port(
        SLICED_BANDWIDTH, "interior_bandwidth", "sl", tensor_vocabulary=True
    )
    assert skipped == {}

    logf = np.array([0.0, 1.0, 3.0, 7.0, 8.5, 12.0])   # deliberately irregular
    tensor = AbstractTensor.get_tensor(logf)
    expected = 2.0 / (logf[2:] - logf[:-2])

    entry = namespace["sl__interior_bandwidth"]
    got = entry(tensor, slice(2, None), slice(None, -2))
    assert np.allclose(_np(got), expected)

    different = entry(tensor, slice(1, -1), slice(None, -2))
    assert not np.allclose(_np(different), expected)


def test_the_authored_parameter_list_is_still_recoverable():
    """The widened signature does not hide which parameters were authored."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module, _outputs, _exports = lower_ast_source_to_ssa(
            SLICED_BANDWIDTH, "interior_bandwidth", name="pn", extraction_contract=CONTRACT
        )
    function = module.functions["pn__interior_bandwidth"]
    authored = dict(function.metadata["parameter_names"])
    assert list(authored) == ["logf"]
    assert len(function.args) > len(authored)
