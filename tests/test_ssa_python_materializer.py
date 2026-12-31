"""Prove the SSA definitions materialize back into Python that runs and agrees.

The materializer's claim is that a definition which crossed a boundary can be
made executable Python again, body and all. That claim is only worth having if
the Python it produces computes what the SSA said, so the central test here is
the same calibration case ``test_ssa_reference_evaluator`` uses: the symbolic
fluid step, whose authored mathematics is independently available as SymPy.

If the materialized Python matches that oracle, the materializer preserved the
meaning across a 291-instruction body. If it does not, this file is what says
so, before anything is round-tripped through it.
"""
from __future__ import annotations

import ast

import pytest

from src.compiler.oop_schema import (
    ClassSchema,
    FieldSchema,
    MethodSchema,
    ParameterSchema,
)
from src.compiler.ssa_python_materializer import (
    INVENTED,
    UNIMPLEMENTED,
    MaterializationError,
    materialize_class,
    materialize_function_body,
    materialize_module,
    to_source,
)
from src.transmogrifier.ssa import (
    BasicBlock,
    Function,
    Instr,
    SSAClassDefinition,
    SSAClassField,
    SSAClassMethod,
    SSAClassTable,
    SSAValue,
)
from pathlib import Path


#: The repository's program extraction contract; the compiler refuses
#: to lower without one.
CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "extraction_contracts"
    / "program_extraction.yaml"
)


# -- vocabulary -----------------------------------------------------------


def test_vocabulary_is_derived_not_invented():
    """No opcode may be spelled here that the compiler's own table lacks."""

    assert INVENTED == frozenset()


def test_the_unimplemented_edge_is_declared_rather_than_guessed():
    """Opcodes needing a stated bit width stay out, and stay named."""

    assert {"ULt", "ULe", "SExt", "ZExt", "FpToUi"} <= UNIMPLEMENTED


def _one_block(*instructions, name="f", args=()):
    return Function(name, list(args), {"entry": BasicBlock("entry", list(instructions))})


@pytest.mark.parametrize("attributes", [
    {"text": "j,ij->i"},
    {"token": -3308515377338344406},
    {"token": 0},
])
def test_string_token_preserves_the_interned_integer(attributes):
    from src.compiler.string_table import string_token

    result = SSAValue(0, dtype="int64")
    function = _one_block(
        Instr("string_token", [], result, attributes=attributes),
        Instr("Ret", [result], None),
    )
    body, _ = materialize_function_body(function, tensor_vocabulary=True)
    expected = attributes.get("token", string_token("j,ij->i"))
    assert ast.literal_eval(body[0].value) == expected


def test_string_token_without_a_source_refuses():
    function = _one_block(Instr("string_token", [], SSAValue(0, dtype="int64")))
    with pytest.raises(MaterializationError, match="exact token or text"):
        materialize_function_body(function)


def test_basic_index_preserves_drop_and_reverse_slice():
    x = SSAValue(0, dtype="float64", shape=(4, 2))
    result = SSAValue(1, dtype="float64", shape=(4,))
    index = Instr("Indexed", [x], result, attributes={
        "basic_index_source_shape": x.shape,
        "basic_index_axes": (((3, 2, 1, 0), False), ((1,), True)),
    })
    function = _one_block(index, Instr("Ret", [result], None), args=[x])
    body, _ = materialize_function_body(function, parameter_names=("x",))
    assert ast.unparse(body[0].value) == "x[3::-1, 1]"
    index.attributes["basic_index_axes"] = (((3, 1, 0), False), ((1,), True))
    with pytest.raises(MaterializationError, match="not a basic slice"):
        materialize_function_body(function, parameter_names=("x",))


def test_an_unknown_operation_raises_rather_than_emitting_something():
    result = SSAValue(1, dtype="float64")
    function = _one_block(
        Instr("NoSuchOperation", [SSAValue(0)], result),
        args=[SSAValue(0, dtype="float64")],
    )

    with pytest.raises(MaterializationError, match="no Python form"):
        materialize_function_body(function)


def test_an_unimplemented_opcode_explains_the_missing_width():
    result = SSAValue(2, dtype="int64")
    function = _one_block(
        Instr("ULt", [SSAValue(0), SSAValue(1)], result),
        args=[SSAValue(0), SSAValue(1)],
    )

    with pytest.raises(MaterializationError, match="stated bit width"):
        materialize_function_body(function)


def test_control_flow_is_refused_by_name_rather_than_flattened():
    """A CFG is not silently emitted as straight-line Python."""

    function = Function(
        "branchy",
        [],
        {
            "entry": BasicBlock("entry", []),
            "then": BasicBlock("then", []),
        },
    )

    with pytest.raises(MaterializationError) as raised:
        materialize_function_body(function)
    assert "'entry'" in str(raised.value) and "'then'" in str(raised.value)


# -- the constant that motivates the whole exercise -----------------------


def test_a_constant_authored_inside_a_body_survives_materialization():
    """The custom trig epsilon case, which a bare method name cannot carry."""

    epsilon = SSAValue(1, dtype="float64")
    scaled = SSAValue(2, dtype="float64")
    argument = SSAValue(0, dtype="float64")
    function = _one_block(
        Instr("Const", [], epsilon, attributes={"value": 1.0000000001e-07}),
        Instr("Add", [argument, epsilon], scaled),
        Instr("Ret", [scaled], SSAValue(3)),
        name="with_epsilon",
        args=[argument],
    )

    body, _ = materialize_function_body(function, parameter_names=("x",))
    source = to_source(ast.Module(body=body, type_ignores=[]))

    assert "1.0000000001e-07" in source
    assert "x + t1" in source


def test_a_constant_spelled_constant_survives_materialization():
    """The compiler's own SSA builder spells a Const's payload ``constant``,
    not ``value`` -- confirmed by reading ``ssa_reference_evaluator`` and
    ``ssa_c_backend``, which both check ``constant`` first. This materializer
    checked only ``value``, so it silently could not run any Const the
    compiler itself produces (this exact shape reached
    ``compile_vehicle_member_material_ssa``'s output during the 2026-09-03
    Route C fixes and raised "no 'value' attribute")."""

    literal = SSAValue(1, dtype="float64")
    scaled = SSAValue(2, dtype="float64")
    argument = SSAValue(0, dtype="float64")
    function = _one_block(
        Instr("Const", [], literal, attributes={"constant": 2.5}),
        Instr("Mul", [argument, literal], scaled),
        Instr("Ret", [scaled], SSAValue(3)),
        name="with_constant_key",
        args=[argument],
    )

    body, _ = materialize_function_body(function, parameter_names=("x",))
    source = to_source(ast.Module(body=body, type_ignores=[]))

    assert "2.5" in source
    assert "x * t1" in source


def test_none_value_materializes_as_python_none_not_zero():
    absent = SSAValue(1, dtype="none")
    function = _one_block(
        Instr("NoneValue", [], absent),
        Instr("Ret", [absent], None),
        name="absent",
    )

    body, _ = materialize_function_body(function)
    source = to_source(ast.Module(body=body, type_ignores=[]))

    assert "t1 = None" in source
    assert "return t1" in source


# -- tensor-vocabulary redirects for opcodes this file previously missed ----
#
# ``Tanh`` was absent from ``_UNARY_SPELLING`` entirely (declared
# unimplemented by default rather than wired to the catalogued ``tanh``
# method every backend already has); ``Max``/``Min`` were hardwired to the
# Python builtins regardless of ``tensor_vocabulary``, which raises the
# moment a real multi-element tensor reaches one (builtin ``max``/``min``
# call ``bool()`` on a comparison, and a tensor's comparison is itself a
# tensor). Found and fixed during the 2026-09-03 SymPy-route inventory.


def test_tanh_is_wired_to_the_tensor_method_under_tensor_vocabulary():
    from src.common.tensors import AbstractTensor
    import numpy as np

    argument = SSAValue(0, dtype="float64")
    result = SSAValue(1, dtype="float64")
    function = _one_block(
        Instr("Tanh", [argument], result),
        Instr("Ret", [result], SSAValue(2)),
        name="tanh_law",
        args=[argument],
    )

    body, uses_math = materialize_function_body(
        function, parameter_names=("x",), tensor_vocabulary=True,
    )
    source = to_source(ast.Module(body=body, type_ignores=[]))
    assert "x.tanh()" in source
    assert not uses_math

    namespace = {"AbstractTensor": AbstractTensor}
    exec(compile(f"def tanh_law(x):\n" + "\n".join(f"    {line}" for line in source.splitlines()), "<t>", "exec"), namespace)
    values = np.array([-2.0, -1.0, 0.5, 3.0])
    got = namespace["tanh_law"](AbstractTensor.get_tensor(values))
    assert np.allclose(np.asarray(got.data), np.tanh(values))


def test_tanh_without_tensor_vocabulary_still_spells_math_tanh():
    argument = SSAValue(0, dtype="float64")
    result = SSAValue(1, dtype="float64")
    function = _one_block(
        Instr("Tanh", [argument], result),
        Instr("Ret", [result], SSAValue(2)),
        name="tanh_scalar",
        args=[argument],
    )

    body, uses_math = materialize_function_body(function, parameter_names=("x",))
    source = to_source(ast.Module(body=body, type_ignores=[]))
    assert "math.tanh(x)" in source
    assert uses_math


def test_max_picks_the_non_constant_operand_as_the_tensor_receiver():
    """The synthesized zero bound in ``Max(0, x)`` must not become the receiver.

    A plain Python ``int``/``float`` has no ``.maximum`` method, so putting
    the constant operand first (the SSA's authored argument order) and
    calling ``.maximum`` on it the way the unary redirect calls a method on
    its single operand would repeat Route A's exact "numeric receiver" bug
    this file exists to avoid.
    """

    from src.common.tensors import AbstractTensor
    import numpy as np

    argument = SSAValue(0, dtype="float64")
    zero = SSAValue(1, dtype="float64")
    result = SSAValue(2, dtype="float64")
    function = _one_block(
        Instr("Const", [], zero, attributes={"value": 0.0}),
        Instr("Max", [zero, argument], result),
        Instr("Ret", [result], SSAValue(3)),
        name="max_law",
        args=[argument],
    )

    body, _ = materialize_function_body(
        function, parameter_names=("x",), tensor_vocabulary=True,
    )
    source = to_source(ast.Module(body=body, type_ignores=[]))
    assert ".maximum(" in source
    assert "max(" not in source

    namespace = {"AbstractTensor": AbstractTensor}
    exec(compile(f"def max_law(x):\n" + "\n".join(f"    {line}" for line in source.splitlines()), "<t>", "exec"), namespace)
    values = np.array([-2.0, -1.0, 0.5, 3.0])
    got = namespace["max_law"](AbstractTensor.get_tensor(values))
    assert np.allclose(np.asarray(got.data), np.maximum(0.0, values))


def test_max_of_two_constants_stays_the_scalar_builtin():
    """Both operands provably constant: no tensor is involved, so builtin
    ``max`` is correct and no ``.maximum`` receiver needs to be found."""

    left = SSAValue(0, dtype="float64")
    right = SSAValue(1, dtype="float64")
    result = SSAValue(2, dtype="float64")
    function = _one_block(
        Instr("Const", [], left, attributes={"value": 1.0}),
        Instr("Const", [], right, attributes={"value": 2.0}),
        Instr("Max", [left, right], result),
        Instr("Ret", [result], SSAValue(3)),
        name="max_constants",
    )

    body, _ = materialize_function_body(function, tensor_vocabulary=True)
    source = to_source(ast.Module(body=body, type_ignores=[]))
    assert "max(" in source
    assert ".maximum(" not in source


@pytest.mark.parametrize("operation, expected", [
    ("And", lambda m: m & True),
    ("LAnd", lambda m: m & True),
    ("Or", lambda m: m | False),
    ("LOr", lambda m: m | False),
    ("Xor", lambda m: m ^ True),
])
def test_a_constant_left_operand_of_a_tensor_bitop_is_not_the_receiver(operation, expected):
    """``True & mask`` must not be spelled with the literal on the left.

    AbstractTensor defines ``__and__``/``__or__``/``__xor__`` but no reflected
    ``__rand__``/``__ror__``/``__rxor__``, so ``(True & m)`` raises TypeError
    at run time. And/Or/Xor are commutative, so the tensor operand goes first,
    as ``Max``/``Min`` already do above.
    """

    from src.common.tensors import AbstractTensor
    import numpy as np

    mask = SSAValue(0, dtype="bool")
    constant = SSAValue(1, dtype="bool")
    result = SSAValue(2, dtype="bool")
    value = operation in ("And", "LAnd", "Xor")
    function = _one_block(
        Instr("Const", [], constant, attributes={"value": value}),
        Instr(operation, [constant, mask], result),
        Instr("Ret", [result], SSAValue(3)),
        name="bitop_law",
        args=[mask],
    )

    body, _ = materialize_function_body(
        function, parameter_names=("m",), tensor_vocabulary=True,
    )
    source = to_source(ast.Module(body=body, type_ignores=[]))
    namespace = {"AbstractTensor": AbstractTensor}
    exec(compile("def bitop_law(m):\n" + "\n".join(f"    {line}" for line in source.splitlines()), "<t>", "exec"), namespace)
    values = np.array([True, True, False])
    got = namespace["bitop_law"](AbstractTensor.get_tensor(values))
    want = expected(AbstractTensor.get_tensor(values))
    assert np.array_equal(np.asarray(got.data), np.asarray(want.data))


def test_pi_reads_the_one_shared_bounded_constant_home():
    """``Pi`` is a semantic operation until lowering, same as every native
    backend (``ssa_c_backend``, ``ssa_llvm_backend``, ...) reads it -- not a
    restated ``math.pi`` literal that could drift from theirs."""

    import math

    result = SSAValue(0, dtype="float64")
    function = _one_block(
        Instr("Pi", [], result),
        Instr("Ret", [result], SSAValue(1)),
        name="pi_law",
    )

    body, _ = materialize_function_body(function)
    source = to_source(ast.Module(body=body, type_ignores=[]))
    assert repr(math.pi) in source


# -- classes ---------------------------------------------------------------


def test_the_ssa_field_layout_becomes_source_order():
    definition = SSAClassDefinition(
        identity="fluid.Cell",
        fields=(SSAClassField("v", 1), SSAClassField("u", 0)),
        methods=(),
    )

    node, _ = materialize_class(definition)
    source = to_source(node)

    assert node.name == "Cell"
    # Emitted in slot order, not in the order the SSA record happened to list.
    assert source.index("u: object") < source.index("v: object")
    # The dotted identity is not silently dropped when Python cannot spell it.
    assert "fluid.Cell" in source


def test_a_gap_in_the_slot_layout_is_reported_not_closed_up():
    """Closing a gap would move every field after it, silently."""

    definition = SSAClassDefinition(
        identity="Gapped",
        fields=(SSAClassField("a", 0), SSAClassField("c", 2)),
    )

    with pytest.raises(MaterializationError, match="gapless"):
        materialize_class(definition)


def test_a_method_with_no_supplied_body_raises_instead_of_passing():
    """A class that silently no-ops is worse than one that will not run."""

    definition = SSAClassDefinition(
        identity="Cell",
        methods=(SSAClassMethod("advance", 3, "cell_advance"),),
    )

    node, _ = materialize_class(definition)
    source = to_source(node)

    assert "NotImplementedError" in source
    assert "cell_advance" in source
    assert "pass" not in source


def test_a_class_materializes_into_something_that_actually_runs():
    """Fields, a constructor, and a real body, executed."""

    receiver = SSAValue(0)
    gain = SSAValue(1, dtype="float64")
    read = SSAValue(2, dtype="float64")
    scaled = SSAValue(3, dtype="float64")
    body = _one_block(
        Instr("Const", [], gain, attributes={"value": 2.5}),
        Instr("GetAttr", [receiver], read, attributes={"attribute": "u"}),
        Instr("Mul", [read, gain], scaled),
        Instr("SetAttr", [receiver, scaled], SSAValue(4), attributes={"attribute": "u"}),
        Instr("Ret", [scaled], SSAValue(5)),
        name="cell_amplify",
        args=[receiver],
    )

    schema = ClassSchema(
        identity="fluid.Cell",
        fields=(
            FieldSchema(name="u", type_name="float", slot=0, initial=1.5),
            FieldSchema(name="v", type_name="float", slot=1, initial=0.0),
        ),
        methods=(
            MethodSchema(
                name="amplify",
                parameters=(),
                returns="float",
                function_name="cell_amplify",
            ),
        ),
    )

    module = materialize_module([schema], functions={"cell_amplify": body})
    namespace: dict = {}
    exec(compile(module, "<materialized>", "exec"), namespace)

    cell = namespace["Cell"]()
    assert cell.u == 1.5
    assert cell.amplify() == 3.75
    # The SetAttr was a real write, not a discarded value.
    assert cell.u == 3.75


def test_the_schema_recovered_from_ssa_still_projects_back_onto_it():
    """Materializing must not be a place where the layout quietly changes."""

    definition = SSAClassDefinition(
        identity="Cell",
        fields=(SSAClassField("u", 0), SSAClassField("v", 1)),
        methods=(SSAClassMethod("advance", 7, "cell_advance"),),
    )
    schema = ClassSchema.from_ssa_class_definition(definition)

    assert schema.ssa_projection_agrees(definition) == ()
    node, _ = materialize_class(definition)
    assert [
        statement.target.id
        for statement in node.body
        if isinstance(statement, ast.AnnAssign)
    ] == ["u", "v"]


def test_a_class_table_materializes_as_one_module():
    table = SSAClassTable(
        classes=(
            SSAClassDefinition(identity="A", fields=(SSAClassField("x", 0),)),
            SSAClassDefinition(identity="B", fields=(SSAClassField("y", 0),)),
        )
    )

    module = materialize_module(table)
    assert [node.name for node in module.body if isinstance(node, ast.ClassDef)] == [
        "A",
        "B",
    ]


def test_a_static_method_keeps_its_decorator_and_drops_the_receiver():
    schema = ClassSchema(
        identity="Util",
        methods=(
            MethodSchema(
                name="scale",
                parameters=(ParameterSchema(name="x", type_name="float"),),
                returns="float",
                is_static=True,
            ),
        ),
    )

    source = to_source(materialize_class(schema)[0])
    assert "@staticmethod" in source
    assert "def scale(x: float) -> float:" in source


# -- the loop closed at AbstractTensor.ssa --------------------------------


def test_a_class_stated_through_the_mirrors_comes_back_as_python():
    """State it with the shared vocabulary, get Python back."""

    from src.common.tensors import AbstractTensor

    ssa = AbstractTensor.ssa
    definition = ssa.define_class(
        "fluid.Cell",
        fields=(ssa.define_field("u", 0), ssa.define_field("v", 1)),
        methods=(ssa.define_method("advance", 3, "cell_advance"),),
    )

    source = to_source(ssa.to_python(definition))
    assert source.startswith("class Cell:")
    assert "u: object" in source and "v: object" in source


def test_the_materializer_import_stays_deferred():
    """``abstraction`` must remain importable without the compiler tables.

    The mirrors module already defers its ``transmogrifier`` import for this
    reason; ``to_python`` reaches further still, into the likeness tables, so
    the same rule has to hold or every consumer of AbstractTensor pays for it.
    """

    import subprocess
    import sys

    probe = (
        "import sys;"
        "import src.common.tensors.abstraction_methods.ssa_structure;"
        "print('src.compiler.ssa_python_materializer' in sys.modules)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == "False"


# -- calibration against independently known truth ------------------------


@pytest.fixture(scope="module")
def fluid_step():
    from src.compiler.symbolic_fluid_model import compile_symbolic_fluid_step

    return compile_symbolic_fluid_step()


def test_materialized_python_reproduces_the_authored_mathematics(fluid_step):
    """A real 291-instruction body, executed, against its SymPy oracle.

    This is the same case the reference evaluator is calibrated on, for the
    same reason: three independent paths to one set of numbers. If the
    materialized Python joins them, the materializer preserved the meaning.
    """

    import sympy

    from src.compiler.symbolic_fluid_model import (
        symbolic_viscous_shallow_water_equations,
    )

    function = fluid_step.function
    argument_names = tuple(function.metadata["argument_names"])
    output_names = tuple(function.metadata["output_names"])

    body, uses_math = materialize_function_body(
        function, parameter_names=argument_names
    )
    definition = ast.FunctionDef(
        name="materialized",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in argument_names],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=body,
        decorator_list=[],
        returns=None,
        type_comment=None,
        type_params=[],
    )
    prologue = [ast.Import(names=[ast.alias(name="math")])] if uses_math else []
    module = ast.fix_missing_locations(
        ast.Module(body=prologue + [definition], type_ignores=[])
    )
    namespace: dict = {}
    exec(compile(module, "<materialized>", "exec"), namespace)

    values = dict.fromkeys(argument_names, 0.0)
    values.update(
        coriolis=0.0, dt=0.2, dx=0.25, gravity=1.0, linear_drag=0.0,
        minimum_height=0.001, tracer_diffusivity=0.0, viscosity=0.0,
        height_center=1.008425, height_east=1.0, height_north=1.00037,
        height_south=1.00037, height_west=1.0,
        momentum_x_center=0.01, momentum_x_east=0.002, momentum_x_north=0.003,
        momentum_x_south=0.004, momentum_x_west=0.005,
        momentum_y_center=0.01, momentum_y_east=0.006, momentum_y_north=0.007,
        momentum_y_south=0.008, momentum_y_west=0.009,
        tracer_center=0.5, tracer_east=0.1, tracer_north=0.2,
        tracer_south=0.3, tracer_west=0.4,
    )
    positional = [values[name] for name in argument_names]
    produced = namespace["materialized"](*positional)

    model = symbolic_viscous_shallow_water_equations()
    by_name = {str(equation.lhs): equation.rhs for equation in model.equations}
    ordered = [model.symbols[name] for name in argument_names]
    for name, value in zip(output_names, produced):
        oracle = float(sympy.lambdify(ordered, by_name[name], "numpy")(*positional))
        assert float(value) == pytest.approx(oracle, abs=1e-12)


def test_materialized_python_agrees_with_the_ssa_reference_evaluator(fluid_step):
    """The two independent readings of the same SSA must not diverge."""

    from src.compiler.ssa_reference_evaluator import SSAReferenceEvaluator

    function = fluid_step.function
    argument_names = tuple(function.metadata["argument_names"])

    values = dict.fromkeys(argument_names, 0.25)
    values.update(dt=0.2, dx=0.25, gravity=1.0, minimum_height=0.001)
    positional = [values[name] for name in argument_names]

    body, uses_math = materialize_function_body(
        function, parameter_names=argument_names
    )
    definition = ast.FunctionDef(
        name="materialized",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in argument_names],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=body,
        decorator_list=[],
        returns=None,
        type_comment=None,
        type_params=[],
    )
    prologue = [ast.Import(names=[ast.alias(name="math")])] if uses_math else []
    module = ast.fix_missing_locations(
        ast.Module(body=prologue + [definition], type_ignores=[])
    )
    namespace: dict = {}
    exec(compile(module, "<materialized>", "exec"), namespace)
    produced = namespace["materialized"](*positional)

    evaluated = SSAReferenceEvaluator(fluid_step.module).run(
        function.name,
        {int(formal.id): value for formal, value in zip(function.args, positional)},
    )
    for materialized_value, reference_value in zip(produced, evaluated.returned):
        assert float(materialized_value) == pytest.approx(
            float(reference_value), abs=1e-12
        )


# -- the whole round trip: Python -> SSA -> Python, executed --------------
#
# This is the diagnostic the round trip exists for. A compiled program whose
# IR can be handed back as runnable Python can be *read* and *diffed* against
# what was authored, which matters in a pipeline whose failures are
# characteristically silent and plausible rather than loud.

def _lower(source: str, entrypoint: str, name: str):
    import warnings

    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return lower_ast_source_to_ssa(source, entrypoint, name=name, extraction_contract=CONTRACT)


def _run_round_trip(source: str, entrypoint: str, name: str):
    from src.compiler.ssa_python_materializer import materialize_ir_module

    module, _outputs, _exports = _lower(source, entrypoint, name)
    emitted, skipped = materialize_ir_module(module)
    namespace: dict = {}
    exec(compile(emitted, "<round-trip>", "exec"), namespace)
    return namespace, skipped, emitted


@pytest.mark.parametrize("probe", [1.0, 2.0, -3.5, 0.0])
def test_a_lowered_program_round_trips_to_python_that_computes_the_same(probe):
    source = """
def scale(a):
    return a * 0.5

def update(a):
    return a - 0.05 * scale(a)
"""
    namespace, _skipped, _emitted = _run_round_trip(source, "update", "rt")

    produced = namespace["rt__update"](probe)
    authored = probe - 0.05 * (probe * 0.5)
    assert produced == pytest.approx(authored, abs=1e-15)


def test_the_region_call_convention_survives_as_ordinary_python():
    """Call publishes an aggregate; GetElementPtr/Load project it.

    Python's tuple is that aggregate, so the convention needs no encoding.
    Rendering it this way is what makes the calling convention inspectable --
    it is otherwise only visible as GetElementPtr attributes.
    """

    source = """
def scale(a):
    return a * 0.5

def update(a):
    return a - 0.05 * scale(a)
"""
    _namespace, _skipped, emitted = _run_round_trip(source, "update", "rt2")
    rendered = to_source(emitted)

    assert "planned_region_0(" in rendered      # the region call
    assert "[0]" in rendered                    # the aggregate projection
    assert "return (" in rendered               # the published aggregate


def test_a_region_publishes_what_its_callers_project():
    """The contract is stated at the call site, and the region's Ret keeps it.

    The ``output_ids`` tuple lives on the Call; the region's own Ret must
    publish exactly those values, in the callers' order.
    """

    source = """
def scale(a):
    return a * 0.5

def update(a):
    return a - 0.05 * scale(a)
"""
    module, _outputs, _exports = _lower(source, "update", "rt3")
    regions = [
        function
        for name, function in module.functions.items()
        if "planned_region" in name
    ]
    assert regions, "expected at least one planned region"
    from src.compiler.ssa_python_materializer import _region_output_contracts

    contracts = _region_output_contracts(module)
    for region in regions:
        returned = tuple(
            int(value.id)
            for block in region.blocks.values()
            for instruction in block.instrs
            if instruction.op == "Ret"
            for value in instruction.args
        )
        assert returned == contracts[region.name]


def test_functions_that_cannot_be_materialized_are_reported_not_dropped():
    """A module quietly missing half a program is the failure to avoid."""

    from src.compiler.ssa_python_materializer import materialize_ir_module

    class _Module:
        def __init__(self, functions):
            self.functions = functions

    fine = Function(
        "fine",
        [SSAValue(0)],
        {"entry": BasicBlock("entry", [Instr("Ret", [SSAValue(0)], None)])},
    )
    broken = Function(
        "broken",
        [SSAValue(0)],
        {
            "entry": BasicBlock(
                "entry",
                [Instr("NoSuchOperation", [SSAValue(0)], SSAValue(1))],
            )
        },
    )

    emitted, skipped = materialize_ir_module(_Module({"fine": fine, "broken": broken}))

    assert [node.name for node in emitted.body if hasattr(node, "name")] == ["fine"]
    assert "broken" in skipped
    assert "no Python form" in skipped["broken"]


def test_disagreeing_call_sites_are_reported_rather_than_resolved():
    """Two callers projecting different outputs is a defect, not a choice."""

    from src.compiler.ssa_python_materializer import _region_output_contracts

    class _Module:
        def __init__(self, functions):
            self.functions = functions

    def call(callee, outputs, result_id):
        return Instr(
            "Call",
            [SSAValue(0)],
            SSAValue(result_id),
            attributes={
                "callee": callee, "output_ids": outputs,
                "result_convention": "ssa.aggregate",
            },
        )

    module = _Module({
        "a": Function("a", [], {"entry": BasicBlock("entry", [call("r", (1, 2), 5)])}),
        "b": Function("b", [], {"entry": BasicBlock("entry", [call("r", (2, 1), 6)])}),
    })
    contracts = _region_output_contracts(module)
    assert isinstance(contracts["r"], str)
    assert "disagree" in contracts["r"]


# -- the counted loop -----------------------------------------------------
#
# Deliberately narrow: this is not general control-flow reconstruction, which
# remains unattempted. It recognises the five-block counted loop the lowering
# actually emits -- preheader, header of phis and a condition, body, latch,
# exit -- and refuses anything else by name.

_LOOP_SOURCE = """
def helper(a):
    return a * 1.0

def train(w, epochs):
    total = helper(w)
    for _ in range(epochs):
        next_w = w - 0.05 * w
        w = next_w
        total = w
    return total
"""


@pytest.mark.parametrize(
    ("start", "epochs"),
    [
        (2.0, 3),
        (1.0, 5),
        (3.0, 1),
        # Zero trips is the case that separates a correct translation from one
        # that merely works: the exit reads the carried value under the id
        # produced INSIDE the body, which never runs here.
        (-4.0, 0),
    ],
)
def test_a_counted_loop_round_trips_and_computes_the_authored_answer(start, epochs):
    namespace, skipped, _emitted = _run_round_trip(_LOOP_SOURCE, "train", "lp")

    assert skipped == {}, f"a function was not materialized: {skipped}"

    produced = namespace["lp__train"](**{"w": start, "epochs": epochs})
    authored = start
    for _ in range(epochs):
        authored = authored - 0.05 * authored
    assert produced == pytest.approx(authored, abs=1e-12)


def test_the_loop_is_translated_mechanically_rather_than_prettily():
    """``while True`` with the condition inside, because the header may compute.

    Hoisting the test into the ``while`` clause would have to duplicate or
    reorder whatever the header does before it compares. Correctness of the
    emitted Python matters more here than its shape.
    """

    _namespace, _skipped, emitted = _run_round_trip(_LOOP_SOURCE, "train", "lp2")
    rendered = to_source(emitted)

    assert "while True:" in rendered
    assert "break" in rendered


def test_parameter_names_follow_the_carried_value_back_to_the_argument():
    """``parameter_names`` points a looped parameter at its phi, not its formal."""

    import inspect as _inspect

    namespace, _skipped, _emitted = _run_round_trip(_LOOP_SOURCE, "train", "lp3")
    signature = _inspect.signature(namespace["lp3__train"])

    # Both names recovered; the ORDER is the SSA's, which is the compiled ABI.
    assert set(signature.parameters) == {"w", "epochs"}


def test_a_control_shape_that_is_not_a_counted_loop_still_refuses():
    from src.compiler.ssa_python_materializer import materialize_function_body

    function = Function(
        "branchy",
        [],
        {
            "entry": BasicBlock("entry", []),
            "then": BasicBlock("then", []),
            "other": BasicBlock("other", []),
        },
    )
    with pytest.raises(MaterializationError, match="counted loop"):
        materialize_function_body(function)


# -- corpus equivalence ---------------------------------------------------
#
# One example proves the path exists; a corpus is what makes it a test. Each
# case is authored Python, lowered, materialized back, executed, and compared
# against running the authored version directly.

_CORPUS = [
    (
        "arithmetic-chain",
        """
def helper(a):
    return a * 1.0

def train(x):
    return helper(x) * 3.0 - 2.0
""",
        [(1.0,), (-2.5,), (0.0,)],
        lambda x: x * 3.0 - 2.0,
    ),
    (
        "two-parameters",
        """
def helper(a, b):
    return a * b

def train(x, y):
    return helper(x, y) + x - y
""",
        [(2.0, 3.0), (-1.0, 4.0)],
        lambda x, y: x * y + x - y,
    ),
    (
        "loop-single-carried",
        """
def helper(a):
    return a * 1.0

def train(w, n):
    total = helper(w)
    for _ in range(n):
        next_w = w * 0.9
        w = next_w
        total = w
    return total
""",
        [(2.0, 3), (1.0, 0), (5.0, 7)],
        None,
    ),
    (
        "loop-nested-arithmetic",
        """
def helper(a):
    return a * 1.0

def train(w, n):
    total = helper(w)
    for _ in range(n):
        next_w = (w * 2.0 - 1.0) * 0.5
        w = next_w
        total = w
    return total
""",
        [(3.0, 2), (1.0, 5)],
        None,
    ),
]

_CORPUS_REFERENCE = {
    "loop-single-carried": lambda w, n: (
        [w := w * 0.9 for _ in range(n)] and w
    ) if n else w,
    "loop-nested-arithmetic": lambda w, n: (
        [w := (w * 2.0 - 1.0) * 0.5 for _ in range(n)] and w
    ) if n else w,
}


@pytest.mark.parametrize(
    ("label", "source", "probes", "reference"),
    _CORPUS,
    ids=[case[0] for case in _CORPUS],
)
def test_the_round_trip_is_equivalent_across_a_corpus(
    label, source, probes, reference
):
    import inspect as _inspect

    prefix = label.replace("-", "_")
    namespace, skipped, _emitted = _run_round_trip(source, "train", prefix)
    assert skipped == {}, f"{label}: not everything materialized: {skipped}"

    compiled = namespace[f"{prefix}__train"]
    authored = reference or _CORPUS_REFERENCE[label]
    authored_names = list(_inspect.signature(authored).parameters)
    compiled_names = list(_inspect.signature(compiled).parameters)

    # Bind by name where the IR carried one. Some shapes lose parameter names
    # entirely (see the test below), and there the emitted formal is ``tN``;
    # a single unnamed parameter is still bound unambiguously by position.
    if set(compiled_names) == set(authored_names):
        call = lambda probe: compiled(**dict(zip(authored_names, probe)))
    else:
        assert len(compiled_names) == len(probes[0]) == 1, (
            f"{label}: names lost and arity > 1, so binding is ambiguous: "
            f"{compiled_names}"
        )
        call = lambda probe: compiled(*probe)

    for probe in probes:
        assert call(probe) == pytest.approx(authored(*probe), abs=1e-12)


def test_parameter_names_do_not_survive_every_shape():
    """A gap in the IR, recorded rather than papered over.

    ``def train(x): return helper(x) * 3.0 - 2.0`` lowers with an EMPTY
    ``parameter_names`` -- the name ``x`` is not recorded anywhere in the
    function's metadata -- while ``def train(x, y): return helper(x, y) + x - y``
    records both. The materializer cannot invent what the IR does not carry, so
    the formal comes back as ``t0``.

    This matters for a round trip meant to be diffed against source: an emitted
    program whose parameters are ``t0`` is still correct and still runnable, but
    it is less readable than the IR could support. The fix belongs where the
    metadata is written, not here.
    """

    module, _outputs, _exports = _lower(
        """
def helper(a):
    return a * 1.0

def train(x):
    return helper(x) * 3.0 - 2.0
""",
        "train",
        "unnamed",
    )
    # The recorded gap is closed where the metadata is written: the single
    # formal of this shape now carries its authored name too.
    metadata = module.functions["unnamed__train"].metadata or {}
    assert tuple(metadata.get("parameter_names") or ()) == (("x", 0),)

    module, _outputs, _exports = _lower(
        """
def helper(a, b):
    return a * b

def train(x, y):
    return helper(x, y) + x - y
""",
        "train",
        "named",
    )
    metadata = module.functions["named__train"].metadata or {}
    assert {name for name, _value in metadata.get("parameter_names") or ()} == {"x", "y"}


def test_the_scheduler_orders_regions_by_dataflow_now():
    """FIXED: a consumer region scheduled before its producer is reordered.

    The plan's flat order could list a consumer region first; the lowering
    then reached its feed before anything produced it, and ``external_value``
    minted the feed as a FORMAL -- a one-parameter source becoming a
    two-parameter program. ``_dependency_ordered`` in precompile_to_ssa now
    stable-sorts contiguous runs of pure region statements by their recorded
    signatures, outside loop bodies only (carried-value rebinding is itself
    an ordering constraint the signatures cannot see).
    """

    module, _outputs, _exports = _lower(
        """
def helper(a):
    return a * 1.0

def train(x):
    return helper(x) / 4.0 + x ** 2.0
""",
        "train",
        "ordered",
    )
    function = module.functions["ordered__train"]
    assert len(function.args) == 1, [int(a.id) for a in function.args]


def test_storage_formals_are_declared_abi_and_leased_at_entry():
    """FIXED: the workspace convention is declared, so it stops being a defect.

    The caller-provides-workspace chain (the LAPACK WORK-array move) appends
    a storage formal for a callee frame value. It is now stamped into
    ``Function.metadata["storage_formals"]`` with dtype and shape; the
    materializer drops it from the signature and allocates it at entry --
    the lease model applied to the Python target -- and the self-check
    validates declaration/signature parity instead of reporting a defect.
    """

    from src.compiler.ssa_self_check import check_dead_storage_formals
    from src.compiler.ssa_python_materializer import materialize_ir_module

    module, _outputs, _exports = _lower(
        """
def inner(a):
    return a + 1.0

def middle(a):
    return inner(a) * 2.0

def train(x):
    return middle(x) - inner(x)
""",
        "train",
        "deadstore",
    )
    # Linking no longer leases a workspace formal for this chain at all: every
    # frame carries only its authored formal, and none is left undeclared.
    function = module.functions["deadstore__train"]
    assert [int(value.id) for value in function.args] == [
        int(value_id) for _name, value_id in function.metadata["parameter_names"]
    ]
    assert not tuple(function.metadata.get("storage_formals") or ())
    assert check_dead_storage_formals(module) == []

    emitted, skipped = materialize_ir_module(module)
    assert skipped == {}
    namespace: dict = {}
    exec(compile(emitted, "<round-trip>", "exec"), namespace)
    import inspect as _inspect
    compiled = namespace["deadstore__train"]
    # The authored signature is restored: one parameter.
    assert len(_inspect.signature(compiled).parameters) == 1
    for probe in (1.0, 5.0, -2.0):
        assert compiled(probe) == pytest.approx(
            (probe + 1.0) * 2.0 - (probe + 1.0), abs=1e-12
        )


def test_an_undeclared_storage_formal_is_still_a_finding():
    """The validator's teeth: declaration parity, both directions."""

    from src.compiler.ssa_self_check import check_dead_storage_formals
    from src.transmogrifier.ssa import BasicBlock, Function, SSAValue

    storage = SSAValue(
        7, dtype="float64",
        accounting={"linked_call_frame_storage": "callee_x", "callsite_id": 1},
    )

    class _Module:
        functions = {
            "f": Function("f", [SSAValue(0), storage],
                          {"entry": BasicBlock("entry", [])})
        }

    findings = check_dead_storage_formals(_Module())
    assert findings and "not declared" in findings[0].detail
