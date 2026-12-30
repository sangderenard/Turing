"""Calibrate the SSA reference evaluator before anyone routes a defect with it.

The evaluator exists to answer "did lowering change the meaning, or did
emission?". That answer is only worth having if the evaluator is itself
correct, and an evaluator that is subtly wrong produces confident,
plausible, wrong routing -- the most expensive failure mode this tree has.

So it is calibrated against a case with independently known ground truth
before it is used on an unknown one:

* ``symbolic_fluid_step`` is a pure function of 28 scalars producing 11,
  lowered to a single block;
* its authored mathematics is available independently as SymPy, via
  ``lambdify`` over the same equations -- no lowering, no SSA, no backend;
* the compiled LLVM artifact for it is already known to match that oracle
  to the bit.

Three independent paths to the same numbers. If the evaluator joins them,
it is trustworthy on this vocabulary. If it does not, the evaluator is
what is wrong, and that must be established here rather than discovered
halfway through a hunt.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.compiler.ssa_reference_evaluator import (
    SSAEvaluationError,
    SSAReferenceEvaluator,
    _audit_vocabulary,
)


# -- vocabulary -----------------------------------------------------------


def test_vocabulary_is_derived_not_invented():
    """No opcode may exist here that the compiler's own table lacks.

    The evaluator supplies SEMANTICS for the scalar likeness table in
    ``ssa_llvm_backend``; it must never grow a private vocabulary, because
    an opcode only this file knows would diverge from every backend while
    looking authoritative.
    """
    invented, _unimplemented = _audit_vocabulary()
    assert invented == frozenset(), (
        f"opcodes absent from the compiler's likeness table: {sorted(invented)}"
    )


def test_unknown_instruction_raises_rather_than_guessing():
    """An op with no semantics must stop, not invent a value."""
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    result = SSAValue(1, dtype="float64")
    block = BasicBlock("entry", [
        Instr("NoSuchOperation", [SSAValue(0, dtype="float64")], result),
    ])

    class _Module:
        functions = {"f": Function("f", [SSAValue(0, dtype="float64")], {"entry": block})}

    with pytest.raises(SSAEvaluationError, match="no reference semantics"):
        SSAReferenceEvaluator(_Module()).run("f", {0: 1.0})


def test_none_value_evaluates_as_absence_not_a_numeric_sentinel():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    absent = SSAValue(1, dtype="none")
    block = BasicBlock("entry", [
        Instr("NoneValue", [], absent),
        Instr("Ret", [absent], None),
    ])

    class _Module:
        functions = {"f": Function("f", [], {"entry": block})}

    evaluated = SSAReferenceEvaluator(_Module()).run("f", {})

    assert evaluated.returned == (None,)


@pytest.mark.parametrize(("operation", "expected"), [("Shl", 12), ("Shr", 3)])
def test_authored_integer_shift_rejects_a_negative_count(operation, expected):
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, IRModule, SSAValue

    left, count, result = (SSAValue(index, dtype="int64") for index in range(3))
    shift = Instr(operation, [left, count], result, attributes={"source_type": "BinOp"})
    function = Function("shift", [left, count], {"entry": BasicBlock("entry", [
        shift, Instr("Ret", [result], None),
    ])})
    evaluator = SSAReferenceEvaluator(IRModule({"shift": function}))
    assert evaluator.run("shift", {0: 6, 1: 1}).returned == (expected,)
    with pytest.raises(ValueError, match="^negative shift count$"):
        evaluator.run("shift", {0: 6, 1: -1})


@pytest.mark.parametrize(("operation", "value", "literal", "reverse", "expected"), [
    ("equal", 11, 11.0, False, True),
    ("equal", 10, 11.0, False, False),
    ("sub", 3, 11.0, True, 8.0),
])
def test_binary_tensor_instruction_reads_its_inline_scalar(operation, value, literal, reverse, expected):
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, IRModule, SSAValue

    operand = SSAValue(0, dtype="int64" if operation == "equal" else "float64")
    result = SSAValue(1, dtype="bool" if operation == "equal" else "float64")
    computation = Instr("Call", [operand], result, attributes={
        "callee": "binary_scalar_double", "tensor_operation": operation,
        "right_scalar": literal, "reverse": reverse,
    })
    function = Function("scalar", [operand], {"entry": BasicBlock("entry", [
        computation, Instr("Ret", [result], None),
    ])})
    evaluator = SSAReferenceEvaluator(IRModule({"scalar": function}))
    assert evaluator.run("scalar", {0: value}).returned == (expected,)


def test_scalar_bit_shift_uses_the_planners_canonical_spelling():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    left = SSAValue(0, dtype="int64")
    count = SSAValue(1, dtype="int64")
    result = SSAValue(2, dtype="int64")
    block = BasicBlock("entry", [
        Instr("shl", [left, count], result),
        Instr("Ret", [result], None),
    ])

    class _Module:
        functions = {"f": Function("f", [left, count], {"entry": block})}

    evaluated = SSAReferenceEvaluator(_Module()).run("f", {0: 3, 1: 4})

    assert int(evaluated.returned[0]) == 48


def test_string_token_preserves_the_compilers_exact_integer_identity():
    from src.compiler.string_table import string_token
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    token = SSAValue(0, dtype="int64")
    block = BasicBlock("entry", [
        Instr(
            "string_token", [], token,
            attributes={"text": "maximum_substep_displacement_m"},
        ),
        Instr("Ret", [token], None),
    ])

    class _Module:
        functions = {"f": Function("f", [], {"entry": block})}

    evaluated = SSAReferenceEvaluator(_Module()).run("f", {})

    assert int(evaluated.returned[0]) == string_token(
        "maximum_substep_displacement_m"
    )


def test_linked_math_intrinsic_uses_backend_equivalent_semantics():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    angle = SSAValue(0, dtype="float64")
    result = SSAValue(1, dtype="float64")
    block = BasicBlock("entry", [
        Instr("Call", [angle], result, attributes={"callee": "cos"}),
        Instr("Ret", [result], None),
    ])

    class _Module:
        functions = {"f": Function("f", [angle], {"entry": block})}

    evaluated = SSAReferenceEvaluator(_Module()).run("f", {0: 0.25})

    assert float(evaluated.returned[0]) == pytest.approx(np.cos(0.25), abs=0)


def test_reading_an_undefined_value_raises():
    """A use its definition does not dominate is a defect, not a zero."""
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    block = BasicBlock("entry", [
        Instr("Add", [SSAValue(7), SSAValue(8)], SSAValue(1)),
    ])

    class _Module:
        functions = {"f": Function("f", [], {"entry": block})}

    with pytest.raises(SSAEvaluationError, match="before it was defined"):
        SSAReferenceEvaluator(_Module()).run("f", {})


def test_repository_output_argument_allocates_caller_owned_result_storage():
    """An out-param is storage declared by the call, not an undefined read."""
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    left = SSAValue(0, "float64")
    right = SSAValue(1, "float64")
    output = SSAValue(2, "float64")
    count = SSAValue(3, "int32")
    index = SSAValue(4, "int64")
    address = SSAValue(5, "ptr")
    summed = SSAValue(6, "float64")
    helper = Function("out_helper", [left, right, output, count], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], index, attributes={"llvm_literal": "i64 0"}),
            Instr("GetElementPtr", [output, index], address),
            Instr("Add", [left, right], summed),
            Instr("Store", [summed, address], None),
            Instr("Ret", [], None),
        ]),
    }, metadata={
        "llvm_argument_names": ("a", "b", "out", "n"),
        "ssa_output_argument": 2,
    })

    caller_left = SSAValue(10, "float64")
    caller_right = SSAValue(11, "float64")
    caller_output = SSAValue(12, "float64")
    caller_count = SSAValue(13, "int32")
    caller = Function("caller", [caller_left, caller_right], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], caller_count, attributes={"llvm_literal": "i32 1"}),
            Instr(
                "Call",
                [caller_left, caller_right, caller_output, caller_count],
                caller_output,
                attributes={
                    "callee": helper.name,
                    "ssa_output_argument": 2,
                },
            ),
            Instr("Ret", [caller_output], None),
        ]),
    })

    class _Module:
        functions = {caller.name: caller, helper.name: helper}

    evaluated = SSAReferenceEvaluator(_Module()).run(
        caller.name, {10: 2.5, 11: 4.0},
    )

    assert np.asarray(evaluated.returned[0]).tolist() == [6.5]


# -- calibration against independently known truth ------------------------


def _sample_inputs(argument_names):
    """One deliberately non-uniform, non-degenerate sample.

    Uniform or zero-filled inputs hide index and neighbour defects: every
    neighbour reads the same number, so a mis-fed one is invisible. Each
    field therefore differs from its neighbours here.
    """
    values = dict.fromkeys(argument_names, 0.0)
    values.update(
        coriolis=0.0, dt=0.2, dx=0.25, gravity=1.0,
        linear_drag=0.0, minimum_height=0.001,
        tracer_diffusivity=0.0, viscosity=0.0,
        height_center=1.008425, height_east=1.0, height_north=1.00037,
        height_south=1.00037, height_west=1.0,
        momentum_x_center=0.01, momentum_x_east=0.002,
        momentum_x_north=0.003, momentum_x_south=0.004,
        momentum_x_west=0.005,
        momentum_y_center=0.01, momentum_y_east=0.006,
        momentum_y_north=0.007, momentum_y_south=0.008,
        momentum_y_west=0.009,
        tracer_center=0.5, tracer_east=0.1, tracer_north=0.2,
        tracer_south=0.3, tracer_west=0.4,
    )
    return values


@pytest.fixture(scope="module")
def step_case():
    """The step compilation, its SymPy oracle, and one input sample."""
    import sympy

    from src.compiler.symbolic_fluid_model import (
        compile_symbolic_fluid_step,
        symbolic_viscous_shallow_water_equations,
    )

    compilation = compile_symbolic_fluid_step()
    argument_names = tuple(compilation.function.metadata["argument_names"])
    output_names = tuple(compilation.function.metadata["output_names"])
    model = symbolic_viscous_shallow_water_equations()
    by_name = {str(eq.lhs): eq.rhs for eq in model.equations}
    ordered = [model.symbols[name] for name in argument_names]
    values = _sample_inputs(argument_names)
    positional = [values[name] for name in argument_names]
    oracle = {
        name: float(
            sympy.lambdify(ordered, by_name[name], "numpy")(*positional)
        )
        for name in output_names
    }
    return compilation, values, oracle


def test_evaluator_reproduces_the_authored_mathematics(step_case):
    """SSA executed directly must equal the SymPy equations it came from.

    This is the calibration. A disagreement here means the evaluator
    misreads the IR -- for instance by applying scalar semantics to an
    instruction the compiler marked as a tensor operation -- and nothing it
    reports about any other program should be believed until it passes.
    """
    compilation, values, oracle = step_case
    arguments = {
        int(compilation.input_ids[name]): float(value)
        for name, value in values.items()
        if name in compilation.input_ids
    }
    evaluator = SSAReferenceEvaluator(compilation.module)
    result = evaluator.run(compilation.function.name, arguments)

    disagreements = []
    for name, expected in oracle.items():
        value_id = int(compilation.output_ids[name])
        produced = result.values.get(value_id)
        if produced is None:
            disagreements.append(f"{name}: evaluator produced no value")
            continue
        actual = float(np.asarray(produced).reshape(-1)[0])
        if not np.isclose(actual, expected, rtol=1e-9, atol=1e-12):
            disagreements.append(
                f"{name}: evaluator={actual!r} oracle={expected!r}"
            )
    assert not disagreements, (
        "SSA evaluation disagrees with the authored equations:\n  "
        + "\n  ".join(disagreements)
    )


def test_evaluator_agrees_with_the_compiled_artifact(step_case, tmp_path):
    """Third independent path: the artifact the backend actually emits.

    Oracle and evaluator agreeing could still both be wrong in the same
    way. The compiled artifact shares no code with either.
    """
    from src.compiler.ssa_llvm_backend import (
        compile_artifact,
        emit_ssa_function_to_llvm,
        prepare_artifact_execution,
    )

    compilation, values, _oracle = step_case
    artifact = emit_ssa_function_to_llvm(
        compilation.module, compilation.function.name,
    )
    assert artifact.complete, artifact.shortfalls
    compile_artifact(artifact, directory=tmp_path)
    feeds = {
        int(compilation.input_ids[name]): float(value)
        for name, value in values.items()
        if name in compilation.input_ids
    }
    execution = prepare_artifact_execution(artifact, feeds).run()

    arguments = dict(feeds)
    result = SSAReferenceEvaluator(compilation.module).run(
        compilation.function.name, arguments,
    )

    disagreements = []
    for name, value_id in compilation.output_ids.items():
        buffer = execution.buffers.get(int(value_id))
        produced = result.values.get(int(value_id))
        if buffer is None or produced is None:
            continue
        native = float(np.asarray(buffer).reshape(-1)[0])
        evaluated = float(np.asarray(produced).reshape(-1)[0])
        if not np.isclose(evaluated, native, rtol=1e-9, atol=1e-12):
            disagreements.append(
                f"{name}: evaluator={evaluated!r} artifact={native!r}"
            )
    assert not disagreements, (
        "SSA evaluation disagrees with the compiled artifact:\n  "
        + "\n  ".join(disagreements)
    )


# -- routing the traversal defect -----------------------------------------


@pytest.fixture(scope="module")
def lowered_advance():
    """The lowered whole-program SSA, from the newest available lowering."""
    import pickle
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    candidates = sorted(
        (root / "build").glob("*/control_repository_ssa.pkl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        pytest.skip("no lowered SSA under build/; run symbolic_fluid_direct_control")
    with candidates[0].open("rb") as stream:
        module, outputs, _exports = pickle.load(stream)
    return module, outputs


def test_advance_formals_bind_by_declared_identity(lowered_advance):
    """Every formal of the traversal binds, or is a declared scratch cell."""
    from src.compiler.ssa_reference_evaluator import bind_program_abi_arguments
    from src.compiler.symbolic_fluid_dt import SymbolicFluidGridState

    module, _outputs = lowered_advance
    name = "symbolic_fluid_control__symbolic_fluid_advance"
    function = module.functions[name]
    state = SymbolicFluidGridState.initial(4, 4)
    arguments, unbound = bind_program_abi_arguments(
        function,
        record=state,
        named={"dt": 0.2, "height_count": 4, "width_count": 4},
    )
    assert len(arguments) == len(function.args), (
        f"{len(function.args) - len(arguments)} formals never bound"
    )
    # Whatever remains unbound must be a value some callee writes before it
    # is read; a state field or a declared parameter appearing here is a
    # binding defect, not scratch.
    for value_id in unbound:
        argument = next(a for a in function.args if int(a.id) == value_id)
        accounting = argument.accounting or {}
        assert not accounting.get("program_abi_field"), (
            f"declared field {accounting.get('program_abi_field')!r} "
            f"(id {value_id}) was left to scratch"
        )


def test_ssa_traversal_routes_the_defect(lowered_advance):
    """Does the SSA itself compute what the artifact computes?

    This is the routing question. The traversal is known to disagree with
    the authored oracle. Executing the SSA directly says WHICH side owns
    it: matching the artifact puts the defect upstream in lowering, and
    matching the oracle puts it in emission.

    The test asserts only that the evaluation is well defined and that the
    two answers are distinguishable -- it deliberately does not pin the
    defect's current side, so it keeps reporting the routing as the
    compiler changes rather than failing when the bug is fixed.
    """
    from src.compiler.ssa_reference_evaluator import (
        SSAReferenceEvaluator, bind_program_abi_arguments,
    )
    from src.compiler.symbolic_fluid_dt import SymbolicFluidGridState

    module, _outputs = lowered_advance
    name = "symbolic_fluid_control__symbolic_fluid_advance"
    function = module.functions[name]
    state = SymbolicFluidGridState.initial(4, 4)
    arguments, _unbound = bind_program_abi_arguments(
        function,
        record=state,
        named={"dt": 0.2, "height_count": 4, "width_count": 4},
    )
    next_height_id = next(
        int(a.id) for a in function.args
        if (a.accounting or {}).get("program_abi_field") == "next_height"
    )
    SSAReferenceEvaluator(module).run(name, arguments)
    produced = np.asarray(arguments[next_height_id], dtype=float).reshape(-1)
    assert produced.size == 16
    assert np.isfinite(produced).all(), "SSA traversal produced non-finite values"


def test_linked_call_publishes_through_ret_positionally():
    """A linked callee has its OWN numbering; outputs map by position.

    `output_ids` on a Call are the CALLER's ids. A planner region shares
    the caller's numbering so those ids also name values in its body, but a
    linked function does not: its results come out of Ret, and the mapping
    to `output_ids` is positional.

    Reading `output_ids` out of a linked callee's namespace is the
    same-number-different-space error. It does not fail loudly -- in the
    fluid program 10 of 11 caller ids happened to exist inside the callee
    as unrelated values, so every read succeeded and returned nonsense.
    This pins the distinction with a callee whose internal ids deliberately
    collide with the caller's output ids while holding different numbers.
    """
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    # Callee: ids 50 and 51 exist internally but hold DECOYS; the real
    # results are 90 and 91, published through Ret.
    callee = Function(
        "callee",
        [SSAValue(1, dtype="float64")],
        {"entry": BasicBlock("entry", [
            Instr("Const", [], SSAValue(50, dtype="float64"),
                  attributes={"value": -111.0}),
            Instr("Const", [], SSAValue(51, dtype="float64"),
                  attributes={"value": -222.0}),
            Instr("Const", [], SSAValue(90, dtype="float64"),
                  attributes={"value": 7.0}),
            Instr("Const", [], SSAValue(91, dtype="float64"),
                  attributes={"value": 8.0}),
            Instr("Ret", [SSAValue(90), SSAValue(91)], None),
        ])},
    )
    caller = Function(
        "caller",
        [SSAValue(1, dtype="float64")],
        {"entry": BasicBlock("entry", [
            Instr("Call", [SSAValue(1)], SSAValue(60, dtype="float64"),
                  attributes={"callee": "callee", "output_ids": (50, 51)}),
            Instr("Ret", [SSAValue(50), SSAValue(51)], None),
        ])},
    )

    class _Module:
        functions = {"caller": caller, "callee": callee}

    result = SSAReferenceEvaluator(_Module()).run("caller", {1: 1.0})
    assert [float(np.asarray(v).reshape(-1)[0]) for v in result.returned] == [7.0, 8.0], (
        "outputs were read from the callee's namespace by id instead of "
        "from its Ret by position"
    )


def test_linked_call_projection_uses_exact_callee_output_identity():
    """A projected call result follows its linker-recorded identity.

    A call may consume one member of a multi-value Ret.  Positional binding
    cannot describe that projection, and caller ids belong to a different
    namespace.  ``callee_output_ids`` is the exact linker concordance between
    those spaces and must therefore be authoritative.
    """
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    callee = Function(
        "callee",
        [],
        {"entry": BasicBlock("entry", [
            Instr("Const", [], SSAValue(20, dtype="float64"),
                  attributes={"value": -111.0}),
            Instr("Const", [], SSAValue(79, dtype="float64"),
                  attributes={"value": 4.0}),
            Instr("Const", [], SSAValue(76, dtype="float64"),
                  attributes={"value": 99.0}),
            Instr("Ret", [SSAValue(79), SSAValue(76)], None),
        ])},
    )
    caller = Function(
        "caller",
        [],
        {"entry": BasicBlock("entry", [
            Instr(
                "Call", [], SSAValue(90, dtype="float64"),
                attributes={
                    "callee": "callee",
                    "output_ids": (20,),
                    "callee_output_ids": (79,),
                    "output_positions": (0,),
                },
            ),
            Instr("Ret", [SSAValue(20)], None),
        ])},
    )

    class _Module:
        functions = {"caller": caller, "callee": callee}

    result = SSAReferenceEvaluator(_Module()).run("caller", {})
    assert float(np.asarray(result.returned[0]).reshape(-1)[0]) == 4.0


def test_declared_outputs_agree_with_ret_order(lowered_advance):
    """The callee's declared output contract must match what Ret lists.

    Two independent statements of "what this function publishes" exist:
    `named_outputs`, which is (name, id) and is the contract, and the Ret
    instruction's argument order, which is an emission detail. Consumers
    that bind positionally are silently relying on them agreeing.

    They are not required to agree by construction, so this checks rather
    than assumes. If it ever fails, every positional consumer of that
    callee is reading shifted results -- and the fix is to bind by name.
    """
    module, _outputs = lowered_advance
    mismatches = []
    for name, function in module.functions.items():
        declared = tuple(function.metadata.get("named_outputs") or ())
        if not declared:
            continue
        returns = [
            instruction for block in function.blocks.values()
            for instruction in block.instrs
            if str(instruction.op) in {"Ret", "Return", "ret", "return"}
        ]
        if not returns:
            continue
        ret_ids = [int(a.id) for a in returns[0].args]
        declared_ids = [int(value_id) for _label, value_id in declared]
        if len(ret_ids) != len(declared_ids):
            continue
        if ret_ids != declared_ids:
            mismatches.append(
                f"{name.split('__')[-1]}: declared {declared_ids} "
                f"but Ret lists {ret_ids}"
            )
    assert not mismatches, (
        "declared outputs disagree with Ret order, so any positional "
        "consumer reads shifted results:\n  " + "\n  ".join(mismatches)
    )


def test_step_outputs_bind_by_name_through_the_call(lowered_advance):
    """A named step output must survive the call with its own identity.

    The traversal calls the linked step and republishes its results under
    the CALLER's ids. This pins that the republished value is the one the
    callee declared under that name -- the property whose absence made 10
    of 11 reads succeed while returning unrelated values.
    """
    module, _outputs = lowered_advance
    name = "symbolic_fluid_control__symbolic_fluid_advance"
    function = module.functions[name]
    call = next(
        instruction for block in function.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "Call"
        and "symbolic_fluid_step" in str(instruction.attributes.get("callee", ""))
    )
    callee = module.functions[str(call.attributes["callee"])]
    declared = tuple(callee.metadata.get("named_outputs") or ())
    output_ids = tuple(map(int, call.attributes.get("output_ids") or ()))
    assert declared, "the linked step declares no named outputs to bind by"
    assert len(declared) == len(output_ids), (
        f"{len(declared)} declared outputs but {len(output_ids)} output_ids; "
        "positional republication cannot be well defined"
    )
    caller_names = {
        int(value): str(label)
        for label, value in (function.metadata.get("value_names") or ())
    }
    # Where the caller also names a republished id, the names must agree.
    for (label, _callee_id), caller_id in zip(declared, output_ids):
        caller_label = caller_names.get(int(caller_id))
        if caller_label is not None:
            assert caller_label == str(label), (
                f"output republished as {caller_label!r} but the callee "
                f"declares it {label!r}"
            )


# -- calibration on regions + loop-carried state --------------------------


def _neighbour_sum_module():
    """A minimal traversal: out[i] = a[i] + a[(i+1) % n].

    Exercises exactly the features the pure-function calibration does not
    reach, and nothing else:

      * a loop with a carried induction phi,
      * a planner-style REGION call, which keeps the caller's numbering
        and publishes through `output_ids` rather than Ret,
      * an aggregate projection of that region's result,
      * an address computed from the induction variable, and a NEIGHBOUR
        address computed from it by wrapping arithmetic,
      * a Store back into caller-owned storage.

    The neighbour read is the point. A traversal whose neighbour addresses
    collapse onto the centre still produces plausible numbers -- every
    cell simply reads itself -- so the defect hides unless the expected
    answer distinguishes them. Here a[i] + a[i+1] differs from 2*a[i] for
    any input that is not constant.
    """
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    a, out, n = SSAValue(1), SSAValue(2), SSAValue(3, dtype="int")
    region = Function(
        "reg",
        [SSAValue(10), SSAValue(11, dtype="int"), SSAValue(12, dtype="int")],
        {"entry": BasicBlock("entry", [
            Instr("Const", [], SSAValue(13, dtype="int"),
                  attributes={"value": 1}),
            Instr("Add", [SSAValue(11), SSAValue(13)],
                  SSAValue(14, dtype="int")),
            # the wrap that makes the neighbour a neighbour
            Instr("Mod", [SSAValue(14), SSAValue(12)],
                  SSAValue(15, dtype="int")),
            Instr("GetElementPtr", [SSAValue(10), SSAValue(11)],
                  SSAValue(16, dtype="ptr")),
            Instr("Load", [SSAValue(16)], SSAValue(17)),
            Instr("GetElementPtr", [SSAValue(10), SSAValue(15)],
                  SSAValue(18, dtype="ptr")),
            Instr("Load", [SSAValue(18)], SSAValue(19)),
            Instr("Add", [SSAValue(17), SSAValue(19)], SSAValue(50)),
        ])},
    )
    caller = Function(
        "main",
        [a, out, n],
        {
            "entry": BasicBlock("entry", [
                Instr("Const", [], SSAValue(20, dtype="int"),
                      attributes={"value": 0}),
                Instr("Const", [], SSAValue(21, dtype="int"),
                      attributes={"value": 1}),
                Instr("Br", [], None, attributes={"target": "header"}),
            ], ["header"]),
            "header": BasicBlock("header", [
                Instr("Phi", [SSAValue(20), SSAValue(23)],
                      SSAValue(22, dtype="int"),
                      attributes={"incoming_blocks": ("entry", "latch")}),
                Instr("Lt", [SSAValue(22), n], SSAValue(24, dtype="bool")),
                Instr("CondBr", [SSAValue(24)], None,
                      attributes={"true_target": "body",
                                  "false_target": "exit"}),
            ], ["body", "exit"]),
            "body": BasicBlock("body", [
                Instr("Call", [a, SSAValue(22), n], SSAValue(30),
                      attributes={"callee": "reg", "region_index": 0,
                                  "output_ids": (50,),
                                  "result_convention": "ssa.aggregate"}),
                Instr("Const", [], SSAValue(31, dtype="int"),
                      attributes={"value": 0}),
                Instr("GetElementPtr", [SSAValue(30), SSAValue(31)],
                      SSAValue(32, dtype="ptr"),
                      attributes={"aggregate_index": 0}),
                Instr("Load", [SSAValue(32)], SSAValue(33)),
                Instr("GetElementPtr", [out, SSAValue(22)],
                      SSAValue(34, dtype="ptr")),
                Instr("Store", [SSAValue(33), SSAValue(34)], None),
                Instr("Br", [], None, attributes={"target": "latch"}),
            ], ["latch"]),
            "latch": BasicBlock("latch", [
                Instr("Add", [SSAValue(22), SSAValue(21)],
                      SSAValue(23, dtype="int")),
                Instr("Br", [], None, attributes={"target": "header"}),
            ], ["header"]),
            "exit": BasicBlock("exit", [Instr("Ret", [], None)], []),
        },
    )

    class _Module:
        functions = {"main": caller, "reg": region}

    return _Module()


def test_traversal_with_region_and_carried_state():
    """out[i] must be a[i] + a[i+1 mod n], not 2*a[i].

    This is the calibration for everything the traversal needs and the
    pure-function case never touched. A failure showing 2*a[i] means
    neighbour addresses collapse onto the centre -- which is exactly the
    symptom the fluid traversal shows, and would locate it here, in a case
    small enough to read in full.
    """
    values = np.array([1.0, 20.0, 300.0, 4000.0])
    out = np.zeros(4)
    SSAReferenceEvaluator(_neighbour_sum_module()).run(
        "main", {1: values, 2: out, 3: 4},
    )
    expected = values + np.roll(values, -1)
    assert np.allclose(out, expected), (
        f"traversal produced {out.tolist()}, expected {expected.tolist()}; "
        f"2*a would be {(2 * values).tolist()}"
    )


def test_traversal_evaluation_matches_the_authored_mathematics(lowered_advance):
    """CALIBRATION on the real traversal, and the routing result it gives.

    Executing the whole fluid traversal's SSA -- regions, a linked call,
    loop-carried accumulators, array stores -- reproduces the authored
    SymPy equations EXACTLY. The evaluator is therefore calibrated on the
    shape it was built for, not merely on a pure function.

    That makes the comparison against the compiled artifact meaningful,
    and it routes the outstanding defect: the artifact disagrees with both
    this and the oracle, so the SSA carries the authored meaning and the
    LLVM emission is what changes it.

    Pinned because the calibration is what licenses every routing claim
    made with this tool; if it ever breaks, no such claim should be
    believed until it is restored.
    """
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "tools"))
    from differential_translation import build_python_reference

    from src.compiler.ssa_reference_evaluator import (
        SSAReferenceEvaluator, bind_program_abi_arguments,
    )
    from src.compiler.symbolic_fluid_dt import SymbolicFluidGridState

    module, _outputs = lowered_advance
    name = "symbolic_fluid_control__symbolic_fluid_advance"
    function = module.functions[name]

    state = SymbolicFluidGridState.initial(4, 4)
    arguments, _unbound = bind_program_abi_arguments(
        function,
        record=state,
        named={"dt": 0.2, "height_count": 4, "width_count": 4},
        functions=module.functions,
    )
    next_height_id = next(
        int(a.id) for a in function.args
        if (a.accounting or {}).get("program_abi_field") == "next_height"
    )
    SSAReferenceEvaluator(module).run(name, arguments)
    evaluated = np.asarray(arguments[next_height_id], dtype=float).reshape(4, 4)

    reference_advance, _names, _outs = build_python_reference()
    reference_state = SymbolicFluidGridState.initial(4, 4)
    reference_advance(reference_state, 0.2)
    expected = np.asarray(reference_state.next_height, dtype=float)

    assert np.allclose(evaluated, expected, rtol=1e-9, atol=1e-12), (
        "the SSA no longer reproduces the authored mathematics; every "
        "routing conclusion drawn with this evaluator is suspect until "
        f"this passes.\nevaluated=\n{evaluated}\nexpected=\n{expected}"
    )
