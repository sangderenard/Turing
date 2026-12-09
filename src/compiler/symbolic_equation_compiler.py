"""Compile named SymPy equations into one repository-SSA function.

The equations are the numerical authority.  This module only coordinates the
existing SymPy -> ProcessGraph translator and ProcessGraph -> SSA scheduler;
it does not evaluate, rewrite, or reimplement their right-hand sides.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import copy
import inspect
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import sympy

from .hierarchical_plan import is_predicate_operation
from .ir_identities import reduce_constant_exponent_pow
from .ssa_builder import process_graph_to_ssa_instrs
from .symbolic_process_graph import (
    ingest_sympy_expression,
    ingest_sympy_expressions,
    matrix_component_name,
)
from .external_functions import declared_external_functions
from .sympy_dual_ir_cache import SympyDualIRCache
from ..common.tensors.accelerator_backends.aot_checkpoint import callable_digest
from ..common.tensors.accelerator_backends.artifact_cache import implementation_digest
from ..transmogrifier.graph.graph_express2 import (
    ProcessGraph,
    SourceDefinition,
    resolve_source_definition,
)
from ..transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue


@dataclass(frozen=True, slots=True)
class SymbolicPublication:
    """Backend-neutral meaning assigned to one named symbolic result."""

    output: str
    semantic: str
    presentation: str = "field"
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class SymbolicEquationCompilation:
    """Inspectable checkpoints from authored equations to repository SSA."""

    equations: tuple[sympy.Equality, ...]
    process_graph: ProcessGraph
    instructions: tuple[Instr, ...]
    function: Function
    module: IRModule
    input_ids: Mapping[str, int]
    output_ids: Mapping[str, int]
    publications: tuple[SymbolicPublication, ...]
    cache_identity: str | None = None
    cache_hit: bool = False


def _numeric_constant(value: Any) -> Any:
    # ProcessGraph spells SymPy's singletons (One, Zero, NegativeOne) as
    # Python ints.  Left as ints, a node this module declares float64 kept
    # an integer payload, and a consumer that stores the constant into a
    # value slot (a Piecewise Select arm) stored ``i64 1`` and read it back
    # as the double 5e-324.  A predicate's bool is not a number here.
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, sympy.Integer):
        return float(value)
    if isinstance(value, sympy.Number):
        return float(value)
    return value


def _declares_integer(annotation: Any) -> bool:
    """True when a parameter annotation declares an integer and no float or
    tensor: ``dim: 'int'``, ``dim: 'int | tuple[int, ...] | None'``."""

    import ast

    if annotation is inspect.Parameter.empty:
        return False
    text = annotation if isinstance(annotation, str) else getattr(
        annotation, "__name__", str(annotation))
    try:
        names = {node.id for node in ast.walk(ast.parse(str(text), mode="eval"))
                 if isinstance(node, ast.Name)}
    except SyntaxError:
        return False
    return "int" in names and not names & {"float", "Any", "AbstractTensor", "object"}


def _operation_parameter_cell(operation: str, position: int) -> Any:
    """The book cell of operand ``position`` of tensor ``operation``'s
    declared parameter, or None when the operation declares none there.

    Read from the operation's DECLARED signature on ``AbstractTensor`` (the
    class the AbstractTensor stage calls) and posted as a
    ``tensor_operation_parameter`` row (NOVEL from the declaration): the
    parameter, its annotation and whether it declares an integer.  The
    operand position maps onto the signature by the call form the
    materializer spells (``TENSOR_CALL_FORMS``): a receiver call's operand 0
    is ``self``, the signature's first parameter, so operand ``position`` is
    parameter ``position`` either way."""

    from ..common.tensors.abstraction import AbstractTensor
    from .concordance_declarations import (
        DECLARED_SIGNATURE, INGESTION, TENSOR_OPERATION_PARAMETER,
        TensorParameterFact,
    )
    from .identity_concordance import Mode, Novel, current_identity_book
    from .ssa_python_materializer import TENSOR_CALL_FORMS

    if operation not in TENSOR_CALL_FORMS:
        return None
    try:
        signature = inspect.signature(getattr(AbstractTensor, operation))
    except (TypeError, ValueError, AttributeError):
        return None
    parameters = [
        parameter for parameter in signature.parameters.values()
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)]
    if position >= len(parameters):
        return None
    parameter = parameters[position]
    annotation = (
        "" if parameter.annotation is inspect.Parameter.empty
        else str(parameter.annotation))
    return current_identity_book().post(
        TENSOR_OPERATION_PARAMETER, (str(operation), int(position)),
        TensorParameterFact(parameter.name, annotation,
                            _declares_integer(parameter.annotation)),
        stage=INGESTION, provenance=Novel(DECLARED_SIGNATURE, ()),
        mode=Mode.CONCORD,
    )


def _tensor_operation_signatures() -> tuple[tuple[str, str], ...]:
    """Every catalogued tensor operation's declared signature, as text."""

    from ..common.tensors.abstraction import AbstractTensor
    from .ssa_python_materializer import TENSOR_CALL_FORMS

    rows = []
    for operation in sorted(TENSOR_CALL_FORMS):
        try:
            rows.append((operation, str(inspect.signature(getattr(AbstractTensor, operation)))))
        except (TypeError, ValueError, AttributeError):
            rows.append((operation, ""))
    return tuple(rows)


def _post_constant_roles(graph: Any) -> dict[int, Any]:
    """Post each constant node's role and return the rows by node.

    aa5f1aac made every plain-int constant a float64 value (a Piecewise arm
    ``1`` stored as ``i64 1`` read back as 5e-324).  A constant is a number
    there because its consumer reads a value.  The quadrature's axis
    constants (``unsqueeze(-1)``, ``sum(0)``) are read by consumers whose
    declared parameter is an integer; floatified they became
    ``unsqueeze(-1.0)`` and the AbstractTensor stage raised.

    The decision is a ``constant_role`` row: ``structural`` (int64) when
    every use is at a parameter its operation declares an integer, else
    ``numeric`` (float64).  It is DERIVED from the constant's
    ``ingestion_value`` cell, every consumer's cell and the declared
    parameter cell of every use that has one; the caller reads the dtype
    back from the row.  Never the value, never a name."""

    from .concordance_declarations import (
        CONSTANT_ROLE, INGESTION, INGESTION_VALUE, ConstantRoleFact,
    )
    from .identity_concordance import Derived, Mode, current_identity_book

    book = current_identity_book()
    scope = graph.G.graph.get("ingestion_value_scope")
    if scope is None:
        raise RuntimeError("constant roles need the ingestion's value scope")
    scope = tuple(scope)
    rows: dict[int, Any] = {}
    for node_id, data in graph.G.nodes(data=True):
        if str(data.get("type") or data.get("op") or "").casefold() not in {
                "const", "constant"}:
            continue
        constant_cell = book.latest_ref(INGESTION_VALUE, (scope, int(node_id)))
        if constant_cell is None:
            raise RuntimeError(f"constant node {node_id} has no ingestion_value row")
        sources = [constant_cell]
        uses = []
        for consumer in graph.G.successors(node_id):
            consumer_data = graph.G.nodes[consumer]
            consumer_cell = book.latest_ref(INGESTION_VALUE, (scope, int(consumer)))
            if consumer_cell is not None:
                sources.append(consumer_cell)
            operation = (consumer_data.get("attributes") or {}).get("tensor_operation")
            for parent, role in consumer_data.get("parents") or ():
                if int(parent) != int(node_id):
                    continue
                position = (int(str(role).split(":", 1)[1])
                            if str(role).startswith("arg:") else None)
                parameter_cell = (
                    _operation_parameter_cell(str(operation), position)
                    if operation and position is not None else None)
                if parameter_cell is not None:
                    sources.append(parameter_cell)
                uses.append(
                    parameter_cell is not None
                    and book.page(parameter_cell.page).latest(parameter_cell.row).integer)
        structural = bool(uses) and all(uses)
        fact = ConstantRoleFact(
            "structural" if structural else "numeric",
            "int64" if structural else "float64")
        book.post(
            CONSTANT_ROLE, (scope, int(node_id)), fact, stage=INGESTION,
            provenance=Derived(tuple(dict.fromkeys(sources))), mode=Mode.CONCORD,
        )
        rows[int(node_id)] = book.page(CONSTANT_ROLE).latest((scope, int(node_id)))
    return rows


@dataclass(frozen=True, slots=True)
class SymbolicOutputDeclaration:
    """One declared output of an authored equation set.

    ``component`` is the element index of a matrix-valued equation (``()``
    for a scalar one).  ``form`` is ``"assignment"`` when the lhs is a
    declared name (a Symbol, or an element of a MatrixSymbol) and the output
    is the rhs, or ``"residual"`` when the lhs is any other expression and
    the output is ``lhs - rhs`` (the lane's linear-system convention; zero
    where the equation holds).
    """

    name: str
    equation_index: int
    component: tuple[int, ...]
    form: str
    expression: sympy.Basic


def _is_matrix(value: Any) -> bool:
    return isinstance(value, (sympy.MatrixBase, sympy.MatrixExpr))


def _scalar_output(
    lhs: sympy.Basic, rhs: sympy.Basic, unnamed: str,
    equation_index: int, component: tuple[int, ...],
) -> SymbolicOutputDeclaration:
    from sympy.matrices.expressions.matexpr import MatrixElement


    if isinstance(lhs, sympy.Symbol):
        return SymbolicOutputDeclaration(
            str(lhs), equation_index, component, "assignment", rhs)
    if (
        isinstance(lhs, MatrixElement)
        and isinstance(lhs.args[0], sympy.MatrixSymbol)
        and all(getattr(item, "is_Integer", False) for item in lhs.args[1:])
    ):
        return SymbolicOutputDeclaration(
            matrix_component_name(
                lhs.args[0].name, tuple(int(item) for item in lhs.args[1:])),
            equation_index, component, "assignment", rhs)
    # As written: the residual is the two authored sides, unevaluated.
    residual = sympy.Add(
        lhs, sympy.Mul(sympy.Integer(-1), rhs, evaluate=False), evaluate=False)
    return SymbolicOutputDeclaration(
        unnamed, equation_index, component, "residual", residual)


def declared_symbolic_outputs(
    equations: Sequence[sympy.Equality], name: str,
) -> tuple[SymbolicOutputDeclaration, ...]:
    """The outputs an authored equation set declares, in authored order.

    A scalar equation declares one output; a matrix-valued equation (lhs a
    Matrix, MatrixSymbol or matrix expression, rhs of the same shape)
    declares one output per component, row-major.  An output whose lhs is
    not a declared name is named from the equation: a MatrixSymbol lhs names
    its components ``matrix_component_name(M, (i, j))``; any other equation
    is named ``<name>_<equation index>`` and its components
    ``<name>_<equation index>_<i>_<j>``.
    """


    declarations: list[SymbolicOutputDeclaration] = []
    for index, equation in enumerate(equations):
        if not isinstance(equation, sympy.Equality):
            raise TypeError(f"expected a SymPy Equality, got {equation!r}")
        lhs, rhs = equation.lhs, equation.rhs
        unnamed = f"{name}_{index}"
        if _is_matrix(lhs) or _is_matrix(rhs):
            if not (_is_matrix(lhs) and _is_matrix(rhs)):
                raise TypeError(
                    "a matrix-valued equation needs a matrix on both sides: "
                    f"{equation!r}")
            if tuple(lhs.shape) != tuple(rhs.shape):
                raise TypeError(
                    f"equation sides differ in shape {tuple(lhs.shape)} vs "
                    f"{tuple(rhs.shape)}: {equation!r}")
            rows, columns = (int(extent) for extent in lhs.shape)
            base = lhs.name if isinstance(lhs, sympy.MatrixSymbol) else unnamed
            for row in range(rows):
                for column in range(columns):
                    component = (row, column)
                    declarations.append(_scalar_output(
                        lhs[row, column], rhs[row, column],
                        matrix_component_name(base, component),
                        index, component,
                    ))
            continue
        declarations.append(_scalar_output(lhs, rhs, unnamed, index, ()))
    return tuple(declarations)


def _compile_sympy_equations_uncached(
    equations: Sequence[sympy.Equality],
    *,
    name: str = "symbolic_equation_step",
    schedule: str = "asap",
    publications: Sequence[SymbolicPublication] = (),
    dtype: str = "float64",
    external_derivatives: Mapping[Any, Any] | None = None,
) -> SymbolicEquationCompilation:
    """Lower simultaneous named SymPy equations into repository SSA.

    Each equation declares its outputs (``declared_symbolic_outputs``): a
    Symbol lhs names one result, a matrix-valued equation one result per
    component, and an lhs that is not a declared name contributes its
    residual.  Every output expression is compiled verbatim through the
    canonical SymPy ProcessGraph importer.  Output names are not permitted
    as right-hand-side inputs: one invocation is a simultaneous state
    transition, and recurrence belongs to the caller that feeds the returned
    state into the next invocation.
    """

    authored = tuple(equations)
    if not authored:
        raise ValueError("symbolic equation program requires equations")
    declarations = declared_symbolic_outputs(authored, name)
    output_names = tuple(row.name for row in declarations)
    if len(output_names) != len(set(output_names)):
        raise ValueError("symbolic equation output names must be unique")
    output_symbols = frozenset(
        equation.lhs for equation in authored
        if isinstance(equation.lhs, sympy.Symbol)
    )
    recursive = {
        str(symbol)
        for row in declarations if row.form == "assignment"
        for symbol in row.expression.free_symbols & output_symbols
    }
    if recursive:
        raise ValueError(
            "simultaneous next-state outputs cannot be RHS inputs: "
            + ", ".join(sorted(recursive))
        )

    publication_rows = tuple(publications)
    unknown_publications = {
        row.output for row in publication_rows
    } - set(output_names)
    if unknown_publications:
        raise ValueError(
            "publications name unknown symbolic outputs: "
            + ", ".join(sorted(unknown_publications))
        )

    if dtype not in {"float32", "float64"}:
        raise ValueError("symbolic equation dtype must be float32 or float64")
    graph = ProcessGraph(materialize_memory=False, source_language="sympy")
    # Each external's declared derivative external (the host's, e.g. the
    # craft's velocity for its position): the ingestion's Derivative branch
    # resolves a derivative of an external to it (``external_functions``).
    derivatives = dict(external_derivatives or {})
    graph.G.graph["external_derivatives"] = derivatives
    # The law's equations and declared outputs are on the book before the
    # graph exists, so every ingested node derives from its equation's output
    # cell (the same rows ``_post_symbolic_outputs`` posts per call).
    output_cells = _post_symbolic_program(
        name,
        tuple(sympy.srepr(equation) for equation in authored),
        authored,
        tuple(
            (row.name, row.equation_index, row.component, row.form)
            for row in declarations
        ),
        derivatives,
    )
    # The host's derivative declarations as book cells: a resolved
    # Derivative's ``symbolic_transform`` row derives from them.
    from .concordance_declarations import EXTERNAL_DERIVATIVE
    from .identity_concordance import current_identity_book

    program_key = _symbolic_program_key(
        name, tuple(sympy.srepr(equation) for equation in authored))
    graph.G.graph["external_derivative_cells"] = {
        str(function.__name__): cell
        for function in derivatives
        for cell in (current_identity_book().latest_ref(
            EXTERNAL_DERIVATIVE, (program_key, str(function.__name__))),)
        if cell is not None}
    roots = ingest_sympy_expressions(
        graph,
        tuple(row.expression for row in declarations),
        output_names=output_names,
        strict=True,
        expression_sources=tuple(output_cells[row.name] for row in declarations),
    )
    # Input columns are declared by the importer (a Symbol by its name, an
    # element of a MatrixSymbol by ``matrix_component_name``).  Two inputs
    # spelled alike, or an input spelled like an output, would be one column
    # standing for two values: refuse rather than let the spelling decide.
    input_columns: dict[str, sympy.Basic] = {}
    for _node_id, data in graph.G.nodes(data=True):
        if data.get("op") not in {"input", "Input", "Symbol"}:
            continue
        column = str((data.get("attributes") or {}).get("binding_name"))
        value = data.get("expr_obj")
        incumbent = input_columns.setdefault(column, value)
        if incumbent != value:
            raise ValueError(
                f"symbolic input column {column!r} is declared by both "
                f"{incumbent!r} and {value!r}")
    recursive_columns = set(input_columns) & set(output_names)
    if recursive_columns:
        raise ValueError(
            "simultaneous next-state outputs cannot be RHS inputs: "
            + ", ".join(sorted(recursive_columns))
        )
    matrix_element_inputs = tuple(sorted(
        (
            str(attributes["binding_name"]),
            str(attributes["matrix_symbol"]),
            tuple(attributes["matrix_shape"]),
            tuple(attributes["matrix_index"]),
        )
        for _node_id, data in graph.G.nodes(data=True)
        if data.get("op") in {"input", "Input", "Symbol"}
        for attributes in ((data.get("attributes") or {}),)
        if "matrix_symbol" in attributes
    ))
    # These equations are a floating physical model.  SymPy retains exact
    # integer/rational literals in the authored form, while the compiled ABI
    # consistently carries scalar f64 values across all native targets.
    # A structural constant (an axis, a count) keeps its integer: the
    # ``constant_role`` row (``_post_constant_roles``) decides.
    # keeps its integer.
    constant_roles = _post_constant_roles(graph)
    # Every value's ``law_value_axes`` row, in operand order: whether a
    # declared reduction axis (a Sum/Integral ``tensor_operation``) is among
    # its causes, derived through the book's operand rows.
    import networkx as nx

    from .concorded_literals import literal as concorded_literal
    from .symbolic_process_graph import (
        declared_tensor_operation, law_value_axis_free, post_law_value_axes,
        resident_identity_nodes,
    )

    resident = resident_identity_nodes(graph)
    for _node_id in nx.topological_sort(graph.G):
        post_law_value_axes(graph, int(_node_id), resident)
    # Truth values of the law, read from the graph in operand order: a
    # predicate's result, a Boolean literal, and a Select whose two arms are
    # both truth values.  Program: engine_toy.probe_insert.GROUND_LEAD, whose
    # ``settled`` is Piecewise((~short, near), (slow*dt <= -1, far),
    # (False, True)).  Wrong records: the literal ``False`` (a ``const``
    # whose payload is Python ``bool``) and the Select choosing between it
    # and the comparison were both stamped the law's float64.  A precision
    # section then promoted that float64 ``False`` with ``Precision.of``,
    # and ``AbstractTensor.where(mask, comparison, wide False)`` returned a
    # tensor of Precision objects, refused by ``plan_precision``'s capture.
    # Rule: a value is bool when the graph says it is truth; every other
    # value keeps the law's dtype.
    truth: set[int] = set()
    for _node_id in nx.topological_sort(graph.G):
        data = graph.G.nodes[_node_id]
        spelling = str(data.get("op") or data.get("type") or "")
        arms = {str(role): int(parent) for parent, role in (data.get("parents") or ())}
        if (
            is_predicate_operation(spelling)
            or (spelling.casefold() in {"const", "constant"}
                and isinstance(data.get("constant"), bool))
            or (spelling.casefold() == "select"
                and {"if_true", "if_false"} <= set(arms)
                and arms["if_true"] in truth and arms["if_false"] in truth)
        ):
            truth.add(int(_node_id))
    for _node_id, data in graph.G.nodes(data=True):
        # A relation's result is not a value of the model, it is a
        # predicate, and blanket float64 erased that. The backend cannot
        # recover it either: `Lt` emits `fcmp`, which yields i1 whatever
        # the SSA declared, so the value disagreed with its own rendering
        # and the first consumer of it -- a Piecewise select -- failed
        # verification. Declaring it here fixes every target at once.
        data["tensor"] = {
            "dtype": "bool" if int(_node_id) in truth else dtype,
            "shape": (),
        }
        # Program: tests/test_graph_function_splicing.py (finite sum,
        # integral, zeta series).  Wrong record: a declared Sum/Integral's
        # reduction axis -- ``arange(count)``, the quadrature rule's
        # ``get_tensor`` and their ``unsqueeze`` placements, which
        # ``symbolic_process_graph`` builds through ``ingest.op`` and
        # declares ``tensor_operation`` -- was stamped ``shape: ()`` with
        # the law's values.  ``arange`` of a runtime count was posted a
        # scalar, its placement a ``(1,)`` span, and the body evaluated over
        # it had no physical span result.  Rule: the scalar shape is stamped
        # only on a value whose ``law_value_axes`` row says no axis is among
        # its causes; a declared tensor operation states its result through
        # its operator law; a literal payload of the lowering (the rule's
        # node and weight tuples) has the extents of its own concorded value.
        if (
            declared_tensor_operation(graph, int(_node_id)) is not None
            or not law_value_axis_free(graph, int(_node_id))
        ):
            if declared_tensor_operation(graph, int(_node_id)) is not None:
                # Its operator law states element class too: the arange over
                # an int64 count is int64 (its ``ssa_value`` row took this
                # stamp's float64, with no physical storage).
                data["tensor"].pop("dtype", None)
            del data["tensor"]["shape"]
            if str(data.get("type") or data.get("op") or "").casefold() in {
                "const", "constant",
            }:
                import numpy

                payload, _cells = concorded_literal(graph, int(_node_id))
                data["tensor"]["shape"] = tuple(
                    int(extent) for extent in numpy.shape(payload))
        role = constant_roles.get(int(_node_id))
        if role is not None and role.role == "structural":
            # read from the row; the attribute cites it
            data["tensor"]["dtype"] = role.dtype
            data.setdefault("attributes", {})["structural_constant"] = True
            data["attributes"]["constant_role_row"] = int(_node_id)
        elif str(data.get("type") or data.get("op") or "").casefold() in {
            "const", "constant",
        }:
            attributes = data.setdefault("attributes", {})
            if "value" in attributes:
                attributes["value"] = _numeric_constant(attributes["value"])
            if "constant" in attributes:
                attributes["constant"] = _numeric_constant(
                    attributes["constant"]
                )
            if "constant" in data:
                data["constant"] = _numeric_constant(data["constant"])
        if data.get("op") in {"input", "Input", "Symbol"}:
            data["type"] = "Input"
            data["op"] = "input"
            data.setdefault("attributes", {})["binding_kind"] = "parameter"

    # A Derivative SymPy could not take is a ``graph_reverse`` socket until
    # now: every node has its descriptor, so the canonical graph reverse can
    # be taken and spliced in.  A socket that was an output is replaced in
    # the graph's roots, which are re-read here.
    from .symbolic_process_graph import resolve_graph_reverse_sockets

    if resolve_graph_reverse_sockets(graph):
        roots = tuple(graph.roots)

    symbolic_inputs = sorted(
        (
            str(data.get("attributes", {}).get("binding_name")),
            int(node_id),
        )
        for node_id, data in graph.G.nodes(data=True)
        if data.get("op") == "input"
    )
    graph.G.graph.update(
        function_name=name,
        function_parameters=tuple(row[0] for row in symbolic_inputs),
        positional_parameters=tuple(row[0] for row in symbolic_inputs),
        keyword_only_parameters=(),
        parameter_defaults={},
        # SymPy nodes still own INGESTION_VALUE identities. Only canonical
        # relabeling may claim canonical_value_ids and a lexical read scope.
        # Scheduling synthesizes output Stores from these ingestion cells.
        identity_table={
            **{input_name: (node_id,) for input_name, node_id in symbolic_inputs},
            **{output_name: (int(root),) for output_name, root in zip(output_names, roots)},
        },
        symbolic_equations=tuple(sympy.srepr(eq) for eq in authored),
    )

    # Scheduling may install storage nodes.  Retain the pre-schedule graph as
    # the authored function body that other front ends link through the shared
    # FunctionTable, and schedule an independent copy into repository SSA.
    authored_graph = graph
    scheduled = tuple(
        process_graph_to_ssa_instrs(copy.deepcopy(graph), schedule=schedule)
    )
    if dtype == "float32":
        # The scheduler historically spells exact numeric constants as f64
        # even when their graph node carries an explicit f32 contract.  A
        # symbolic WebGPU program needs one consistent storage dtype, so
        # preserve predicates and narrow only those residual numeric values.
        for instruction in scheduled:
            for value in (*instruction.args, instruction.res):
                if value is not None and value.dtype in {None, "float64"}:
                    value.dtype = "float32"
    input_instructions = {
        int(instruction.res.id): instruction
        for instruction in scheduled
        if instruction.op in {"input", "Input", "Symbol"}
    }
    input_rows = sorted(
        (
            str(instruction.attributes.get("binding_name")),
            value_id,
            instruction,
        )
        for value_id, instruction in input_instructions.items()
    )
    function_args = [instruction.res for _name, _id, instruction in input_rows]
    body: list[Instr] = []
    for instruction in scheduled:
        if instruction.op in {"input", "Input", "Symbol"}:
            continue
        if str(instruction.op).startswith("Store["):
            continue
        if instruction.op in {"const", "Constant"}:
            attributes = dict(instruction.attributes)
            payload = attributes.get("constant", attributes.get("value"))
            attributes["constant"] = (
                payload if attributes.get("structural_constant")
                else _numeric_constant(payload))
            instruction = Instr(
                "Const", list(instruction.args), instruction.res,
                arg_roles=list(instruction.arg_roles),
                attributes=attributes,
                source_span=instruction.source_span,
            )
        # SymPy function nodes arrive through ProcessGraph as direct calls
        # (for example ``callee='acos'``).  Late native backends intentionally
        # consume the canonical tensor primitive ABI rather than linking an
        # arbitrary source-language function name.  Preserve the operation in
        # metadata and route it through that ABI so symbolic arc/contact math
        # can lower to C, LLVM, and the other tensor targets uniformly.
        if instruction.op in {"Call", "call"}:
            callee = str(instruction.attributes.get("callee") or "")
            if tuple(getattr(instruction.res, "shape", ()) or ()) and callee in {
                "acos", "acosh", "asin", "asinh", "atan", "atanh",
                "cos", "cosh", "exp", "log", "sin", "sinh", "sqrt",
                "tan", "tanh",
            }:
                attributes = dict(instruction.attributes)
                attributes["callee"] = "unary_double"
                attributes["tensor_operation"] = callee
                instruction = Instr(
                    "Call", list(instruction.args), instruction.res,
                    arg_roles=list(instruction.arg_roles),
                    attributes=attributes,
                    source_span=instruction.source_span,
                )
        body.append(instruction)
    if dtype == "float32":
        for instruction in body:
            for value in (*instruction.args, instruction.res):
                if value is not None and value.dtype in {None, "float64"}:
                    value.dtype = "float32"
    output_values = [SSAValue(int(root), dtype) for root in roots]
    body.append(Instr("Ret", output_values, None))
    function = Function(
        name,
        function_args,
        {"entry": BasicBlock("entry", body)},
        metadata={
            "argument_names": tuple(row[0] for row in input_rows),
            "output_names": output_names,
            "parameter_names": tuple(
                (row[0], int(row[2].res.id)) for row in input_rows
            ),
            "named_outputs": tuple(
                (output_name, int(root))
                for output_name, root in zip(output_names, roots)
            ),
            "symbolic_equations": tuple(sympy.srepr(eq) for eq in authored),
            # (output, equation index, component index, form) per output,
            # in output order; posted on the book by compile_sympy_equations.
            "symbolic_outputs": tuple(
                (row.name, row.equation_index, row.component, row.form)
                for row in declarations
            ),
            # (column, MatrixSymbol, shape, element index) per input column
            # that is an element of a MatrixSymbol.
            "matrix_element_inputs": matrix_element_inputs,
            # (name, arity) per undefined Function the outputs apply: each is
            # a declared external the host supplies at runtime
            # (``external_functions``).
            # Read from the ingested graph: a derivative of an external
            # calls its declared derivative external.
            "external_functions": tuple(sorted({
                (str(attributes["external_function"]), len(data.get("parents") or ()))
                for _node_id, data in authored_graph.G.nodes(data=True)
                for attributes in ((data.get("attributes") or {}),)
                if attributes.get("external_function")})),
            "external_derivatives": tuple(sorted(
                (str(function.__name__), str(derivative.__name__))
                for function, derivative in derivatives.items())),
            "symbolic_source": "sympy",
            "symbolic_dtype": dtype,
            "publications": tuple(
                {
                    "output": row.output,
                    "semantic": row.semantic,
                    "presentation": row.presentation,
                    "unit": row.unit,
                }
                for row in publication_rows
            ),
        },
    )
    module = IRModule({name: function})
    # The cached reciprocal constant and later signal-core limbs must share
    # the book that minted their SSA ids. A cache hit without this owner
    # restarted minting at 1000000000 and defined that value twice.
    module.metadata["identity_book"] = current_identity_book()
    # The direct symbolic route keeps the scheduler's graph IDs.  It must
    # publish their SSA identities at this producer, just like the control
    # and JavaScript lowerings.  Previously even x + 1 reached C emission
    # with input id 1 on INGESTION_VALUE but absent from SSA_VALUE, so the
    # emitter correctly refused the function header.  Cite the exact graph
    # cells here; do not infer origins or weaken the emitter's source check.
    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        CONTROL_SSA, FUNCTION_OUTPUT, FUNCTION_PARAMETER, SSA_BLOCK,
        SSA_VALUE, SSABlockKind, SSAValueFact, SSAValueOrigin,
    )
    from .identity_concordance import Derived, Mode

    book = current_identity_book()
    cells = {}
    for value in (*function.args, *(item.res for item in body if item.res is not None)):
        cells[int(value.id)] = book.post(
            SSA_VALUE, (name, int(value.id)),
            SSAValueFact(value.dtype, tuple(value.shape or ()),
                         SSAValueOrigin.ADOPTED_GRAPH_ID),
            stage=CONTROL_SSA,
            provenance=Derived((node_identity_cell(authored_graph, int(value.id), book=book),)),
            mode=Mode.CONCORD,
        )
    for parameter, value_id in function.metadata["parameter_names"]:
        book.post(FUNCTION_PARAMETER, (name, parameter), value_id,
                  stage=CONTROL_SSA, provenance=Derived((cells[value_id],)),
                  mode=Mode.CONCORD)
    for slot, value in enumerate(output_values):
        book.post(FUNCTION_OUTPUT, (name, slot), (None, int(value.id)),
                  stage=CONTROL_SSA, provenance=Derived((cells[int(value.id)],)),
                  mode=Mode.CONCORD)
    book.post(SSA_BLOCK, (name, name, "entry"), SSABlockKind.ENTRY,
              stage=CONTROL_SSA,
              provenance=Derived(tuple(cells[int(value.id)] for value in output_values)),
              mode=Mode.CONCORD)
    # The same contract-governed identity pass the whole-program path runs at
    # finalization; without it the direct scalar lanes would receive raw Pow
    # and each backend's private spelling table would become a second,
    # unaudited policy.
    reduce_constant_exponent_pow(module.functions)
    if dtype == "float32":
        for current in module.functions.values():
            for block in current.blocks.values():
                for instruction in block.instrs:
                    for value in (*instruction.args, instruction.res):
                        if value is not None and value.dtype in {None, "float64"}:
                            value.dtype = "float32"
    return SymbolicEquationCompilation(
        equations=authored,
        process_graph=authored_graph,
        instructions=tuple(function.blocks["entry"].instrs),
        function=function,
        module=module,
        input_ids={row[0]: row[1] for row in input_rows},
        output_ids=dict(zip(output_names, roots)),
        publications=publication_rows,
    )


def _publication_record(publication: SymbolicPublication) -> Mapping[str, Any]:
    return {
        "output": publication.output,
        "semantic": publication.semantic,
        "presentation": publication.presentation,
        "unit": publication.unit,
    }


def compile_sympy_equations(
    equations: Sequence[sympy.Equality],
    *,
    name: str = "symbolic_equation_step",
    schedule: str = "asap",
    publications: Sequence[SymbolicPublication] = (),
    dtype: str = "float64",
    external_derivatives: Mapping[Any, Any] | None = None,
) -> SymbolicEquationCompilation:
    """Lower equations once, then reuse their persistent repository dual IR.

    ``external_derivatives`` maps an undefined Function (an external the host
    supplies) to the undefined Function the host declares as its derivative
    (``{r1: v1, v1: a1}``): a Derivative of the external compiles as a call
    to that external.  A Derivative of an external with none declared is
    refused by name.

    The cache identity contains the canonical symbolic structure, ordered live
    parameter ABI (inherent in the equations), publications, dtype, scheduling
    policy, interpreter/SymPy serialization versions, and the lowering
    implementation digest.  Runtime parameter values remain outside the key
    unless a caller intentionally specializes them into the equations.
    """

    authored = tuple(equations)
    publication_rows = tuple(publications)
    # One compiled program is one book, from these symbolic rows through to
    # emission (``symbolic_program_book``; ``piece_from_law`` lowers on it).
    symbolic_program_book(
        str(name), tuple(sympy.srepr(equation) for equation in authored))
    implementation = _pipeline_implementation()
    record = {
        "name": str(name),
        "schedule": str(schedule),
        "dtype": str(dtype),
        "equations": tuple(sympy.srepr(equation) for equation in authored),
        "publications": tuple(
            _publication_record(publication) for publication in publication_rows
        ),
        "python_cache_tag": sys.implementation.cache_tag,
        "sympy_version": sympy.__version__,
        # The structural-constant decision reads the declared signatures of
        # the AbstractTensor operations (``_structural_operand``); a changed
        # declaration must not be served a stale constant.
        "tensor_operation_signatures": _tensor_operation_signatures(),
        "external_derivatives": tuple(sorted(
            (sympy.srepr(function), sympy.srepr(derivative))
            for function, derivative in dict(external_derivatives or {}).items())),
    }
    cached = SympyDualIRCache(implementation).dual_ir(
        record,
        lambda: _compile_sympy_equations_uncached(
            authored,
            name=name,
            schedule=schedule,
            publications=publication_rows,
            dtype=dtype,
            external_derivatives=external_derivatives,
        ),
    )
    if not isinstance(cached.value, SymbolicEquationCompilation):
        # A locally corrupted or obsolete payload must never cross the public
        # compiler boundary. Recompute with caching disabled for this call.
        value = _compile_sympy_equations_uncached(
            authored,
            name=name,
            schedule=schedule,
            publications=publication_rows,
            dtype=dtype,
            external_derivatives=external_derivatives,
        )
        value = replace(value, cache_identity=cached.identity, cache_hit=False)
    else:
        value = replace(
            cached.value,
            cache_identity=cached.identity,
            cache_hit=cached.hit,
        )
    _post_symbolic_outputs(value, name)
    value.process_graph.G.graph["symbolic_compilation_recipe"] = {
        "equations": authored,
        "name": str(name),
        "schedule": str(schedule),
        "publications": publication_rows,
        "dtype": str(dtype),
        "external_derivatives": dict(external_derivatives or {}),
        "node_count": len(value.process_graph.G),
        "edge_count": value.process_graph.G.number_of_edges(),
    }
    return value


def rebuild_symbolic_process_graph_in_current_book(graph: ProcessGraph) -> ProcessGraph:
    """Re-ingest an unmodified symbolic function into the active book.

    A linked graph may have been obtained from the persistent dual-IR cache or
    compiled before the enclosing source compiler opened its identity book.
    Its graph nodes therefore cannot reuse the old book's minted ingestion
    scope.  Replaying the retained authored equations through the same
    compiler is the exact source-to-graph operation and mints this book's own
    node identities.  A graph whose topology was subsequently edited is
    refused here: replaying only its original equations would discard those
    edits.
    """

    recipe = graph.G.graph.get("symbolic_compilation_recipe")
    if not isinstance(recipe, Mapping):
        return graph
    from .concordance_declarations import INGESTION_VALUE
    from .identity_concordance import current_identity_book

    scope = graph.G.graph.get("ingestion_value_scope")
    if scope is not None and all(
        current_identity_book().latest_ref(
            INGESTION_VALUE, (tuple(scope), int(node_id)),
        ) is not None
        for node_id in graph.G
    ):
        return graph
    if (
        len(graph.G) != int(recipe["node_count"])
        or graph.G.number_of_edges() != int(recipe["edge_count"])
    ):
        raise ValueError(
            "linked symbolic ProcessGraph topology changed after compilation; "
            "its authored graph edits need their own portable source recipe"
        )
    rebuilt = _compile_sympy_equations_uncached(
        tuple(recipe["equations"]),
        name=str(recipe["name"]),
        schedule=str(recipe["schedule"]),
        publications=tuple(recipe["publications"]),
        dtype=str(recipe["dtype"]),
        external_derivatives=dict(recipe["external_derivatives"]),
    )
    _post_symbolic_outputs(rebuilt, str(recipe["name"]))
    # The recorded socket bindings are part of the authored graph: rebuild
    # each body in this book and bind it again, in the order first bound.
    from .dual_ir_math import rebuild_math_program_graph
    from .process_graph_function_linking import bind_process_graph_function_sockets

    for socket in tuple(recipe.get("socket_bindings") or ()):
        bind_process_graph_function_sockets(
            rebuilt.process_graph,
            {socket["function"]: rebuild_math_program_graph(socket["body"])},
        )
    if (
        len(rebuilt.process_graph.G) != int(recipe["node_count"])
        or rebuilt.process_graph.G.number_of_edges() != int(recipe["edge_count"])
    ):
        raise ValueError(
            "replaying a linked symbolic ProcessGraph's recipe did not reproduce "
            "its recorded topology"
        )
    rebuilt.process_graph.G.graph["symbolic_compilation_recipe"] = dict(recipe)

    # Some callers narrow only the public boundary of the compiled law (for
    # example removing parameter-echo outputs).  Node identities are stable
    # under the exact replay, so retain those declared surface selections.
    for key in (
        "function_parameters",
        "positional_parameters",
        "keyword_only_parameters",
        "function_outputs",
        "deployment_outputs",
        "identity_table",
    ):
        if key in graph.G.graph:
            rebuilt.process_graph.G.graph[key] = copy.deepcopy(graph.G.graph[key])
    rebuilt.process_graph.roots = list(graph.roots)
    return rebuilt.process_graph


def symbolic_program_scope(
    compilation: SymbolicEquationCompilation, name: str,
) -> tuple[str, str]:
    """The book scope of one compiled set: (law name, digest of its
    authored equations), the ``program`` field of ``symbolic_equation`` and
    ``symbolic_equation_output`` rows."""

    reprs = tuple(compilation.function.metadata.get("symbolic_equations") or ())
    return _symbolic_program_key(name, reprs)


def symbolic_program_book(name: str, reprs: Sequence[str]) -> Any:
    """The one book of the symbolic program (``name``, ``reprs``): its
    symbolic rows, its external leaves' lowerings, its law lowering and its
    emission all post here (2026-10-03, coordinator: one compiled program is
    one book).

    The active book is this program's book when it was opened for this
    program, or when it is an enclosing compile's book (a program compiled
    inside another compile is part of it).  Otherwise -- no book, the
    DETACHED default (never resumed: the ``emission_concordance.
    emission_book`` rule), a standalone reverse compile's book, or another
    symbolic program's -- a fresh book is opened, marked with the program,
    and left current for the lowering the caller runs next, as a standalone
    reverse acquisition leaves its book (``process_graph_autograd``).  Two
    programs never share a book."""

    from .identity_concordance import _ACTIVE_IDENTITY_BOOK, begin_identity_book

    program = _symbolic_program_key(name, reprs)
    current = _ACTIVE_IDENTITY_BOOK.get()
    if (
        current is not None
        and not getattr(current, "detached", False)
        and not getattr(current, "standalone_reverse_compile", False)
        and getattr(current, "symbolic_program", program) == program
    ):
        return current
    book, _token = begin_identity_book()
    book.symbolic_program = program
    return book


def compilation_program_book(compilation: SymbolicEquationCompilation) -> Any:
    """The book of a compiled program, for its lowering (``piece_from_law``).

    The program's own book when it is active; else (a compilation carried
    from elsewhere, or another program compiled since) a fresh program book
    on which the program's symbolic rows are posted again (``CONCORD``, the
    same rows ``compile_sympy_equations`` posts on a cache hit)."""

    name = str(compilation.function.name)
    reprs = tuple(compilation.function.metadata.get("symbolic_equations") or ())
    book = symbolic_program_book(name, reprs)
    _post_symbolic_outputs(compilation, name)
    return book


def _symbolic_program_key(name: str, reprs: Sequence[str]) -> tuple[str, str]:
    """(law name, digest of the authored equations' sreprs): the one key
    ``symbolic_program_scope`` reads back from a compilation's metadata and
    ``_post_symbolic_program`` posts under before ingestion."""

    import hashlib

    return (
        str(name),
        hashlib.sha256("\n".join(reprs).encode("utf-8")).hexdigest(),
    )


def _post_symbolic_program(
    name: str,
    reprs: Sequence[str],
    equations: Sequence[sympy.Equality],
    outputs: Sequence[tuple],
    derivatives: Mapping[Any, Any] | None = None,
) -> dict[str, Any]:
    """Post each authored equation (NOVEL root) and each declared output
    (DERIVED from its equation's cell) on the active book; return the
    output cells by output name.  ``CONCORD``: posting the same set again
    writes no new cell, so the pre-ingestion post and the per-call post of
    ``_post_symbolic_outputs`` agree."""

    from .concordance_declarations import (
        INGESTION, SYMBOLIC_EQUATION_OUTPUT,
        SymbolicOutputFact, SymbolicOutputForm,
    )
    from .identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    program = _symbolic_program_key(name, reprs)
    book = current_identity_book()
    cells = {
        index: resolve_source_definition(definition)
        for index, definition in enumerate(
            _symbolic_equation_source_definitions(name, reprs, equations)
        )
    }
    output_cells = {}
    for output, equation_index, component, form in outputs:
        output_cells[str(output)] = book.post(
            SYMBOLIC_EQUATION_OUTPUT, (program, str(output)),
            SymbolicOutputFact(
                int(equation_index), tuple(component), SymbolicOutputForm(form)),
            stage=INGESTION, provenance=Derived((cells[int(equation_index)],)),
            mode=Mode.CONCORD,
        )
    # Undefined Functions the outputs apply: declared externals (NOVEL,
    # minted) and their callsites (DERIVED), ``external_functions``.
    from .external_functions import post_external_functions

    post_external_functions(
        program, tuple(equations), cells,
        tuple((row.name, row.equation_index, row.expression)
              for row in declared_symbolic_outputs(tuple(equations), name)),
        output_cells, derivatives,
    )
    return output_cells


def _symbolic_equation_source_definitions(
    name: str,
    reprs: Sequence[str],
    equations: Sequence[sympy.Equality],
) -> tuple[SourceDefinition, ...]:
    """Book-independent authored roots for one symbolic function.

    Linked ProcessGraphs outlive the identity book in which their equations
    were first lowered.  Carry the declared roots, not stale ``Ref`` objects,
    so a later whole-program book can post the exact same equation identities
    and derive the function address from the complete authored set.
    """

    import hashlib

    from .concordance_declarations import (
        SYMBOLIC_EQUATION,
        SymbolicEquationFact,
    )

    program = _symbolic_program_key(name, reprs)
    return tuple(
        SourceDefinition(
            SYMBOLIC_EQUATION,
            (program, index),
            SymbolicEquationFact(
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
                tuple(int(extent) for extent in equation.lhs.shape)
                if _is_matrix(equation.lhs)
                else (),
            ),
        )
        for index, (text, equation) in enumerate(zip(reprs, equations))
    )


def _post_symbolic_outputs(
    compilation: SymbolicEquationCompilation, name: str,
) -> None:
    """Record each authored equation and the outputs it declares on the book.

    Posted on every call, cache hit or not, into the active book (the one the
    compilation's own module tables were posted to).  The equation is a NOVEL
    root; each output is DERIVED from its equation's cell, with the component
    index and the form.  ``CONCORD``: the same set compiled again writes no
    new cell.
    """

    metadata = compilation.function.metadata
    reprs = tuple(metadata.get("symbolic_equations") or ())
    outputs = tuple(metadata.get("symbolic_outputs") or ())
    if not reprs or not outputs:
        return
    compilation.process_graph.G.graph["function_source_definitions"] = (
        _symbolic_equation_source_definitions(
            name, reprs, compilation.equations,
        )
    )
    derivatives = {
        sympy.Function(function): sympy.Function(derivative)
        for function, derivative in metadata.get("external_derivatives") or ()}
    _post_symbolic_program(name, reprs, compilation.equations, outputs, derivatives)


def _pipeline_implementation() -> str:
    """Digest of the lowering implementation every cached layer depends on.

    The ingestion module and the externals module are digested whole: the
    declared lowerings (quadrature axes, reductions, derivative resolution)
    live in helpers the named callables reach, and a stale entry served the
    old axis constants after ``_place_axis`` changed."""

    from . import external_functions, symbolic_process_graph

    return callable_digest(
        symbolic_process_graph,
        external_functions,
        _compile_sympy_equations_uncached,
        declared_symbolic_outputs,
        _scalar_output,
        SymbolicOutputDeclaration,
        declared_external_functions,
        _post_constant_roles,
        _operation_parameter_cell,
        _declares_integer,
        matrix_component_name,
        ingest_sympy_expression,
        ingest_sympy_expressions,
        process_graph_to_ssa_instrs,
        reduce_constant_exponent_pow,
        ProcessGraph,
        Function,
        IRModule,
    )


def _source_files(*values: Any) -> tuple[Path, ...]:
    paths: list[Path] = []
    for value in values:
        try:
            path = inspect.getsourcefile(value)
        except TypeError:
            path = None
        if not path:
            raise TypeError(
                f"{value!r} has no source file; a symbolic producer must be "
                "authored in a module so its revision can be digested"
            )
        paths.append(Path(path))
    return tuple(paths)


def _producer_record(
    producer: Callable[[], Any], key_sources: Sequence[Any],
) -> tuple[Mapping[str, Any], str]:
    """Cheap, construction-free identity of an authored symbolic program.

    The producer builds sympy expressions whose automatic evaluation can take
    minutes for a large model; that cost must not be paid to discover whether
    the result is already on disk.  A symbolic program with no runtime
    parameters is a pure function of its source, so the key is the digest of
    the source FILE of the producer (and of any ``key_sources`` it draws
    helpers or constants from), plus the interpreter and SymPy versions.
    Any edit to those files changes the key, so a stale program can never
    survive an edit silently.
    """

    files = _source_files(producer, *key_sources)
    source_digest = implementation_digest(files)
    record = {
        "producer": f"{producer.__module__}.{producer.__qualname__}",
        "producer_sources": source_digest,
        "python_cache_tag": sys.implementation.cache_tag,
        "sympy_version": sympy.__version__,
    }
    return record, source_digest


def symbolic_equations_cached(
    producer: Callable[[], Any], *, key_sources: Sequence[Any] = (),
) -> Any:
    """Run a zero-argument authored equation producer once per source revision.

    Returns exactly what ``producer`` returns (typically
    ``(equations, symbols)``), loaded from the persistent ``solved-equations``
    layer when the producer's source files are unchanged.
    """

    record, source_digest = _producer_record(producer, key_sources)
    cached = SympyDualIRCache(source_digest).solved_equations(record, producer)
    return cached.value


def compile_symbolic_program(
    producer: Callable[[], Any],
    *,
    name: str,
    schedule: str = "asap",
    publications: Sequence[SymbolicPublication] = (),
    dtype: str = "float64",
    key_sources: Sequence[Any] = (),
) -> SymbolicEquationCompilation:
    """Compile an authored symbolic program once per source revision.

    This is the entry point every ``compile_*_ssa`` should use.  On a hit the
    finished :class:`SymbolicEquationCompilation` is loaded without
    constructing a single sympy expression; on a miss the producer runs
    (through :func:`symbolic_equations_cached`, so a sibling that needs only
    the equations shares the work) and :func:`compile_sympy_equations`
    lowers it, populating the ``dual-ir`` layer as before.
    """

    publication_rows = tuple(publications)
    producer_record, source_digest = _producer_record(producer, key_sources)
    record = {
        **producer_record,
        "name": str(name),
        "schedule": str(schedule),
        "dtype": str(dtype),
        "publications": tuple(
            _publication_record(publication) for publication in publication_rows
        ),
    }
    implementation = f"{source_digest}:{_pipeline_implementation()}"

    def lower() -> SymbolicEquationCompilation:
        equations, _symbols = symbolic_equations_cached(
            producer, key_sources=key_sources,
        )
        return compile_sympy_equations(
            equations, name=name, schedule=schedule,
            publications=publication_rows, dtype=dtype,
        )

    cached = SympyDualIRCache(implementation).get_or_compute(
        "symbolic-program", record, lower,
    )
    value = cached.value
    if not isinstance(value, SymbolicEquationCompilation):
        value = lower()
        return replace(value, cache_identity=cached.identity, cache_hit=False)
    return replace(value, cache_identity=cached.identity, cache_hit=cached.hit)


__all__ = [
    "SymbolicEquationCompilation",
    "SymbolicPublication",
    "compile_sympy_equations",
    "compile_symbolic_program",
    "symbolic_equations_cached",
]
