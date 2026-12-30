"""Source-AST control normalisation passes (relocated from fortran_c_shell)."""

from __future__ import annotations

import ast
import copy
from typing import Any, Callable, Iterable


def _single_exit_tuple_arity(returns: Iterable[ast.Return]) -> int:
    """Arity shared by every published return when all are tuple literals.

    Mirrors the tail-recursion exit rewrite: a tuple literal of one common
    arity at every site is published one private name per lane, so each lane
    keeps its own SSA producer through the control merge.  Any other shape
    (mixed arities, a non-tuple return, a starred element) reports 0 and the
    whole value is published through one name as before.
    """

    statements = tuple(returns)
    if not statements:
        return 0
    arities = set()
    for statement in statements:
        value = statement.value
        if not isinstance(value, ast.Tuple) or any(
            isinstance(element, ast.Starred) for element in value.elts
        ):
            return 0
        arities.add(len(value.elts))
    if len(arities) != 1:
        return 0
    return int(next(iter(arities)))


def _normalize_top_level_guard_returns(
    tree: ast.Module,
    target_names: Iterable[str],
) -> tuple[dict[str, Any], ...]:
    """Give selected functions one exit without inventing control semantics.

    Repository control regions are owned by branch bodies.  A top-level guard
    whose body contains only an early ``return`` therefore has no numerical
    region to own and historically disappeared before SSA control lowering.
    For compiler-bootstrap targets, rewrite only that canonical guard form to
    assignments to a private result followed by one final return.  ProcessGraph
    can then retain both arms as ordinary nested control.  The authored source
    and its hash remain the public compilation receipt; this is a deterministic
    compiler-complementary AST normalization recorded separately below.
    """

    requested = {str(name) for name in target_names if str(name)}
    if not requested:
        return ()
    receipts: list[dict[str, Any]] = []

    def selected(qualified_name: str, simple_name: str) -> bool:
        return qualified_name in requested or simple_name in requested

    def normalize_function(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        qualified_name: str,
    ) -> None:
        if not selected(qualified_name, node.name) or not node.body:
            return
        if not isinstance(node.body[-1], ast.Return):
            return
        terminal = node.body[-1]
        if terminal.value is None:
            return

        occupied = {
            candidate.id
            for candidate in ast.walk(node)
            if isinstance(candidate, ast.Name)
        }

        guard_lines: list[int] = []
        rewritten_returns: list[ast.Return] = []

        def nest(
            statements: list[ast.stmt],
            emit: Callable[[ast.Return], list[ast.stmt]],
        ) -> list[ast.stmt] | None:
            for index, statement in enumerate(statements[:-1]):
                if not (
                    isinstance(statement, ast.If)
                    and not statement.orelse
                    and statement.body
                    and isinstance(statement.body[-1], ast.Return)
                    and statement.body[-1].value is not None
                ):
                    continue
                tail = nest(statements[index + 1 :], emit)
                if tail is None:
                    tail = [
                        *statements[index + 1 : -1],
                        *emit(statements[-1]),
                    ]
                guarded_return = statement.body[-1]
                rewritten = ast.If(
                    test=statement.test,
                    body=[
                        *statement.body[:-1],
                        *emit(guarded_return),
                    ],
                    orelse=tail,
                )
                ast.copy_location(rewritten, statement)
                guard_lines.append(int(getattr(statement, "lineno", 0)))
                return [*statements[:index], rewritten]
            return None

        def collect(statement: ast.Return) -> list[ast.stmt]:
            rewritten_returns.append(statement)
            return []

        # First pass: decide whether the canonical guard form is present and
        # gather every return the rewrite will publish, so the exit shape is
        # chosen from all sites at once (as the tail-recursion rewrite does).
        if nest(list(node.body), collect) is None:
            return
        guard_lines.clear()
        tuple_result_arity = _single_exit_tuple_arity(rewritten_returns)
        if tuple_result_arity:
            result_names = []
            for lane in range(tuple_result_arity):
                result_index = lane
                while (
                    f"__turing_single_exit_result_{result_index}" in occupied
                ):
                    result_index += tuple_result_arity
                result_name = f"__turing_single_exit_result_{result_index}"
                result_names.append(result_name)
                occupied.add(result_name)
        else:
            result_name = "__turing_single_exit_result"
            suffix = 0
            while result_name in occupied:
                suffix += 1
                result_name = f"__turing_single_exit_result_{suffix}"
            result_names = [result_name]

        def result_assignment(statement: ast.Return) -> list[ast.stmt]:
            value = statement.value
            if tuple_result_arity:
                assert isinstance(value, ast.Tuple)
                assignments: list[ast.stmt] = []
                for name, expression in zip(
                    result_names, value.elts, strict=True,
                ):
                    assignment = ast.Assign(
                        targets=[ast.Name(id=name, ctx=ast.Store())],
                        value=expression,
                    )
                    assignments.append(ast.copy_location(
                        assignment, statement,
                    ))
                return assignments
            assignment = ast.Assign(
                targets=[ast.Name(id=result_names[0], ctx=ast.Store())],
                value=value,
            )
            return [ast.copy_location(assignment, statement)]

        rewritten_body = nest(list(node.body), result_assignment)
        assert rewritten_body is not None
        final_return = ast.copy_location(
            ast.Return(value=(
                ast.Tuple(
                    elts=[
                        ast.Name(id=name, ctx=ast.Load())
                        for name in result_names
                    ],
                    ctx=ast.Load(),
                )
                if tuple_result_arity else
                ast.Name(id=result_names[0], ctx=ast.Load())
            )),
            terminal,
        )
        node.body = [*rewritten_body, final_return]
        receipts.append({
            "function": qualified_name,
            "result_name": result_names[0],
            "result_names": tuple(result_names),
            "tuple_result_arity": int(tuple_result_arity),
            "guard_count": len(guard_lines),
            "source_lines": tuple(sorted(guard_lines)),
        })

    def walk_scope(statements: Iterable[ast.stmt], prefix: str = "") -> None:
        for statement in statements:
            if isinstance(statement, ast.ClassDef):
                qualified = (
                    f"{prefix}.{statement.name}" if prefix else statement.name
                )
                walk_scope(statement.body, qualified)
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified = (
                    f"{prefix}.{statement.name}" if prefix else statement.name
                )
                normalize_function(statement, qualified)
                # Nested definitions retain their authored lexical identity.
                walk_scope(statement.body, f"{qualified}.<locals>")

    walk_scope(tree.body)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _normalize_direct_tail_recursion(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Turn direct tail calls into an ordinary authored-control loop.

    A direct ``return f(...)`` in ``f`` does not require a native language
    stack frame: Python evaluates every argument before rebinding the next
    frame, exactly as a simultaneous assignment followed by ``continue``.
    Expressing that identity in the shared AST normalization keeps recursive
    call graphs finite for the deployment planner and gives every backend the
    same loop. Calls which are not direct tail returns, use ``*args`` or
    ``**kwargs``, or omit a required argument remain untouched.
    """

    receipts: list[dict[str, Any]] = []

    def normalize_function(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        qualified_name: str,
    ) -> None:
        arguments = node.args
        if arguments.vararg is not None or arguments.kwarg is not None:
            return
        positional = [*arguments.posonlyargs, *arguments.args]
        positional_names = [argument.arg for argument in positional]
        keyword_only_names = [argument.arg for argument in arguments.kwonlyargs]
        parameter_names = [*positional_names, *keyword_only_names]
        positional_defaults = {
            positional_names[
                len(positional_names) - len(arguments.defaults) + index
            ]: default
            for index, default in enumerate(arguments.defaults)
        }
        keyword_defaults = {
            name: default
            for name, default in zip(
                keyword_only_names, arguments.kw_defaults, strict=True,
            )
            if default is not None
        }

        class TailReturnRewriter(ast.NodeTransformer):
            def __init__(self) -> None:
                self.count = 0

            def visit_FunctionDef(self, nested):  # noqa: N802
                return nested

            def visit_AsyncFunctionDef(self, nested):  # noqa: N802
                return nested

            def visit_Lambda(self, nested):  # noqa: N802
                return nested

            def visit_ClassDef(self, nested):  # noqa: N802
                return nested

            def visit_Return(self, statement):  # noqa: N802
                value = statement.value
                if not (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Name)
                    and value.func.id == node.name
                    and not any(
                        keyword.arg is None for keyword in value.keywords
                    )
                    and len(value.args) <= len(positional_names)
                ):
                    return self.generic_visit(statement)
                supplied = {
                    name: expression
                    for name, expression in zip(positional_names, value.args)
                }
                for keyword in value.keywords:
                    assert keyword.arg is not None
                    if (
                        keyword.arg not in parameter_names
                        or keyword.arg in supplied
                    ):
                        return self.generic_visit(statement)
                    supplied[keyword.arg] = keyword.value
                rebound = []
                for name in positional_names:
                    expression = supplied.get(
                        name, positional_defaults.get(name)
                    )
                    if expression is None:
                        return self.generic_visit(statement)
                    rebound.append(copy.deepcopy(expression))
                for name in keyword_only_names:
                    expression = supplied.get(
                        name, keyword_defaults.get(name)
                    )
                    if expression is None:
                        return self.generic_visit(statement)
                    rebound.append(copy.deepcopy(expression))
                assignment = ast.Assign(
                    targets=[ast.Tuple(
                        elts=[
                            ast.Name(id=name, ctx=ast.Store())
                            for name in parameter_names
                        ],
                        ctx=ast.Store(),
                    )],
                    value=ast.Tuple(elts=rebound, ctx=ast.Load()),
                )
                ast.copy_location(assignment, statement)
                continuation = ast.copy_location(ast.Continue(), statement)
                self.count += 1
                return [assignment, continuation]

        rewriter = TailReturnRewriter()
        rewritten = []
        for statement in node.body:
            transformed = rewriter.visit(statement)
            if isinstance(transformed, list):
                rewritten.extend(transformed)
            elif transformed is not None:
                rewritten.append(transformed)
        if not rewriter.count:
            return
        occupied_names = {
            member.id for member in ast.walk(node)
            if isinstance(member, ast.Name)
        }
        remaining_returns = tuple(
            member for statement in rewritten for member in ast.walk(statement)
            if isinstance(member, ast.Return)
        )
        tuple_arities = {
            len(statement.value.elts)
            for statement in remaining_returns
            if isinstance(statement.value, ast.Tuple)
        }
        tuple_result_arity = (
            next(iter(tuple_arities))
            if len(tuple_arities) == 1
            and all(
                isinstance(statement.value, ast.Tuple)
                for statement in remaining_returns
            )
            else 0
        )
        result_names = []
        for lane in range(max(1, tuple_result_arity)):
            result_index = lane
            while f"__turing_tail_result_{result_index}" in occupied_names:
                result_index += max(1, tuple_result_arity)
            result_name = f"__turing_tail_result_{result_index}"
            result_names.append(result_name)
            occupied_names.add(result_name)

        class ExitReturnRewriter(ast.NodeTransformer):
            """Publish every non-recursive exit after the retry loop."""

            def visit_FunctionDef(self, nested):  # noqa: N802
                return nested

            def visit_AsyncFunctionDef(self, nested):  # noqa: N802
                return nested

            def visit_Lambda(self, nested):  # noqa: N802
                return nested

            def visit_ClassDef(self, nested):  # noqa: N802
                return nested

            def visit_Return(self, statement):  # noqa: N802
                value = (
                    statement.value
                    if statement.value is not None
                    else ast.Constant(value=None)
                )
                if tuple_result_arity:
                    assert isinstance(value, ast.Tuple)
                    assignments = []
                    for name, expression in zip(
                        result_names, value.elts, strict=True,
                    ):
                        assignment = ast.Assign(
                            targets=[ast.Name(id=name, ctx=ast.Store())],
                            value=expression,
                        )
                        assignments.append(ast.copy_location(
                            assignment, statement,
                        ))
                else:
                    assignment = ast.Assign(
                        targets=[ast.Name(
                            id=result_names[0], ctx=ast.Store(),
                        )],
                        value=value,
                    )
                    assignments = [ast.copy_location(assignment, statement)]
                return [
                    *assignments,
                    ast.copy_location(ast.Break(), statement),
                ]

        exit_rewriter = ExitReturnRewriter()
        exited = []
        for statement in rewritten:
            transformed = exit_rewriter.visit(statement)
            if isinstance(transformed, list):
                exited.extend(transformed)
            elif transformed is not None:
                exited.append(transformed)
        rewritten = exited
        leading = []
        if (
            rewritten
            and isinstance(rewritten[0], ast.Expr)
            and isinstance(rewritten[0].value, ast.Constant)
            and isinstance(rewritten[0].value.value, str)
        ):
            leading.append(rewritten.pop(0))
        loop = ast.While(
            test=ast.Constant(value=True), body=rewritten, orelse=[]
        )
        ast.copy_location(loop, node)
        final_return = ast.copy_location(
            ast.Return(value=(
                ast.Tuple(
                    elts=[
                        ast.Name(id=name, ctx=ast.Load())
                        for name in result_names
                    ],
                    ctx=ast.Load(),
                )
                if tuple_result_arity else
                ast.Name(id=result_names[0], ctx=ast.Load())
            )), node
        )
        node.body = [*leading, loop, final_return]
        receipts.append({
            "function": qualified_name,
            "tail_call_count": int(rewriter.count),
        })

    def walk_scope(statements: Iterable[ast.stmt], prefix: str = "") -> None:
        for statement in statements:
            if isinstance(statement, ast.ClassDef):
                qualified = (
                    f"{prefix}.{statement.name}" if prefix else statement.name
                )
                walk_scope(statement.body, qualified)
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified = (
                    f"{prefix}.{statement.name}" if prefix else statement.name
                )
                normalize_function(statement, qualified)
                walk_scope(statement.body, f"{qualified}.<locals>")

    walk_scope(tree.body)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


#: Tensor operations that only move a value to a device (operator_catalog's
#: TYPE_AND_DEVICE_OPERATORS that name no dtype).
_DEVICE_ONLY_TENSOR_OPERATIONS = frozenset({"cpu", "cuda", "to_device"})


def _filter_torch_device_placement(
    tree: ast.Module,
    *,
    placement_inputs: set[int] | None = None,
) -> tuple[dict[str, Any], ...]:
    """The torch device filter: device placement leaves the source program.

    Device placement (``device=`` on a tensor operation, ``x.to(device=d)``,
    ``x.cpu()``, ``x.cuda()``, ``x.to_device(d)``) is meant to become the
    deployment section's responsibility -- compartmentalizing those actions
    into VRAM memory loaders and shaders for their numeric sections -- but no
    parser that advanced exists yet (owner, 2026-11-12).  Until it does, the
    repository compiler drops placement: a ``device`` keyword of a catalog
    tensor operation (``tensor_operation_name``, the operator catalog, never
    an arbitrary call) is removed, and a call that only places a value
    (``x.cpu()``, ``x.cuda()``, ``x.to_device(d)``, ``x.to(device=d)`` with
    nothing else) is its receiver.  ``x.to(dtype=p)`` and ``x.to(p)`` keep
    their dtype; a positional ``x.to(d)`` is left as authored, since its one
    argument may be a dtype.

    Program: the AbstractTensor YoungMan's ``_load_map``,
    ``AbstractTensor.tensor(...).to(device=self.device, dtype=self.precision)``:
    ``self.device`` (the string ``"cpu"``) had no dtype in the planner region
    and the compile stopped there.
    """

    from ..transmogrifier.graph.node_special_cases import tensor_operation_name

    receipts: list[dict[str, Any]] = []
    # Treat an unconditional frontend alias like its conventional spelling.
    # Skip names rebound anywhere in this source so screening cannot replace
    # an unrelated receiver that happens to use the same alias.
    frontend_imports = frozenset(
        alias
        for statement in tree.body
        if isinstance(statement, ast.Import)
        for alias in statement.names
        if alias.name in {"numpy", "torch"}
    )
    frontend_aliases: frozenset[str] = frozenset()
    numpy_aliases: frozenset[str] = frozenset()
    if frontend_imports:
        rebound = _rebound_names(tree, except_imports=frontend_imports)
        frontend_aliases = frozenset(
            alias.asname for alias in frontend_imports if alias.asname and alias.asname not in rebound
        )
        numpy_aliases = frozenset(
            alias.asname or alias.name for alias in frontend_imports
            if alias.name == "numpy" and (alias.asname or alias.name) not in rebound
        )

    class Rewriter(ast.NodeTransformer):
        def visit_Call(self, call):  # noqa: N802
            call = self.generic_visit(call)
            operation = tensor_operation_name(
                call, frontend_aliases=frontend_aliases, numpy_aliases=numpy_aliases,
            )
            if operation is None:
                return call
            dropped = [keyword for keyword in call.keywords if keyword.arg == "device"]
            if dropped:
                call.keywords = [keyword for keyword in call.keywords if keyword.arg != "device"]
            receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
            placement_only = receiver is not None and (
                (operation in _DEVICE_ONLY_TENSOR_OPERATIONS and not call.keywords
                 and (operation == "to_device" or not call.args))
                or (operation == "to" and dropped and not call.args and not call.keywords)
            )
            if not dropped and not placement_only:
                return call
            if placement_inputs is not None:
                placement_inputs.update(id(keyword.value) for keyword in dropped)
                if placement_only and operation == "to_device":
                    placement_inputs.update(map(id, call.args))
            receipts.append({
                "operation": operation,
                "line": int(getattr(call, "lineno", -1)),
                "column": int(getattr(call, "col_offset", -1)),
                "dropped_device_keyword": bool(dropped),
                "placement_call_is_its_receiver": bool(placement_only),
            })
            return receiver if placement_only else call

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _project_placement_field_writes(
    tree: ast.Module,
    authored_source: str,
    *,
    abi_records: Iterable[str] = (),
) -> tuple[dict[str, Any], ...]:
    """Project exact placement-only receiver writes out of the native source.

    Judge reads against the complete authored module. A catalogue worker's
    source slice can omit a method that reads the same field at runtime.
    Unresolved receivers and reflective access cannot prove a field private
    to placement. The Python source and its constructor still own the field.
    """
    if not any(isinstance(node, ast.ClassDef) for node in tree.body):
        return ()
    complete = ast.parse(authored_source)
    reads: dict[int, tuple[ast.Attribute, str | None]] = {
        id(node): (node, None) for node in ast.walk(complete)
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
    }
    constructors = {}
    owners = {}
    protected = set(abi_records)
    for owner in complete.body:
        if not isinstance(owner, ast.ClassDef):
            continue
        if owner.name in owners:
            protected.add(owner.name)
        owners[owner.name] = owner
        for method in owner.body:
            if not isinstance(method, ast.FunctionDef) or method.decorator_list:
                continue
            args = (*method.args.posonlyargs, *method.args.args)
            if not args:
                continue
            receiver = args[0].arg
            pending = list(method.body)
            while pending:
                node = pending.pop()
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    continue
                if (id(node) in reads and isinstance(node.value, ast.Name)
                        and node.value.id == receiver):
                    reads[id(node)] = (node, owner.name)
                pending.extend(ast.iter_child_nodes(node))
            if method.name == "__init__":
                constructors[owner.name] = (method, receiver)
        if (owner.bases or owner.keywords or owner.decorator_list
                or any(isinstance(item, ast.FunctionDef)
                       and item.name in {
                           "__getattr__", "__getattribute__", "__setattr__", "__delattr__",
                       }
                       for item in owner.body)):
            protected.add(owner.name)

    if not constructors or not reads:
        return ()
    if any(
        (isinstance(node, ast.Attribute) and node.attr in {
            "__dict__", "getattr", "setattr", "hasattr", "delattr", "vars",
        })
        or (isinstance(node, ast.Name) and node.id in {
            "getattr", "setattr", "hasattr", "delattr", "vars", "eval", "exec",
        })
        for node in ast.walk(complete)
    ):
        return ()
    placement_inputs: set[int] = set()
    _filter_torch_device_placement(complete, placement_inputs=placement_inputs)
    placement_reads: dict[tuple[str, str], list[ast.Attribute]] = {}
    runtime_reads = set()
    for identity, (node, owner) in reads.items():
        if identity in placement_inputs:
            if owner is None:
                continue
            placement_reads.setdefault((owner, node.attr), []).append(node)
        else:
            runtime_reads.add((owner, node.attr))

    writes = {}
    for owner, (constructor, receiver) in constructors.items():
        if owner in protected:
            continue
        parameters = {
            arg.arg for arg in (
                *constructor.args.posonlyargs, *constructor.args.args,
                *constructor.args.kwonlyargs,
            )
        }
        owner_node = owners[owner]
        for statement in constructor.body:
            if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.value, ast.Name)
                    and statement.value.id in parameters):
                continue
            target = statement.targets[0]
            if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id == receiver):
                continue
            consumers = placement_reads.get((owner, target.attr))
            if (not consumers or (owner, target.attr) in runtime_reads
                    or (None, target.attr) in runtime_reads
                    or any(
                        isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and member.name == target.attr
                        or isinstance(member, ast.AnnAssign)
                        and isinstance(member.target, ast.Name) and member.target.id == target.attr
                        or isinstance(member, ast.Assign) and any(
                            isinstance(binding, ast.Name) and binding.id == target.attr
                            for binding in member.targets
                        )
                        for member in owner_node.body
                    )
                    or any(node is not target and isinstance(node, ast.Attribute)
                           and node.attr == target.attr and not isinstance(node.ctx, ast.Load)
                           for node in ast.walk(owner_node))):
                continue
            writes[owner, statement.lineno, statement.col_offset] = (
                ast.dump(statement), target.attr, statement.value.id,
                tuple((node.lineno, node.col_offset) for node in consumers),
            )

    receipts = []
    for owner in tree.body:
        if not isinstance(owner, ast.ClassDef):
            continue
        for constructor in owner.body:
            if not isinstance(constructor, ast.FunctionDef) or constructor.name != "__init__":
                continue
            for index, statement in enumerate(constructor.body):
                proof = writes.get((owner.name, statement.lineno, statement.col_offset))
                if proof is None or proof[0] != ast.dump(statement):
                    continue
                _statement, field, parameter, consumers = proof
                constructor.body[index] = ast.copy_location(ast.Pass(), statement)
                receipts.append({
                    "class": owner.name, "field": field, "parameter": parameter,
                    "line": statement.lineno, "placement_reads": consumers,
                })
    return tuple(receipts)


def _filter_gradient_tracking_marks(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """The gradient-tracking filter: ``x.requires_grad_(flag)`` is ``x``.

    ``AbstractTensor.requires_grad_`` (src/common/tensors/autograd.py) sets the
    tensor's gradient flag, registers it on the tape, and returns the tensor
    itself.  The operator catalog keeps it out of the numerical operators
    (``NON_OPERATOR_PUBLIC_API``: it controls autograd, it is not a node of the
    program).  The compiled analog of the flag is a differentiation input of a
    reverse graph (``process_graph_autograd`` differentiates with respect to
    explicit values; ``abstract_nn.reverse_program`` selects ``wrt`` from the
    ``requires_grad`` feeds), not a tape.  So the call is its receiver in the
    program, and the flag is recorded on SOURCE_GRADIENT_TRACKING_MARK, keyed
    by the call's span, with the receiver's span.

    Program: the AbstractTensor YoungMan's ``configure_geometry`` returns
    ``offsets.requires_grad_(True)`` as a tuple member; the unrecognised call
    produced no value, so ``vertex_offsets`` reached ``_build_triangle_map``
    with no tensor descriptor ("region value 119 (Indexed ...) has no settled
    dtype").  Not applied when a class in the source defines its own
    ``requires_grad_`` (the name would not be AbstractTensor's), or to a call
    with more than one argument or any keyword.
    """

    from ..transmogrifier.graph.graph_express2 import (
        _annotate_visual_source_owners, _source_module_identity,
        post_source_span,
    )
    from .concordance_declarations import (
        INGESTION, SOURCE_GRADIENT_TRACKING_MARK,
    )
    from .identity_concordance import Derived, Mode, current_identity_book

    if not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "requires_grad_"
        for node in ast.walk(tree)
    ) or any(
        isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
        and member.name == "requires_grad_"
        for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        for member in node.body
    ):
        return ()
    # The mark is keyed by the authored call's span: fix the module identity
    # and stamp spans before rewriting, as exception ingestion does.
    module_name = _source_module_identity(tree, None)
    tree._turing_source_module = module_name
    _annotate_visual_source_owners(tree, module_name=module_name)
    receipts: list[dict[str, Any]] = []

    class Rewriter(ast.NodeTransformer):
        def visit_Call(self, call):  # noqa: N802
            call = self.generic_visit(call)
            if not (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "requires_grad_"
                and len(call.args) <= 1
                and not call.keywords
            ):
                return call
            receiver = call.func.value
            if not call.args:
                flag = True
            elif isinstance(call.args[0], ast.Constant) and isinstance(
                call.args[0].value, bool,
            ):
                flag = bool(call.args[0].value)
            else:
                flag = None
            call_cell = post_source_span(None, call)
            receiver_cell = post_source_span(None, receiver)
            if call_cell is None or receiver_cell is None:
                # No span, no record: the call stays as authored.
                return call
            current_identity_book().post(
                SOURCE_GRADIENT_TRACKING_MARK, (call_cell,),
                (flag, receiver_cell), stage=INGESTION,
                provenance=Derived((call_cell, receiver_cell)),
                mode=Mode.CONCORD,
            )
            receipts.append({
                "operation": "requires_grad_",
                "line": int(getattr(call, "lineno", -1)),
                "column": int(getattr(call, "col_offset", -1)),
                "requires_grad": flag,
                "mark_cell": None if call_cell is None else (call_cell,),
            })
            return receiver

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


_COMPILED_REGION_MODULE = "src.compiled_regions"


def _read_compiled_region_markers(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """The compiled-region marker is a declaration, not code.

    ``@compiled_region(name, semantic, ...)`` (``src.compiled_regions``)
    returns the function it marks unchanged; ``compiled_module(__name__, ...)``
    declares a whole module.  Lowered as authored, the decorator is a module
    level call and its import pulls the marker module into the program (a
    two-function probe lowered 7 pursued definitions).  Rule: each marker is
    recorded on SOURCE_COMPILED_REGION, keyed by the marked definition's span
    (the statement's span for a module), DERIVED from that span and the
    marker's, and removed from what is lowered, with the import of the marker
    names.  Only names an import of ``src.compiled_regions`` binds,
    and the tree never rebinds, are the marker: a module's own
    ``compiled_region`` is left as code.
    """

    from src.compiled_regions import (
        MARKER, MODULE_MARKER, _literal_arguments,
    )

    marker_names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == _COMPILED_REGION_MODULE:
            for alias in node.names:
                if alias.name in (MARKER, MODULE_MARKER):
                    marker_names[alias.asname or alias.name] = alias.name
    # A pursued definition arrives without its module's imports; source
    # pursuit stamps on it the names its defining module binds to the
    # marker's own function objects (``_turing_marker_names``).
    for statement in tree.body:
        marker_names.update(getattr(statement, "_turing_marker_names", None) or {})
    if not marker_names:
        return ()
    for node in ast.walk(tree):
        rebound = (
            node.id if isinstance(node, ast.Name)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            else node.arg if isinstance(node, ast.arg)
            else node.name if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            else None
        )
        if rebound in marker_names:
            return ()

    def marker_of(node: ast.AST) -> str | None:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return marker_names.get(node.func.id)
        return None

    from ..transmogrifier.graph.graph_express2 import (
        _annotate_visual_source_owners, _source_module_identity,
        post_source_span,
    )
    from .concordance_declarations import INGESTION, SOURCE_COMPILED_REGION
    from .identity_concordance import Derived, Mode, current_identity_book

    module_name = _source_module_identity(tree, None)
    tree._turing_source_module = module_name
    _annotate_visual_source_owners(tree, module_name=module_name)
    book = current_identity_book()
    receipts: list[dict[str, Any]] = []
    fields = ("name", "semantic", "kind", "consumes", "produces", "disposition")
    defaults = {"kind": "compiled-region", "consumes": "", "produces": "",
                "disposition": "available"}

    def record(definition_cell, marker_cell, call, positional, qualname):
        values = {**defaults, **_literal_arguments(call, positional)}
        fact = tuple(values[field] for field in fields)
        book.post(SOURCE_COMPILED_REGION, (definition_cell,), fact,
                  stage=INGESTION, provenance=Derived((definition_cell, marker_cell)),
                  mode=Mode.CONCORD)
        receipts.append({"qualname": qualname, "region": dict(zip(fields, fact)),
                         "definition_cell": definition_cell})

    def visit(body: list, prefix: tuple[str, ...]) -> list:
        kept = []
        for statement in body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join((*prefix, statement.name))
                markers = [d for d in statement.decorator_list if marker_of(d) == MARKER]
                if markers:
                    definition_cell = post_source_span(statement, statement)
                    for decorator in markers:
                        marker_cell = post_source_span(statement, decorator)
                        if definition_cell is None or marker_cell is None:
                            raise ValueError(
                                f"compiled region {qualname!r}: the marker has no source span")
                        record(definition_cell, marker_cell, decorator,
                               ("name", "semantic"), qualname)
                    statement.decorator_list = [
                        d for d in statement.decorator_list if marker_of(d) != MARKER]
                statement.body = visit(statement.body, (*prefix, statement.name, "<locals>"))
            elif isinstance(statement, ast.ClassDef):
                statement.body = visit(statement.body, (*prefix, statement.name))
            elif (not prefix and isinstance(statement, ast.Expr)
                  and marker_of(statement.value) == MODULE_MARKER):
                cell = post_source_span(None, statement)
                if cell is None:
                    raise ValueError("compiled module marker has no source span")
                call = statement.value
                record(cell, cell, ast.Call(func=call.func, args=call.args[1:],
                                            keywords=call.keywords),
                       ("name", "semantic"), "<whole-module>")
                continue
            elif (isinstance(statement, ast.ImportFrom)
                  and statement.module == _COMPILED_REGION_MODULE):
                statement.names = [alias for alias in statement.names
                                   if (alias.asname or alias.name) not in marker_names]
                if not statement.names:
                    continue
            kept.append(statement)
        return kept or [ast.Pass()]

    tree.body = visit(tree.body, ())
    if tree.body == [] or (len(tree.body) == 1 and isinstance(tree.body[0], ast.Pass)):
        tree.body = []
    ast.fix_missing_locations(tree)
    return tuple(receipts)


_ABSTRACT_TENSOR_MODULES = frozenset({
    "src.common.tensors", "src.common.tensors.abstraction",
})


def _declared_abstract_tensor_names(tree: ast.Module) -> frozenset[str]:
    """Local names bound to ``AbstractTensor`` by an import of its module, and
    never rebound anywhere in ``tree`` (an assignment, a formal, a def/class
    or another import of the same name makes the spelling no proof)."""

    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        and node.module in _ABSTRACT_TENSOR_MODULES
        for alias in node.names if alias.name == "AbstractTensor"
    }
    # A pursued definition arrives without its module's imports; source
    # pursuit stamps on it the names its defining module binds to the
    # AbstractTensor class object (``_turing_abstract_tensor_names``), as it
    # does for compiled-region markers.
    for statement in getattr(tree, "body", ()):
        imported.update(
            getattr(statement, "_turing_abstract_tensor_names", None) or ()
        )
    rebound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            rebound.add(node.id)
        elif isinstance(node, ast.arg):
            rebound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            rebound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if not (
                    isinstance(node, ast.ImportFrom)
                    and node.module in _ABSTRACT_TENSOR_MODULES
                    and alias.name == "AbstractTensor"
                ):
                    rebound.add(bound)
    return frozenset(imported - rebound)


def _rectangular_constant_literal(node: ast.AST):
    """``(dims, flat leaves)`` of a rectangular nested list/tuple display whose
    leaves are numeric constants (int, float, bool), with depth >= 2; else None."""

    def shape_of(item):
        if isinstance(item, (ast.List, ast.Tuple)):
            if not item.elts or any(isinstance(e, ast.Starred) for e in item.elts):
                return None
            inner = [shape_of(e) for e in item.elts]
            if any(s is None for s in inner) or len(set(inner)) != 1:
                return None
            return (len(item.elts), *inner[0])
        if isinstance(item, ast.Constant) and type(item.value) in {int, float, bool}:
            return ()
        if (
            isinstance(item, ast.UnaryOp) and isinstance(item.op, ast.USub)
            and isinstance(item.operand, ast.Constant)
            and type(item.operand.value) in {int, float}
        ):
            return ()
        return None

    def leaves(item):
        if isinstance(item, (ast.List, ast.Tuple)):
            for element in item.elts:
                yield from leaves(element)
        else:
            yield item

    dims = shape_of(node)
    if dims is None or len(dims) < 2:
        return None
    return dims, list(leaves(node))


def _wash_tensor_rectangular_literal(tree: ast.Module) -> tuple[dict[str, Any], ...]:
    """Source identity: ``AbstractTensor.tensor(<R x C nested literal>, ...)`` is
    ``AbstractTensor.tensor(<flat literal>, ...).reshape(R, C)`` (any depth).

    Both are row-major: ``ensure_tensor`` packs the nested display to shape
    (R, C) and ``reshape`` of the flat data gives the same elements, shape and
    dtype (checked: ``[(0, 1), (0, 2), (1, 2)]`` int64 against
    ``[0, 1, 0, 2, 1, 2]`` int64 ``.reshape(3, 2)``).  Leaves must be numeric
    constants, so no leaf can be a runtime sequence that would change the
    packing.  Program: YoungMan ``configure_geometry``'s ``edge_pairs =
    AbstractTensor.tensor([(0, 1), (0, 2), ...], dtype="int64")`` (scratch
    lit2d/c1, c2).  Wrong record: the nested display lowered as a resident
    arena of rows ("private sequence N has no proven capacity") and the tensor
    reached regions as a shapeless handle; the flat literal plus ``reshape``
    lowers.  Recorded on SOURCE_IDENTITY_WASH by the call's span with the
    literal's span.
    """

    from ..transmogrifier.graph.graph_express2 import (
        _annotate_visual_source_owners, _source_module_identity,
        post_source_span,
    )
    from .concordance_declarations import INGESTION, SOURCE_IDENTITY_WASH
    from .identity_concordance import Derived, Mode, current_identity_book

    names = _declared_abstract_tensor_names(tree)

    def washable(call: ast.AST):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "tensor"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in names
            and len(call.args) >= 1
        ):
            return None
        return _rectangular_constant_literal(call.args[0])

    if not names or not any(washable(node) for node in ast.walk(tree)):
        return ()
    module_name = _source_module_identity(tree, None)
    tree._turing_source_module = module_name
    _annotate_visual_source_owners(tree, module_name=module_name)
    receipts: list[dict[str, Any]] = []

    class Rewriter(ast.NodeTransformer):
        def visit_Call(self, call):  # noqa: N802
            call = self.generic_visit(call)
            found = washable(call)
            if found is None:
                return call
            dims, flat = found
            data = call.args[0]
            call_cell = post_source_span(None, call)
            data_cell = post_source_span(None, data)
            if call_cell is None or data_cell is None:
                return call
            current_identity_book().post(
                SOURCE_IDENTITY_WASH, (call_cell,),
                ("tensor_rect_literal_as_flat_reshape", call_cell, data_cell),
                stage=INGESTION,
                provenance=Derived((call_cell, data_cell)),
                mode=Mode.CONCORD,
            )
            flat_call = ast.copy_location(ast.Call(
                func=call.func,
                args=[ast.copy_location(
                    ast.List(elts=list(flat), ctx=ast.Load()), data,
                ), *call.args[1:]],
                keywords=list(call.keywords),
            ), call)
            reshaped = ast.copy_location(ast.Call(
                func=ast.copy_location(ast.Attribute(
                    value=flat_call, attr="reshape", ctx=ast.Load(),
                ), call),
                args=[ast.copy_location(ast.Constant(value=int(extent)), call)
                      for extent in dims],
                keywords=[],
            ), call)
            receipts.append({
                "identity": "tensor_rect_literal_as_flat_reshape",
                "line": int(getattr(call, "lineno", -1)),
                "column": int(getattr(call, "col_offset", -1)),
                "shape": tuple(dims),
                "wash_cell": (call_cell,),
            })
            return reshaped

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _wash_tensor_tuple_data(tree: ast.Module) -> tuple[dict[str, Any], ...]:
    """Source identity: ``AbstractTensor.tensor((a, b), ...)`` is
    ``AbstractTensor.tensor([a, b], ...)``.

    ``AbstractTensor.ensure_tensor`` and every backend's ``tensor_from_list_``
    test ``isinstance(data, (list, tuple))`` and treat both alike (nested
    elements too), so the value is the same.  Program: ``for k in range(n): t =
    AbstractTensor.tensor((k, k + 2), dtype="int64")`` (scratch tpair/c03b; the
    YoungMan ``_edge_lookup`` row once washed to its columns).  Wrong record:
    the runtime tuple display has no SSA producer, so the region capturing it
    left ``root`` with an invented formal ("unaccounted-formal ... dtype=int64");
    the list display of the same members lowers.  Rule: the outermost tuple
    display passed as the data of ``AbstractTensor.tensor`` (named through its
    declared import, never rebound) is rewritten to the list display of the
    same elements, recorded on SOURCE_IDENTITY_WASH by the call's span with the
    display's span.  A call or display with no span stays as authored.
    """

    from ..transmogrifier.graph.graph_express2 import (
        _annotate_visual_source_owners, _source_module_identity,
        post_source_span,
    )
    from .concordance_declarations import INGESTION, SOURCE_IDENTITY_WASH
    from .identity_concordance import Derived, Mode, current_identity_book

    names = _declared_abstract_tensor_names(tree)

    def washable(call: ast.AST) -> bool:
        return (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "tensor"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in names
            and len(call.args) >= 1
            and isinstance(call.args[0], ast.Tuple)
            and not any(isinstance(item, ast.Starred) for item in call.args[0].elts)
        )

    if not names or not any(washable(node) for node in ast.walk(tree)):
        return ()
    module_name = _source_module_identity(tree, None)
    tree._turing_source_module = module_name
    _annotate_visual_source_owners(tree, module_name=module_name)
    receipts: list[dict[str, Any]] = []

    class Rewriter(ast.NodeTransformer):
        def visit_Call(self, call):  # noqa: N802
            call = self.generic_visit(call)
            if not washable(call):
                return call
            data = call.args[0]
            call_cell = post_source_span(None, call)
            data_cell = post_source_span(None, data)
            if call_cell is None or data_cell is None:
                return call
            current_identity_book().post(
                SOURCE_IDENTITY_WASH, (call_cell,),
                ("tensor_tuple_data_as_list", call_cell, data_cell),
                stage=INGESTION,
                provenance=Derived((call_cell, data_cell)),
                mode=Mode.CONCORD,
            )
            call.args[0] = ast.copy_location(
                ast.List(elts=list(data.elts), ctx=ast.Load()), data,
            )
            receipts.append({
                "identity": "tensor_tuple_data_as_list",
                "line": int(getattr(call, "lineno", -1)),
                "column": int(getattr(call, "col_offset", -1)),
                "wash_cell": (call_cell,),
            })
            return call

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _normalize_none_default_assignments(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Turn scalar None-default guards into explicit SSA value choices."""

    receipts: list[dict[str, Any]] = []

    class Rewriter(ast.NodeTransformer):
        def visit_If(self, statement):  # noqa: N802
            statement = self.generic_visit(statement)
            test = statement.test
            if not (
                not statement.orelse
                and len(statement.body) == 1
                and isinstance(statement.body[0], ast.Assign)
                and len(statement.body[0].targets) == 1
                and isinstance(statement.body[0].targets[0], ast.Name)
                and isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Is)
                and len(test.comparators) == 1
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value is None
                and isinstance(test.left, ast.Name)
                and test.left.id == statement.body[0].targets[0].id
                and not isinstance(
                    statement.body[0].value,
                    (ast.List, ast.Dict, ast.Set, ast.Tuple),
                )
            ):
                return statement
            assignment = statement.body[0]
            name = assignment.targets[0].id
            replacement = ast.Assign(
                targets=[ast.Name(id=name, ctx=ast.Store())],
                value=ast.IfExp(
                    test=test,
                    body=assignment.value,
                    orelse=ast.Name(id=name, ctx=ast.Load()),
                ),
            )
            receipts.append({"binding": name})
            return ast.copy_location(replacement, statement)

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _pure_operand(node: ast.AST) -> bool:
    """Whether evaluating ``node`` twice is the same as evaluating it once:
    reads of names, constants, attributes and subscripts, and arithmetic or
    comparison over such reads.  A call (or anything else) is not."""

    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.Attribute):
        return _pure_operand(node.value)
    if isinstance(node, ast.Subscript):
        return _pure_operand(node.value) and _pure_operand(node.slice)
    if isinstance(node, ast.UnaryOp):
        return _pure_operand(node.operand)
    if isinstance(node, ast.BinOp):
        return _pure_operand(node.left) and _pure_operand(node.right)
    if isinstance(node, ast.Tuple):
        return all(_pure_operand(element) for element in node.elts)
    return False


# Builtin conversions and measures.  Over an argument of a builtin type each
# one is a function of its argument alone with no effect: a second
# evaluation, right after the first returned, gives the same value and
# raises nothing new.  (A user ``__int__``/``__len__`` with an effect would
# break this; the native lanes do not dispatch to one, lanes plan A7.)
_PURE_CONVERSION_BUILTINS = frozenset({
    "int", "float", "len", "abs", "ord", "min", "max",
})


def _rebound_names(
    tree: ast.AST, *, except_imports: frozenset[ast.alias] = frozenset(),
) -> frozenset[str]:
    """Every name the module binds anywhere (assignment, deletion, ``def``,
    ``class``, parameter, import, ``global``/``nonlocal``).  A builtin
    whose name is here is not proven to be the builtin."""

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(
            node.ctx, (ast.Store, ast.Del),
        ):
            names.add(node.id)
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias not in except_imports:
                    names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchAs) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
    return frozenset(names)


def _reevaluable_operand(node: ast.AST, rebound: frozenset[str]) -> bool:
    """Whether a chain's middle operand may be spelled twice: a pure read
    (``_pure_operand``), or one of ``_PURE_CONVERSION_BUILTINS`` (one
    positional argument, the name not rebound by the module) applied to
    such an operand."""

    if _pure_operand(node):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _PURE_CONVERSION_BUILTINS
        and node.func.id not in rebound
        and len(node.args) == 1
        and not node.keywords
        and not isinstance(node.args[0], ast.Starred)
        and _reevaluable_operand(node.args[0], rebound)
    )


def _normalize_chained_comparisons(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Spell ``a < b < c`` as ``a < b and b < c``.

    Program: ``if 0 < n < 10: r += 1`` (scratch c208).  Wrong record: the
    planner classifies a chained Compare as dispatch metadata and nothing
    lowered it, so the predicate became a minted root input (always 0).
    Rule: Python defines the chain as the conjunction of its adjacent
    comparisons, each middle operand evaluated once.  A pure middle operand
    reads the same value twice; a chain with an impure middle operand (a
    call) is refused by name rather than evaluated twice.

    Program: ``digits.isdigit() and 0 <= int(digits) <= 9``
    (``identity_concordance.identity_log_lzma_preset``) and
    ``eps < float(value) < hi`` (``dt_controller``; corpus c211).  Wrong
    record: every call was classed as effectful, so both whole-program
    targets were refused at source normalisation (and 22 more compiler
    sources hold ``len(x)``/``abs(x)``/``ord(c)`` middles).  Rule: a
    builtin conversion or measure of a pure operand, under a name the
    module never rebinds, is re-evaluable, and is spelled in place in both adjacent comparisons.
    The first occurrence stays where Python evaluates it, so a guarding
    ``and`` still short-circuits it, and the second runs only after the
    first returned.  It is never hoisted out of the expression.  Any other
    call keeps the refusal.

    Program: ``0 <= max(lows) <= min(highs)``
    (``identity_concordance.py`` 5983, ``CorrelationTable`` interval
    findings; corpus c972).  Wrong record: ``max`` was not in the measure
    set, so the bootstrap stopped at source normalisation 5 s in.  Rule:
    ``min``/``max`` of one pure operand is the same measure of a sequence
    as ``len``, under the same single-argument and not-rebound conditions.

    Program: ``f(d) == origin_cell(book, row[0]) == admission.row[0]``
    (``identity_concordance.py`` 14757, inside ``try/except ValueError``;
    corpus c973).  Wrong record: a user-call middle was refused, so the
    bootstrap stopped at source normalisation 9 s in.  Rule: Python's own
    equivalence, ``x < y <= z`` is ``x < y and y <= z`` with ``y``
    evaluated once.  Such a middle is bound once where Python evaluates
    it, inside the comparison that consumes it first,
    ``a < (t := m) and t < b``, and the next comparison reads ``t``.  ``t``
    is a fresh module-unique name.  Order, the single evaluation, the
    short-circuit (``b`` never runs after a false first comparison), the
    raise point and any guarding ``and`` are all Python's.  The walrus
    hoister leaves a ``NamedExpr`` inside ``and`` where it is.

    Program: ``all(0 <= callee_output_index(slot) < len(callee_outputs)
    for slot in declared_slots)`` (``ssa_llvm_backend.py`` 5075, and the
    filtered dict comprehension at 5449; corpus c979).  Wrong record: every
    chain with a bound middle inside a comprehension was refused, so a
    program whose closure reaches the LLVM backend stopped at source
    normalisation.  Rule: Python allows the same walrus in a comprehension's
    element and conditions, and binds its target in the scope that encloses
    the comprehension (PEP 572).  The name is fresh and module-unique and
    both of its occurrences sit in the one conjunction, so the chain is
    spelled exactly as it is outside a comprehension.  Python forbids that
    walrus in two places, and those keep the refusal: a comprehension's
    iterable expression (with every lambda and comprehension nested in it),
    and a comprehension whose enclosing scope is a class body.  A chain directly in a class body keeps it too: there the
    walrus would add an attribute to the class.
    """

    receipts: list[dict[str, Any]] = []
    rebound = _rebound_names(tree)
    spelled = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    spelled |= rebound
    counter = [0]

    def fresh_name() -> str:
        while True:
            counter[0] += 1
            name = f"_chain_middle_{counter[0]}"
            if name not in spelled:
                spelled.add(name)
                return name

    comprehensions = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    class Rewriter(ast.NodeTransformer):
        # Enclosing scope kinds, innermost last, and how many comprehension
        # iterable expressions enclose the node being visited.  A walrus may
        # bind in a function, a lambda or the module, and in a
        # comprehension's element or condition when the scope enclosing the
        # comprehensions is one of those.  Python carries the iterable
        # restriction into every scope nested in the iterable (a lambda, an
        # inner comprehension), so the count is not reset per scope.
        def __init__(self):
            super().__init__()
            self.scopes: list[type] = [ast.Module]
            self.iterables = 0

        def _scoped(self, node):
            self.scopes.append(type(node))
            try:
                return self.generic_visit(node)
            finally:
                self.scopes.pop()

        visit_FunctionDef = visit_AsyncFunctionDef = _scoped  # noqa: N815
        visit_Lambda = visit_ClassDef = _scoped  # noqa: N815
        visit_ListComp = visit_SetComp = _scoped  # noqa: N815
        visit_DictComp = visit_GeneratorExp = _scoped  # noqa: N815

        def visit_comprehension(self, node):  # noqa: N802
            node.target = self.visit(node.target)
            self.iterables += 1
            try:
                node.iter = self.visit(node.iter)
            finally:
                self.iterables -= 1
            node.ifs = [self.visit(condition) for condition in node.ifs]
            return node

        def _walrus_refusal(self) -> str | None:
            """Why Python would not take a walrus here, or None."""

            if self.scopes[-1] is ast.ClassDef:
                return "a class body, where binding it once would add a class attribute"
            if self.iterables:
                return ("a comprehension iterable expression, where Python "
                        "allows no binding")
            if self.scopes[-1] not in comprehensions:
                return None
            enclosing = next(
                scope for scope in reversed(self.scopes)
                if scope not in comprehensions)
            if enclosing is ast.ClassDef:
                return ("a comprehension in a class body, where Python "
                        "allows no binding")
            return None

        def visit_Compare(self, node):  # noqa: N802
            node = self.generic_visit(node)
            if len(node.ops) <= 1:
                return node
            middles = node.comparators[:-1]
            bound = [not _reevaluable_operand(middle, rebound) for middle in middles]
            refusal = self._walrus_refusal() if any(bound) else None
            if refusal is not None:
                impure = middles[bound.index(True)]
                raise ValueError(
                    "chained comparison at line "
                    f"{getattr(node, 'lineno', '?')} has a middle operand "
                    f"with effects ({ast.unparse(impure)!r}) inside "
                    f"{refusal}"
                )
            operands = [node.left, *node.comparators]
            # Operand i+1 is middle i. A bound middle is spelled as the
            # walrus at its first (right-hand) occurrence and as a load of
            # its name at its second (left-hand) occurrence.
            names = {index + 1: fresh_name() for index, flag in enumerate(bound) if flag}
            comparisons = []
            for index, operator in enumerate(node.ops):
                # A middle operand is the right side of one comparison and
                # the left side of the next: two occurrences, two AST
                # objects (graph nodes are keyed by occurrence).
                if index in names:
                    left = ast.copy_location(
                        ast.Name(id=names[index], ctx=ast.Load()), operands[index])
                elif index > 0:
                    left = copy.deepcopy(operands[index])
                else:
                    left = operands[index]
                right = operands[index + 1]
                if index + 1 in names:
                    right = ast.copy_location(ast.NamedExpr(
                        target=ast.copy_location(
                            ast.Name(id=names[index + 1], ctx=ast.Store()), right),
                        value=right,
                    ), right)
                comparison = ast.Compare(
                    left=left, ops=[operator],
                    comparators=[right],
                )
                ast.copy_location(comparison, operands[index])
                comparison.end_lineno = operands[index + 1].end_lineno
                comparison.end_col_offset = operands[index + 1].end_col_offset
                comparisons.append(comparison)
            receipts.append({
                "line": int(getattr(node, "lineno", -1)),
                "column": int(getattr(node, "col_offset", -1)),
                "comparisons": len(comparisons),
                "reevaluated_conversions": [
                    ast.unparse(middle) for middle, flag in zip(middles, bound)
                    if not flag and not _pure_operand(middle)
                ],
                "bound_middles": [
                    {"name": names[index + 1], "middle": ast.unparse(middle)}
                    for index, (middle, flag) in enumerate(zip(middles, bound))
                    if flag
                ],
            })
            conjunction = ast.BoolOp(op=ast.And(), values=comparisons)
            return ast.copy_location(conjunction, node)

    Rewriter().visit(tree)
    return tuple(receipts)


def _normalize_constant_membership(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Spell ``x in [1, 2, 3]`` as ``x == 1 or x == 2 or x == 3``.

    Program: ``if n in [6, 3, 4]: r = 1`` (fuzzer p3_25).  Wrong record:
    the membership against an inline literal reached the graph as a
    coordinator Call over a folded constant; no region and no resident
    query produced it, so its predicate had no value (refused at C
    emission).  Rule: Python defines membership in a literal collection as
    the disjunction of equalities with its members, in order (``not in``:
    the conjunction of inequalities).  Only numeric literal members and a
    pure left operand are spelled this way; any other membership keeps its
    existing lowering.
    """

    receipts: list[dict[str, Any]] = []

    def numeric(element: ast.AST) -> bool:
        return isinstance(element, ast.Constant) and isinstance(
            element.value, (bool, int, float)
        )

    class Rewriter(ast.NodeTransformer):
        def visit_Compare(self, node):  # noqa: N802
            node = self.generic_visit(node)
            if (
                len(node.ops) != 1
                or not isinstance(node.ops[0], (ast.In, ast.NotIn))
                or not isinstance(
                    node.comparators[0], (ast.List, ast.Tuple, ast.Set),
                )
                or not node.comparators[0].elts
                or not all(numeric(e) for e in node.comparators[0].elts)
                or not _pure_operand(node.left)
            ):
                return node
            negate = isinstance(node.ops[0], ast.NotIn)
            comparisons = []
            for index, member in enumerate(node.comparators[0].elts):
                comparison = ast.Compare(
                    left=(
                        node.left if index == 0 else copy.deepcopy(node.left)
                    ),
                    ops=[ast.NotEq() if negate else ast.Eq()],
                    comparators=[member],
                )
                ast.copy_location(comparison, node)
                comparisons.append(comparison)
            receipts.append({
                "line": int(getattr(node, "lineno", -1)),
                "column": int(getattr(node, "col_offset", -1)),
                "members": len(comparisons),
            })
            if len(comparisons) == 1:
                return comparisons[0]
            return ast.copy_location(ast.BoolOp(
                op=ast.And() if negate else ast.Or(), values=comparisons,
            ), node)

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _normalize_sequence_replication_display(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Spell ``[a, b] * 3`` as ``[a, b, a, b, a, b]``.

    Program: ``xs = [n, 7] * 3`` then ``len(xs) * 100 + xs[4]`` (corpus
    c722).  Wrong record: only a replication of one member has a birth (the
    fill of one value), so a wider row was refused by name.  A display of
    the same members is born, and a repeated pure member is an ordinary
    display (``[n, 7, n, 7]``).  Rule: a list row of two or more pure
    members times a literal count of at most 64 rows is the display of the
    repeated members, in order.  A row that is not pure would evaluate its
    members once in Python and more than once here, and a runtime count has
    no display; both keep the existing lowering.
    """

    receipts: list[dict[str, Any]] = []

    def literal_count(node: ast.AST) -> int | None:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and node.value >= 1
        ):
            return int(node.value)
        return None

    class Rewriter(ast.NodeTransformer):
        def visit_BinOp(self, node):  # noqa: N802
            node = self.generic_visit(node)
            if not isinstance(node.op, ast.Mult):
                return node
            for row, count_node in ((node.left, node.right), (node.right, node.left)):
                count = literal_count(count_node)
                if (
                    isinstance(row, ast.List)
                    and count is not None
                    and len(row.elts) >= 2
                    and len(row.elts) * count <= 64
                    and not any(isinstance(e, ast.Starred) for e in row.elts)
                    and all(_pure_operand(e) for e in row.elts)
                ):
                    members = [
                        element if repeat == 0 else copy.deepcopy(element)
                        for repeat in range(count)
                        for element in row.elts
                    ]
                    receipts.append({
                        "line": int(getattr(node, "lineno", -1)),
                        "column": int(getattr(node, "col_offset", -1)),
                        "members": len(members),
                    })
                    return ast.copy_location(
                        ast.List(elts=members, ctx=ast.Load()), node,
                    )
            return node

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _normalize_builtin_divmod(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Spell ``divmod(a, b)`` as ``(a // b, a % b)``.

    Program: ``q = divmod(n + 7, 5); q[0] * 10 + q[1]`` (fuzzer p8_25).
    Wrong record: the builtin reached the graph as an unlowered call whose
    tuple result had no producer (refused at C emission: "operand has no
    value").  Rule: for numbers Python defines ``divmod(a, b)`` as the pair
    ``(a // b, a % b)`` -- CPython computes float floor division through
    the same divmod -- so the pair of the two operators the compiler
    already lowers is the call.  Only the builtin is rewritten (a module
    that binds the name ``divmod`` keeps its call), and only over pure
    operands, which the pair evaluates twice.  An operand of a class with
    its own ``__divmod__`` is outside this rule.
    """

    receipts: list[dict[str, Any]] = []
    shadowed = any(
        (isinstance(node, ast.Name) and node.id == "divmod"
         and isinstance(node.ctx, (ast.Store, ast.Del)))
        or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)) and node.name == "divmod")
        or (isinstance(node, ast.arg) and node.arg == "divmod")
        or (isinstance(node, ast.alias)
            and (node.asname or node.name) == "divmod")
        for node in ast.walk(tree)
    )
    if shadowed:
        return ()

    class Rewriter(ast.NodeTransformer):
        def visit_Call(self, node):  # noqa: N802
            node = self.generic_visit(node)
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id != "divmod"
                or len(node.args) != 2
                or node.keywords
                or any(isinstance(arg, ast.Starred) for arg in node.args)
                or not all(_pure_operand(arg) for arg in node.args)
            ):
                return node
            left, right = node.args
            pair = ast.Tuple(
                elts=[
                    ast.copy_location(ast.BinOp(
                        left=left, op=ast.FloorDiv(), right=right,
                    ), node),
                    ast.copy_location(ast.BinOp(
                        left=copy.deepcopy(left), op=ast.Mod(),
                        right=copy.deepcopy(right),
                    ), node),
                ],
                ctx=ast.Load(),
            )
            receipts.append({
                "line": int(getattr(node, "lineno", -1)),
                "column": int(getattr(node, "col_offset", -1)),
            })
            return ast.copy_location(pair, node)

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _normalize_set_constructor(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Spell ``set(xs)`` and ``frozenset(xs)`` as a set comprehension.

    Program: ``values = [i % 3 for i in range(n)]; len(frozenset(values))``
    (the SSA interpreter thread's c470-c472).  Wrong record: the one-argument
    constructor became an ``aggregate_materialization`` keyed set that no
    pass fills (only list and tuple snapshots and dict copies have one), so
    ``len`` read an unwritten cell: 0 for n=7, where Python gives 3.  Rule:
    Python defines ``set(it)`` as the set of the members ``it`` yields, which
    is ``{v for v in it}``; a generator argument's own ``elt`` and clauses
    become the comprehension's.  The compiler already lowers a set
    comprehension as unique inserts.  Only the builtins are rewritten (a
    module that binds either name keeps its calls).  A ``frozenset`` result
    has no mutating method a program could call, so its members are the set
    comprehension's.
    """

    names = {"set", "frozenset"}
    shadowed = {
        name
        for node in ast.walk(tree)
        for name in (
            node.id if isinstance(node, ast.Name)
            and isinstance(node.ctx, (ast.Store, ast.Del)) else None,
            node.name if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ) else None,
            node.arg if isinstance(node, ast.arg) else None,
            (node.asname or node.name) if isinstance(node, ast.alias)
            else None,
        )
        if name in names
    }
    rewritable = names - shadowed
    if not rewritable:
        return ()
    used = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    }
    member = "_turing_set_member"
    while member in used:
        member = "_" + member
    receipts: list[dict[str, Any]] = []

    class Rewriter(ast.NodeTransformer):
        def visit_Call(self, node):  # noqa: N802
            node = self.generic_visit(node)
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in rewritable
                or len(node.args) != 1
                or node.keywords
                or isinstance(node.args[0], ast.Starred)
            ):
                return node
            argument = node.args[0]
            if isinstance(argument, (ast.Set, ast.List, ast.Tuple)) and all(
                isinstance(element, ast.Constant) for element in argument.elts
            ):
                # A literal table (``frozenset({"a", "b"})``, often a module
                # constant) is folded whole at compile time.
                return node
            if isinstance(argument, ast.GeneratorExp):
                comprehension = ast.SetComp(
                    elt=argument.elt, generators=argument.generators,
                )
            else:
                comprehension = ast.SetComp(
                    elt=ast.Name(id=member, ctx=ast.Load()),
                    generators=[ast.comprehension(
                        target=ast.Name(id=member, ctx=ast.Store()),
                        iter=argument, ifs=[], is_async=0,
                    )],
                )
            receipts.append({
                "line": int(getattr(node, "lineno", -1)),
                "column": int(getattr(node, "col_offset", -1)),
                "constructor": node.func.id,
            })
            return ast.copy_location(comprehension, node)

    Rewriter().visit(tree)
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


_MAPPING_ANNOTATIONS = frozenset({
    "dict", "Dict", "Mapping", "MutableMapping", "defaultdict",
    "OrderedDict",
})


def _normalize_stored_callable_defaults(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Call a never-rebound callable field's default function directly.

    Program: ``EngineCycleSim.step`` calls ``self.ignition_timing_policy(...)``
    with the dataclass field ``ignition_timing_policy: Callable[...] =
    mbt_ignition_timing_policy``.  Wrong record: a call through a field is a
    callable handed in at run time, so under a full-native contract it was
    refused as a host callback although the function it calls is source in
    the same module.  Rule: in a ``@dataclass`` (whose ``__init__`` copies
    the default onto the instance, so ``self.f(...)`` passes no ``self``; on
    a plain class the same attribute is a bound method), a class-level
    ``f: Callable[...] = g``, with
    ``g`` a function defined once at module level, no store, delete or
    ``setattr(self, ...)`` of ``self.f`` in its class and no other class in
    the module declaring ``f``, has ``g`` as its value in this program; each
    ``self.f(...)`` in the class's methods is spelled ``g(...)``, unless the
    method binds the name ``g`` itself.  Every rewrite leaves a receipt.
    """

    receipts: list[dict[str, Any]] = []

    def callable_annotation(annotation: ast.AST | None) -> bool:
        base = (
            annotation.value if isinstance(annotation, ast.Subscript)
            else annotation
        )
        if isinstance(base, ast.Attribute):
            return base.attr == "Callable"
        return isinstance(base, ast.Name) and base.id == "Callable"

    module_bindings: dict[str, int] = {}
    module_functions: set[str] = set()
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module_functions.add(statement.name)
            module_bindings[statement.name] = (
                module_bindings.get(statement.name, 0) + 1
            )
        for node in ast.walk(statement) if not isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) else ():
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                module_bindings[node.id] = module_bindings.get(node.id, 0) + 1
    single_functions = {
        name for name in module_functions if module_bindings.get(name) == 1
    }

    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    declared_by: dict[str, int] = {}
    for cls in classes:
        for member in cls.body:
            if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                declared_by[member.target.id] = declared_by.get(member.target.id, 0) + 1
            elif isinstance(member, ast.Assign):
                for target in member.targets:
                    if isinstance(target, ast.Name):
                        declared_by[target.id] = declared_by.get(target.id, 0) + 1

    def rebound_fields(cls: ast.ClassDef) -> set[str] | None:
        fields: set[str] = set()
        for node in ast.walk(cls):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            elif isinstance(node, ast.Delete):
                targets = list(node.targets)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"setattr", "delattr"}
                and (not node.args or (
                    isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "self"
                ))
            ):
                return None
            for target in targets:
                for inner in ast.walk(target):
                    if (
                        isinstance(inner, ast.Attribute)
                        and isinstance(inner.value, ast.Name)
                        and inner.value.id == "self"
                    ):
                        fields.add(inner.attr)
        return fields

    def binds_name(function: ast.AST, name: str) -> bool:
        arguments = function.args
        formals = [
            *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
            *([arguments.vararg] if arguments.vararg else []),
            *([arguments.kwarg] if arguments.kwarg else []),
        ]
        if any(argument.arg == name for argument in formals):
            return True
        return any(
            (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
             and node.id == name)
            or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)) and node.name == name)
            or (isinstance(node, (ast.Global, ast.Nonlocal))
                and name in node.names)
            for node in ast.walk(function)
        )

    def is_dataclass(cls: ast.ClassDef) -> bool:
        for decorator in cls.decorator_list:
            target = (
                decorator.func if isinstance(decorator, ast.Call) else decorator
            )
            if (
                isinstance(target, ast.Name) and target.id == "dataclass"
            ) or (
                isinstance(target, ast.Attribute)
                and target.attr == "dataclass"
            ):
                return True
        return False

    for cls in classes:
        if not is_dataclass(cls):
            continue
        defaults: dict[str, str] = {}
        for member in cls.body:
            if (
                isinstance(member, ast.AnnAssign)
                and isinstance(member.target, ast.Name)
                and callable_annotation(member.annotation)
                and isinstance(member.value, ast.Name)
                and member.value.id in single_functions
                and declared_by.get(member.target.id) == 1
            ):
                defaults[member.target.id] = member.value.id
        if not defaults:
            continue
        rebound = rebound_fields(cls)
        if rebound is None:
            continue
        defaults = {
            field: function for field, function in defaults.items()
            if field not in rebound
        }
        if not defaults:
            continue
        for method in cls.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(method):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                    and node.func.attr in defaults
                ):
                    continue
                function = defaults[node.func.attr]
                if binds_name(method, function):
                    continue
                receipts.append({
                    "line": int(getattr(node, "lineno", -1)),
                    "column": int(getattr(node, "col_offset", -1)),
                    "receiver": f"{cls.name}.{node.func.attr}",
                    "function": function,
                })
                replacement = ast.Name(id=function, ctx=ast.Load())
                ast.copy_location(replacement, node.func)
                node.func = replacement
    return tuple(receipts)


def _normalize_dataclass_constructor(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Write out the ``__init__`` that ``@dataclass`` generates.

    Program: ``@dataclass class Acc: total: int``; ``acc = Acc(a);
    add(acc, b); return acc.total * 100 + a``, ``add`` storing into
    ``acc.total``.  Wrong record: with no ``__init__`` in the source the
    construction is a record literal, whose field IS the caller's value
    ``a``; the store through ``acc`` then changed ``a`` itself (a=-3, b=4:
    101, Python 97), and two records built from one value shared it.  The
    same class with an authored ``__init__`` has its own storage per
    construction.  Rule: Python's decorator generates that ``__init__``
    (one parameter per field in order, each assigned on ``self``), so a
    dataclass one of whose fields is stored through a parameter gets it in
    its source and is constructed as every other class is.  So does one
    stored through a name a function returned it to (``p = make(a); p.total =
    p.total + b``) or through the field that holds it (``box.acc.total =
    b``): neither is a literal the write could revise, and the write was
    dropped (12 of 16 wrong).

    Left as declared, to be refused by name where it cannot be carried: a
    class with bases, ``__post_init__``, decorator arguments, a field that is
    not ``int``, ``float`` or ``bool``, or a default that is not a literal
    (a ``field(...)`` default is not).  The field types are the ones measured
    against Python: a ``float32`` slot is refused by the call adapter
    (``vec2`` in ``test_record_field_rebinding``, authored ``__init__`` too),
    and record, list and array fields are not measured.  Also one
    whose field some function stores through a parameter with NO annotation
    (``def put(record, v): record.total = ...``): such a callee has no class
    for ``record`` and its store is dropped, so a class with slots answers
    the construction's value (an authored ``__init__`` does: 12 of 16 port
    combinations wrong).  Refusing the read is the only right answer here
    until that parameter takes its class from the call.
    """

    receipts: list[dict[str, Any]] = []

    def last_name(node: ast.AST | None) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                node = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return ""
        if isinstance(node, ast.Subscript):
            node = node.value
        if isinstance(node, ast.Attribute):
            return node.attr
        return node.id if isinstance(node, ast.Name) else ""

    every_method = {
        id(member) for owner in ast.walk(tree)
        if isinstance(owner, ast.ClassDef) for member in owner.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def returns_class(function: ast.AST, name: str) -> bool:
        return last_name(function.returns) == name or any(
            isinstance(node, ast.Return) and isinstance(node.value, ast.Call)
            and last_name(node.value.func) == name
            for node in ast.walk(function)
        )

    def stored_through_result(cls: ast.ClassDef, fields: set[str]) -> bool:
        makers = {
            function.name for function in ast.walk(tree)
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
            and returns_class(function, cls.name)
        }
        holders = {
            member.target.id for owner in ast.walk(tree)
            if isinstance(owner, ast.ClassDef) for member in owner.body
            if isinstance(member, ast.AnnAssign)
            and isinstance(member.target, ast.Name)
            and any(
                isinstance(part, ast.AST) and last_name(part) == cls.name
                for part in (
                    member.annotation, *ast.walk(member.annotation),
                )
            )
        }

        def names_it(value: ast.AST | None) -> bool:
            return (
                isinstance(value, ast.Call)
                and last_name(value.func) in makers
            ) or (isinstance(value, ast.Attribute) and value.attr in holders)

        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            names = {
                target.id for node in ast.walk(function)
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr))
                and names_it(node.value)
                for target in (
                    node.targets if isinstance(node, ast.Assign)
                    else [node.target]
                )
                if isinstance(target, ast.Name)
            }
            if any(
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store) and node.attr in fields
                and (
                    names_it(node.value) or (
                        isinstance(node.value, ast.Name)
                        and node.value.id in names
                    )
                )
                for node in ast.walk(function)
            ):
                return True
        return False

    def stored_through_parameter(cls: ast.ClassDef, fields: set[str]) -> bool:
        stored = stored_through_result(cls, fields)
        own_methods = {
            id(member) for member in cls.body
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = (
                *function.args.posonlyargs, *function.args.args,
                *function.args.kwonlyargs,
            )
            stored_names = {
                node.value.id for node in ast.walk(function)
                if isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and node.attr in fields
                and isinstance(node.value, ast.Name)
            }
            for position, argument in enumerate(arguments):
                if argument.arg not in stored_names:
                    continue
                if (
                    (id(function) in own_methods and position == 0)
                    or last_name(argument.annotation) == cls.name
                ):
                    stored = True
                elif argument.annotation is None and not (
                    position == 0 and id(function) in every_method
                ):
                    return False
        return stored

    for cls in [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]:
        if cls.bases or cls.keywords or len(cls.decorator_list) != 1 or (
            isinstance(cls.decorator_list[0], ast.Call)
            or last_name(cls.decorator_list[0]) != "dataclass"
        ):
            continue
        if any(
            isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
            and member.name in {"__init__", "__new__", "__post_init__"}
            for member in cls.body
        ):
            continue
        fields = [
            member for member in cls.body
            if isinstance(member, ast.AnnAssign)
            and isinstance(member.target, ast.Name)
            and last_name(member.annotation) != "ClassVar"
        ]
        if not fields or any(
            last_name(member.annotation) not in {"int", "float", "bool"}
            for member in fields
        ):
            continue

        def literal(node: ast.AST) -> bool:
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                node = node.operand
            return isinstance(node, ast.Constant)

        if not all(
            member.value is None or literal(member.value) for member in fields
        ) or not stored_through_parameter(
            cls, {member.target.id for member in fields},
        ):
            continue

        def located(node: ast.AST, source: ast.AST) -> Any:
            for child in ast.walk(node):
                ast.copy_location(child, source)
            return node

        initializer = ast.parse("def __init__(self): pass").body[0]
        located(initializer, fields[0])
        initializer.args.args.extend(
            located(ast.arg(
                arg=member.target.id,
                annotation=copy.deepcopy(member.annotation),
            ), member)
            for member in fields
        )
        initializer.args.defaults = [
            copy.deepcopy(member.value) for member in fields
            if member.value is not None
        ]
        initializer.body = [
            located(ast.Assign(
                targets=[ast.Attribute(
                    value=ast.Name(id="self", ctx=ast.Load()),
                    attr=member.target.id, ctx=ast.Store(),
                )],
                value=ast.Name(id=member.target.id, ctx=ast.Load()),
            ), member)
            for member in fields
        ]
        cls.body.insert(cls.body.index(fields[-1]) + 1, initializer)
        receipts.append({
            "line": int(getattr(cls, "lineno", -1)),
            "column": int(getattr(cls, "col_offset", -1)),
            "dataclass_constructor": cls.name,
            "fields": tuple(member.target.id for member in fields),
        })
    return tuple(receipts)


def _normalize_field_mapping_setdefault(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Spell ``r = self.f.setdefault(k, v)`` as its selection on a dict field.

    Program: ``EngineCycleSim._step_once``: ``base =
    self._circuit_base.setdefault(cid, (float(...), float(...)))`` with
    ``self._circuit_base: dict = {}``.  Wrong record: deployment lowers a
    mapping ``setdefault`` only as the child-pool row a ``setdefault(k,
    []).append(...)`` selects, and refused this one ("mapping child
    setdefault requires a proved empty mutable default").  Rule: for a dict
    Python defines ``setdefault`` as exactly: evaluate the key and the
    default once, store the default under the key when the key is absent,
    and yield the value under the key -- the membership query, keyed store
    and keyed read the compiler already lowers.  Only a ``self`` field every
    assignment of which in its class is a dict display, a dict
    comprehension, ``dict(...)`` or a mapping-annotated one of those is
    rewritten, in a statement that is the call or assigns it to one name.
    An empty list, set or dict display default keeps the child-pool form.
    """

    receipts: list[dict[str, Any]] = []
    counter = [0]

    def mapping_value(value: ast.AST | None) -> bool:
        return isinstance(value, (ast.Dict, ast.DictComp)) or (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "dict"
        )

    def annotation_is_mapping(annotation: ast.AST | None) -> bool:
        if annotation is None:
            return False
        base = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        if isinstance(base, ast.Attribute):
            return base.attr in _MAPPING_ANNOTATIONS
        return isinstance(base, ast.Name) and base.id in _MAPPING_ANNOTATIONS

    def self_field(node: ast.AST) -> str | None:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            return node.attr
        return None

    def mapping_fields(cls: ast.ClassDef) -> frozenset[str]:
        verdict: dict[str, bool] = {}
        for node in ast.walk(cls):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    name = self_field(target)
                    if name is not None:
                        verdict[name] = verdict.get(name, True) and mapping_value(node.value)
                    elif not isinstance(target, ast.Name):
                        for inner in ast.walk(target):
                            name = self_field(inner)
                            if name is not None:
                                verdict[name] = False
            elif isinstance(node, ast.AnnAssign):
                name = self_field(node.target)
                if name is not None and node.value is not None:
                    verdict[name] = verdict.get(name, True) and mapping_value(node.value)
                elif name is not None and not annotation_is_mapping(node.annotation):
                    verdict[name] = False
            elif isinstance(node, (ast.AugAssign, ast.Delete, ast.For, ast.With, ast.NamedExpr)):
                targets = (
                    node.targets if isinstance(node, ast.Delete)
                    else [item.optional_vars for item in node.items if item.optional_vars]
                    if isinstance(node, ast.With)
                    else [node.target]
                )
                for target in targets:
                    for inner in ast.walk(target):
                        name = self_field(inner)
                        if name is not None:
                            verdict[name] = False
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"setattr", "delattr"}
                and (
                    not node.args
                    or isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
                )
            ):
                # Only ``setattr(self, ...)`` can rebind one of this class's
                # fields; ``setattr(self.state, flag, False)``
                # (engine_cycle_sim) writes another object's attribute.
                return frozenset()
        return frozenset(name for name, ok in verdict.items() if ok)

    def keeps_child_pool(default: ast.AST) -> bool:
        return (
            isinstance(default, (ast.List, ast.Set)) and not default.elts
            or isinstance(default, ast.Dict) and not default.keys
        )

    def setdefault_call(value: ast.AST, fields: frozenset[str]):
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "setdefault"
            and self_field(value.func.value) in fields
            and not value.keywords
            and len(value.args) == 2
            and not any(isinstance(arg, ast.Starred) for arg in value.args)
            and not keeps_child_pool(value.args[1])
        ):
            return None
        return value

    def rewrite(statements: list[ast.stmt], fields: frozenset[str]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for statement in statements:
            for field_name in ("body", "orelse", "finalbody"):
                inner = getattr(statement, field_name, None)
                if isinstance(inner, list) and inner and not isinstance(
                    statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    setattr(statement, field_name, rewrite(inner, fields))
            if isinstance(statement, ast.Try):
                for handler in statement.handlers:
                    handler.body = rewrite(handler.body, fields)
            call = None
            target = None
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                call = setdefault_call(statement.value, fields)
                target = statement.targets[0]
            elif isinstance(statement, ast.Expr):
                call = setdefault_call(statement.value, fields)
            if call is None:
                result.append(statement)
                continue
            counter[0] += 1
            key_name = f"__turing_setdefault_key_{counter[0]}"
            value_name = f"__turing_setdefault_value_{counter[0]}"
            receiver = call.func.value

            def load(name):
                return ast.Name(id=name, ctx=ast.Load())

            def mapping():
                return ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                     attr=receiver.attr, ctx=ast.Load())

            replacement = [
                ast.Assign(targets=[ast.Name(id=key_name, ctx=ast.Store())], value=call.args[0]),
                ast.Assign(targets=[ast.Name(id=value_name, ctx=ast.Store())], value=call.args[1]),
                ast.If(
                    test=ast.Compare(left=load(key_name), ops=[ast.NotIn()], comparators=[mapping()]),
                    body=[ast.Assign(
                        targets=[ast.Subscript(value=mapping(), slice=load(key_name), ctx=ast.Store())],
                        value=load(value_name),
                    )],
                    orelse=[],
                ),
            ]
            if target is not None:
                replacement.append(ast.Assign(
                    targets=[ast.Name(id=target.id, ctx=ast.Store())],
                    value=ast.Subscript(value=mapping(), slice=load(key_name), ctx=ast.Load()),
                ))
            for node in replacement:
                ast.copy_location(node, statement)
                ast.fix_missing_locations(node)
            result.extend(replacement)
            receipts.append({
                "line": int(getattr(statement, "lineno", -1)),
                "column": int(getattr(statement, "col_offset", -1)),
                "receiver": f"self.{receiver.attr}",
            })
        return result

    for cls in [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]:
        fields = mapping_fields(cls)
        if not fields:
            continue
        for member in cls.body:
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                member.body = rewrite(member.body, fields)
    return tuple(receipts)


def _normalize_mapping_get(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Spell ``d.get(k)`` and ``d.get(k, e)`` as ``d[k] if k in d else e``.

    Program: ``d = {1: n, 2: 5}; v = d.get(n)`` then ``-1 if v is None
    else v`` (silent lane, scratch s45/b; WRONG at ``main``).  Wrong
    record: the keyed lookup's absent branch yielded 0 -- for a missing
    default and for a non-literal one alike (``d.get(n, m)`` gave 0 for
    ``m``) -- so ``v is None`` was false (clean audit).  Rule: for a
    mapping Python defines ``get`` as exactly this selection, which the
    compiler already lowers (the membership query, the keyed read and the
    optional ``None`` arm).  Only a receiver every binding of which in its
    function is a dict display, a dict comprehension, ``dict(...)``, or a
    mapping annotation is rewritten, with a pure key and a name or constant
    default (each evaluated once either way).  A numeric literal default
    keeps the lookup-or-default helper, which is exact.
    """

    receipts: list[dict[str, Any]] = []

    def annotation_is_mapping(annotation: ast.AST | None) -> bool:
        if annotation is None:
            return False
        base = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        if isinstance(base, ast.Attribute):
            return base.attr in _MAPPING_ANNOTATIONS
        return isinstance(base, ast.Name) and base.id in _MAPPING_ANNOTATIONS

    def mapping_value(value: ast.AST | None) -> bool:
        return isinstance(value, (ast.Dict, ast.DictComp)) or (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "dict"
        )

    def mapping_names(function: ast.AST) -> frozenset[str]:
        verdict: dict[str, bool] = {}

        def bind(name: str, is_mapping: bool) -> None:
            verdict[name] = verdict.get(name, True) and is_mapping

        arguments = function.args
        for argument in (
            *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
        ):
            bind(argument.arg, annotation_is_mapping(argument.annotation))
        for extra in (arguments.vararg, arguments.kwarg):
            if extra is not None:
                bind(extra.arg, False)
        for node in ast.walk(function):
            if node is not function and isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                       ast.ClassDef),
            ):
                # A nested scope may rebind the name; refuse it there too.
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Name) and isinstance(
                        inner.ctx, ast.Store
                    ):
                        bind(inner.id, False)
                continue
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bind(target.id, mapping_value(node.value))
            elif isinstance(node, ast.AnnAssign) and isinstance(
                node.target, ast.Name
            ):
                bind(
                    node.target.id,
                    annotation_is_mapping(node.annotation)
                    and (node.value is None or mapping_value(node.value)),
                )
        plain_targets = {
            id(target)
            for node in ast.walk(function)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        } | {
            id(node.target)
            for node in ast.walk(function)
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
        }
        # Any other store (a loop target, ``with ... as``, an augmented
        # assignment, a tuple target, a walrus, a ``del``) is not a proven
        # mapping binding.
        for node in ast.walk(function):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and id(node) not in plain_targets
            ):
                bind(node.id, False)
        return frozenset(name for name, ok in verdict.items() if ok)

    class Rewriter(ast.NodeTransformer):
        def __init__(self, mappings: frozenset[str]) -> None:
            self.mappings = mappings

        def visit_Call(self, node):  # noqa: N802
            node = self.generic_visit(node)
            func = node.func
            if (
                not isinstance(func, ast.Attribute)
                or func.attr != "get"
                or not isinstance(func.value, ast.Name)
                or func.value.id not in self.mappings
                or node.keywords
                or len(node.args) not in (1, 2)
                or any(isinstance(arg, ast.Starred) for arg in node.args)
                or not _pure_operand(node.args[0])
            ):
                return node
            if len(node.args) == 2:
                default = node.args[1]
                if not isinstance(default, (ast.Name, ast.Constant)):
                    return node
                if isinstance(default, ast.Constant) and isinstance(
                    default.value, (int, float)
                ) and not isinstance(default.value, bool):
                    return node
                default = copy.deepcopy(default)
            else:
                default = ast.copy_location(ast.Constant(value=None), node)
            key = node.args[0]
            receiver = func.value
            selection = ast.IfExp(
                test=ast.copy_location(ast.Compare(
                    left=copy.deepcopy(key), ops=[ast.In()],
                    comparators=[ast.copy_location(ast.Name(
                        id=receiver.id, ctx=ast.Load(),
                    ), receiver)],
                ), node),
                body=ast.copy_location(ast.Subscript(
                    value=ast.copy_location(ast.Name(
                        id=receiver.id, ctx=ast.Load(),
                    ), receiver),
                    slice=key, ctx=ast.Load(),
                ), node),
                orelse=default,
            )
            receipts.append({
                "line": int(getattr(node, "lineno", -1)),
                "column": int(getattr(node, "col_offset", -1)),
                "receiver": receiver.id,
            })
            return ast.copy_location(selection, node)

    for function in [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]:
        mappings = mapping_names(function)
        if not mappings:
            continue
        rewriter = Rewriter(mappings)
        function.body = [rewriter.visit(statement) for statement in function.body]
    if receipts:
        ast.fix_missing_locations(tree)
    return tuple(receipts)


def _normalize_binary_short_circuit(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Right-nest every n-ary ``and``/``or`` into binary operators.

    Python evaluates ``a and b and c`` exactly as ``a and (b and c)``: the
    same operands, in the same order, each at most once, with the same
    result value.  A binary operator's second operand is then the whole
    guarded remainder, which is the arm the short-circuit conditional owns
    (``_short_circuit_control_program``).  The nested operator spans its
    operands' authored source, so lexical ownership reads real extents.
    """

    receipts: list[dict[str, Any]] = []

    class Rewriter(ast.NodeTransformer):
        def visit_BoolOp(self, node):  # noqa: N802
            node = self.generic_visit(node)
            if len(node.values) <= 2:
                return node
            receipts.append({
                "line": int(getattr(node, "lineno", -1)),
                "column": int(getattr(node, "col_offset", -1)),
                "operands": len(node.values),
                "operator": type(node.op).__name__,
            })
            remainder = node.values[-1]
            for operand in reversed(node.values[1:-1]):
                nested = ast.BoolOp(op=type(node.op)(), values=[operand, remainder])
                nested.lineno = operand.lineno
                nested.col_offset = operand.col_offset
                nested.end_lineno = remainder.end_lineno
                nested.end_col_offset = remainder.end_col_offset
                remainder = nested
            node.values = [node.values[0], remainder]
            return node

    Rewriter().visit(tree)
    return tuple(receipts)


def _normalize_loop_else(
    tree: ast.Module,
) -> tuple[dict[str, Any], ...]:
    """Lower a loop's ``else`` arm to the conditional Python defines it as.

    Program: ``for i in range(10): if i * i > n: break`` with ``else: return
    -1`` then ``return i`` (scratch c106).  Wrong record: Control IR has no
    loop ``else``; the arm was laid after the loop unconditionally, so every
    exit -- the ``break`` included -- returned -1 (also at the session base,
    with a clean audit).  Rule: ``for/while ... else E`` runs E exactly when
    no ``break`` of THAT loop ran.  Each such ``break`` first sets a private
    flag, and E follows the loop under ``if not flag``.  Breaks of nested
    loops and nested definitions are their own.  A loop with no break runs
    E unconditionally.  The synthesized statements carry the source
    positions of the ``break`` and of E, so lexical ownership reads real
    extents.
    """

    receipts: list[dict[str, Any]] = []

    def own_breaks(statements: list[ast.stmt]) -> list[ast.Break]:
        found: list[ast.Break] = []

        def walk(node: ast.AST) -> None:
            if isinstance(node, ast.Break):
                found.append(node)
                return
            if isinstance(node, (
                ast.For, ast.AsyncFor, ast.While,
                ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                ast.ClassDef,
            )):
                return
            for child in ast.iter_child_nodes(node):
                walk(child)

        for statement in statements:
            walk(statement)
        return found

    def located(node: ast.AST, source: ast.AST, end: ast.AST | None = None):
        end = end or source
        node.lineno = source.lineno
        node.col_offset = source.col_offset
        node.end_lineno = getattr(end, "end_lineno", source.lineno)
        node.end_col_offset = getattr(end, "end_col_offset", source.col_offset)
        return ast.fix_missing_locations(node)

    class Rewriter(ast.NodeTransformer):
        def rewrite_block(self, statements: list[ast.stmt]) -> list[ast.stmt]:
            rewritten: list[ast.stmt] = []
            for statement in statements:
                statement = self.visit(statement)
                if (
                    isinstance(statement, (ast.For, ast.AsyncFor, ast.While))
                    and statement.orelse
                ):
                    rewritten.extend(self.lower(statement))
                else:
                    rewritten.append(statement)
            return rewritten

        def lower(self, loop: ast.stmt) -> list[ast.stmt]:
            orelse = list(loop.orelse)
            loop.orelse = []
            # The loop's extent no longer includes the arm: the arm runs
            # after the loop, and readers of the loop's exit values there
            # are post-loop reads.
            loop.end_lineno = getattr(loop.body[-1], "end_lineno", loop.end_lineno)
            loop.end_col_offset = getattr(
                loop.body[-1], "end_col_offset", loop.end_col_offset,
            )
            breaks = own_breaks(loop.body)
            receipts.append({
                "line": int(loop.lineno),
                "column": int(loop.col_offset),
                "breaks": len(breaks),
            })
            if not breaks:
                return [loop, *orelse]
            flag = f"__turing_loop_broke_{loop.lineno}_{loop.col_offset}"
            first, last = orelse[0], orelse[-1]

            class BreakFlag(ast.NodeTransformer):
                def generic_visit(self, node):  # noqa: D401
                    if isinstance(node, (
                        ast.For, ast.AsyncFor, ast.While,
                        ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                        ast.ClassDef,
                    )) and node is not loop:
                        return node
                    for field, value in ast.iter_fields(node):
                        if isinstance(value, list) and value and all(
                            isinstance(item, ast.stmt) for item in value
                        ):
                            expanded: list[ast.stmt] = []
                            for item in value:
                                if isinstance(item, ast.Break) and any(
                                    item is own for own in breaks
                                ):
                                    expanded.append(located(ast.Assign(
                                        targets=[ast.Name(id=flag, ctx=ast.Store())],
                                        value=ast.Constant(value=True),
                                    ), item))
                                    expanded.append(item)
                                else:
                                    expanded.append(self.visit(item))
                            setattr(node, field, expanded)
                        elif isinstance(value, ast.AST):
                            self.visit(value)
                    return node

            BreakFlag().generic_visit(loop)
            initial = located(ast.Assign(
                targets=[ast.Name(id=flag, ctx=ast.Store())],
                value=ast.Constant(value=False),
            ), breaks[0])
            guard = located(ast.If(
                test=ast.UnaryOp(
                    op=ast.Not(), operand=ast.Name(id=flag, ctx=ast.Load()),
                ),
                body=orelse,
                orelse=[],
            ), first, last)
            return [initial, loop, guard]

        def generic_visit(self, node):  # noqa: D401
            for field, value in ast.iter_fields(node):
                if isinstance(value, list) and value and all(
                    isinstance(item, ast.stmt) for item in value
                ):
                    setattr(node, field, self.rewrite_block(value))
                elif isinstance(value, list):
                    setattr(node, field, [
                        self.visit(item) if isinstance(item, ast.AST) else item
                        for item in value
                    ])
                elif isinstance(value, ast.AST):
                    setattr(node, field, self.visit(value))
            return node

    Rewriter().visit(tree)
    return tuple(receipts)
