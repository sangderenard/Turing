"""Normalize destructuring assignments into evaluate-once scalar assignments.

The ProcessGraph assignment path is deliberately simple: one target receives
one value.  Python destructuring is lowered to that vocabulary before graph
ingestion so every authored target goes through the ordinary assignment path.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterator


def normalize_optional_tuple_fields(tree, member_annotations, python_types):
    """Lower a closed scalar tuple field to its ordered record slots and presence bit.

    Every occurrence must be a direct receiver access. Each write is a tuple
    display or None, possibly selected by an expression. Physical fields cite
    the original declaration and the ordinary record compiler owns their state.
    """
    from ..transmogrifier.graph.graph_express2 import (
        _annotate_visual_source_owners, _class_schema_from_ast, method_receiver_formal,
    )
    from .concordance_declarations import CLASS_FIELD_DECLARATION, FieldFact, INGESTION
    from .identity_concordance import Derived, Mode, current_identity_book

    def is_none(value):
        return isinstance(value, ast.Constant) and value.value is None

    def supported_write(value, width):
        if isinstance(value, ast.IfExp):
            return supported_write(value.body, width) and supported_write(value.orelse, width)
        return is_none(value) or (
            isinstance(value, ast.Tuple) and len(value.elts) == width
            and not any(isinstance(member, ast.Starred) for member in value.elts)
        )

    book = current_identity_book()
    scalar_zeros = {"float": 0.0, "int": 0, "bool": False}
    for definition in tuple(node for node in tree.body if isinstance(node, ast.ClassDef)):
        methods = {method: method_receiver_formal(method) for method in definition.body
                   if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))}
        owners = {node: method for method in methods for node in ast.walk(method)}
        parents = {child: node for node in owners for child in ast.iter_child_nodes(node)}
        carried = dict(getattr(definition, "_turing_initializer_declarations", ()))
        declarations = tuple(
            node for node in owners
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute)
            and isinstance(node.target.value, ast.Name)
            and node.target.value.id == methods[owners[node]]
        ) + tuple(carried)
        declarations = tuple(node for node in declarations
                             if set(python_types(node.annotation)) == {"builtins.NoneType", "builtins.tuple"})
        if not declarations:
            continue
        _annotate_visual_source_owners(tree)
        class_row = _class_schema_from_ast(definition)["class_node_id"]
        if class_row is None:
            continue
        for declaration in declarations:
            field = declaration.target.attr
            declaration_owner = owners.get(declaration)
            if declaration_owner is not None and declaration_owner.name not in {"__init__", "__post_init__"}:
                continue
            members = member_annotations(declaration.annotation)
            if not members or not all(isinstance(member, ast.Name) and member.id in scalar_zeros for member in members):
                continue
            uses = tuple(node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == field)
            if not uses or any(node not in owners or not isinstance(node.value, ast.Name)
                   or node.value.id != methods[owners[node]] or isinstance(node.ctx, ast.Del) for node in uses):
                continue
            writes = {parents[node] for node in uses if isinstance(node.ctx, ast.Store)}
            if any(not isinstance(write, (ast.Assign, ast.AnnAssign))
                   or (isinstance(write, ast.Assign) and len(write.targets) != 1)
                   or not supported_write(write.value, len(members)) for write in writes):
                continue
            row = (*class_row[:2], field)
            if carried.get(declaration) is not None:
                incumbent = book.page(CLASS_FIELD_DECLARATION).latest(row)
                mode = Mode.REVISE if isinstance(incumbent, FieldFact) and not incumbent.annotation else Mode.CONCORD
                book.post(
                    CLASS_FIELD_DECLARATION, row,
                    FieldFact("instance", ast.unparse(declaration.annotation), ()),
                    stage=INGESTION, provenance=Derived((carried[declaration],)), mode=mode,
                )
            cell = book.latest_ref(CLASS_FIELD_DECLARATION, row)
            if cell is None:
                continue
            slots = tuple(f"_turing_tuple_{field}_{index}" for index in range(len(members)))
            presence = f"_turing_tuple_{field}_present"
            occupied = {node.attr for node in ast.walk(definition) if isinstance(node, ast.Attribute)}
            if occupied.intersection((*slots, presence)):
                continue
            occupied_names = {node.id for node in owners if isinstance(node, ast.Name)}
            temporaries = tuple(f"_turing_tuple_input_{field}_{index}" for index in range(len(members)))
            if occupied_names.intersection(temporaries):
                continue
            if declaration_owner is None:
                # The original initializer is outside the executable slice.
                # Keep its proven None default on the native instance slots,
                # so a newly materialized receiver starts absent.
                for slot, annotation, value in (
                    *((slot, member.id, scalar_zeros[member.id])
                      for slot, member in zip(slots, members, strict=True)),
                    (presence, "bool", False),
                ):
                    statement = ast.copy_location(ast.AnnAssign(
                        target=ast.Name(id=slot, ctx=ast.Store()),
                        annotation=ast.Name(id=annotation, ctx=ast.Load()),
                        value=ast.Constant(value), simple=1,
                    ), declaration)
                    statement._turing_tuple_field_declaration = cell
                    definition.body.append(statement)

            class Lower(ast.NodeTransformer):
                def visit_Attribute(self, node):
                    if node not in uses or not isinstance(node.ctx, ast.Load):
                        return self.generic_visit(node)
                    def read_slot(slot):
                        return ast.Attribute(value=ast.Name(id=node.value.id, ctx=ast.Load()),
                                             attr=slot, ctx=ast.Load())

                    payload = ast.Tuple(elts=[read_slot(slot) for slot in slots], ctx=ast.Load())
                    return ast.copy_location(ast.IfExp(
                        test=read_slot(presence),
                        body=payload, orelse=ast.Constant(None),
                    ), node)

                def visit_Assign(self, node):
                    if node not in writes:
                        return self.generic_visit(node)
                    return self.store(node, node.targets[0].value, self.visit(node.value))

                def visit_AnnAssign(self, node):
                    if node not in writes:
                        return self.generic_visit(node)
                    return self.store(node, node.target.value, self.visit(node.value))

                def store(self, origin, receiver, value):
                    if isinstance(value, ast.IfExp):
                        return [ast.copy_location(ast.If(
                            test=value.test, body=self.store(origin, receiver, value.body),
                            orelse=self.store(origin, receiver, value.orelse),
                        ), origin)]
                    present = not is_none(value)
                    statements = []
                    if present:
                        for name, item in zip(temporaries, value.elts, strict=True):
                            statements.append(ast.copy_location(ast.Assign(
                                targets=[ast.Name(id=name, ctx=ast.Store())], value=item,
                            ), origin))
                    if present or origin is declaration:
                        for index, (slot, member) in enumerate(zip(slots, members, strict=True)):
                            field_value = (ast.Name(id=temporaries[index], ctx=ast.Load()) if present
                                           else ast.Constant(scalar_zeros[member.id]))
                            statements.append(self.field_write(origin, receiver, slot, member.id, field_value))
                    statements.append(self.field_write(origin, receiver, presence, "bool", ast.Constant(present)))
                    return statements

                @staticmethod
                def field_write(origin, receiver, slot, annotation, value):
                    target = ast.Attribute(value=ast.Name(id=receiver.id, ctx=ast.Load()),
                                           attr=slot, ctx=ast.Store())
                    if origin is declaration:
                        statement = ast.AnnAssign(
                            target=target, annotation=ast.Name(id=annotation, ctx=ast.Load()),
                            value=value, simple=0,
                        )
                        statement._turing_tuple_field_declaration = cell
                    else:
                        statement = ast.Assign(targets=[target], value=value)
                    return ast.copy_location(statement, origin)

            Lower().visit(definition)
    ast.fix_missing_locations(tree)


@dataclass(frozen=True, slots=True)
class AssignmentNormalizationReceipt:
    line: int
    target_count: int
    temporary_names: tuple[str, ...]
    projections: tuple[tuple[str, int, str], ...] = ()
    scope: str = "<module>"
    #: One generated ``target = temporary[position]`` statement per entry of
    #: ``projections``, in order: the authored construct the projection
    #: relation stands on once the rewritten tree is ingested (its
    #: ``source_span`` row).
    projection_statements: tuple[ast.Assign, ...] = ()


class _DestructuringAssignmentNormalizer(ast.NodeTransformer):
    def __init__(self, tree: ast.AST):
        self._used_names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        }
        self._used_names.update(
            node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)
        )
        self._next_temporary = 0
        self.receipts: list[AssignmentNormalizationReceipt] = []
        self._scope: list[str] = []

    def _visit_scope(self, node: ast.AST, name: str):
        self._scope.append(str(name))
        try:
            return self.generic_visit(node)
        finally:
            self._scope.pop()

    def visit_ClassDef(self, node: ast.ClassDef):  # noqa: N802
        return self._visit_scope(node, node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef):  # noqa: N802
        return self._visit_scope(node, node.name)

    def visit_AsyncFunctionDef(  # noqa: N802
        self, node: ast.AsyncFunctionDef,
    ):
        return self._visit_scope(node, node.name)

    def _fresh_name(self) -> str:
        while True:
            name = f"__turing_assignment_value_{self._next_temporary}"
            self._next_temporary += 1
            if name not in self._used_names:
                self._used_names.add(name)
                return name

    @staticmethod
    def _load(name: str, location: ast.AST) -> ast.Name:
        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), location)

    @staticmethod
    def _projection(
        aggregate_name: str, projection: int | slice, location: ast.AST,
    ) -> ast.Subscript:
        if isinstance(projection, slice):
            slice_expression: ast.expr = ast.Slice(
                lower=(
                    None if projection.start is None
                    else ast.Constant(projection.start)
                ),
                upper=(
                    None if projection.stop is None
                    else ast.Constant(projection.stop)
                ),
                step=(
                    None if projection.step is None
                    else ast.Constant(projection.step)
                ),
            )
        else:
            slice_expression = ast.Constant(projection)
        return ast.copy_location(
            ast.Subscript(
                value=_DestructuringAssignmentNormalizer._load(
                    aggregate_name, location
                ),
                slice=slice_expression,
                ctx=ast.Load(),
            ),
            location,
        )

    def _iterate_assignment(
        self,
        target: ast.expr,
        value: ast.expr,
        *,
        location: ast.AST,
        temporaries: list[str],
        projections: list[tuple[str, int, str]],
        aggregate_name: str | None = None,
        projection_statements: list[ast.Assign] | None = None,
    ) -> Iterator[ast.Assign]:
        """Yield ordinary assignments for one target/value pair."""

        if not isinstance(target, (ast.Tuple, ast.List)):
            yield ast.copy_location(
                ast.Assign(targets=[target], value=value), location
            )
            return

        starred = tuple(
            index
            for index, element in enumerate(target.elts)
            if isinstance(element, ast.Starred)
        )
        if len(starred) > 1:
            # Python's parser normally rejects this.  Keep the invariant
            # explicit for programmatically constructed ASTs.
            raise ValueError("destructuring permits at most one starred target")
        starred_index = starred[0] if starred else None
        trailing = (
            len(target.elts) - starred_index - 1
            if starred_index is not None else 0
        )
        if aggregate_name is None:
            aggregate_name = self._fresh_name()
            temporaries.append(aggregate_name)
            yield ast.copy_location(
                ast.Assign(
                    targets=[ast.copy_location(
                        ast.Name(id=aggregate_name, ctx=ast.Store()), target
                    )],
                    value=value,
                ),
                location,
            )
        for index, element in enumerate(target.elts):
            if isinstance(element, ast.Starred):
                projection: int | slice = slice(
                    index, -trailing if trailing else None
                )
                binding_target = element.value
            else:
                projection = (
                    index - len(target.elts)
                    if starred_index is not None and index > starred_index
                    else index
                )
                binding_target = element
            projected_value: ast.expr = self._projection(
                aggregate_name, projection, binding_target
            )
            recorded = (
                isinstance(projection, int)
                and isinstance(binding_target, ast.Name)
            )
            if recorded:
                projections.append((
                    str(aggregate_name), int(projection), binding_target.id,
                ))
            if isinstance(element, ast.Starred):
                # Python always binds a starred assignment target to a new
                # list, regardless of the source aggregate's concrete type.
                projected_value = ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="list", ctx=ast.Load()),
                        args=[projected_value],
                        keywords=[],
                    ),
                    binding_target,
                )
            for assignment in self._iterate_assignment(
                binding_target,
                projected_value,
                location=location,
                temporaries=temporaries,
                projections=projections,
                projection_statements=projection_statements,
            ):
                # A Name target yields exactly one statement: the
                # projection's own.
                if recorded and projection_statements is not None:
                    projection_statements.append(assignment)
                    recorded = False
                yield assignment

    def visit_Assign(self, node: ast.Assign):  # noqa: N802 - ast visitor API
        node = self.generic_visit(node)
        if not any(isinstance(target, (ast.Tuple, ast.List)) for target in node.targets):
            return node

        # A literal tuple/list RHS already exposes the exact source expression
        # paired with every flat target. Evaluate all elements into temporaries
        # first (preserving Python's evaluate-entire-RHS-before-stores rule),
        # then assign those real values directly. Building an aggregate temp
        # and synthetic ``temp[i]`` projections here loses the producer/source
        # correlation when numerical regions are later partitioned.
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], (ast.Tuple, ast.List))
            and isinstance(node.value, (ast.Tuple, ast.List))
            and len(node.targets[0].elts) == len(node.value.elts)
            and all(
                not isinstance(element, (ast.Tuple, ast.List, ast.Starred))
                for element in node.targets[0].elts
            )
        ):
            temporaries = [self._fresh_name() for _ in node.value.elts]
            normalized = [
                ast.copy_location(ast.Assign(
                    targets=[ast.copy_location(
                        ast.Name(id=name, ctx=ast.Store()), expression
                    )],
                    value=expression,
                ), node)
                for name, expression in zip(temporaries, node.value.elts)
            ]
            normalized.extend(
                ast.copy_location(ast.Assign(
                    targets=[target],
                    value=self._load(name, target),
                ), node)
                for target, name in zip(node.targets[0].elts, temporaries)
            )
            self.receipts.append(AssignmentNormalizationReceipt(
                line=int(getattr(node, "lineno", -1)),
                target_count=len(node.targets[0].elts),
                temporary_names=tuple(temporaries),
                scope=".".join(self._scope) or "<module>",
            ))
            return normalized

        temporaries: list[str] = []
        projections: list[tuple[str, int, str]] = []
        projection_statements: list[ast.Assign] = []
        root_name = self._fresh_name()
        temporaries.append(root_name)
        normalized: list[ast.Assign] = [ast.copy_location(
            ast.Assign(
                targets=[ast.copy_location(
                    ast.Name(id=root_name, ctx=ast.Store()), node
                )],
                value=node.value,
            ),
            node,
        )]
        for target in node.targets:
            if isinstance(target, (ast.Tuple, ast.List)):
                # The root temporary already owns the evaluate-once RHS.  Its
                # elements are the values paired with this authored target.
                for assignment in self._iterate_assignment(
                    target,
                    self._load(root_name, target),
                    location=node,
                    temporaries=temporaries,
                    projections=projections,
                    aggregate_name=root_name,
                    projection_statements=projection_statements,
                ):
                    normalized.append(assignment)
            else:
                normalized.append(ast.copy_location(
                    ast.Assign(
                        targets=[target],
                        value=self._load(root_name, target),
                    ),
                    node,
                ))
        self.receipts.append(AssignmentNormalizationReceipt(
            line=int(getattr(node, "lineno", -1)),
            target_count=sum(
                1
                for target in node.targets
                for member in ast.walk(target)
                if isinstance(member, (ast.Name, ast.Attribute, ast.Subscript))
                and isinstance(getattr(member, "ctx", None), ast.Store)
            ),
            temporary_names=tuple(temporaries),
            projections=tuple(projections),
            scope=".".join(self._scope) or "<module>",
            projection_statements=tuple(projection_statements),
        ))
        return normalized


def normalize_destructuring_assignments(
    tree: ast.AST,
) -> tuple[AssignmentNormalizationReceipt, ...]:
    """Rewrite tuple/list assignment in place and return audit receipts."""

    normalizer = _DestructuringAssignmentNormalizer(tree)
    normalizer.visit(tree)
    ast.fix_missing_locations(tree)
    return tuple(normalizer.receipts)


__all__ = [
    "AssignmentNormalizationReceipt",
    "normalize_destructuring_assignments",
]
