"""Read admitted intrinsic result fields from the source concordance."""

from __future__ import annotations

import ast

from .concordance_declarations import (
    CLASS_DECLARATION, FUNCTION_RETURN_ANNOTATION, INGESTION_VALUE,
    SOURCE_CALLABLE_SIGNATURE, SOURCE_INTRINSIC_ADMISSION,
    SOURCE_METHOD_RETURN_FIELD_IDENTITY, SOURCE_NAMED_TUPLE_LAYOUT,
)
from .concorded_literals import origin_cell
from .identity_concordance import Ref, current_identity_book


def intrinsic_return_class(graph, node_id: int):
    """One declared class return, selected by the exact intrinsic admission.

    Any, containers and unions are not singleton class declarations. This
    reads source annotations only; no tensor storage or dtype proves class.
    """
    from ..common.tensors.topological_reducer import node_identity_cell

    book = current_identity_book()
    call = node_identity_cell(graph, int(node_id))
    try:
        origin = origin_cell(book, call)
    except ValueError:
        return None, ()
    admission = book.latest_ref(SOURCE_INTRINSIC_ADMISSION, (origin,))
    if admission is None:
        return None, ()
    signature = book.page(admission.page).cell(admission.row, admission.column)[2]
    if not isinstance(signature, Ref) or signature.page != SOURCE_CALLABLE_SIGNATURE:
        return None, ()
    definition = book.page(signature.page).cell(signature.row, signature.column)[0]
    identity, sources = declared_return_class(book, definition.row[:2])
    if identity is None:
        return None, ()
    return identity, (call, origin, admission, signature, definition, *sources)


def declared_return_class(book, function_identity):
    """Read one concrete class from an authored function's return declaration."""
    annotation = book.latest_ref(FUNCTION_RETURN_ANNOTATION, function_identity)
    if annotation is None:
        return None, ()
    spelling = book.page(annotation.page).cell(annotation.row, annotation.column)
    try:
        expression = ast.parse(spelling, mode="eval").body
        if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
            expression = ast.parse(expression.value, mode="eval").body
    except SyntaxError:
        return None, ()
    if not isinstance(expression, (ast.Name, ast.Attribute)):
        return None, ()
    classes = tuple(source for source, _stage in book.edges_into(annotation)
                    if source.page == CLASS_DECLARATION)
    if len(classes) != 1:
        return None, ()
    declaration = classes[0]
    declared = book.page(declaration.page).cell(declaration.row, declaration.column)
    module, name = declaration.row
    identity = name if name.startswith(module + ".") else module + "." + name
    if ast.unparse(expression) not in {declared.class_name, name, identity}:
        return None, ()
    if identity in {"builtins.object", "typing.Any"}:
        return None, ()
    return identity, (annotation, declaration)


def mapped_declared_return_class(book, entry, class_identities):
    """Read a selected callee's source return evidence in its Map IR identity."""

    identity = entry.metadata.get("source_identity")
    if entry.graph is not None:
        identity = entry.graph.G.graph.get("authored_function_identity") or identity
    if not identity:
        return None, ()
    _, sources = declared_return_class(book, tuple(identity))
    if not sources:
        result = book.latest_ref(SOURCE_METHOD_RETURN_FIELD_IDENTITY, tuple(identity))
        if result is None:
            return None, ()
        field = book.page(result.page).cell(result.row, result.column)
        if book.latest_ref(field.page, field.row) != field:
            return None, ()
        owner = book.page(field.page).cell(field.row, field.column)
        if not isinstance(owner, type):
            return None, ()
        declaration = book.latest_ref(CLASS_DECLARATION, (owner.__module__, owner.__qualname__))
        if declaration is None:
            return None, ()
        sources = (result, field, declaration)
    else:
        declaration = sources[1]
    if book.latest_ref(declaration.page, declaration.row) != declaration:
        return None, ()
    class_identity = class_identities.get(declaration.row)
    return (class_identity, sources) if class_identity is not None else (None, ())


def intrinsic_result_fields(graph, node_id: int):
    """Return ``(ordered (name, field Ref)s, proof Refs)`` for one intrinsic.

    The call's exact canonical-to-ingestion lineage selects its admission.
    The callable's authored return annotation selects one declared class; its
    NamedTuple layout supplies order. This reports no member dtype or physical
    output representation.
    """

    from ..common.tensors.topological_reducer import node_identity_cell

    book = current_identity_book()
    call = node_identity_cell(graph, int(node_id))
    if call is None:
        return (), ()
    try:
        origin = origin_cell(book, call)
    except ValueError:
        return (), ()
    if origin.page != INGESTION_VALUE:
        return (), ()
    admission = book.latest_ref(SOURCE_INTRINSIC_ADMISSION, (origin,))
    if admission is None:
        return (), ()
    admission_fact = book.page(SOURCE_INTRINSIC_ADMISSION).cell(
        admission.row, admission.column,
    )
    if not (
        isinstance(admission_fact, tuple) and len(admission_fact) == 3
        and isinstance(admission_fact[1], dict)
        and admission_fact[1].get("action") == "intrinsic"
        and isinstance(admission_fact[2], Ref)
        and admission_fact[2].page == SOURCE_CALLABLE_SIGNATURE
    ):
        return (), ()
    signature = admission_fact[2]
    signature_fact = book.page(SOURCE_CALLABLE_SIGNATURE).cell(
        signature.row, signature.column,
    )
    if not (isinstance(signature_fact, tuple) and signature_fact):
        return (), ()
    definition = signature_fact[0]
    if not isinstance(definition, Ref):
        return (), ()
    annotation = book.latest_ref(
        FUNCTION_RETURN_ANNOTATION, definition.row[:2],
    )
    if annotation is None:
        return (), ()
    classes = tuple(
        source for source, _ in book.edges_into(annotation)
        if source.page == CLASS_DECLARATION
    )
    if len(classes) != 1:
        return (), ()
    layout = book.latest_ref(SOURCE_NAMED_TUPLE_LAYOUT, (classes[0],))
    if layout is None:
        return (), ()
    fact = book.page(SOURCE_NAMED_TUPLE_LAYOUT).cell(
        layout.row, layout.column,
    )
    if not (isinstance(fact, tuple) and len(fact) == 2):
        return (), ()
    members = fact[1]
    if not isinstance(members, tuple) or not members:
        return (), ()
    fields = tuple((name, field) for name, field, _span in members)
    return fields, (
        call, origin, admission, signature, definition, annotation,
        classes[0], layout,
    )
