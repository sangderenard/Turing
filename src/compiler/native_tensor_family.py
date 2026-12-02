"""Selected native tensor families, without strengthening authored ``Any``.

The Huffman selector uses topk's raw indices through ensure_tensor. A span
layout does not prove that Python branch. Inspect the selected backend's
actual raw-type declaration/return and the public wrapper before reboxing
that exact aggregate output as a storage view.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import textwrap

from .concordance_declarations import (
    INGESTION, INGEST_SOURCE, NATIVE_TENSOR_FAMILY_SOURCE,
    NATIVE_TENSOR_RESULT_FAMILY, NATIVE_TENSOR_WRAP, SOURCE_AGGREGATE_LAYOUT,
    SSA_VALUE, TENSOR_SSA_LOWERING,
    SOURCE_VALUE_CLASS, VALUE_TYPE_ABI,
)
from .identity_concordance import Derived, Mode, Novel
from .ssa_record_return_state import function_scope_of, ssa_value_identity_cell


def _assignments(tree):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Assign)]


def _single_assignment(tree, name):
    values = [node.value for node in _assignments(tree)
              if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id == name]
    return values[0] if len(values) == 1 else None


def raw_result_slots(fact):
    """Recheck the stored source fragments; unknown shapes/types prove nothing."""
    if not isinstance(fact, tuple) or len(fact) != 7:
        return ()
    module, backend, raw_type, declaration, hook_text, public_text, wrap_text = fact
    try:
        declaration = ast.parse(declaration).body[0]
        hook = ast.parse(hook_text).body[0]
        public = ast.parse(public_text).body[0]
        wrap = ast.parse(wrap_text).body[0]
    except (SyntaxError, TypeError, IndexError):
        return ()
    if (not module or not backend or not raw_type
            or not isinstance(declaration, ast.Assign)
            or len(declaration.targets) != 1
            or not isinstance(declaration.targets[0], ast.Name)
            or declaration.targets[0].id != "tensor_type_"
            or not isinstance(declaration.value, ast.Name)
            or declaration.value.id != raw_type):
        return ()
    if not all(isinstance(node, ast.FunctionDef) for node in (hook, public, wrap)):
        return ()
    # The public operation binds the exact backend hook's ordered results.
    bindings = [node for node in _assignments(public)
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == hook.name]
    returns = [node.value for node in ast.walk(hook)
               if isinstance(node, ast.Return)]
    public_returns = [node.value for node in ast.walk(public)
                      if isinstance(node, ast.Return)]
    if (len(bindings) != 1 or len(returns) != 1
            or not isinstance(returns[0], ast.Tuple)
            or len(public_returns) != 1
            or not isinstance(public_returns[0], ast.Call)):
        return ()
    targets = bindings[0].targets[0].elts
    outputs = returns[0].elts
    if len(targets) != len(outputs) or any(not isinstance(n, ast.Name) for n in targets):
        return ()
    # The raw-type branch must attach the input as .data and return that
    # same wrapper. A conversion, clone, or different return is not an alias.
    wrap_ok = False
    backend_assignment = _single_assignment(wrap, "backend_cls")
    if (backend_assignment is None or ast.dump(backend_assignment)
            != ast.dump(ast.parse("self.__class__", mode="eval").body)):
        return ()
    for branch in ast.walk(wrap):
        if not isinstance(branch, ast.If):
            continue
        expected = ast.parse("isinstance(tensor, self.tensor_type)", mode="eval").body
        if ast.dump(branch.test) != ast.dump(expected):
            continue
        if len(branch.body) != 3:
            continue
        create, attach, result = branch.body
        wrap_ok = (
            isinstance(create, ast.Assign) and len(create.targets) == 1
            and isinstance(create.targets[0], ast.Name)
            and isinstance(create.value, ast.Call)
            and isinstance(create.value.func, ast.Name)
            and create.value.func.id == "backend_cls"
            and isinstance(attach, ast.Assign) and len(attach.targets) == 1
            and ast.dump(attach.targets[0]) == ast.dump(ast.Attribute(
                value=ast.Name(id=create.targets[0].id, ctx=ast.Load()),
                attr="data", ctx=ast.Store()))
            and isinstance(attach.value, ast.Name) and attach.value.id == "tensor"
            and isinstance(result, ast.Return) and isinstance(result.value, ast.Name)
            and result.value.id == create.targets[0].id
        )
    if not wrap_ok:
        return ()
    raw_bindings = set()
    for position, value in enumerate(outputs):
        if not isinstance(value, ast.Name):
            continue
        constructor = _single_assignment(hook, value.id)
        if (isinstance(constructor, ast.Call)
                and isinstance(constructor.func, ast.Name)
                and constructor.func.id == raw_type):
            raw_bindings.add(targets[position].id)
    return tuple(position for position, value in enumerate(public_returns[0].args)
                 if isinstance(value, ast.Name) and value.id in raw_bindings)


def selected_family_source(reference, operation, slot, *, book):
    source = getattr(reference, "backend_source", None)
    if source is None:
        return None
    from ..common.tensors.abstraction import AbstractTensor

    module, filename, backend_name = source
    tree = ast.parse(Path(filename).read_text(encoding="utf-8"))
    backend = next((node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == backend_name), None)
    public_callable = getattr(AbstractTensor, str(operation), None)
    if backend is None or not inspect.isfunction(public_callable):
        return None
    public_text = textwrap.dedent(inspect.getsource(public_callable))
    public = ast.parse(public_text)
    hooks = [node for node in backend.body if isinstance(node, ast.FunctionDef)
             and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                     and call.func.attr == node.name for call in ast.walk(public))]
    declarations = [node for node in backend.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "tensor_type_"
                            for target in node.targets)]
    if len(hooks) != 1 or len(declarations) != 1:
        return None
    raw_type = declarations[0].value
    if not isinstance(raw_type, ast.Name) or not any(
            isinstance(node, ast.ClassDef) and node.name == raw_type.id for node in tree.body):
        return None
    fact = (module, backend_name, raw_type.id, ast.unparse(declarations[0]),
            ast.unparse(hooks[0]), public_text,
            textwrap.dedent(inspect.getsource(AbstractTensor.ensure_tensor)))
    if slot not in raw_result_slots(fact):
        return None
    row = (reference.source_identity, str(operation), int(slot))
    incumbent = book.latest_ref(NATIVE_TENSOR_FAMILY_SOURCE, row)
    if incumbent is not None:
        if book.page(incumbent.page).cell(incumbent.row, incumbent.column) != fact:
            raise ValueError("selected native tensor family source changed")
        return incumbent
    return book.post(NATIVE_TENSOR_FAMILY_SOURCE, row, fact, stage=INGESTION,
                     provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD)


def _authored_callable_source(target, owner, qualname):
    import hashlib
    from types import CodeType

    filename = getattr(owner, "__file__", None)
    if (not isinstance(filename, str) or not inspect.isfunction(target)
            or target.__module__ != owner.__name__ or target.__qualname__ != qualname
            or target.__code__.co_filename != filename
            or getattr(target, "__wrapped__", None) is not None):
        return None

    def code_objects(code):
        yield code
        for value in code.co_consts:
            if isinstance(value, CodeType):
                yield from code_objects(value)

    text = Path(filename).read_bytes()
    authored = compile(text, filename, "exec", dont_inherit=True)
    originals = tuple(code for code in code_objects(authored) if code.co_qualname == qualname)
    if len(originals) != 1 or originals[0] != target.__code__:
        return None
    return hashlib.sha256(text).hexdigest(), textwrap.dedent(inspect.getsource(target))


def selected_numpy_vector_index_source(declaration, fingerprint, *, book):
    """Read a declared source backend, independently of the native kernel target."""
    import sys

    from ..common.tensors.abstraction import AbstractTensor, BACKEND_REGISTRY
    from ..common.tensors.compression import octet_lz
    from .extraction_contract import ExtractionContractError

    def refuse():
        raise ExtractionContractError(
            f"{declaration.function}: declared NumPy vector indexing has no exact source backend"
        )

    def source_witness(target, owner, qualname):
        source = _authored_callable_source(target, owner, qualname)
        if source is None:
            refuse()
        return source

    abstraction = sys.modules[AbstractTensor.__module__]
    factory = octet_lz._tensor
    getitem = inspect.getattr_static(AbstractTensor, "__getitem__")
    registry = inspect.getattr_static(AbstractTensor, "check_or_build_registry")
    construct = inspect.getattr_static(AbstractTensor, "tensor")
    if type(registry) is not staticmethod or type(construct) is not classmethod:
        refuse()
    factory_witness = source_witness(factory, octet_lz, "_tensor")
    registry_witness = source_witness(registry.__func__, abstraction, "AbstractTensor.check_or_build_registry")
    construction_witness = source_witness(construct.__func__, abstraction, "AbstractTensor.tensor")
    getitem_witness = source_witness(getitem, abstraction, "AbstractTensor.__getitem__")
    backend = registry.__func__()
    module, _, name = declaration.backend.rpartition(".")
    backend_module = sys.modules.get(module)
    if (backend_module is None or backend is not getattr(backend_module, name, None)
            or backend is not getattr(backend_module, "_AUTHORED_NUMPY_TENSOR_CLASS", None)
            or backend is not BACKEND_REGISTRY.get("numpy")
            or backend.__module__ != module or backend.__qualname__ != name
            or inspect.getattr_static(backend, "__getitem__") is not getitem
            or inspect.getattr_static(backend, "get_item_", None) is not None
            or inspect.getattr_static(backend, "__getattribute__") is not object.__getattribute__
            or inspect.getattr_static(backend, "__getattr__", None) is not None):
        refuse()
    import numpy as np
    raw_type = inspect.getattr_static(backend, "tensor_type")
    if (inspect.getattr_static(backend, "tensor_type_") is not np.ndarray
            or type(raw_type) is not property
            or raw_type is not inspect.getattr_static(AbstractTensor, "tensor_type")):
        refuse()
    raw_type_witness = source_witness(raw_type.fget, abstraction, "AbstractTensor.tensor_type")
    raw_type_body = ast.parse(raw_type_witness[1]).body[0].body
    if (len(raw_type_body) != 1
            or ast.dump(raw_type_body[0]) != ast.dump(ast.parse("return self.tensor_type_").body[0])):
        refuse()
    public_cast = inspect.getattr_static(AbstractTensor, "to_dtype")
    if (inspect.getattr_static(backend, "to_dtype") is not public_cast
            or AbstractTensor._preferred_device is not None):
        refuse()
    cast = source_witness(public_cast, abstraction, "AbstractTensor.to_dtype")
    backend_cast = source_witness(
        inspect.getattr_static(backend, "to_dtype_"), backend_module, f"{name}.to_dtype_",
    )

    # A same-name hook is not a tensor-return proof. Verify the exact direct
    # ndarray fallback and wrapper arm in the inspected public method.
    factory_body = ast.parse(factory_witness[1]).body[0].body
    expected_factory = ast.parse(
        'return AbstractTensor.tensor(list(values)).to_dtype("int64")'
    ).body[0]
    if (len(factory_body) != 1 or ast.dump(factory_body[0]) != ast.dump(expected_factory)
            or factory.__globals__.get("AbstractTensor") is not AbstractTensor):
        refuse()
    public = ast.parse(getitem_witness[1]).body[0]
    expected_dispatch = ast.parse(
        'if hasattr(self, "get_item_"):\n'
        '    result = self.get_item_(data, index)\n'
        'else:\n'
        '    result = data[index]\n'
    ).body[0]
    dispatches = [node for node in public.body if ast.dump(node) == ast.dump(expected_dispatch)]
    if len(dispatches) != 1:
        refuse()
    index = public.body.index(dispatches[0])
    wrapper = public.body[index + 1]
    expected_test = ast.parse("isinstance(result, self.tensor_type)", mode="eval").body
    if (not isinstance(wrapper, ast.If)
            or ast.dump(wrapper.test) != ast.dump(expected_test)
            or len(wrapper.body) != 3
            or ast.dump(wrapper.body[1]) != ast.dump(ast.parse("wrapped.data = result").body[0])
            or ast.dump(wrapper.body[2]) != ast.dump(ast.parse("return finalize(wrapped)").body[0])):
        refuse()
    create = wrapper.body[0]
    if (not isinstance(create, ast.Assign) or not isinstance(create.value, ast.Call)
            or ast.dump(create.value.func) != ast.dump(ast.parse("type(self)", mode="eval").body)
            or len(create.targets) != 1 or not isinstance(create.targets[0], ast.Name)
            or create.targets[0].id != "wrapped"):
        refuse()
    fact = (
        tuple(declaration.receipt().items()), factory_witness, registry_witness,
        construction_witness, getitem_witness, raw_type_witness, cast, backend_cast,
        (np.__version__, np.ndarray.__module__, np.ndarray.__qualname__, "__getitem__"),
    )
    row = (f"{fingerprint}:{declaration.function}", "__getitem__", 0)
    return book.post(
        NATIVE_TENSOR_FAMILY_SOURCE, row, fact, stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
    )


def numpy_liked_arange_sources(backend, *, book):
    """Read the installed creation seam for an already proved NumPy receiver."""
    import hashlib
    import numpy as np
    from ..common.tensors import abstraction, numpy_backend
    from ..transmogrifier.graph.graph_express2 import ingest_callable_signature_by_reference
    from .concordance_declarations import SOURCE_CALLABLE_SIGNATURE, STATIC_SYMBOL_DEFINITION

    installation = abstraction._ARANGE_CREATION_INSTALLATION
    if installation is None or backend is not numpy_backend._AUTHORED_NUMPY_TENSOR_CLASS:
        return ()
    descriptor, original, wrapper_code, original_code, attach, attach_code = installation
    tensor = abstraction.AbstractTensor
    wrapper = descriptor.__func__
    arange, arange_code, array_range = numpy_backend._AUTHORED_NUMPY_ARANGE
    if (inspect.getattr_static(tensor, "arange", None) is not descriptor
            or inspect.getattr_static(backend, "arange", None) is not descriptor
            or inspect.getattr_static(backend, "arange_", None) is not arange
            or arange.__code__ is not arange_code
            or getattr(arange, "__wrapped__", None) is not None
            or arange.__globals__.get("np") is not np or np.arange is not array_range
            or wrapper.__code__ is not wrapper_code
            or original.__code__ is not original_code
            or getattr(wrapper, "__wrapped__", None) is not original
            or getattr(original, "__wrapped__", None) is not None
            or wrapper.__globals__.get("AbstractTensor") is not tensor
            or wrapper.__globals__.get("_attach_requires_and_record") is not attach
            or attach.__code__ is not attach_code
            or getattr(attach, "__wrapped__", None) is not None):
        return ()
    try:
        closure = inspect.getclosurevars(wrapper).nonlocals
    except ValueError:
        return ()
    if set(closure) != {"op_name", "raw_fn"} or (
        closure["op_name"] != "arange" or closure["raw_fn"] is not original
    ):
        return ()
    proofs = []
    for chain in ((wrapper, original), (arange,), (attach,)):
        expected = tuple(
            (fn.__module__, fn.__qualname__, hashlib.sha256(
                fn.__code__.co_code + repr(tuple(fn.__code__.co_names)).encode("utf-8")
            ).hexdigest())
            for fn in chain
        )
        signature = ingest_callable_signature_by_reference(chain[0])
        if (signature is None or signature.page != SOURCE_CALLABLE_SIGNATURE
                or book.latest_ref(signature.page, signature.row) != signature):
            return ()
        symbol, = signature.row
        definition, authored_chain, _ = book.page(signature.page).cell(signature.row, signature.column)
        if (symbol.page != STATIC_SYMBOL_DEFINITION
                or book.latest_ref(symbol.page, symbol.row) != symbol
                or symbol.row[:2] != expected[0][:2]
                or book.page(symbol.page).cell(symbol.row, symbol.column).digest != expected[0][2]
                or book.latest_ref(definition.page, definition.row) != definition
                or definition.row[:2] != expected[-1][:2] or authored_chain != expected):
            return ()
        proofs.extend((symbol, definition, signature))
    return tuple(dict.fromkeys(proofs))


def concord_numpy_liked_arange_activation(caller, call_id, reference, child):
    """Keep the selected arange fork on its exact activation's binding."""
    from .concordance_declarations import SCOPE_ORIGIN
    from .identity_concordance import current_identity_book
    from .planner_concordance_posts import _post_call_binding

    source = "src.common.tensors.compression.octet_lz"
    if (tuple(caller.G.graph.get("authored_function_identity") or ()) != (source, "_powers")
            or tuple(child.G.graph.get("authored_function_identity") or ()) != (source, "_arange")
            or child.G.graph.get("function_ref") != reference):
        return
    book = current_identity_book()
    definitions = book.pages.get(NATIVE_TENSOR_FAMILY_SOURCE.name)
    if definitions is None or not any(row[1:] == ("__getitem__", 0) for row in definitions.rows()):
        return
    scope = tuple(child.G.graph.get("lexical_read_scope") or ())
    origin = book.latest_ref(SCOPE_ORIGIN, (scope,))
    if origin is not None:
        _post_call_binding(caller, call_id, reference, "callsite_shell", source_cells=(origin,))


def numpy_liked_arange_result_sources(book, graph, result, count, like, definition):
    """Join the returned cast to the exact static creation and type operands."""
    from ..common.tensors.topological_reducer import _occurrence_cell
    from .concordance_declarations import (
        CANONICAL_VALUE, PROCESS_GRAPH_OPERANDS, STATIC_REFERENCE_USE, STATIC_SYMBOL_DEFINITION,
    )

    scope = tuple(graph.G.graph.get("lexical_read_scope") or ())
    if not scope or any(
        value.page != CANONICAL_VALUE or value.row[0] != scope
        or book.latest_ref(value.page, value.row) != value
        for value in (result, count, like)
    ):
        return ()

    def call(value, expected):
        expression = graph.G.nodes.get(value.row[1], {}).get("expr_obj")
        if not isinstance(expression, ast.Call) or ast.dump(expression) != ast.dump(
            ast.parse(expected, mode="eval").body
        ):
            return None
        return expression

    def operands(value, roles):
        proof = book.latest_ref(PROCESS_GRAPH_OPERANDS, value.row)
        if proof is None:
            return None, ()
        entries = book.page(proof.page).cell(proof.row, proof.column)
        if tuple(role for _, role in entries) != roles:
            return None, ()
        actuals = tuple(actual for actual, _ in entries)
        if any(actual.page != CANONICAL_VALUE or actual.row[0] != scope
               or book.latest_ref(actual.page, actual.row) != actual for actual in actuals):
            return None, ()
        sources = {source for source, _ in book.edges_into(proof)}
        if not {value, *actuals} <= sources:
            return None, ()
        return proof, actuals

    cast = call(result, 'AbstractTensor.arange(count, cls=type(like)).to_dtype("int64")')
    if cast is None:
        return ()
    cast_edge, args = operands(result, ("arg:0", "operand"))
    if cast_edge is None:
        return ()
    dtype, creation = args
    literal = graph.G.nodes.get(dtype.row[1], {}).get("expr_obj")
    create = call(creation, "AbstractTensor.arange(count, cls=type(like))")
    if not isinstance(literal, ast.Constant) or literal.value != "int64" or create is None:
        return ()
    create_edge, args = operands(creation, ("arg:0", "kw:cls"))
    if create_edge is None or args[0] != count:
        return ()
    kind = args[1]
    type_call = call(kind, "type(like)")
    type_edge, args = operands(kind, ("arg:0", "callee"))
    if (type_call is None or type_edge is None or args[0] != like
            or cast.func.value is not create or create.keywords[0].value is not type_call):
        return ()

    from ..common.tensors.numpy_backend import NumPyTensorOperations
    from .extraction_contract import ExtractionContractError, ProgramABITensorIndexDispatch

    if (definition.page != NATIVE_TENSOR_FAMILY_SOURCE
            or definition.row[1:] != ("__getitem__", 0)
            or book.latest_ref(definition.page, definition.row) != definition):
        return ()
    fact = book.page(definition.page).cell(definition.row, definition.column)
    if not isinstance(fact, tuple) or len(fact) != 9:
        return ()
    fingerprint, separator, function = definition.row[0].partition(":")
    declaration = ProgramABITensorIndexDispatch(**dict(fact[0]))
    if not separator or declaration.function != function:
        return ()
    try:
        if selected_numpy_vector_index_source(declaration, fingerprint, book=book) != definition:
            return ()
    except (ExtractionContractError, ValueError):
        return ()
    seam = numpy_liked_arange_sources(NumPyTensorOperations, book=book)
    if not seam:
        return ()
    type_symbol = book.latest_ref(STATIC_SYMBOL_DEFINITION, ("builtins", "type", ""))
    static_page = book.page(STATIC_REFERENCE_USE)
    uses = []
    for occurrence, path, symbol in (
        (create.func, "AbstractTensor.arange", seam[0]),
        (type_call.func, "type", type_symbol),
    ):
        expected = _occurrence_cell(graph, occurrence)
        matches = []
        if expected is None or symbol is None:
            return ()
        for row in static_page.rows():
            if row[1] != id(occurrence):
                continue
            reference = book.latest_ref(STATIC_REFERENCE_USE, row)
            sources = {source for source, _ in book.edges_into(reference)}
            if (getattr(static_page.latest(row), "path", None) == path
                    and {expected, symbol} <= sources):
                matches.append(reference)
        if len(matches) != 1:
            return ()
        uses.extend(matches)
    return tuple(dict.fromkeys((
        result, count, like, dtype, creation, kind, cast_edge, create_edge, type_edge,
        definition, type_symbol, *uses, *seam,
    )))


def numpy_liked_arange_call_sources(book, caller, plan, child, like, definition):
    """Read the arange result from one concrete bound caller operand and child."""
    from ..common.tensors.topological_reducer import _occurrence_cell
    from ..transmogrifier.function_table import function_address_identity
    from .concordance_declarations import (
        CALL_BINDING, CANONICAL_VALUE, FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS, READ_SCOPE_FORK,
        RETURN_SITE_CONTAINER, RETURN_SITE_SLOT, SCOPE_ORIGIN, STATIC_REFERENCE_USE,
        CallResolution, ContainerKind, ScopeFork,
    )
    from .identity_concordance import _canonical_identity_base

    scope = tuple(caller.G.graph.get("lexical_read_scope") or ())
    child_scope = tuple(child.G.graph.get("lexical_read_scope") or ())
    if like.page != CANONICAL_VALUE or like.row[0] != scope:
        return ()

    def current(page, row):
        ref = book.latest_ref(page, row)
        return (None, None) if ref is None else (ref, book.page(page).cell(row, ref.column))

    def sources(ref):
        return {parent for parent, _ in book.edges_into(ref)}

    row = (scope, plan.callsite_id)
    call, _ = current(CANONICAL_VALUE, row)
    binding, resolution = current(CALL_BINDING, row)
    origin, fork = current(SCOPE_ORIGIN, (child_scope,))
    operands, actuals = current(PROCESS_GRAPH_OPERANDS, row)
    if (None in (call, binding, origin, operands)
            or getattr(resolution, "resolution", None) != CallResolution.CALLSITE_SHELL
            or resolution.callee != child.G.graph.get("function_ref")
            or not isinstance(fork, ScopeFork) or not fork.copy_on_read or fork.projection is not None
            or {parent for parent in sources(binding) if parent.page == SCOPE_ORIGIN} != {origin}
            or call not in sources(operands)):
        return ()
    entry = caller.function_table.entry(resolution.callee)
    address, callee = current(FUNCTION_ADDRESS, (function_address_identity(entry),))
    if callee != resolution.callee or not {call, address} <= sources(binding):
        return ()

    expression = caller.G.nodes.get(plan.callsite_id, {}).get("expr_obj")
    if (not isinstance(expression, ast.Call) or ast.dump(expression) != ast.dump(
        ast.parse("_arange(count, like)", mode="eval").body
    )):
        return ()
    occurrence = _occurrence_cell(caller, expression.func)
    static = book.page(STATIC_REFERENCE_USE)
    uses = []
    for key in static.rows():
        if key[1] != id(expression.func):
            continue
        use, fact = current(STATIC_REFERENCE_USE, key)
        if (getattr(fact, "path", None) == "_arange"
                and {occurrence, address} <= sources(use)):
            uses.append(use)
    if len(uses) != 1 or len(plan.argument_bindings) != 2 or tuple(
        role for _, role in actuals
    ) != ("arg:0", "arg:1"):
        return ()
    (count_actual, _), (like_actual, _) = actuals
    (count_id, count_formal), (like_id, like_formal) = plan.argument_bindings
    if (like_actual != like or like.row[1] != like_id
            or count_actual.row != (scope, count_id)
            or not {count_actual, like} <= sources(operands)
            or any(book.latest_ref(ref.page, ref.row) != ref for ref in (count_actual, like))):
        return ()
    formals = []
    for value, name in ((count_formal, "count"), (like_formal, "like")):
        data = child.G.nodes.get(value, {})
        ref, _ = current(CANONICAL_VALUE, (child_scope, value))
        if (data.get("type") != "Input" or (data.get("attributes") or {}).get("binding_name") != name
                or ref is None):
            return ()
        formals.append(ref)

    sites = child.G.graph.get("return_site_spans") or {}
    if len(sites) != 1 or len(plan.result_bindings) != 1:
        return ()
    (returned_id, caller_result), = plan.result_bindings
    site, = sites
    container, kind = current(RETURN_SITE_CONTAINER, (child_scope, site))
    slot, returned = current(RETURN_SITE_SLOT, (child_scope, site, 0))
    child_result, _ = current(CANONICAL_VALUE, (child_scope, returned_id))
    original_slot, original_returned = current(RETURN_SITE_SLOT, (tuple(fork.source_scope), site, 0))
    original_result, _ = current(CANONICAL_VALUE, (tuple(fork.source_scope), returned_id))
    if (kind != ContainerKind.VALUE or caller_result != plan.callsite_id
            or None in (slot, child_result, original_slot, original_result)
            or returned != original_returned or returned != original_result
            or (original_slot, READ_SCOPE_FORK) not in book.edges_into(slot)
            or _canonical_identity_base(book, child_result) != returned):
        return ()
    result = numpy_liked_arange_result_sources(book, child, child_result, *formals, definition)
    if not result:
        return ()
    return tuple(dict.fromkeys((
        call, binding, origin, address, operands, uses[0], count_actual, like,
        container, slot, original_slot, returned, *result,
    )))


def numpy_factory_definition_sources(target, *, book):
    """Read only the contracted definitions for this exact lexical factory object."""
    from .concordance_declarations import STATIC_SYMBOL_DEFINITION

    page = book.pages.get(NATIVE_TENSOR_FAMILY_SOURCE.name)
    if page is None:
        return ()
    candidates = tuple(
        (row, fact) for row in page.rows()
        if row[1:] == ("__getitem__", 0)
        for fact in (page.latest(row),)
        if isinstance(fact, tuple) and len(fact) == 9
    )
    if not candidates:
        return ()
    from ..common.tensors.compression import octet_lz
    from ..common.tensors.topological_reducer import _static_symbol_definition_cell
    from ..transmogrifier.graph.graph_express2 import ingest_callable_signature_by_reference

    if target is not octet_lz._tensor:
        return ()
    signature = ingest_callable_signature_by_reference(target)
    symbol = _static_symbol_definition_cell(target)
    if (signature is None or symbol is None or symbol.page != STATIC_SYMBOL_DEFINITION
            or signature.row[0] != symbol):
        return ()
    return (symbol, signature, *(
        book.latest_ref(NATIVE_TENSOR_FAMILY_SOURCE, row)
        for row, _ in candidates
    ))


def numpy_factory_call_lineage(book, caller, plan_call, child, declaration):
    """Join the exact lexical factory use to its selected child and return slot."""
    from .concordance_declarations import (
        CALL_BINDING, CANONICAL_VALUE, FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS,
        READ_SCOPE_FORK, RETURN_SITE_CONTAINER, RETURN_SITE_SLOT, SCOPE_ORIGIN,
        SOURCE_CALLABLE_SIGNATURE, STATIC_REFERENCE_USE, STATIC_SYMBOL_DEFINITION,
        CallResolution, ContainerKind,
    )
    from .identity_concordance import Ref, _canonical_identity_base
    from ..common.tensors.topological_reducer import _occurrence_cell, _source_numeric_scope
    from ..transmogrifier.function_table import function_address_identity

    graph = caller.G
    scope = tuple(graph.graph.get("lexical_read_scope") or ())
    child_scope = tuple(child.graph.get("lexical_read_scope") or ())
    call_id = int(plan_call.callsite_id)
    data = graph.nodes.get(call_id, {})
    expression = data.get("expr_obj")
    if not scope or not child_scope or not isinstance(expression, ast.Call):
        return ()

    def current(page, row):
        ref = book.latest_ref(page, row)
        return (None, None) if ref is None else (ref, book.page(page).cell(row, ref.column))

    def sources(ref):
        return {parent for parent, _ in book.edges_into(ref)}

    call, _ = current(CANONICAL_VALUE, (scope, call_id))
    binding, binding_fact = current(CALL_BINDING, (scope, call_id))
    operand, operands = current(PROCESS_GRAPH_OPERANDS, (scope, call_id))
    if (None in (call, binding, operand)
            or getattr(binding_fact, "resolution", None) != CallResolution.CALLSITE_SHELL
            or binding_fact.callee != child.graph.get("function_ref")
            or call not in sources(operand)
            or book.latest_ref(declaration.page, declaration.row) != declaration):
        return ()
    entry = caller.function_table.entry(binding_fact.callee)
    address, address_fact = current(FUNCTION_ADDRESS, (function_address_identity(entry),))
    if (address is None or address_fact != binding_fact.callee
            or not {call, address} <= sources(binding)):
        return ()

    definition_fact = book.page(declaration.page).cell(declaration.row, declaration.column)
    factory_module, _, factory_name = dict(definition_fact[0])["factory"].rpartition(".")
    expected_symbol, _ = current(STATIC_SYMBOL_DEFINITION, (factory_module, factory_name, ""))
    occurrence = _occurrence_cell(caller, expression.func)
    uses = []
    use_page = book.page(STATIC_REFERENCE_USE)
    for row in use_page.rows():
        if row[1] != id(expression.func):
            continue
        use, fact = current(STATIC_REFERENCE_USE, row)
        if use is None or getattr(fact, "path", None) != "_tensor":
            continue
        read = sources(use)
        signatures = tuple(
            parent for parent in read if parent.page == SOURCE_CALLABLE_SIGNATURE
            and book.latest_ref(parent.page, parent.row) == parent
            and parent.row[0] == expected_symbol
        )
        if (occurrence is not None and expected_symbol is not None
                and {occurrence, address, declaration, expected_symbol} <= read
                and len(signatures) == 1):
            uses.append((use, signatures[0]))
    if len(uses) != 1:
        return ()

    actuals = tuple(value for value, role in operands if role == "arg:0")
    if len(actuals) != 1 or len(plan_call.argument_bindings) != 1:
        return ()
    (actual_id, formal_id), = plan_call.argument_bindings
    actual, = actuals
    formal, _ = current(CANONICAL_VALUE, (child_scope, int(formal_id)))
    actual_class, actual_type = current(SOURCE_VALUE_CLASS, (_source_numeric_scope(graph), int(actual_id)))
    if (actual.row != (scope, int(actual_id)) or formal is None
            or book.latest_ref(actual.page, actual.row) != actual
            or not isinstance(actual_type, tuple) or actual_type[:2] != ("builtins.bytes", 1)):
        return ()

    sites = child.graph.get("return_site_spans") or {}
    if len(sites) != 1 or len(plan_call.result_bindings) != 1:
        return ()
    site, = sites
    container, kind = current(RETURN_SITE_CONTAINER, (child_scope, site))
    slot, returned = current(RETURN_SITE_SLOT, (child_scope, site, 0))
    (returned_id, caller_result), = plan_call.result_bindings
    child_result, _ = current(CANONICAL_VALUE, (child_scope, int(returned_id)))
    if (kind != ContainerKind.VALUE or not isinstance(returned, Ref)
            or returned.page != CANONICAL_VALUE or child_result is None
            or book.latest_ref(returned.page, returned.row) != returned
            or int(caller_result) != call_id
            or _canonical_identity_base(book, child_result) != returned):
        return ()

    # Complete child scopes may read the original slot through an exact
    # copy-on-read chain. Projected regions and sibling slots cannot stand in.
    lineage = []
    current_scope = child_scope
    current_slot = slot
    while True:
        origin, fork = current(SCOPE_ORIGIN, (current_scope,))
        if fork is None:
            break
        if origin is None or not fork.copy_on_read or fork.projection is not None:
            return ()
        source_scope = tuple(fork.source_scope)
        parent, parent_payload = current(RETURN_SITE_SLOT, (source_scope, site, 0))
        if (parent is None or parent_payload != returned
                or (parent, READ_SCOPE_FORK) not in book.edges_into(current_slot)):
            return ()
        lineage.extend((origin, parent))
        current_scope, current_slot = source_scope, parent
    if returned.row != (current_scope, int(returned_id)):
        return ()
    return (declaration, call, binding, address, operand, expected_symbol, *uses[0],
            actual, actual_class, formal, container, slot, returned, child_result, *lineage)


def _numpy_seed_multiply_dispatch_sources(book, *, include_add=False):
    """Verify ordinary NumPy seed dispatch for multiply and, when asked, add."""
    import sys

    import numpy as np

    from ..common.tensors import abstraction, extended_precision, numpy_backend
    from ..transmogrifier.graph.graph_express2 import ingest_callable_signature_by_reference
    from .concordance_declarations import SOURCE_CALLABLE_SIGNATURE, STATIC_SYMBOL_DEFINITION

    tensor = abstraction.AbstractTensor
    backend = numpy_backend._AUTHORED_NUMPY_TENSOR_CLASS
    precision = extended_precision.Precision
    multiply = inspect.getattr_static(tensor, "__mul__", None)
    apply = inspect.getattr_static(tensor, "_apply_operator", None)
    unwrap = inspect.getattr_static(tensor, "_AbstractTensor__unwrap", None)
    pre = inspect.getattr_static(tensor, "_pre_autograd", None)
    width = inspect.getattr_static(precision, "width_of", None)
    backend_apply = inspect.getattr_static(backend, "_apply_operator__", None)
    reflected = getattr(abstraction, "_defers_to_reflected", None)
    dtype = inspect.getattr_static(tensor, "get_dtype", None)
    bool_dtype = inspect.getattr_static(tensor, "bool_dtype", None)
    backend_bool_dtype = inspect.getattr_static(backend, "bool_dtype_", None)
    ensure = inspect.getattr_static(tensor, "ensure_tensor", None)
    from_list = inspect.getattr_static(tensor, "_tensor_from_list", None)
    tensor_init = inspect.getattr_static(tensor, "__init__", None)
    backend_init = inspect.getattr_static(backend, "__init__", None)
    if (type(pre) is not staticmethod or type(width) is not staticmethod
            or type(bool_dtype) is not property or type(backend_bool_dtype) is not property
            or type(from_list) is not classmethod
            or inspect.getattr_static(backend, "get_dtype", None) is not dtype
            or inspect.getattr_static(backend, "bool_dtype", None) is not bool_dtype
            or inspect.getattr_static(backend, "ensure_tensor", None) is not ensure
            or inspect.getattr_static(backend, "_tensor_from_list", None) is not from_list
            or from_list.__func__.__kwdefaults__ != {"like": None, "requires_grad": False}
            or not inspect.isfunction(tensor_init) or tensor_init.__defaults__ != (False, False, None)
            or not inspect.isfunction(backend_init) or backend_init.__defaults__ != (False, None, False)
            or np.array is not numpy_backend._AUTHORED_NUMPY_SCALAR_ARRAY
            or inspect.getattr_static(backend, "__mul__", None) is not multiply
            or inspect.getattr_static(backend, "_apply_operator", None) is not apply
            or inspect.getattr_static(backend, "_AbstractTensor__unwrap", None) is not unwrap
            or type(backend) is not type or backend.__bases__ != (tensor,)
            or type(precision) is not type or backend.__dict__.get("_is_scaled_class", False)
            or inspect.getattr_static(backend, "__new__", None) is not object.__new__
            or inspect.getattr_static(backend, "__setattr__", None) is not object.__setattr__
            or inspect.getattr_static(backend, "data", None) is not None
            or not inspect.isfunction(apply) or apply.__kwdefaults__ != {
                "limbs": 1, "accumulator": None, "accumulate_output": False,
            }
            or not inspect.isfunction(unwrap) or unwrap.__defaults__ != (None,)
            or pre.__func__.__defaults__ != (None,)
            or numpy_backend.np is not np):
        return ()
    methods = (
        (multiply, abstraction, "AbstractTensor.__mul__"),
        (apply, abstraction, "AbstractTensor._apply_operator"),
        (unwrap, abstraction, "AbstractTensor._AbstractTensor__unwrap"),
        (pre.__func__, abstraction, "AbstractTensor._pre_autograd"),
        (reflected, abstraction, "_defers_to_reflected"),
        (width.__func__, extended_precision, "Precision.width_of"),
        (backend_apply, numpy_backend, "NumPyTensorOperations._apply_operator__"),
        (dtype, abstraction, "AbstractTensor.get_dtype"),
        (bool_dtype.fget, abstraction, "AbstractTensor.bool_dtype"),
        (inspect.getattr_static(backend, "get_dtype_", None), numpy_backend, "NumPyTensorOperations.get_dtype_"),
        (backend_bool_dtype.fget, numpy_backend, "NumPyTensorOperations.bool_dtype_"),
        (ensure, abstraction, "AbstractTensor.ensure_tensor"),
        (from_list.__func__, abstraction, "AbstractTensor._tensor_from_list"),
        (tensor_init, abstraction, "AbstractTensor.__init__"),
        (backend_init, numpy_backend, "NumPyTensorOperations.__init__"),
        (inspect.getattr_static(backend, "tensor_from_list_", None), numpy_backend, "NumPyTensorOperations.tensor_from_list_"),
        (inspect.getattr_static(backend, "_torch_dtype_to_numpy", None), numpy_backend, "NumPyTensorOperations._torch_dtype_to_numpy"),
    )
    if include_add:
        add = inspect.getattr_static(tensor, "__add__", None)
        if inspect.getattr_static(backend, "__add__", None) is not add:
            return ()
        methods = (*methods, (add, abstraction, "AbstractTensor.__add__"))
    proof = []
    for method, module, name in methods:
        if (sys.modules.get(module.__name__) is not module
                or _authored_callable_source(method, module, name) is None
                or method.__globals__ is not vars(module)):
            return ()
        signature = ingest_callable_signature_by_reference(method)
        if (signature is None or signature.page != SOURCE_CALLABLE_SIGNATURE
                or book.latest_ref(signature.page, signature.row) != signature):
            return ()
        symbol, = signature.row
        definition, chain, _ = book.page(signature.page).cell(signature.row, signature.column)
        if (symbol.page != STATIC_SYMBOL_DEFINITION or symbol.row[:2] != (module.__name__, name)
                or definition.row[:2] != (module.__name__, name) or len(chain) != 1
                or book.latest_ref(symbol.page, symbol.row) != symbol
                or book.latest_ref(definition.page, definition.row) != definition):
            return ()
        proof.extend((symbol, definition, signature))
    return tuple(dict.fromkeys(proof))


def _numpy_liked_argument_sources(book, caller, plan, child, name, actual):
    """Read an exact operand/formal from the selected call.

    Literal specializations identify the selection and require explicit actuals.
    The named operand comes from the operand ledger and PlanCall binding.
    """
    from .call_argument_binding import _callsite_parameter_name, _method_parameter_layout
    from .concordance_declarations import (
        CALL_BINDING, CANONICAL_VALUE, FUNCTION_ADDRESS, PLANNER_SPECIALIZATION_PAGE,
        PROCESS_GRAPH_OPERANDS, CallResolution, SpecializationFact, SpecializationSource,
    )
    from ..transmogrifier.function_table import function_address_identity

    scope = tuple(caller.G.graph.get("lexical_read_scope") or ())
    child_scope = tuple(child.G.graph.get("lexical_read_scope") or ())
    if actual.page != CANONICAL_VALUE or actual.row[0] != scope:
        return None, ()

    def current(page, row):
        ref = book.latest_ref(page, row)
        return (None, None) if ref is None else (ref, book.page(page).cell(row, ref.column))

    def sources(ref):
        return {parent for parent, _ in book.edges_into(ref)}

    row = (scope, plan.callsite_id)
    call, _ = current(CANONICAL_VALUE, row)
    address_binding, resolution = current(CALL_BINDING, row)
    operand_binding, operands = current(PROCESS_GRAPH_OPERANDS, row)
    if (None in (call, address_binding, operand_binding)
            or getattr(resolution, "resolution", None) != CallResolution.CALLSITE_SHELL
            or resolution.callee != child.G.graph.get("function_ref")
            or call not in sources(operand_binding)):
        return None, ()
    entry = caller.function_table.entry(resolution.callee)
    address, callee = current(FUNCTION_ADDRESS, (function_address_identity(entry),))
    if callee != resolution.callee or not {call, address} <= sources(address_binding):
        return None, ()
    receiver, positions, _ = _method_parameter_layout(child.G)
    actuals = {}
    for value, role in operands:
        parameter = _callsite_parameter_name(role, receiver, positions)
        if parameter is None:
            continue
        if (parameter in actuals or value.row[0] != scope or book.latest_ref(value.page, value.row) != value
                or value not in sources(operand_binding)):
            return None, ()
        actuals[parameter] = value
    if actuals.get(name) != actual:
        return None, ()

    formals = tuple(
        formal for caller_id, formal in plan.argument_bindings
        if caller_id == actual.row[1]
        and child.G.nodes.get(formal, {}).get("type") == "Input"
        and (child.G.nodes[formal].get("attributes") or {}).get("binding_name") == name
    )
    if len(formals) != 1:
        return None, ()
    formal, _ = current(CANONICAL_VALUE, (child_scope, formals[0]))
    if formal is None:
        return None, ()

    specialized = []
    for row in book.page(PLANNER_SPECIALIZATION_PAGE).scope_rows(child_scope):
        literal, fact = current(PLANNER_SPECIALIZATION_PAGE, row)
        if not isinstance(fact, SpecializationFact) or fact.source != SpecializationSource.LITERAL:
            continue
        if row[1] not in actuals or not {call, actuals[row[1]]} <= sources(literal):
            return None, ()
        specialized.append(literal)
    if not specialized:
        return None, ()
    return formal, (call, address_binding, address, operand_binding, actual, formal, *specialized)


def numpy_powers_like_sources(book, caller, plan, prefix_shell, root_calls, root_children):
    """Read both authored powers-like actuals from one proved prefix activation."""
    from ..common.tensors.topological_reducer import _source_numeric_scope
    from .concordance_declarations import CANONICAL_VALUE, PROCESS_GRAPH_OPERANDS
    from .extraction_contract import ExtractionContractError, ProgramABITensorIndexDispatch
    from .hierarchical_plan import PlanCall

    source = "src.common.tensors.compression.octet_lz"
    prefix = prefix_shell.process_graph
    if tuple(prefix.G.graph.get("authored_function_identity") or ()) != (source, "_prefix_hashes"):
        return ()
    scope = tuple(caller.G.graph.get("lexical_read_scope") or ())
    row = (scope, plan.callsite_id)
    operands = book.page(PROCESS_GRAPH_OPERANDS).latest(row)
    if not operands:
        return ()
    octets = tuple(value for value, role in operands if role == "arg:0")
    if len(octets) != 1 or octets[0].page != CANONICAL_VALUE or octets[0].row[0] != scope:
        return ()
    octets, = octets
    factory_site = octets.row[1]
    factory_class = book.latest_ref(SOURCE_VALUE_CLASS, (_source_numeric_scope(caller.G), factory_site))
    if factory_class is None:
        return ()
    class_fact = book.page(SOURCE_VALUE_CLASS).cell(factory_class.row, factory_class.column)
    if not isinstance(class_fact, tuple) or class_fact[:2] != ("src.common.tensors.abstraction.AbstractTensor", 1):
        return ()
    class_sources = {parent for parent, _ in book.edges_into(factory_class)}
    definitions = tuple(
        parent for parent in class_sources
        if parent.page == NATIVE_TENSOR_FAMILY_SOURCE and parent.row[1:] == ("__getitem__", 0)
    )
    calls = tuple(candidate for candidate in root_calls if candidate.callsite_id == factory_site)
    factory_child = root_children.get(factory_site)
    if len(definitions) != 1 or len(calls) != 1 or factory_child is None:
        return ()
    definition, = definitions
    if book.latest_ref(definition.page, definition.row) != definition:
        return ()
    fact = book.page(definition.page).cell(definition.row, definition.column)
    if not isinstance(fact, tuple) or len(fact) != 9:
        return ()
    fingerprint, sep, function = definition.row[0].partition(":")
    authored = tuple(caller.G.graph.get("authored_function_identity") or ())
    if len(authored) != 2 or function != (
        authored[1] if authored[0].startswith("<string:") else ".".join(authored)
    ) or not sep:
        return ()
    try:
        declaration = ProgramABITensorIndexDispatch(**dict(fact[0]))
        if declaration.function != function or selected_numpy_vector_index_source(
            declaration, fingerprint, book=book,
        ) != definition:
            return ()
    except (ExtractionContractError, TypeError, ValueError):
        return ()
    factory = numpy_factory_call_lineage(book, caller, calls[0], factory_child, definition)
    if not factory or octets not in factory or not set(factory) <= class_sources:
        return ()
    prefix_formal, prefix_proof = _numpy_liked_argument_sources(
        book, caller, plan, prefix, "octets", octets,
    )
    if not prefix_proof:
        return ()
    sites = tuple(
        node for node, data in prefix.G.nodes(data=True)
        for expression in (data.get("expr_obj"),)
        if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
        and expression.func.id == "_powers"
    )
    if len(sites) != 2:
        return ()
    proved = []
    for site in sites:
        choices = tuple(
            child_plan for child_plan in plan.callee.items
            if isinstance(child_plan, PlanCall) and child_plan.callsite_id == site
        )
        shell = prefix_shell.callsite_function_shells.get(site)
        if len(choices) != 1 or shell is None:
            return ()
        child = shell.process_graph
        if tuple(child.G.graph.get("authored_function_identity") or ()) != (source, "_powers"):
            return ()
        formal, proof = _numpy_liked_argument_sources(
            book, prefix, choices[0], child, "like", prefix_formal,
        )
        if not proof:
            return ()
        proved.append((child, formal, tuple(dict.fromkeys((factory_class, *factory, *prefix_proof, *proof)))))
    if proved[0][1] == proved[1][1]:
        return ()
    return tuple(proved)


def numpy_powers_seed_multiply_sources(book, caller, plan, prefix_shell, root_calls, root_children):
    """Read each exact arange receiver multiplied by authored int zero."""
    return _numpy_powers_seed_sources(
        book, caller, plan, prefix_shell, root_calls, root_children, include_add=False,
    )


def numpy_powers_seed_add_sources(book, caller, plan, prefix_shell, root_calls, root_children):
    """Read each exact seed as the proved multiplication plus authored int one."""
    return _numpy_powers_seed_sources(
        book, caller, plan, prefix_shell, root_calls, root_children, include_add=True,
    )


def _numpy_powers_seed_sources(book, caller, plan, prefix_shell, root_calls, root_children, *, include_add):
    from ..common.tensors.topological_reducer import _occurrence_cell
    from ..transmogrifier.ssa_registry import Handler
    from .concordance_declarations import (
        CANONICAL_VALUE, LOOP_CARRIED_BINDING, PROCESS_GRAPH_OPERANDS,
        SOURCE_LITERAL_VALUE, SOURCE_OPERATOR_KIND,
    )
    from .concorded_literals import literal_from_identity, operator_handler, origin_cell
    from .hierarchical_plan import PlanCall
    from .identity_concordance import _canonical_identity_base
    from .loop_composer import selected_loop_return_sources

    likes = numpy_powers_like_sources(book, caller, plan, prefix_shell, root_calls, root_children)
    if not likes:
        return ()
    dispatch = _numpy_seed_multiply_dispatch_sources(book, include_add=include_add)
    if not dispatch:
        return ()

    def binary(graph, value, syntax, handler):
        scope = tuple(graph.G.graph["lexical_read_scope"])
        if (value.page != CANONICAL_VALUE or value.row[0] != scope
                or book.latest_ref(value.page, value.row) != value):
            return (), ()
        data = graph.G.nodes.get(value.row[1], {})
        expression = data.get("expr_obj")
        if not isinstance(expression, ast.BinOp) or type(expression.op) is not syntax:
            return (), ()
        try:
            origin = origin_cell(book, value)
        except ValueError:
            return (), ()
        operator = book.latest_ref(SOURCE_OPERATOR_KIND, (origin,))
        inputs = book.latest_ref(PROCESS_GRAPH_OPERANDS, value.row)
        if (origin != _occurrence_cell(graph, expression)
                or book.latest_ref(origin.page, origin.row) != origin
                or operator is None or inputs is None
                or origin not in {ref for ref, _ in book.edges_into(operator)}
                or operator_handler(book.page(operator.page).cell(operator.row, operator.column)) != handler):
            return (), ()
        events = book.page(inputs.page).cell(inputs.row, inputs.column)
        parents = tuple(data.get("parents") or ())
        if (tuple(role for _, role in events) != ("lhs", "rhs")
                or len(parents) != 2 or set(parents) != {(ref.row[1], role) for ref, role in events}):
            return (), ()
        operands = tuple(ref for ref, _ in events)
        if (any(ref.page != CANONICAL_VALUE or ref.row[0] != scope
                or book.latest_ref(ref.page, ref.row) != ref for ref in operands)
                or not {value, *operands} <= {ref for ref, _ in book.edges_into(inputs)}):
            return (), ()
        return operands, (value, origin, operator, inputs)

    def integer_literal(graph, scalar, expected):
        literal, literal_sources = literal_from_identity(book, scalar)
        constant = graph.G.nodes.get(scalar.row[1], {}).get("expr_obj")
        scalar_base = _canonical_identity_base(book, scalar)
        try:
            scalar_origin = origin_cell(book, scalar)
        except ValueError:
            return ()
        if (type(literal) is not int or literal != expected or not isinstance(constant, ast.Constant)
                or type(constant.value) is not int or constant.value != expected
                or scalar_origin != _occurrence_cell(graph, constant)
                or book.latest_ref(scalar_base.page, scalar_base.row) != scalar_base
                or book.latest_ref(scalar_origin.page, scalar_origin.row) != scalar_origin
                or not literal_sources or any(ref.page != SOURCE_LITERAL_VALUE
                    or book.latest_ref(ref.page, ref.row) != ref
                    or scalar_base not in {parent for parent, _ in book.edges_into(ref)}
                    for ref in literal_sources)):
            return ()
        return (scalar, scalar_base, scalar_origin, *literal_sources)

    proved = []
    for graph, like, ancestry in likes:
        picks = tuple(
            (item, child) for item in plan.callee.items if isinstance(item, PlanCall)
            for child in (prefix_shell.callsite_function_shells.get(item.callsite_id),)
            if child is not None and child.process_graph is graph
        )
        if len(picks) != 1:
            return ()
        (powers, powers_shell), = picks
        if len(powers.result_bindings) != 1:
            return ()
        (returned_id, caller_result), = powers.result_bindings
        if caller_result != powers.callsite_id:
            return ()
        returned = selected_loop_return_sources(book, graph, returned_id)
        carries = tuple(ref for ref in returned if ref.page == LOOP_CARRIED_BINDING)
        definitions = tuple(ref for ref in ancestry if ref.page == NATIVE_TENSOR_FAMILY_SOURCE)
        if len(carries) != 1 or len(definitions) != 1:
            return ()
        carry, = carries
        definition, = definitions
        seed = book.latest_ref(CANONICAL_VALUE, (like.row[0], carry.row[3]))
        if seed is None or seed not in returned:
            return ()
        seed_inputs, seed_path = binary(graph, seed, ast.Add, Handler.Add)
        if not seed_path:
            return ()
        multiply = seed_inputs[0]
        multiply_inputs, multiply_path = binary(graph, multiply, ast.Mult, Handler.Mul)
        if not multiply_path:
            return ()
        receiver, scalar = multiply_inputs
        zero = integer_literal(graph, scalar, 0)
        if not zero:
            return ()
        one = integer_literal(graph, seed_inputs[1], 1) if include_add else ()
        if include_add and not one:
            return ()
        calls = tuple(
            item for item in powers.callee.items if isinstance(item, PlanCall)
            and item.callsite_id == receiver.row[1]
        )
        arange = powers_shell.callsite_function_shells.get(receiver.row[1])
        if len(calls) != 1 or arange is None:
            return ()
        received = numpy_liked_arange_call_sources(
            book, graph, calls[0], arange.process_graph, like, definition,
        )
        if not received or receiver not in received:
            return ()
        proved.append((seed if include_add else multiply, tuple(dict.fromkeys((
            *ancestry, *returned, *seed_path, *multiply_path, *zero, *one,
            *received, *dispatch,
        )))))
    return tuple(proved)


def require_numpy_factory_calls(book, caller, calls, children, *, programme_dispatch):
    """Verify direct contracted factories while the exact PlanCalls are live."""
    if not programme_dispatch:
        return
    from .extraction_contract import ExtractionContractError

    graph = caller.G
    authored = tuple(graph.graph.get("authored_function_identity") or ())
    if len(authored) != 2:
        return
    module, function = map(str, authored)
    full_name = function if module.startswith("<string:") else f"{module}.{function}"
    matching = tuple(item for item in programme_dispatch if item["function"] == full_name)
    if not matching:
        return
    if len(matching) != 1:
        raise ExtractionContractError(f"{full_name}: duplicate NumPy factory declarations")
    declaration, = matching
    page = book.page(NATIVE_TENSOR_FAMILY_SOURCE)
    definitions = tuple(
        (book.latest_ref(NATIVE_TENSOR_FAMILY_SOURCE, row), page.latest(row))
        for row in page.rows()
        if row[1:] == ("__getitem__", 0) and row[0].endswith(f":{full_name}")
    )
    from ..common.tensors.topological_reducer import _concord_source_value_class, _source_numeric_scope

    factory_sites = tuple(
        int(node_id) for node_id, data in graph.nodes(data=True)
        for expression in (data.get("expr_obj"),)
        if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
        and expression.func.id == "_tensor"
    )
    if not factory_sites:
        return
    if len(definitions) != 1:
        raise ExtractionContractError(f"{full_name}: expected one current NumPy backend declaration")
    (definition, fact), = definitions
    if definition is None or not isinstance(fact, tuple) or len(fact) != 9 or dict(fact[0]) != declaration:
        raise ExtractionContractError(f"{full_name}: current NumPy backend declaration disagrees")
    from .extraction_contract import ProgramABITensorIndexDispatch
    if selected_numpy_vector_index_source(
        ProgramABITensorIndexDispatch(**declaration), definition.row[0].split(":", 1)[0], book=book,
    ) != definition:
        raise ExtractionContractError(f"{full_name}: current NumPy backend declaration changed")
    for site in factory_sites:
        candidates = tuple(plan for plan in calls if int(plan.callsite_id) == site)
        child = children.get(site)
        if len(candidates) != 1 or child is None:
            raise ExtractionContractError(f"{full_name}: NumPy factory activation absent at call {site}")
        proof = numpy_factory_call_lineage(book, caller, candidates[0], child, definition)
        if not proof:
            raise ExtractionContractError(f"{full_name}: NumPy factory lineage absent at call {site}")
        _concord_source_value_class(
            _source_numeric_scope(graph), site, "src.common.tensors.abstraction.AbstractTensor",
            source="contracted NumPy factory result", provenance=Derived(proof),
        )


def post_result_family(reference, operation, function, kernel, receiver,
                       layout, member, slot, *, book):
    declaration = selected_family_source(reference, operation, slot, book=book)
    if declaration is None:
        return None
    layout_fact = book.page(SOURCE_AGGREGATE_LAYOUT).cell(layout.row, layout.column)
    value_id = int(layout_fact.members[slot].value_id)
    output_name, formal_id = tuple(kernel.metadata["named_outputs"])[slot]
    formal = ssa_value_identity_cell(kernel, int(formal_id), book=book)
    result = ssa_value_identity_cell(function, value_id, book=book)
    receiver_cell = ssa_value_identity_cell(function, int(receiver.id), book=book)
    if any(cell is None for cell in (formal, result, receiver_cell)):
        raise ValueError("native tensor family lacks exact output or receiver identity")
    fact = (declaration, str(kernel.name), str(output_name), formal,
            layout, member, int(slot), receiver_cell)
    return book.post(
        NATIVE_TENSOR_RESULT_FAMILY, (function_scope_of(function), value_id), fact,
        stage=TENSOR_SSA_LOWERING,
        provenance=Derived((declaration, formal, result, layout, member, receiver_cell)),
        mode=Mode.CONCORD,
    )


def _receiver_class_proofs(book, receiver_cell):
    proofs = []
    pending, seen = [receiver_cell], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for parent, _stage in book.edges_into(current):
            if parent.page == SSA_VALUE and parent.row == receiver_cell.row:
                pending.append(parent)
            elif parent.page == SOURCE_VALUE_CLASS:
                if book.page(parent.page).cell(parent.row, parent.column)[0] == (
                        "src.common.tensors.abstraction.AbstractTensor"):
                    if parent not in proofs:
                        proofs.append(parent)
            elif parent.page == VALUE_TYPE_ABI:
                abi = book.page(parent.page).cell(parent.row, parent.column)
                if abi.alternatives == ("src.common.tensors.abstraction.AbstractTensor",):
                    if parent not in proofs:
                        proofs.append(parent)
    return proofs


def wrap_family(function, receiver, raw, *, book):
    cell = book.latest_ref(NATIVE_TENSOR_RESULT_FAMILY,
                           (function_scope_of(function), int(raw.id)))
    if cell is None:
        return None
    fact = book.page(cell.page).cell(cell.row, cell.column)
    receiver_cell = ssa_value_identity_cell(function, int(receiver.id), book=book)
    if receiver_cell is None:
        return None
    # Huffman's topk(-priority) is wrapped by weights.ensure_tensor. Those
    # are distinct tensors. The exact receiver's AbstractTensor class/ABI
    # selects the same native backend reference; do not demand data identity.
    proofs = _receiver_class_proofs(book, receiver_cell)
    receiver_proof = (receiver_cell if fact[7].row == receiver_cell.row
                      else next(iter(proofs), None))
    if receiver_proof is None:
        return None
    declaration = fact[0]
    if fact[6] not in raw_result_slots(book.page(declaration.page).cell(
            declaration.row, declaration.column)):
        raise ValueError("native tensor family no longer proves raw wrapping")
    return cell, receiver_proof


def family_findings(module):
    """Audit exact native member/formal and wrapper edges, including stale slots."""
    from .identity_concordance import Finding, Ref
    book = (getattr(module, "metadata", {}) or {}).get("identity_book")
    if book is None:
        return []
    found = []
    for row in book.page(NATIVE_TENSOR_RESULT_FAMILY).rows():
        cell = book.latest_ref(NATIVE_TENSOR_RESULT_FAMILY, row)
        declaration, kernel_name, name, formal, layout, member, slot, receiver = book.page(
            cell.page).cell(cell.row, cell.column)
        source_fact = book.page(declaration.page).cell(declaration.row, declaration.column)
        layout_fact = book.page(layout.page).cell(layout.row, layout.column)
        kernel = module.functions.get(kernel_name)
        sources = {source for source, _stage in book.edges_into(cell)}
        valid = (declaration.page == NATIVE_TENSOR_FAMILY_SOURCE
                 and slot == declaration.row[2] and slot in raw_result_slots(source_fact)
                 and 0 <= slot < len(layout_fact.members)
                 and int(layout_fact.members[slot].value_id) == row[1]
                 and member in layout_fact.members[slot].source_cells
                 and kernel is not None
                 and tuple(kernel.metadata.get("named_outputs", ()))[slot] == (name, formal.row[1])
                 and formal.row[0] == function_scope_of(kernel)
                 and {declaration, formal, layout, member, receiver} <= sources)
        if not valid:
            found.append(Finding("native-tensor-family", str(row[0]), row[1],
                                 "raw backend family lost its source, exact member or output formal"))
    for row in book.page(NATIVE_TENSOR_WRAP).rows():
        cell = book.latest_ref(NATIVE_TENSOR_WRAP, row)
        wrapping = book.page(cell.page).cell(cell.row, cell.column)
        if (not isinstance(wrapping, tuple) or len(wrapping) != 5
                or not all(isinstance(value, Ref) for value in wrapping)
                or wrapping[0].page != NATIVE_TENSOR_RESULT_FAMILY
                or any(value.page != SSA_VALUE for value in wrapping[1:4])
                or wrapping[4].page not in {SSA_VALUE, SOURCE_VALUE_CLASS, VALUE_TYPE_ABI}):
            found.append(Finding("native-tensor-wrap", str(row[0]), row[1],
                                 "wrapper lacks its typed source identity references"))
            continue
        family, raw, receiver, result, receiver_proof = wrapping
        try:
            family_fact = book.page(family.page).cell(family.row, family.column)
        except (KeyError, IndexError, TypeError):
            family_fact = None
        if (not isinstance(family_fact, tuple) or len(family_fact) != 8
                or not isinstance(family_fact[7], Ref)):
            found.append(Finding("native-tensor-wrap", str(row[0]), row[1],
                                 "wrapper lacks its exact result family receiver"))
            continue
        sources = {source for source, _stage in book.edges_into(cell)}
        receiver_valid = family_fact[7].row == receiver.row and receiver_proof == receiver
        if receiver_proof.page == SOURCE_VALUE_CLASS:
            receiver_valid = book.page(receiver_proof.page).cell(
                receiver_proof.row, receiver_proof.column)[0] == (
                    "src.common.tensors.abstraction.AbstractTensor")
        elif receiver_proof.page == VALUE_TYPE_ABI:
            receiver_valid = book.page(receiver_proof.page).cell(
                receiver_proof.row, receiver_proof.column).alternatives == (
                    "src.common.tensors.abstraction.AbstractTensor",)
        if receiver_proof != receiver:
            receiver_valid = receiver_valid and receiver_proof in _receiver_class_proofs(
                book, receiver)
        if (family.row != raw.row or not receiver_valid or result.row != row
                or not {family, raw, receiver, result, receiver_proof} <= sources):
            found.append(Finding("native-tensor-wrap", str(row[0]), row[1],
                                 "wrapper no longer names its exact raw value and receiver"))
        # The Huffman wrapper's Ret was correctly rewritten to raw19, but
        # cached descriptor20 still claimed separately owned data20. The
        # aggregate legalizer reads that descriptor, so the source wrapping
        # proof must agree with its exact region output storage as well.
        for name, function in module.functions.items():
            region = (function.metadata or {}).get("source_region_integral") or {}
            if (function_scope_of(function) != row[0]
                    or row[1] not in tuple(map(int, region.get("output_value_ids", ())))
                    or int(raw.row[-1]) not in {int(value.id) for value in function.args}):
                continue
            table = module.tensor_tables.get(name)
            owner = None if table is None else table.by_id(int(raw.row[-1]))
            wrapped = None if table is None else table.by_id(int(row[1]))
            if (owner is None or wrapped is None
                    or wrapped.storage != "view"
                    or wrapped.data_value_id != owner.data_value_id
                    or wrapped.alias_of != owner.tensor_id
                    or wrapped.owns_allocation
                    or wrapped.arena_id != owner.arena_id
                    or wrapped.allocation_owner != owner.allocation_owner):
                found.append(Finding(
                    "native-tensor-wrap-storage", str(name), int(row[1]),
                    "native wrapping receipt disagrees with its descriptor storage alias",
                ))
    return found
