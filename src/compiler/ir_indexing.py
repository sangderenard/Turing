"""Backend-neutral lowering of subscript ops to SSA address primitives.

``d[i]`` and ``d[i] = v`` arrive as the ops ``Indexed(base, index...) -> res``
and ``IndexedStore(base, index..., value) -> res``. When scalar selectors
consume every tensor axis, both are an *address* into ``base`` followed by a
load or a store. This module rewrites that proven scalar case to ``GetElementPtr`` plus ``Load`` /
``Store`` -- the same address vocabulary the repository SSA and every backend
already speak. Slice-bearing operations remain semantic until tensor/layout
settlement can choose a view, gather, or scatter with authoritative extents.

A store mutates ``base`` in place, so its result value (the "returned array")
aliases ``base``: uses of the result are rewritten to ``base`` rather than
carrying a fresh SSA name for the same storage.
"""
from __future__ import annotations

import dataclasses
from typing import Any

from ..transmogrifier.ssa import Instr, SSAValue

_GATHER = ("Indexed", "gather")
_SCATTER = ("IndexedStore", "index_set")


def lower_indexing_to_ssa_addressing(functions) -> None:
    """Rewrite scalar ``Indexed``/``IndexedStore`` ops to address primitives.

    Operations retaining tensor axes remain intact for tensor/layout settlement.

    ``functions`` is a mapping of name -> repository SSA ``Function``.
    """

    from .concordance_declarations import ADDRESS, CONTROL_SSA_FINISH
    from .ssa_record_return_state import (
        mint_ssa_value, posted_ssa_value_fact,
    )
    from .identity_concordance import current_identity_book

    for function in functions.values():

        constants = {
            int(instruction.res.id): instruction.attributes.get(
                "constant", instruction.attributes.get("value")
            )
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Const", "const"}
            and instruction.res is not None
        }

        def carries_slice_selector(instruction: Instr) -> bool:
            canonical_op = str(
                instruction.attributes.get("tensor_operation")
                or instruction.attributes.get("tensor")
                or instruction.op
            )
            if canonical_op in _GATHER:
                selectors = instruction.args[1:]
            elif canonical_op in _SCATTER:
                selectors = instruction.args[1:-1]
            else:
                return False
            # ``...`` is a full-extent selector, not an address: it resolves
            # against the base's rank exactly as a slice does.
            return any(
                isinstance(constants.get(int(selector.id)), slice)
                or constants.get(int(selector.id)) is Ellipsis
                for selector in selectors
            )

        def carries_span_selector(instruction: Instr) -> bool:
            canonical_op = str(
                instruction.attributes.get("tensor_operation")
                or instruction.attributes.get("tensor")
                or instruction.op
            )
            selectors = (
                instruction.args[1:]
                if canonical_op in _GATHER else
                instruction.args[1:-1]
                if canonical_op in _SCATTER else ()
            )
            return any(
                (fact := posted_ssa_value_fact(
                    function, int(selector.id), book=current_identity_book(),
                )) is not None
                and fact.storage == "span"
                and fact.rank is not None
                and int(fact.rank) > 0
                for selector in selectors
            )

        # Program: ``AbstractTensor.atomic_add(layer, (q.z, q.y, q.x), v)``,
        # whose body reads ``self[index]``.  Wrong record: the fixed tuple
        # formal arrives as its scalar members re-packed by one ``Tuple``,
        # and the address was ``GetElementPtr(self, <tuple>)`` -- one opaque
        # index -- so the element read became a span and the Tuple had no
        # emission.  Rule: ``x[t]`` with ``t`` a fixed tuple is
        # ``x[t[0], ..., t[n-1]]``; the Tuple's own operands are those
        # members, so they are the address's indices.
        tuple_members = {
            int(instruction.res.id): tuple(instruction.args)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.op == "Tuple" and instruction.res is not None
            and instruction.args
            and all(
                not tuple(argument.shape or ())
                and not isinstance(constants.get(int(argument.id)), slice)
                and constants.get(int(argument.id)) is not Ellipsis
                for argument in instruction.args
            )
        }
        expanded_tuples: set[int] = set()

        def address_indices(indices):
            if len(indices) == 1 and int(indices[0].id) in tuple_members:
                expanded_tuples.add(int(indices[0].id))
                return list(tuple_members[int(indices[0].id)])
            return list(indices)

        def retains_tensor_axes(instruction: Instr) -> bool:
            # matrix[i] has scalar selectors but still denotes a row. Its
            # implicit trailing slices need the same layout lowering as [:].
            # A scalar GEP+Load here read only the first element of that row.
            operation = str(instruction.attributes.get("tensor_operation")
                            or instruction.attributes.get("tensor") or instruction.op)
            if operation not in (*_GATHER, *_SCATTER) or not instruction.args:
                return False
            axes = instruction.attributes.get("basic_index_axes")
            if axes is not None and any(not drop for _, drop in axes):
                return True
            selectors = instruction.args[1:] if operation in _GATHER else instruction.args[1:-1]
            selectors = (tuple_members[int(selectors[0].id)]
                         if len(selectors) == 1 and int(selectors[0].id) in tuple_members else selectors)
            fact = posted_ssa_value_fact(function, int(instruction.args[0].id),
                                         book=current_identity_book())
            return (fact is not None and fact.storage == "span" and fact.rank is not None
                    and int(fact.rank) > len(selectors))

        # base value each store's result aliases, so later uses read the same
        # storage the store mutated in place.
        aliases: dict[int, SSAValue] = {}
        for block in function.blocks.values():
            rewritten = []
            for instruction in block.instrs:
                canonical_op = str(
                    instruction.attributes.get("tensor_operation")
                    or instruction.attributes.get("tensor")
                    or instruction.op
                )
                if (carries_slice_selector(instruction)
                        or carries_span_selector(instruction)
                        or retains_tensor_axes(instruction)):
                    # A Python slice (or ``...``) is not an address operand. Keep the
                    # semantic indexing operation until tensor/layout
                    # settlement can normalize its retained axes into a
                    # contiguous view, gather/copy, or scatter/update. Only
                    # all-scalar selectors are universal GEP arithmetic.
                    rewritten.append(instruction)
                elif canonical_op in _GATHER and len(instruction.args) >= 2:
                    base, *indices = instruction.args
                    indices = address_indices(indices)
                    # The energy audit's four raw GEP ids had no mint edge.
                    # This address is made from the exact indexing operands,
                    # not an unrelated global-counter identity.
                    # An address is a ``ptr``, as every other minted
                    # address is; left untyped, the backends now refuse it
                    # (``y[0]`` in a planned region, c411/c412).
                    address = SSAValue(mint_ssa_value(
                        function, ADDRESS, (base, *indices, instruction.res),
                        dtype="ptr", stage=CONTROL_SSA_FINISH,
                    ), dtype="ptr")
                    lowered_attributes = {
                        **dict(instruction.attributes or {}),
                        "lowered_from": str(canonical_op),
                    }
                    rewritten.append(
                        Instr(
                            "GetElementPtr", [base, *indices], address,
                            attributes=lowered_attributes,
                        )
                    )
                    rewritten.append(Instr(
                        "Load", [address], instruction.res,
                        attributes=lowered_attributes,
                    ))
                elif canonical_op in _SCATTER and len(instruction.args) >= 3:
                    base = instruction.args[0]
                    value = instruction.args[-1]
                    indices = address_indices(instruction.args[1:-1])
                    address = SSAValue(mint_ssa_value(
                        function, ADDRESS, (base, *indices, instruction.res),
                        dtype="ptr", stage=CONTROL_SSA_FINISH,
                    ), dtype="ptr")
                    # The store has no result in address SSA, but the source
                    # IndexedStore result is the exact identity of this
                    # resident-memory effect.  Carry that identity across the
                    # lowering transaction so integral accounting can prove
                    # the effect was materialized instead of requiring the
                    # deliberately eliminated alias value to remain defined.
                    lowered_attributes = {
                        **dict(instruction.attributes or {}),
                        "lowered_from": str(canonical_op),
                        **({"source_effect_value_id": int(instruction.res.id)}
                           if instruction.res is not None else {}),
                    }
                    rewritten.append(
                        Instr(
                            "GetElementPtr", [base, *indices], address,
                            attributes=lowered_attributes,
                        )
                    )
                    rewritten.append(
                        Instr(
                            "Store", [value, address], None,
                            attributes=lowered_attributes,
                        )
                    )
                    if instruction.res is not None:
                        aliases[int(instruction.res.id)] = base
                else:
                    rewritten.append(instruction)
            block.instrs = rewritten

        # A Tuple whose only readers were the addresses it now spells is
        # spent: nothing reads the aggregate itself.
        still_read = {
            int(argument.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            for argument in instruction.args
        }
        spent = expanded_tuples - still_read
        if spent:
            for block in function.blocks.values():
                block.instrs = [
                    instruction for instruction in block.instrs
                    if not (instruction.op == "Tuple"
                            and instruction.res is not None
                            and int(instruction.res.id) in spent)
                ]

        if not aliases:
            continue

        # A store's result is its mutated base: point every later use at
        # base. Bases CHAIN: when stores to one array are sequential in a
        # block -- which is what every unrolled loop and every size-baked
        # kernel produces -- store #2's base is store #1's result, so the
        # map holds 189 -> 146 -> 2. Resolving one level leaves a use
        # pointing at 146, a version id no instruction defines: the SSA is
        # then use-before-def and the evaluator (honestly) refuses while
        # some emitters (dishonestly) emitted it. Resolve every alias to
        # its ROOT storage.
        def root(value: SSAValue) -> SSAValue:
            seen: set[int] = set()
            while int(value.id) in aliases and int(value.id) not in seen:
                seen.add(int(value.id))
                value = aliases[int(value.id)]
            return value

        for block in function.blocks.values():
            for index, instruction in enumerate(block.instrs):
                if any(int(a.id) in aliases for a in instruction.args):
                    block.instrs[index] = dataclasses.replace(
                        instruction,
                        args=[root(a) if int(a.id) in aliases else a
                              for a in instruction.args],
                    )

    _propagate_scalar_dtypes(functions)


#: Scalar dtypes a ``Const`` may declare; a declared one is kept as stated.
from ..transmogrifier.dtype_layout import DTYPES as _DTYPE_LAYOUTS
from ..transmogrifier.dtype_layout import python_float_result_dtype

_CANONICAL_INTEGER_DTYPES = frozenset(
    name for name, layout in _DTYPE_LAYOUTS.items()
    if layout.kind in {"int", "uint"}
)
_DECLARED_LITERAL_DTYPES = frozenset({
    "bool",
    "int", "int8", "int16", "int32", "int64", "i32", "i64",
    "float", "float16", "float32", "float64", "double", "f32", "f64",
}) | _CANONICAL_INTEGER_DTYPES


def _selected_metadata_load_widths(book, scope, owner, instructions):
    """Find declared int32 loads of a resident positional pool's rank and count."""
    from .concordance_declarations import (
        ADDRESS, CANONICAL_VALUE, CELL_SET, CONTROL_BLOCK, CONTROL_EXPRESSION,
        CONTROL_PROGRAM, LOAD, SCALAR_DTYPE_SETTLEMENT, SEQUENCE_DESCRIPTOR,
        SSA_VALUE, TENSOR_SHAPE_CONCORDANCE, ControlBlockKind,
    )
    from .source_sequence_lifetime import _fact

    page = book.page(TENSOR_SHAPE_CONCORDANCE)
    contracts = tuple(
        (book.latest_ref(TENSOR_SHAPE_CONCORDANCE, row), fact)
        for row in page.scope_rows(scope)
        if isinstance(fact := page.latest(row), dict)
        and fact.get("source") == "control-positional-tensor-lookup"
    )
    if not contracts:
        return {}
    definitions = {}
    for instruction in instructions:
        if instruction.res is not None:
            definitions.setdefault(int(instruction.res.id), []).append(instruction)

    def witness(identifier, opcode, arity, transform, *, settled_handle=False):
        matches = definitions.get(identifier, ())
        if len(matches) != 1:
            return None
        instruction, = matches
        if instruction.op != opcode or len(instruction.args) != arity:
            return None
        cell = book.latest_ref(SSA_VALUE, (scope, identifier))
        mint = None if cell is None else book.mint_of(cell)
        if mint is None and cell is not None and settled_handle:
            origins = tuple(
                parent for parent, stage in book.edges_into(cell)
                if stage == SCALAR_DTYPE_SETTLEMENT
                and parent.page == SSA_VALUE and parent.row == cell.row
            )
            if len(origins) == 1:
                mint = book.mint_of(origins[0])
        if mint is None or mint[0] != transform or len(mint[1]) != 1:
            return None
        bundle, = mint[1]
        operands = tuple(int(value.id) for value in instruction.args)
        if arity == 1:
            return (cell, operands, bundle) if (
                bundle.page == SSA_VALUE and bundle.row == (scope, operands[0])
            ) else None
        if bundle.page != CELL_SET:
            return None
        parents = {parent.key: parent for parent, _ in book.edges_into(bundle)}
        keys = tuple(_fact(book, bundle))
        if len(keys) != arity or set(keys) != set(parents):
            return None
        if tuple((parents[key].page, parents[key].row) for key in keys) != tuple(
            (SSA_VALUE, (scope, operand)) for operand in operands
        ):
            return None
        return cell, operands, bundle

    proven = {}
    ambiguous = set()
    descriptors = tuple(
        book.latest_ref(SEQUENCE_DESCRIPTOR, row)
        for row in book.page(SEQUENCE_DESCRIPTOR).rows()
        if isinstance(row[0], tuple) and row[0][0] == owner
    )
    for contract, fact in contracts:
        if (
            fact.get("program_abi_storage"), fact.get("program_abi_rank"),
            fact.get("tensor_metadata_state"),
        ) != ("span", 1, "dynamic"):
            continue
        shape, rank, count = (fact.get(f"tensor_{kind}_value_id")
                              for kind in ("shape", "rank", "element_count"))
        if any(type(identifier) is not int for identifier in (shape, rank, count)):
            continue
        shape_gep = witness(shape, "GetElementPtr", 2, ADDRESS)
        rank_load = witness(rank, "Load", 1, LOAD)
        count_load = witness(count, "Load", 1, LOAD)
        if None in (shape_gep, rank_load, count_load) or count_load[1] != (shape,):
            continue
        causes = {parent for parent, _ in book.edges_into(contract)}
        if not {shape_gep[0], rank_load[0], count_load[0]} <= causes:
            continue
        rank_gep = witness(rank_load[1][0], "GetElementPtr", 2, ADDRESS)
        shape_offset = witness(shape_gep[1][1], "Mul", 2, CONTROL_EXPRESSION)
        if (rank_gep is None or shape_offset is None
                or rank_gep[1][1] != shape_offset[1][0]):
            continue
        handle = witness(rank_gep[1][1], "Load", 1, LOAD, settled_handle=True)
        handle_gep = None if handle is None else witness(handle[1][0], "GetElementPtr", 2, ADDRESS)
        if handle_gep is None:
            continue
        roles = (shape_gep[1][0], rank_gep[1][0], shape_offset[1][1])
        pools = tuple(
            (descriptor, table.sequence_id, pool.handle_column)
            for descriptor in descriptors if (table := _fact(book, descriptor)) is not None
            for pool in table.positional_child_pools
            if (pool.shape_value_id, pool.rank_value_id, pool.shape_stride_value_id) == roles
            and table.column_value_ids[pool.handle_column] == handle_gep[1][0]
        )
        if len(pools) != 1 or any(
            book.latest_ref(SSA_VALUE, (scope, identifier)) not in causes for identifier in roles
        ):
            continue
        if any(
            (item.dtype, item.physical_dtype, item.storage, item.rank)
            != ("int32", "int32", "scalar", 0)
            for item in (_fact(book, rank_load[0]), _fact(book, count_load[0]))
        ):
            continue
        descriptor, sequence, ordinal = pools[0]
        programs = tuple(cell for cell in causes if cell.page == CONTROL_PROGRAM
                         and book.latest_ref(cell.page, cell.row) == cell)
        if len(programs) != 1:
            continue
        program, = programs
        target = book.latest_ref(CANONICAL_VALUE, (program.row[0], contract.row[1]))
        if target is None or target not in causes:
            continue
        projections = _fact(book, program).projected_iterable_bindings
        loops = []
        for loop in causes:
            if (loop.page != CONTROL_BLOCK or loop.row[1] is not ControlBlockKind.LOOP
                    or loop.row[0] != program.row[0]
                    or book.latest_ref(loop.page, loop.row) != loop):
                continue
            induction = _fact(book, loop).extra[0]
            projected = tuple(
                (value, position) for source, value, loop_index, position in projections
                if source.row[-1] == sequence and loop_index == induction
            )
            if tuple(position for _, position in projected) == (0, 1) and (target, ordinal) in projected:
                loops.append(loop)
        if len(loops) != 1:
            continue
        proof = (
            contract, descriptor, program, target, loops[0], shape_gep[2],
            rank_gep[2], shape_offset[2], handle[2], handle_gep[2],
        )
        for value_id, load in ((rank, rank_load), (count, count_load)):
            if value_id in proven:
                ambiguous.add(value_id)
            proven[value_id] = (*proof, load[2])
    return {value_id: proof for value_id, proof in proven.items() if value_id not in ambiguous}


def _propagate_scalar_dtypes(functions) -> None:
    """Settle scalar contracts after structural indexing is expanded.

    ``Indexed`` knows the element dtype of its base, while the universal
    ``GetElementPtr`` temporary intentionally does not.  Preserve that fact
    across the rewrite, then carry casts and integer arithmetic through the
    one function's SSA namespace.  Caller/callee agreement is handled by the
    explicit call signature; a bare integer ID is never used to conflate two
    function-local values.  This is type accounting only: IDs and instruction
    order are unchanged.
    """

    integers = {
        "int", "int8", "int16", "int32", "int64", "i32", "i64",
    } | set(_CANONICAL_INTEGER_DTYPES)
    floats = {"float", "float16", "float32", "float64", "double", "f32", "f64"}
    preserving = {
        "Add", "Sub", "Mul", "FloorDiv", "Mod", "Pow", "Min", "Max",
        "BitAnd", "BitOr", "BitXor", "Shl", "Shr", "Neg", "Abs", "Invert",
    }
    predicates = {
        "Eq", "Ne", "Lt", "Le", "Gt", "Ge", "ULt", "ULe",
        "LAnd", "LOr", "LNot", "LXor",
    }

    from .concordance_declarations import (
        BindingKind, ControlBinding, CONTROL_VALUE_BINDING, REGION_VALUE_DTYPE,
        INFERRED_INTEGER_WIDEN,
        IntegerWidthDecision, IntegerWidthFact, SCALAR_DTYPE_SETTLEMENT,
        SCALAR_INTEGER_WIDTH, SSA_VALUE, SSAValueFact,
        OPERATOR_RESULT_TYPE,
    )
    from .identity_concordance import (
        Derived, Mode, Novel, current_identity_book,
    )
    from .ssa_record_return_state import function_scope_of
    from .ssa_record_return_state import accepted_ssa_component

    narrow_integers = {"int", "int8", "int16", "int32", "i32", "i64"}
    book = current_identity_book()

    from ..common.tensors.accelerator_backends.llvm_repository_ssa import (
        post_repository_kernel_identity,
    )

    # Every resident occurrence of one ``ssa_value`` row, across every
    # function whose rows share a scope (a planned region's formals and
    # the owner's values are one identity).  Program: the list probe's
    # ``total + len(xs)`` region: the region was settled before its owner,
    # so its formal 21 kept the planning spelling float64 after the owner
    # revised the shared row to int64; the call adapter then read the stale
    # formal, cast the int64 actual to float64 and revised the row back.
    # Rule: the writer that revises a row updates every view of that row.
    scope_occurrences: dict[tuple, list[SSAValue]] = {}
    for _occurrence_function in functions.values():
        if accepted_ssa_component(_occurrence_function):
            continue
        _occurrence_scope = function_scope_of(_occurrence_function)
        for _occurrence in (
            *_occurrence_function.args,
            *(
                item
                for block in _occurrence_function.blocks.values()
                for instruction in block.instrs
                for item in (
                    *instruction.args,
                    *(value for _, value in (
                        instruction.attributes.get("incoming") or ()
                    ) if instruction.op in {"Phi", "phi"}),
                    *((instruction.res,) if instruction.res is not None
                      else ()),
                )
            ),
        ):
            scope_occurrences.setdefault(
                (_occurrence_scope, int(_occurrence.id)), [],
            ).append(_occurrence)

    for function in functions.values():
        # A composed dependency carries the identity book that already
        # accepted every value in its body.  Re-running this unit's scalar
        # settlement against the ambient book cannot strengthen that body:
        # it can only restate the imported values without their owner cells.
        # The dependency was audited before ``accepted_ssa_component`` was
        # attached, so its settled widths are immutable input here.
        if accepted_ssa_component(function):
            continue
        scope = function_scope_of(function)
        # An imported repository kernel's values get their identity rows on
        # this book (its definition root and per-value rows) before any
        # decision here reads them.
        post_repository_kernel_identity(function, book)

        def value_cell(value_id: int):
            """The value's ``ssa_value`` cell and its fact, or (None, None)."""
            ref = book.latest_ref(SSA_VALUE, (scope, int(value_id)))
            if ref is None:
                return None, None
            return ref, book.pages[SSA_VALUE.name].cells.get(
                (ref.row, ref.column)
            )

        def declared_llvm_integer_division(instruction, result_id: int):
            """The imported LLVM declaration for an integer division result.

            Python ``Div`` produces a float, but the repository kernel's
            ``sdiv``/``udiv`` is a typed integer operation.  Its own
            repository value cell, not the SSA handler spelling, owns that
            physical width.
            """
            if instruction.attributes.get("llvm_opcode") not in {"sdiv", "udiv"}:
                return None
            from .identity_concordance import ConcordanceRefusal
            from .concordance_declarations import REPOSITORY_KERNEL_VALUE

            source, fact = value_cell(result_id)
            if source is None or fact is None or fact.dtype not in integers:
                raise ConcordanceRefusal(
                    f"LLVM integer division lacks its declared result: {(scope, result_id)!r}"
                )
            if not any(
                cause.page == REPOSITORY_KERNEL_VALUE
                for cause, _stage in book.edges_into(source)
            ):
                raise ConcordanceRefusal(
                    f"LLVM integer division lacks its repository value: {(scope, result_id)!r}"
                )
            if any(dtype_of.get(int(arg.id)) != fact.dtype for arg in instruction.args):
                raise ConcordanceRefusal(
                    f"LLVM integer division operand width disagrees with its declaration: "
                    f"{(scope, result_id)!r}"
                )
            return str(fact.dtype)

        operator_page = book.pages.get(OPERATOR_RESULT_TYPE.name)
        operation_domain_cells: dict[int, Any] = {}

        def operation_domain(instruction, result_id: int):
            """Read the exact operation claim from its operand identity edges."""
            if operator_page is None or not instruction.args:
                return None
            operand_refs = tuple(
                ref for operand in instruction.args
                for ref, _fact in (value_cell(int(operand.id)),)
                if ref is not None
            )
            if len(operand_refs) != len(instruction.args):
                return None
            matches = []
            for row in operator_page.rows():
                if not (isinstance(row, tuple) and row and int(row[-1]) == result_id):
                    continue
                cell = book.latest_ref(OPERATOR_RESULT_TYPE, row)
                fact = None if cell is None else operator_page.cell(
                    cell.row, cell.column,
                )
                if not (isinstance(fact, tuple) and len(fact) == 2):
                    continue
                incoming = tuple(
                    source for source, _stage in book.edges_into(cell)
                )
                if all(ref in incoming for ref in operand_refs):
                    matches.append((str(fact[1]), cell))
            distinct = tuple(dict.fromkeys(dtype for dtype, _cell in matches))
            if len(distinct) > 1:
                from .identity_concordance import ConcordanceRefusal

                raise ConcordanceRefusal(
                    "one SSA operator result has multiple exact numeric "
                    f"domains: scope={scope!r}, value={result_id}, "
                    f"domains={distinct!r}"
                )
            if len(distinct) != 1:
                return None
            exact_cells = tuple(dict.fromkeys(
                cell for dtype, cell in matches if dtype == distinct[0]
            ))
            if len(exact_cells) != 1:
                from .identity_concordance import ConcordanceRefusal

                raise ConcordanceRefusal(
                    "one SSA operator result has multiple exact operation "
                    f"owners: scope={scope!r}, value={result_id}"
                )
            return distinct[0], exact_cells[0]

        # The keep/widen statement for each result the integer-width rule
        # applied to, posted on ``scalar_integer_width`` once the fixed point
        # settles: (decision, source dtype, settled dtype, source cell).
        width_decisions: dict[int, tuple] = {}
        values: dict[int, list[SSAValue]] = {}
        instructions = []
        for value in function.args:
            values.setdefault(int(value.id), []).append(value)
        for block in function.blocks.values():
            for instruction in block.instrs:
                instructions.append(instruction)
                for value in (
                    *instruction.args,
                    *(value for _, value in (instruction.attributes.get("incoming") or ())
                      if instruction.op in {"Phi", "phi"}),
                    *((instruction.res,) if instruction.res is not None else ()),
                ):
                    values.setdefault(int(value.id), []).append(value)

        # Shared control identities may occur in several planned regions.
        # Seeding from each region's local objects let a stale formal undo
        # another region's published int64 feed (resident value 7), and let
        # stale tire projections override a completed producer contract.
        # Inference starts from the book, never from occurrence order.
        from .structural_concordance import function_value_structure

        dtype_of: dict[int, str] = {}
        for value_id in values:
            structure, _cell = function_value_structure(function, value_id, book=book)
            if structure.dtype is not None:
                dtype_of[value_id] = structure.dtype

        address_base: dict[int, int] = {}
        for instruction in instructions:
            if (
                instruction.op == "GetElementPtr"
                and instruction.res is not None
                and instruction.args
            ):
                address_base[int(instruction.res.id)] = int(
                    instruction.args[0].id
                )
        # Program: ``xs = []; ... xs.pop(0) ...; for x in xs: total = total
        # * 10 + x`` (corpus c146).  Wrong record: the loop target's Load
        # from the owned heap arena kept a provisional declared ``int``
        # (i32) though the arena's rows are int64, and LLVM refused the
        # load ("heap load result disagrees with its declared element
        # layout").  Rule: a Load through an element address of a heap
        # arena reads the arena's declared element dtype.
        heap_element_of: dict[int, str] = {}
        for instruction in instructions:
            for argument in instruction.args:
                heap_element = (argument.accounting or {}).get(
                    "heap_element_dtype"
                )
                if heap_element is not None:
                    heap_element_of[int(argument.id)] = str(heap_element)

        # A Python scalar literal is a weak operand: it names a value, not an
        # element width, so beside a typed float operand it does not widen the
        # result (``float32 * 2.0`` is float32, as in the eager lane).
        weak_literal_ids = {
            int(instruction.res.id)
            for instruction in instructions
            if instruction.op == "Const"
            and instruction.res is not None
            and isinstance(
                instruction.attributes.get("value"), (bool, int, float)
            )
        }
        aggregate_result_ids = {
            int(instruction.res.id) for instruction in instructions
            if instruction.op == "Call" and instruction.res is not None
            and instruction.attributes.get("result_convention") == "ssa.aggregate"
        }
        from .concordance_declarations import TENSOR_METADATA_RESULT_BINDING
        metadata_output_ids = {
            int(value_id)
            for row in book.page(TENSOR_METADATA_RESULT_BINDING).rows()
            if row[0] == scope
            for value_id in book.page(
                TENSOR_METADATA_RESULT_BINDING
            ).latest(row)[2]
        }
        # The selected pool's metadata loads read explicit int32 storage even
        # though the general heap-load lane must settle provisional dtypes.
        selected_metadata_loads = _selected_metadata_load_widths(
            book, scope, function.name, instructions,
        )

        def declared_region_load(value_id: int):
            row = (scope, value_id)
            binding = book.latest_ref(CONTROL_VALUE_BINDING, row)
            width = book.latest_ref(SCALAR_INTEGER_WIDTH, row)
            region_dtype = book.latest_ref(REGION_VALUE_DTYPE, row)
            if binding is None or width is None or region_dtype is None:
                return ()
            bound = book.page(CONTROL_VALUE_BINDING).cell(binding.row, binding.column)
            kept = book.page(SCALAR_INTEGER_WIDTH).cell(width.row, width.column)
            region = book.page(REGION_VALUE_DTYPE).cell(region_dtype.row, region_dtype.column)
            value_ref, _fact = value_cell(value_id)
            if (isinstance(bound, ControlBinding)
                    and bound.kind is BindingKind.REGION_RESULT and bound.ssa_value == value_ref
                    and kept == IntegerWidthFact(IntegerWidthDecision.KEPT_DECLARED, region, region)
                    and region == dtype_of.get(value_id)):
                return binding, region_dtype
            return ()

        # An aggregate projection of a region's explicit cast reads the
        # same typed value as its producer. Its proven width survived the
        # cast and must survive the generated Call -> GEP -> Load too.
        region_loads = {}
        for instruction in instructions:
            if (instruction.op == "Load" and instruction.res is not None and instruction.args
                    and address_base.get(int(instruction.args[0].id)) in aggregate_result_ids):
                result_id = int(instruction.res.id)
                if proof := declared_region_load(result_id):
                    region_loads[result_id] = proof
        declared_load_ids = {
            int(instruction.res.id) for instruction in instructions
            if instruction.op == "Load" and instruction.res is not None
            and instruction.attributes.get("lowered_from") not in _GATHER
            # A planned Call -> GEP -> Load is an abstract return projection,
            # not a physical memory-width declaration. The oscillator's
            # source output69 retains an int placeholder with int64 on its
            # identity book; its existing projection settlement still applies.
            and (not instruction.args or address_base.get(int(instruction.args[0].id))
                 not in aggregate_result_ids
                 or (instruction.attributes.get("computed_tensor_metadata")
                     and int(instruction.res.id) in metadata_output_ids)
                 or (
                     value_cell(int(instruction.res.id))[1] is not None
                     and getattr(value_cell(int(instruction.res.id))[1], "physical_dtype", None)
                     == dtype_of.get(int(instruction.res.id))
                 ))
            and dtype_of.get(int(instruction.res.id), "") in _DECLARED_LITERAL_DTYPES
            and (not instruction.args or address_base.get(int(instruction.args[0].id))
                 not in heap_element_of)
        } | selected_metadata_loads.keys() | region_loads.keys()

        def declared_float(instruction) -> str | None:
            """The widest float width the non-literal operands declare.

            The declared promotion rule is the precision layer's: the wider
            element type wins (``topological_reducer._widest_element``).
            Python's ``float`` is binary64 here, not that table's alias.
            """

            from ..common.tensors.topological_reducer import _widest_element

            return _widest_element(*(
                {"float": "float64"}.get(spelling, spelling)
                for value in instruction.args
                if int(value.id) not in weak_literal_ids
                for spelling in (dtype_of.get(int(value.id)),)
            ))

        # Latch conversions the SSA builder declared to follow their loop
        # header (``_carried_integer_narrowing``): result id -> header id.
        header_following = {
            int(instruction.res.id): int(instruction.attributes["carried_header_id"])
            for instruction in instructions
            if instruction.op == "Cast" and instruction.res is not None
            and instruction.attributes.get("carried_header_id") is not None
        }

        for _ in range(max(1, len(instructions))):
            changed = False
            for instruction in instructions:
                if instruction.res is None:
                    continue
                result_id = int(instruction.res.id)
                operand_dtypes = tuple(
                    dtype_of.get(int(value.id)) for value in instruction.args
                )
                inferred = None
                if instruction.op == "Const":
                    literal = instruction.attributes.get("value")
                    declared = dtype_of.get(result_id, "")
                    # A typed pointer literal (including null) is an address
                    # value, not an integer inferred from its Python
                    # spelling. Preserve that physical contract.
                    if "ptr" in declared.casefold():
                        inferred = declared
                    # A declared scalar dtype is the literal's identity; the
                    # Python spelling is evidence only when nothing was
                    # declared.  ``Metrics.advanced_dt: float | None = None``
                    # mints its absent payload as float64 ``Const 0``.
                    elif declared in _DECLARED_LITERAL_DTYPES:
                        inferred = declared
                    elif isinstance(literal, bool):
                        inferred = "bool"
                    elif type(literal) is int:
                        from ..transmogrifier.dtype_layout import (
                            python_int_literal_dtype,
                        )

                        inferred = python_int_literal_dtype(literal)
                    elif isinstance(literal, float):
                        inferred = "float64"
                    else:
                        inferred = None
                elif instruction.op == "BitCast":
                    # The bitcast's target is a declared representation.
                    # Publish its width before the owner settles the region
                    # result projection, which has no conversion of its own.
                    inferred = instruction.attributes.get("target_dtype")
                elif instruction.op == "Cast":
                    inferred = instruction.attributes.get("target_dtype")
                    # A latch conversion declared by the SSA builder
                    # (``carried_header_id``) targets its header's width,
                    # not a width of its own: it follows the settled header.
                    header_id = instruction.attributes.get("carried_header_id")
                    header_dtype = (
                        None if header_id is None
                        else dtype_of.get(int(header_id))
                    )
                    if header_dtype in integers and header_dtype != inferred:
                        from .ssa_call_input_adapters import (
                            _numeric_conversion_attributes,
                        )

                        instruction.attributes.update(
                            target_dtype=header_dtype,
                            **_numeric_conversion_attributes(
                                dtype_of.get(
                                    int(instruction.args[0].id),
                                    instruction.args[0].dtype,
                                ),
                                header_dtype,
                            ),
                        )
                        width_decisions.pop(result_id, None)
                        inferred = header_dtype
                elif instruction.op in {"Phi", "phi"}:
                    # A merge is storage selection, not numeric promotion.
                    # Metrics.hard_failure's incoming bool slots settle after
                    # call linking, but its provisional merge stayed double.
                    # Follow the exact incoming identities to a fixed point;
                    # mixed representations still require explicit edge Casts
                    # and are deliberately left for the backend to reject.
                    incoming = instruction.attributes.get("incoming")
                    incoming_values = (tuple(value for _, value in incoming)
                                       if incoming else tuple(instruction.args))
                    # A latch Cast that follows this header carries the
                    # header's own width back; the header is decided by
                    # its other incomings (its seed), as it was minted.
                    seeded = tuple(
                        value for value in incoming_values
                        if header_following.get(int(value.id)) != result_id
                    )
                    incoming_types = {
                        dtype_of.get(int(value.id))
                        for value in (seeded or incoming_values)
                    }
                    if len(incoming_types) == 1 and None not in incoming_types:
                        inferred = next(iter(incoming_types))
                elif instruction.op == "Load" and instruction.args:
                    declared = dtype_of.get(result_id, "")
                    base_id = address_base.get(int(instruction.args[0].id))
                    candidate = None if base_id is None else dtype_of.get(base_id)
                    heap_element = heap_element_of.get(base_id)
                    if heap_element in integers | floats | {"bool"}:
                        inferred = heap_element
                    elif (
                        instruction.attributes.get("lowered_from") in _GATHER
                        and candidate in integers | floats | {"bool"}
                    ):
                        # The compiler's heap micro-test reads an int64 span
                        # whose LoopResult base was provisional float64 when
                        # its Indexed result was cut. Linking settles the
                        # base, but retaining that provisional Load dtype
                        # read integer 1's bits as a subnormal double, then
                        # stored zero back into the heap. Indexed is an
                        # element read, not a conversion: its exact GEP base
                        # supplies the element type after settlement. A raw
                        # typed Load from an opaque pointer keeps its declared
                        # contract in the branch below.
                        inferred = candidate
                    elif declared and "ptr" not in declared.casefold():
                        # LLVM opaque pointers do not state a pointee type.
                        # The Load result does, as does the original Indexed
                        # result retained by address lowering; never replace
                        # that explicit scalar contract with ``ptr``.
                        inferred = declared
                    else:
                        # Program: an owned tensor returned by make(count)
                        # has a second field-zero Load whose booked result is
                        # ptr.  The GEP base is the aggregate Call result;
                        # copying that container's ssa.aggregate dtype onto
                        # the loaded pointer revised ptr/scalar to aggregate.
                        # A container type is not a field type.  Preserve an
                        # exact declared Load contract, otherwise infer only
                        # from a scalar element dtype proved on the base.
                        inferred = (
                            declared if declared not in {"", "unknown"}
                            else candidate if candidate in integers | floats | {"bool"}
                            else None
                        )
                elif instruction.op == "BitLength":
                    inferred = "int64"
                elif instruction.op in predicates:
                    inferred = "bool"
                elif instruction.op in preserving and operand_dtypes and all(
                    candidate is not None for candidate in operand_dtypes
                ):
                    if any(candidate in floats for candidate in operand_dtypes):
                        # Non-literal widths first; else the float operand's
                        # own record (a literal ``2.5`` is binary64).
                        inferred = (
                            declared_float(instruction)
                            or python_float_result_dtype(operand_dtypes)
                        )
                declared_llvm_division = declared_llvm_integer_division(
                    instruction, result_id,
                ) if instruction.op == "Div" else None
                operation_claim = operation_domain(instruction, result_id)
                if operation_claim is not None:
                    inferred, operation_cell = operation_claim
                    operation_domain_cells[result_id] = operation_cell
                    if (declared_llvm_division is not None
                            and inferred != declared_llvm_division):
                        from .identity_concordance import ConcordanceRefusal

                        raise ConcordanceRefusal(
                            "LLVM integer division disagrees with its numeric domain: "
                            f"{(scope, result_id)!r}"
                        )
                elif declared_llvm_division is not None:
                    # Program: broadcast_int64.  Wrong record: LLVM `sdiv
                    # i32` result 505 was read as Python Div and changed to
                    # float64, then Mul 523/Add 524 poisoned Phi 525.  The
                    # exact imported repository value keeps its i32 width.
                    inferred = declared_llvm_division
                elif instruction.op in {"Div", "Sqrt", "Exp", "Log"}:
                    inferred = (
                        declared_float(instruction)
                        or python_float_result_dtype(operand_dtypes)
                    )
                # A Const's DECLARED integer width is its identity (rule
                # above) and survives; only an inferred integer widens to
                # int64.  tensor_ssa_lowering mints kernel shape vectors as
                # declared int32 (``int_vector``), the width broadcast_double
                # reads; widening them here stored [2, 2] as i64 which the
                # kernel read as i32 [2, 0]: zero output extent, the
                # broadcast temporary never written, and the linear
                # forward/loss/backward motion ran NaN from ``x @ W + b``.
                #
                # The decision is a posted row (lane A, 2026-10-03), one per
                # (function scope, result) on ``scalar_integer_width``:
                # KEPT_DECLARED is DERIVED from the Const's ``ssa_value``
                # cell, whose fact states the declared width (the minter
                # posted it: ``tensor_ssa_lowering``'s ``int_vector``, the
                # control builder's literals).  A Const the book never saw
                # (a repository kernel's ``llvm_literal``, imported with no
                # ``ssa_value`` rows) keeps its declared width as before but
                # the row is ``Unsourced(CONST_DECLARED_WIDTH_NOT_ON_BOOK)``:
                # the audit's worklist names the importer that owes the cell.
                # WIDENED is NOVEL(INFERRED_INTEGER_WIDEN) from the value's
                # own ``ssa_value`` cell.  The book and the instruction
                # disagreeing about a declared width is a missing edge: raise.
                if (
                    operation_claim is None
                    and inferred in narrow_integers
                    and instruction.op not in {"Phi", "phi"}
                ):
                    declared = dtype_of.get(result_id, "")
                    if (
                        (instruction.op == "Const"
                         or result_id in declared_load_ids
                         or declared_llvm_division == declared
                         or (
                             instruction.op in {"Cast", "BitCast"}
                             and instruction.attributes.get("target_dtype")
                             == declared
                         ))
                        and declared in _DECLARED_LITERAL_DTYPES
                        and inferred == declared
                    ):
                        # AbstractTensor.arange(bit_count) explicitly narrows
                        # its checked int64 count to the native kernel's
                        # int32 count. Cast declares that target width; it
                        # is not an inferred Python integer to widen back.
                        # Source-linked native object SET reaches the dynamic
                        # store's i32 status cell. Widening its raw typed Loads
                        # alone changed both incoming statuses to i64 while
                        # their explicit Phi stayed i32. Load is a memory read,
                        # not an implicit conversion. Keep its declared width
                        # at this writer, under the same identity check as Const.
                        declared_cell, declared_fact = value_cell(result_id)
                        if declared_cell is not None and str(
                            getattr(declared_fact, "dtype", None)
                        ) != declared:
                            raise ValueError(
                                "declared integer width disagreement for "
                                f"{(scope, result_id)!r}: instruction="
                                f"{declared!r}, book={declared_fact!r}"
                            )
                        width_decisions[result_id] = (
                            IntegerWidthDecision.KEPT_DECLARED,
                            declared, declared, declared_cell,
                        )
                    else:
                        width_decisions[result_id] = (
                            IntegerWidthDecision.WIDENED,
                            str(inferred), "int64", value_cell(result_id)[0],
                        )
                        inferred = "int64"
                if inferred is not None and dtype_of.get(result_id) != inferred:
                    dtype_of[result_id] = str(inferred)
                    changed = True
            if not changed:
                break

        for result_id, (
            decision, source_dtype, dtype, source_cell,
        ) in width_decisions.items():
            fact = IntegerWidthFact(decision, source_dtype, dtype)
            if source_cell is None:
                raise ValueError(
                    f"{SCALAR_INTEGER_WIDTH.name}: no source cell for "
                    f"{(scope, int(result_id))!r} -- the value has no "
                    "ssa_value cell on the book"
                )
            if decision is IntegerWidthDecision.KEPT_DECLARED:
                provenance = Derived((source_cell, *selected_metadata_loads.get(result_id, ()),
                                      *region_loads.get(result_id, ())))
            else:
                provenance = Novel(INFERRED_INTEGER_WIDEN, (source_cell,))
            book.post(
                SCALAR_INTEGER_WIDTH, (scope, int(result_id)), fact,
                stage=SCALAR_DTYPE_SETTLEMENT, provenance=provenance,
                mode=Mode.CONCORD,
            )

        # Commit inferred contracts before materializing any occurrence.
        # Phi causes are its incoming identities, not argument-list order.
        producers = {
            int(instruction.res.id): instruction
            for instruction in instructions if instruction.res is not None
        }
        for value_id, dtype in dtype_of.items():
            previous, fact = value_cell(int(value_id))
            producer = producers.get(int(value_id))
            incoming = (None if producer is None or producer.op not in {"Phi", "phi"}
                        else producer.attributes.get("incoming"))
            operands = (tuple(value for _, value in incoming) if incoming
                        else () if producer is None else producer.args)
            operand_cells = tuple(
                cell for operand in operands
                for cell in (value_cell(int(operand.id))[0],) if cell is not None
            )
            width_cell = book.latest_ref(SCALAR_INTEGER_WIDTH, (scope, int(value_id)))
            operation_cell = operation_domain_cells.get(int(value_id))
            if previous is None or fact is None:
                raise ValueError(f"scalar settlement lacks SSA identity: {(scope, value_id)!r}")
            if fact.dtype != dtype:
                book.post(SSA_VALUE, (scope, int(value_id)),
                          # Rule: a rebuilt fact carries its physical fields.
                          dataclasses.replace(fact, dtype=dtype),
                          stage=SCALAR_DTYPE_SETTLEMENT,
                          provenance=Derived(tuple(dict.fromkeys(
                              cell for cell in (
                                  previous, *operand_cells, width_cell,
                                  operation_cell,
                              )
                              if cell is not None))),
                          mode=Mode.REVISE)
            for value in scope_occurrences.get(
                (scope, int(value_id)), values.get(value_id, ()),
            ):
                value.dtype = dtype
