"""Backend-neutral analysis of planned-region aggregate call records.

The planner represents a multiple-output call as one abstract aggregate value
followed by ``GetElementPtr``/``Load`` projections.  Native backends do not
need to materialize that abstract tuple: they need the declared output record
and the concrete SSA value bound to each record position.  This module keeps
that identity-sensitive analysis in one place so C, LLVM, and Fortran can use
the same contract.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..transmogrifier.ssa import Function, Instr, IRModule, SSAValue


@dataclass(frozen=True, slots=True)
class AggregateProjection:
    position: int
    output_id: int
    address: Instr
    load: Instr

    @property
    def value(self) -> SSAValue:
        assert self.load.res is not None
        return self.load.res


@dataclass(frozen=True, slots=True)
class AggregateCallRecord:
    caller: str
    callee: str
    call: Instr
    output_ids: tuple[int, ...]
    projections: tuple[AggregateProjection, ...]

    def projection_for_output(self, output_id: int) -> AggregateProjection | None:
        return next(
            (item for item in self.projections if item.output_id == output_id),
            None,
        )


@dataclass(frozen=True, slots=True)
class AggregateABIAnalysis:
    calls: tuple[AggregateCallRecord, ...]
    outputs_by_callee: Mapping[str, tuple[SSAValue, ...]]

    def call_record(self, instruction: Instr) -> AggregateCallRecord | None:
        return next((item for item in self.calls if item.call is instruction), None)


def is_storage_view(value: SSAValue, storage: SSAValue, *, function=None, book=None) -> bool:
    """Whether ``value`` is an explicitly correlated view of ``storage``.

    Ordered call views are distinct objects so they may carry per-position
    shapes.  Numeric equality alone is unsafe because linker/planner numbering
    domains can collide; the ``ssa_storage_alias`` receipt is authoritative.
    """

    if value is storage or (
        (value.accounting or {}).get("ssa_storage_alias") == int(storage.id)
    ):
        return True
    if function is None:
        return False
    from .ssa_record_return_state import ssa_value_identity_cell
    from .structural_concordance import function_value_structure
    from ..transmogrifier.dtype_layout import resolve

    value_cell = ssa_value_identity_cell(function, value.id, book=book)
    storage_cell = ssa_value_identity_cell(function, storage.id, book=book)
    if value_cell is None or value_cell != storage_cell:
        return False
    # Distinct Python occurrences may be views of one posted SSA identity.
    # A declared reshape remains a distinct view, even of the same storage.
    if tuple(value.shape or ()) != tuple(storage.shape or ()):
        return False
    left, right = resolve(value.dtype), resolve(storage.dtype)
    if left is None or right is None or left.name != right.name:
        return False
    for occurrence in (value, storage):
        declared = (occurrence.accounting or {}).get("ssa_storage_view")
        if declared and tuple(declared["view_shape"]) != tuple(storage.shape or ()):
            return False
    structure, _cell = function_value_structure(function, value.id, book=book)
    for occurrence in (value, storage):
        accounting = occurrence.accounting or {}
        for label, authoritative in (
            ("physical_dtype", structure.physical_dtype),
            ("program_abi_storage", structure.declared_storage or structure.storage),
            ("program_abi_rank", structure.rank),
        ):
            if label in accounting and accounting[label] != authoritative:
                return False
    return structure.dtype == left.name and tuple(structure.shape) == tuple(value.shape or ())


def _function_values(function: Function) -> dict[int, SSAValue]:
    values = {int(value.id): value for value in function.args}
    if function.metadata.get("native_interface") or function.metadata.get("linked_piece_interface"):
        values.update((int(value.id), value) for value in
                      function.metadata["declared_native_outputs"])
    for block in function.blocks.values():
        for instruction in block.instrs:
            if instruction.res is None:
                continue
            value_id = int(instruction.res.id)
            existing = values.get(value_id)
            if existing is None or (
                not tuple(existing.shape or ())
                and tuple(instruction.res.shape or ())
            ):
                values[value_id] = instruction.res
    return values


def analyze_aggregate_abi(
    module: IRModule, function_names: Iterable[str] | None = None,
) -> AggregateABIAnalysis:
    """Resolve planned aggregate records without changing the IR.

    ``output_ids`` is the authored return record and may repeat identities.
    Native output parameters are canonicalized by identity, while projections
    retain their record positions.  Type/shape information is taken from the
    callee when available and otherwise from the caller projection carrying
    that exact declared identity.
    """

    selected = tuple(
        str(name) for name in (
            function_names if function_names is not None else module.functions
        )
        if str(name) in module.functions
    )
    values = {
        name: _function_values(module.functions[name]) for name in selected
    }
    from .ssa_storage_requirements import owned_tensor_data_bindings
    from .concordance_declarations import TENSOR_SOURCE_OWNED_RETURN
    from .identity_concordance import identity_book
    from .ssa_record_return_state import function_scope_of

    owned_outputs = {
        name: {
            binding.tensor_id: binding
            for binding in owned_tensor_data_bindings(module, name)
        }
        for name in selected
    }
    calls: list[AggregateCallRecord] = []
    output_candidates: dict[str, dict[int, SSAValue]] = {}
    output_order: dict[str, list[int]] = {}
    returned_layouts: dict[str, tuple[SSAValue, ...]] = {}

    # Ordinary source functions state their native output ABI directly with
    # Ret.  Planned regions may omit Ret and publish the same information via
    # aggregate call records below.  Seed both through one identity table so
    # every backend sees the same caller-owned output contract.
    for function_name in selected:
        returned = next((
            tuple(instruction.args)
            for block in module.functions[function_name].blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Ret", "ret", "Return", "return"}
        ), tuple(module.functions[function_name].metadata.get("declared_native_outputs", ())))
        if len(returned) == 1:
            aggregate_ids = tuple(map(
                int,
                (returned[0].accounting or {}).get(
                    "ssa_aggregate_outputs", (),
                ),
            ))
            if aggregate_ids and all(
                value_id in values[function_name]
                for value_id in aggregate_ids
            ):
                returned = tuple(
                    values[function_name][value_id]
                    for value_id in aggregate_ids
                )
        # Program: arange(bit_count) crosses a planned region as logical
        # tensor 6, whose exact owned data carrier is ptr 4001.  Wrong
        # record: seeding native outputs from Ret's logical 6 and then
        # appending the caller's canonical 4001 creates two output ports for
        # one tensor.  The audited descriptor binding identifies the sole
        # physical output; retain Ret unchanged as the semantic source.
        canonical_returned = []
        for value in returned:
            binding = owned_outputs[function_name].get(int(value.id))
            if binding is None:
                canonical_returned.append(value)
                continue
            carrier = values[function_name].get(binding.data_value_id)
            if carrier is None or str(carrier.dtype) != "ptr":
                raise ValueError(
                    f"owned tensor %{value.id} in {function_name} has no "
                    "exact native pointer carrier"
                )
            canonical_returned.append(carrier)
        returned_layouts[function_name] = tuple(canonical_returned)
        order = output_order.setdefault(function_name, [])
        candidates = output_candidates.setdefault(function_name, {})
        for value in canonical_returned:
            value_id = int(value.id)
            if value_id not in order:
                order.append(value_id)
            candidates[value_id] = value

    for caller_name in selected:
        function = module.functions[caller_name]
        instructions = [
            instruction
            for block in function.blocks.values()
            for instruction in block.instrs
        ]
        for call in instructions:
            if (
                call.op not in {"Call", "call"}
                or call.res is None
                or call.attributes.get("result_convention") != "ssa.aggregate"
            ):
                continue
            callee = str(call.attributes.get("callee") or "")
            caller_output_ids = tuple(map(
                int, call.attributes.get("output_ids", ())
            ))
            output_positions = tuple(map(
                int,
                call.attributes.get("output_positions", range(
                    len(caller_output_ids)
                )),
            ))
            callee_output_ids = tuple(map(
                int,
                call.attributes.get("callee_output_ids", caller_output_ids),
            ))
            if not callee or not caller_output_ids:
                continue
            # ``callee_output_ids`` / ``output_positions`` are derived
            # correlations of the caller's output list.  A stale derivation
            # of a different length must not silently drop the call from the
            # aggregate ABI: with no record the call is never emitted, its
            # projections have no storage, and the failure surfaces only as
            # untraceable operand fallout (the contact graph's 20).  Fall
            # back to the positional identity, which is exact for a region.
            if len(output_positions) != len(caller_output_ids):
                output_positions = tuple(range(len(caller_output_ids)))
            if len(callee_output_ids) != len(caller_output_ids):
                callee_output_ids = caller_output_ids
            # An ordinary source Call keeps semantic output ids in its Call
            # and RESULT_BINDING. A source-owned return publishes its arena
            # through a distinct loaded ptr carrier at its authored position.
            # The audited page joins those views; canonicalize only the native
            # output ID read by the aggregate ABI, never the semantic Call.
            source_owned = identity_book(module).page(
                TENSOR_SOURCE_OWNED_RETURN,
            )
            physical_output_ids = list(callee_output_ids)
            for index, (position, caller_id, callee_id) in enumerate(zip(
                output_positions, caller_output_ids, callee_output_ids,
            )):
                relation_row = (
                    function_scope_of(function), caller_name,
                    int(call.res.id), callee, callee_id,
                )
                relation_ref = identity_book(module).latest_ref(
                    TENSOR_SOURCE_OWNED_RETURN, relation_row,
                )
                if relation_ref is None:
                    continue
                relation = source_owned.cell(
                    relation_ref.row, relation_ref.column,
                )
                source_binding = owned_outputs.get(callee, {}).get(callee_id)
                caller_binding = owned_outputs.get(caller_name, {}).get(caller_id)
                from .concordance_declarations import CALLSITE_RETURN_MEMBER
                ordinals = tuple(
                    parent.row[2] for parent, _stage in identity_book(module).edges_into(relation_ref)
                    if parent.page == CALLSITE_RETURN_MEMBER
                )
                if (
                    (ordinals and ordinals != (position,))
                    or (not ordinals and position != 0)
                    or source_binding is None or caller_binding is None
                    or not source_binding.inherited
                    or not caller_binding.inherited
                    or relation_ref not in source_binding.proof_cells
                    or relation_ref not in caller_binding.proof_cells
                    or tuple(relation) != (
                        source_binding.data_value_id,
                        source_binding.owner_value_id,
                        caller_binding.data_value_id,
                        caller_binding.owner_value_id,
                        caller_id, source_binding.count_value_id,
                        source_binding.element_dtype,
                    )
                ):
                    raise ValueError(
                        "source owned aggregate output lacks exact carrier relation"
                    )
                physical_output_ids[index] = source_binding.data_value_id
            selected_by_position = {
                position: (caller_id, callee_id)
                for position, caller_id, callee_id in zip(
                    output_positions, caller_output_ids, physical_output_ids
                )
            }
            # Call records may omit outputs already carried by an in/out
            # formal while retaining the original sparse output_positions.
            # Reconstruct the complete positional aggregate from the callee's
            # Ret layout.  Compressing the sparse list shifts every later
            # field left (for example Metrics.div_inf into max_vel) and loses
            # repeated identities such as max_vel/max_flux entirely.
            for position, returned_value in enumerate(
                returned_layouts.get(callee, ())
            ):
                selected_by_position.setdefault(
                    int(position),
                    (int(returned_value.id), int(returned_value.id)),
                )
            complete_callee_output_ids = tuple(
                int(selected_by_position[position][1])
                for position in sorted(selected_by_position)
            )
            addresses: dict[int, tuple[int, Instr]] = {}
            projections: list[AggregateProjection] = []
            for follower in instructions:
                if (
                    follower.op in {"GetElementPtr", "getelementptr"}
                    and follower.res is not None
                    and follower.args
                    and int(follower.args[0].id) == int(call.res.id)
                ):
                    position = follower.attributes.get("aggregate_index")
                    if position is not None:
                        addresses[int(follower.res.id)] = (int(position), follower)
                elif (
                    follower.op in {"Load", "load"}
                    and follower.res is not None
                    and follower.args
                    and int(follower.args[0].id) in addresses
                ):
                    position, address = addresses[int(follower.args[0].id)]
                    selected = selected_by_position.get(position)
                    if selected is not None:
                        _caller_id, callee_id = selected
                        projections.append(AggregateProjection(
                            position, callee_id, address, follower,
                        ))
            record = AggregateCallRecord(
                caller_name, callee, call, complete_callee_output_ids,
                tuple(projections),
            )
            calls.append(record)
            order = output_order.setdefault(callee, [])
            candidates = output_candidates.setdefault(callee, {})
            callee_values = values.get(callee, {})
            for output_id in physical_output_ids:
                if output_id not in order:
                    order.append(output_id)
                candidate = callee_values.get(output_id)
                projection = record.projection_for_output(output_id)
                if candidate is None and projection is not None:
                    projected = projection.value
                    candidate = SSAValue(
                        output_id,
                        dtype=projected.dtype,
                        shape=tuple(projected.shape or ()),
                        device=projected.device,
                        accounting=dict(projected.accounting or {}),
                    )
                if candidate is None:
                    candidate = values[caller_name].get(output_id)
                if candidate is not None:
                    existing = candidates.get(output_id)
                    if existing is None or (
                        not tuple(existing.shape or ())
                        and tuple(candidate.shape or ())
                    ):
                        candidates[output_id] = candidate

    outputs_by_callee = {
        callee: tuple(
            output_candidates[callee][output_id]
            for output_id in order
            if output_id in output_candidates[callee]
        )
        for callee, order in output_order.items()
    }
    return AggregateABIAnalysis(tuple(calls), outputs_by_callee)


def _constant_integer(instruction: Instr) -> int | None:
    if instruction.op not in {"Const", "const"}:
        return None
    for key in ("constant", "value", "data"):
        value = instruction.attributes.get(key)
        if isinstance(value, (bool, int)):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
    return None


def _aggregate_projections(
    function: Function, aggregate: SSAValue,
) -> dict[int, AggregateProjection]:
    """Return projections of one exact aggregate occurrence.

    Integer SSA ids are not globally unique across linked planner domains.
    The aggregate object (or an explicit ``ssa_storage_alias`` view of it) is
    therefore the root of the walk; numeric equality alone is never enough.
    """

    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    constants = {
        id(instruction.res): value
        for instruction in instructions
        if instruction.res is not None
        and (value := _constant_integer(instruction)) is not None
    }
    addresses: dict[int, tuple[int, Instr]] = {}
    projections: dict[int, AggregateProjection] = {}
    for instruction in instructions:
        if (
            instruction.op in {"GetElementPtr", "getelementptr"}
            and instruction.res is not None
            and instruction.args
            and (
                instruction.args[0] is aggregate
                or is_storage_view(instruction.args[0], aggregate)
            )
        ):
            position = instruction.attributes.get("aggregate_index")
            if position is None and len(instruction.args) > 1:
                position = constants.get(id(instruction.args[1]))
            if position is not None:
                addresses[id(instruction.res)] = (int(position), instruction)
        elif (
            instruction.op in {"Load", "load"}
            and instruction.res is not None
            and instruction.args
            and id(instruction.args[0]) in addresses
        ):
            position, address = addresses[id(instruction.args[0])]
            projections[position] = AggregateProjection(
                position, int(instruction.res.id), address, instruction,
            )
    return projections


def _post_passthrough_rebinding(
    function: Function, source: SSAValue, replacement: SSAValue,
    via: tuple[str, int], *, sources=(),
) -> int:
    """Post ``aggregate_passthrough_rebinding`` for one folded projection and
    return the replacement id THE ROW states.

    DERIVED(the original's and the replacement's ``ssa_value`` cells; a fold
    that can name neither is written raw, which the book tags ``Unsourced``).
    The row's fourth field is the declared view shape the replacement carries
    (absent when the output is the storage itself).
    """

    from .concordance_declarations import (
        AGGREGATE_ABI_LEGALIZATION, AGGREGATE_PASSTHROUGH_REBINDING,
    )
    from .identity_concordance import Mode, current_identity_book
    from .precompile_to_ssa import _post_derived_or_raw
    from .ssa_record_return_state import function_scope_of, identity_cells

    book = current_identity_book()
    row = (function_scope_of(function), int(source.id))
    declared_view = (replacement.accounting or {}).get("ssa_storage_view")
    _post_derived_or_raw(
        book, AGGREGATE_PASSTHROUGH_REBINDING, row,
        (int(replacement.id), str(via[0]), int(via[1]), *(
            (tuple(int(extent) for extent in declared_view["view_shape"]),)
            if declared_view else ()
        )),
        (*identity_cells(function, source, replacement), *sources),
        stage=AGGREGATE_ABI_LEGALIZATION, mode=Mode.REVISE,
    )
    # Folding advance's returned publication spans retired their projection
    # slots, but return-field Phi aliases still pointed at those slots. The
    # operand rewrite below and the residency ledger are the same proven fold,
    # not independent records. Advance dependent aliases through this exact
    # passthrough row before removing the source definition.
    aliases = dict(function.metadata.get("value_aliases", {}) or {})
    if int(source.id) in aliases or int(source.id) in set(map(int, aliases.values())):
        from .fortran_c_shell import _publish_concordant_function_aliases
        _publish_concordant_function_aliases(
            function, {int(source.id): int(replacement.id)},
            provenance="exact_aggregate_passthrough_rebinding",
            sources={int(source.id): (
                book.latest_ref(AGGREGATE_PASSTHROUGH_REBINDING, row),
                *identity_cells(function, source, replacement),
            )},
        )
    return int(book.page(AGGREGATE_PASSTHROUGH_REBINDING).latest(row)[0])


def _replace_exact_uses(
    function: Function, source: SSAValue, replacement: SSAValue,
    *, via: tuple[str, int], sources=(),
) -> None:
    """Rebind every use of ``source`` to ``replacement`` (the fold removes
    ``source``'s definition), as one row on the book.

    A use is an operand or an id-carrying reference: a Phi's
    ``initial_value_id`` names the value that stood before the merge, and a
    Phi whose initial is the folded projection must name what the row says
    now stands there.  Left alone it names an id with no definition in the
    function (N=2 orbital dt system: the return-merge field Phis of
    ``pub_limits`` / ``pub_limits_present`` of ``step_with_dt_control_used``).
    """

    rebound_id = _post_passthrough_rebinding(function, source, replacement, via, sources=sources)
    for block in function.blocks.values():
        for instruction in block.instrs:
            instruction.args[:] = [
                replacement
                if is_storage_view(argument, source, function=function)
                else argument
                for argument in instruction.args
            ]
            attributes = instruction.attributes
            if (
                attributes
                and attributes.get("initial_value_id") is not None
                and int(attributes["initial_value_id"]) == int(source.id)
            ):
                attributes["initial_value_id"] = rebound_id


def _remove_instructions(function: Function, removed: set[int]) -> None:
    for block in function.blocks.values():
        block.instrs[:] = [
            instruction for instruction in block.instrs
            if id(instruction) not in removed
        ]


def _remove_dead_projection_constants(
    function: Function, candidates: Iterable[SSAValue],
) -> None:
    candidate_ids = {id(value) for value in candidates}
    if not candidate_ids:
        return
    used = {
        id(argument)
        for block in function.blocks.values()
        for instruction in block.instrs
        for argument in instruction.args
    }
    for block in function.blocks.values():
        block.instrs[:] = [
            instruction
            for instruction in block.instrs
            if not (
                instruction.op in {"Const", "const"}
                and instruction.res is not None
                and id(instruction.res) in candidate_ids
                and id(instruction.res) not in used
            )
        ]


def legalize_aggregate_adapters(module: IRModule) -> bool:
    """Expand projection adapters onto their producer's real tensor values.

    A linked multi-output call is a structural aggregate, not flat numerical
    storage.  Region planning can place a small consumer after such a call
    whose formal is the aggregate and whose first instructions merely project
    its members.  Native backends must see those projected tensor addresses as
    ordinary call operands.  Pass-through adapter results are rebound in the
    caller, while genuinely computed results retain the aggregate output ABI.

    The transformation is deliberately shared and identity-sensitive so C,
    LLVM, and Fortran consume the same legalized call record.
    """

    changed = False
    # Snapshot because a projection-only adapter can become unreachable and be
    # removed after its sole call disappears.
    for caller in tuple(module.functions.values()):
        calls = [
            instruction
            for block in caller.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Call", "call"}
        ]
        producers = [
            instruction for instruction in calls
            if instruction.res is not None
            and instruction.attributes.get("result_convention") == "ssa.aggregate"
        ]
        for call in tuple(calls):
            callee_name = str(call.attributes.get("callee") or "")
            adapter = module.functions.get(callee_name)
            if adapter is None or call not in calls:
                continue
            for formal_position, (actual, formal) in enumerate(tuple(zip(
                call.args, adapter.args,
            ))):
                formal_projections = _aggregate_projections(adapter, formal)
                if not formal_projections:
                    continue
                candidates = [
                    producer for producer in producers
                    if producer is not call
                    and producer.res is not None
                    and is_storage_view(actual, producer.res)
                ]
                linked_from = (actual.accounting or {}).get(
                    "ssa_linked_storage_from"
                )
                if linked_from is not None:
                    exact = [
                        producer for producer in candidates
                        if int(producer.attributes.get(
                            "plan_callsite_id", -1
                        )) == int(linked_from)
                    ]
                    if exact:
                        candidates = exact
                if len(candidates) != 1:
                    continue
                producer = candidates[0]
                assert producer.res is not None
                producer_projections = _aggregate_projections(
                    caller, producer.res,
                )
                if not all(
                    position in producer_projections
                    for position in formal_projections
                ):
                    continue

                expanded_formals: list[SSAValue] = []
                expanded_actuals: list[SSAValue] = []
                source_by_formal_id: dict[int, SSAValue] = {}
                removed_adapter: set[int] = set()
                adapter_constant_candidates: list[SSAValue] = []
                for position, projection in formal_projections.items():
                    projected = producer_projections[position].value
                    formal_value = projection.value
                    actual_view = SSAValue(
                        int(projected.id),
                        dtype=formal_value.dtype or projected.dtype,
                        shape=tuple(formal_value.shape or projected.shape or ()),
                        device=formal_value.device or projected.device,
                        accounting={
                            **dict(projected.accounting or {}),
                            **dict(formal_value.accounting or {}),
                            "ssa_storage_alias": int(projected.id),
                            "ssa_aggregate_projection": (
                                int(producer.res.id), int(position),
                            ),
                        },
                    )
                    expanded_formals.append(formal_value)
                    expanded_actuals.append(actual_view)
                    source_by_formal_id[int(formal_value.id)] = projected
                    removed_adapter.update((
                        id(projection.address), id(projection.load),
                    ))
                    if len(projection.address.args) > 1:
                        adapter_constant_candidates.append(
                            projection.address.args[1]
                        )

                adapter.args[formal_position:formal_position + 1] = (
                    expanded_formals
                )
                call.args[formal_position:formal_position + 1] = expanded_actuals
                _remove_instructions(adapter, removed_adapter)
                _remove_dead_projection_constants(
                    adapter, adapter_constant_candidates,
                )

                output_ids = tuple(map(
                    int, call.attributes.get("output_ids", ())
                ))
                output_positions = tuple(map(
                    int,
                    call.attributes.get(
                        "output_positions", range(len(output_ids))
                    ),
                ))
                caller_projections = _aggregate_projections(
                    caller, call.res,
                ) if call.res is not None else {}
                tensor_table = module.tensor_tables.get(callee_name)

                def source_for_output(output_id: int) -> SSAValue | None:
                    pending = [int(output_id)]
                    seen: set[int] = set()
                    while pending:
                        value_id = pending.pop()
                        if value_id in seen:
                            continue
                        seen.add(value_id)
                        source = source_by_formal_id.get(value_id)
                        if source is not None:
                            return source
                        descriptor = (
                            tensor_table.by_id(value_id)
                            if tensor_table is not None else None
                        )
                        if descriptor is not None:
                            pending.append(int(descriptor.data_value_id))
                            if descriptor.alias_of is not None:
                                pending.append(int(descriptor.alias_of))
                    return None

                retained_indices: list[int] = []
                removed_caller: set[int] = set()
                caller_constant_candidates: list[SSAValue] = []
                for index, (output_id, output_position) in enumerate(zip(
                    output_ids, output_positions,
                )):
                    source = source_for_output(output_id)
                    projection = caller_projections.get(output_position)
                    if source is None:
                        retained_indices.append(index)
                        continue
                    # An unobserved pass-through output is dead for the same
                    # reason as an observed one: the adapter computes no new
                    # storage for it.  Only the observed form needs caller-use
                    # rebinding and projection removal.
                    if projection is None:
                        continue
                    replacement = SSAValue(
                        int(source.id),
                        dtype=projection.value.dtype or source.dtype,
                        shape=tuple(projection.value.shape or source.shape or ()),
                        device=projection.value.device or source.device,
                        accounting={
                            **dict(source.accounting or {}),
                            **dict(projection.value.accounting or {}),
                            "ssa_storage_alias": int(source.id),
                            "ssa_aggregate_passthrough": (
                                callee_name, int(output_id),
                            ),
                        },
                    )
                    _replace_exact_uses(
                        caller, projection.value, replacement,
                        via=(callee_name, int(output_id)),
                    )
                    removed_caller.update((
                        id(projection.address), id(projection.load),
                    ))
                    if len(projection.address.args) > 1:
                        caller_constant_candidates.append(
                            projection.address.args[1]
                        )

                _remove_instructions(caller, removed_caller)
                _remove_dead_projection_constants(
                    caller, caller_constant_candidates,
                )

                # Remove expanded formals which served only pass-through
                # publication.  The computed adapter keeps exactly the tensor
                # projections it really reads.
                used_formals = {
                    id(argument)
                    for block in adapter.blocks.values()
                    for instruction in block.instrs
                    for argument in instruction.args
                }
                keep_expanded = [
                    index for index, value in enumerate(expanded_formals)
                    if id(value) in used_formals
                ]
                start = formal_position
                adapter.args[start:start + len(expanded_formals)] = [
                    expanded_formals[index] for index in keep_expanded
                ]
                call.args[start:start + len(expanded_actuals)] = [
                    expanded_actuals[index] for index in keep_expanded
                ]

                for key in (
                    "output_ids", "output_positions", "output_slots",
                    "callee_output_ids",
                ):
                    values = tuple(call.attributes.get(key, ()))
                    if key == "output_positions" and not values:
                        values = output_positions
                    if values and len(values) == len(output_ids):
                        call.attributes[key] = tuple(
                            values[index] for index in retained_indices
                        )
                call.attributes["aggregate_adapter_legalized"] = True

                if not retained_indices:
                    meaningful = [
                        instruction
                        for block in adapter.blocks.values()
                        for instruction in block.instrs
                        if instruction.op not in {"Const", "const"}
                    ]
                    if not meaningful:
                        _remove_instructions(caller, {id(call)})
                changed = True

    if changed:
        called = {
            str(instruction.attributes.get("callee") or "")
            for function in module.functions.values()
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Call", "call"}
        }
        for name in tuple(module.functions):
            function = module.functions[name]
            if (
                name not in called
                and "__planned_region_" in name
                and not any(
                    instruction.op not in {"Const", "const"}
                    for block in function.blocks.values()
                    for instruction in block.instrs
                )
            ):
                module.functions.pop(name, None)
                module.tensor_tables.pop(name, None)
    return changed


def legalize_aggregate_output_views(module: IRModule) -> bool:
    """Name aggregate outputs by their resident tensor storage identity.

    Planned regions may publish several reshape/view identities backed by one
    computed tensor.  The caller keeps those semantic projection identities
    and shapes, while the callee output ABI must name the one value it really
    computes.  ``callee_output_ids`` is the existing shared correlation for
    precisely that distinction and naturally retains repeated aliases.
    """

    changed = False
    from .concordance_declarations import (
        CALL_RECORD, ARGUMENT_BINDING, RESULT_STORAGE_BINDING,
        RECORD_DESCRIPTOR, RECORD_RETURN_LAYOUT, SEQUENCE_DESCRIPTOR,
        AGGREGATE_ABI_LEGALIZATION,
        TENSOR_RUNTIME_RESHAPE_VALIDITY, TENSOR_RUNTIME_VIEW_GEOMETRY,
        TENSOR_RUNTIME_PREFIX_SLICE_GEOMETRY,
        TENSOR_METADATA_RESULT_BINDING, AGGREGATE_PASSTHROUGH_REBINDING,
        TENSOR_METADATA_CALL_BINDING, REGION_SIGNATURE, NATIVE_TENSOR_WRAP,
    )
    from .frame_identity_book import _frame_register_sequence, _frame_table_cell
    from .identity_concordance import Derived, Mode, current_identity_book
    from .ssa_record_return_state import (
        function_scope_of, metadata_result_caller_value,
        returned_record_sequence_pairs, ssa_value_identity_cell,
    )

    book = current_identity_book()

    def bind_rebound_region_input(function, source, replacement, rebinding):
        """Keep a later planned Call's exact formal after a proven view fold.

        _ascending_order's region3 folds view20 to raw19. Region4 already
        consumed view20 with a complete runtime metadata triple. Its live
        actual becomes raw19, while its original feed and formal stay 20.
        The region signature, producer result binding and rebinding jointly
        prove that same input; the metadata descriptors prove each port.
        """
        source_id = int(source.id) if isinstance(source, SSAValue) else int(source)
        replacement_id = (int(replacement.id) if isinstance(replacement, SSAValue)
                          else int(replacement))
        scope = function_scope_of(function)
        wrapping = book.latest_ref(NATIVE_TENSOR_WRAP,
                                   (scope, source_id))
        if wrapping is None:
            return
        wrap_fact = book.page(NATIVE_TENSOR_WRAP).cell(
            wrapping.row, wrapping.column,
        )
        if (not isinstance(wrap_fact, tuple) or len(wrap_fact) != 5
                or wrap_fact[1].row != (scope, replacement_id)):
            raise ValueError("rebound tensor lacks selected native wrap identity")
        for block in function.blocks.values():
            for consumer in block.instrs:
                if consumer.op != "Call" or consumer.res is None:
                    continue
                target = module.functions.get(str(consumer.attributes.get("callee") or ""))
                region = consumer.attributes.get("region_index")
                feeds = tuple(consumer.attributes.get("feed_ids", ()))
                if target is None or type(region) is not int or not feeds:
                    continue
                affected = tuple(index for index, feed in enumerate(feeds)
                                 if int(feed) == source_id)
                if not affected:
                    continue
                signature_ref = book.latest_ref(REGION_SIGNATURE, (scope, region))
                signature = (None if signature_ref is None else
                             book.page(REGION_SIGNATURE).cell(
                                 signature_ref.row, signature_ref.column))
                target_table = module.tensor_tables.get(target.name)
                formal_descriptor = (None if target_table is None else
                                     target_table.by_id(source_id))
                # Ordinary static tensor and sequence passthroughs keep the
                # incumbent fold. This extra input receipt belongs only to
                # an already booked dynamic tensor result and its exact
                # downstream dynamic formal.
                if (formal_descriptor is None
                        or formal_descriptor.metadata_state != "dynamic"):
                    continue
                if (len(affected) != 1 or signature is None
                        or tuple(signature.feeds).count(source_id) != 1
                        or len(consumer.args) != len(target.args)
                        or len(consumer.args) != len(feeds)
                        or int(consumer.args[affected[0]].id) != replacement_id
                        or int(target.args[affected[0]].id) != source_id
                        ):
                    continue
                fields = ("shape_value_id", "rank_value_id",
                          "element_count_value_id")
                formal_ids = tuple(getattr(formal_descriptor, field)
                                   for field in fields)
                result_matches = []
                for result_row in book.page(TENSOR_METADATA_RESULT_BINDING).rows():
                    if result_row[0] != scope:
                        continue
                    result_ref = book.latest_ref(TENSOR_METADATA_RESULT_BINDING,
                                                 result_row)
                    result_fact = book.page(TENSOR_METADATA_RESULT_BINDING).cell(
                        result_ref.row, result_ref.column)
                    producers = tuple(
                        instruction for source_block in function.blocks.values()
                        for instruction in source_block.instrs
                        if instruction.op == "Call" and instruction.res is not None
                        and int(instruction.res.id) == result_row[1]
                        and instruction.attributes.get("callee") == result_row[2]
                    )
                    if len(producers) != 1:
                        continue
                    projected = metadata_result_caller_value(
                        module, function, producers[0], result_ref, book=book,
                    )
                    if projected is not None and projected[0] == replacement_id:
                        result_matches.append((result_ref, projected[1],
                                               tuple(result_fact[2])))
                if len(result_matches) != 1:
                    continue
                actual_ids = result_matches[0][2]
                if (len(actual_ids) != 3
                        or any(type(value_id) is not int for value_id in
                               (*actual_ids, *formal_ids))
                        or any(sum(int(actual.id) == actual_id
                                   and int(formal.id) == formal_id
                                   for actual, formal in zip(
                                       consumer.args, target.args, strict=True)) != 1
                               for actual_id, formal_id in zip(
                                   actual_ids, formal_ids, strict=True))):
                    continue
                rebound = book.latest_ref(AGGREGATE_PASSTHROUGH_REBINDING,
                                          (scope, source_id))
                if rebound != rebinding:
                    raise ValueError("rebound region Call lost its exact alias")
                proof = tuple(dict.fromkeys((
                    signature_ref, result_matches[0][0],
                    *result_matches[0][1], rebinding, wrapping,
                    ssa_value_identity_cell(function, int(consumer.res.id), book=book),
                    *(ssa_value_identity_cell(function, actual_id, book=book)
                      for actual_id in actual_ids),
                    *(ssa_value_identity_cell(target, formal_id, book=book)
                      for formal_id in formal_ids),
                )))
                if any(cell is None for cell in proof):
                    raise ValueError("rebound region Call lacks exact SSA cells")
                row = (scope, function.name, block.name,
                       int(consumer.res.id), target.name)
                prior_binding = book.latest_ref(TENSOR_METADATA_CALL_BINDING, row)
                if prior_binding is None:
                    book.post(
                        TENSOR_METADATA_CALL_BINDING, row,
                        (actual_ids, formal_ids), stage=AGGREGATE_ABI_LEGALIZATION,
                        provenance=Derived(proof), mode=Mode.CONCORD,
                    )
                elif book.page(TENSOR_METADATA_CALL_BINDING).cell(
                    prior_binding.row, prior_binding.column,
                ) != (actual_ids, formal_ids):
                    raise ValueError("rebound region conflicts with booked Call metadata")
                keys = ("tensor_shape_value_id", "tensor_rank_value_id",
                        "tensor_element_count_value_id")
                for occurrence in (
                    *target.args,
                    *(value for target_block in target.blocks.values()
                      for instruction in target_block.instrs
                      for value in (*instruction.args,
                                    *((instruction.res,) if instruction.res is not None else ()))
                      if int(value.id) == source_id),
                ):
                    if int(occurrence.id) != source_id:
                        continue
                    prior = dict(occurrence.accounting or {})
                    if any(prior.get(key) not in (None, formal_id)
                           for key, formal_id in zip(keys, formal_ids, strict=True)):
                        raise ValueError("rebound region formal metadata disagrees")
                    occurrence.accounting = {
                        **prior, "tensor_metadata_state": "dynamic",
                        **dict(zip(keys, formal_ids, strict=True)),
                    }
                prior_declared = consumer.attributes.get("callee_input_ids")
                exact_formals = tuple(int(value.id) for value in target.args)
                if (prior_declared is not None
                        and tuple(map(int, prior_declared)) != exact_formals):
                    raise ValueError("rebound region Call has conflicting input binding")
                consumer.attributes["callee_input_ids"] = exact_formals
                consumer.attributes["feed_ids"] = tuple(
                    int(value.id) for value in consumer.args
                )

    def project_metadata_passthrough(function, call_id, callee_name, bindings):
        """Carry one computed metadata triple through exact aggregate folds."""
        replacements = {
            int(original): (int(actual), int(callee_id))
            for _position, original, callee_id, actual, *_ in bindings
        }
        page = book.page(TENSOR_METADATA_RESULT_BINDING)
        folded_rows = []
        for row in tuple(page.rows()):
            if row[0] != function_scope_of(function):
                continue
            direct = row[:3] == (function_scope_of(function), int(call_id), callee_name)
            prior = book.latest_ref(TENSOR_METADATA_RESULT_BINDING, row)
            output_id, formal_ids, caller_ids = page.cell(prior.row, prior.column)
            if not any(int(value_id) in replacements for value_id in caller_ids):
                continue
            # Program: tests/test_graph_function_splicing.py finite sum.  A
            # region returning ``arange(count).unsqueeze(-1)`` returns the
            # view's own shape and rank (minted in the region) with the
            # source's count (its input formal, passed through).  Wrong
            # record: the fold required all three IDs to be passthroughs and
            # refused.  Rule: fold exactly the IDs that are passthroughs (each
            # by its own rebinding); a minted ID stays the region's output.
            if not all(
                int(value_id) not in replacements
                or not direct
                or replacements[int(value_id)][1] == int(formal_id)
                for value_id, formal_id in zip(caller_ids, formal_ids, strict=True)
            ):
                raise ValueError("computed metadata has an incomplete aggregate fold")
            current_ids = tuple(
                replacements[int(value_id)][0]
                if int(value_id) in replacements else int(value_id)
                for value_id in caller_ids
            )
            rebinding_cells = tuple(
                book.latest_ref(AGGREGATE_PASSTHROUGH_REBINDING,
                                (function_scope_of(function), int(value_id)))
                for value_id in caller_ids
                if int(value_id) in replacements
            )
            if any(cell is None for cell in rebinding_cells):
                raise ValueError("computed metadata fold lacks its exact rebinding")
            incoming = None
            if not direct:
                # A downstream result can already return this metadata triple
                # through its own input formals. Folding the upstream triple
                # must revise that derived view too, before deleting its IDs.
                incoming = next((book.latest_ref(TENSOR_METADATA_CALL_BINDING, candidate)
                    for candidate in book.page(TENSOR_METADATA_CALL_BINDING).rows()
                    if candidate[:2] == (row[0], function.name)
                    and candidate[3:] == (row[1], row[2])
                    and all(pair in tuple(zip(
                        *book.page(TENSOR_METADATA_CALL_BINDING).latest(candidate), strict=True,
                    )) for pair in zip(current_ids, formal_ids, strict=True))), None)
                if incoming is None:
                    raise ValueError("transitive metadata fold lacks its exact incoming Call binding")
            occurrences = list(function.args)
            for block in function.blocks.values():
                for instruction in block.instrs:
                    occurrences.extend(instruction.args)
                    if instruction.res is not None:
                        occurrences.append(instruction.res)
            for value in occurrences:
                # A runtime view folded onto its storage carries the view's
                # geometry under the storage's id (``folded_view_id``).
                folded_view = (value.accounting or {}).get("ssa_storage_view")
                # Program: flux_spring_step, ``length = ....clamp_min(1e-6)``
                # (region 23's 142) and ``length.unsqueeze(1)`` (region 24's
                # runtime view 144, folded onto storage 142).  Wrong record:
                # the folded view is spelled with the storage's id 142 but
                # carries the VIEW's geometry; folding 142's own triple read
                # that occurrence as 142's and refused ("disagrees with
                # result accounting").  Rule: an occurrence whose
                # ``folded_view_id`` names another output is that view, not
                # this output; it is folded with that view's own triple.
                folded_other = (
                    isinstance(folded_view, Mapping)
                    and folded_view.get("folded_view_id") is not None
                    and int(folded_view["folded_view_id"]) != int(output_id)
                )
                if (int(value.id) != int(output_id) or folded_other) and not (
                    isinstance(folded_view, Mapping)
                    and folded_view.get("folded_view_id") == int(output_id)
                ):
                    continue
                accounting = dict(value.accounting or {})
                for key, old_id, new_id in zip(
                    ("tensor_shape_value_id", "tensor_rank_value_id",
                     "tensor_element_count_value_id"),
                    caller_ids, current_ids, strict=True,
                ):
                    if accounting.get(key) not in (None, int(old_id), int(new_id)):
                        raise ValueError(
                            "computed metadata fold disagrees with result accounting"
                        )
                    accounting[key] = int(new_id)
                value.accounting = accounting
            book.post(
                TENSOR_METADATA_RESULT_BINDING, row,
                (int(output_id), tuple(map(int, formal_ids)), current_ids),
                stage=AGGREGATE_ABI_LEGALIZATION,
                provenance=Derived((prior, *rebinding_cells,
                                    *((incoming,) if incoming is not None else ()))),
                mode=Mode.REVISE,
            )
            folded_rows.append((row, tuple(map(int, caller_ids)), rebinding_cells))
        # The same projected values can already be actuals of a later planned
        # Call. The fold rewrites its live operands; revise each booked Call
        # binding once, after every folded result row is revised. Program:
        # declared Sum; region 6 returns two tensors (12, 21) sharing one
        # metadata triple, both feeding region 7. Wrong record: revising per
        # row left the binding citing row 21's stale column (row 12's fold had
        # already rewritten the shared actuals, so row 21's fold skipped it).
        # Rule: one revision, through every exact rebinding, citing the latest
        # column of every result row the binding names.
        call_page = book.page(TENSOR_METADATA_CALL_BINDING)
        for call_row in tuple(call_page.rows()):
            if call_row[0] != function_scope_of(function) or call_row[1] != function.name:
                continue
            previous_call = book.latest_ref(TENSOR_METADATA_CALL_BINDING, call_row)
            actual_ids, formal_input_ids = call_page.cell(
                previous_call.row, previous_call.column,
            )
            hits = tuple(
                folded for folded in folded_rows
                if any(int(value_id) in folded[1] for value_id in actual_ids)
            )
            if not hits:
                continue
            if not all(any(int(actual_id) == int(old_id)
                           for actual_id in actual_ids)
                       for folded in hits for old_id in folded[1]):
                raise ValueError("computed metadata Call fold is incomplete")
            consumers = tuple(instruction for block in function.blocks.values()
                              for instruction in block.instrs
                              if instruction.op == "Call" and instruction.res is not None
                              and int(instruction.res.id) == call_row[3]
                              and instruction.attributes.get("callee") == call_row[4])
            if len(consumers) != 1:
                continue
            # two_cast_shared_geometry and _varints return several tensors
            # with one input geometry. Each folded row owns its exact metadata
            # IDs; no search by equal geometry chooses between them.
            folded_ids = {value_id for folded in hits for value_id in folded[1]}
            revised_actuals = tuple(
                replacements[int(value_id)][0]
                if int(value_id) in folded_ids
                and int(value_id) in replacements else int(value_id)
                for value_id in actual_ids
            )
            book.post(
                TENSOR_METADATA_CALL_BINDING, call_row,
                (revised_actuals, tuple(map(int, formal_input_ids))),
                stage=AGGREGATE_ABI_LEGALIZATION,
                provenance=Derived(tuple(dict.fromkeys((
                    previous_call,
                    *(cell for folded in hits for cell in folded[2]),
                    *(book.latest_ref(TENSOR_METADATA_RESULT_BINDING, folded[0])
                      for folded in hits),
                    *(book.latest_ref(TENSOR_METADATA_RESULT_BINDING, source.row)
                      for source, _ in book.edges_into(previous_call)
                      if source.page == TENSOR_METADATA_RESULT_BINDING),
                )))),
                mode=Mode.REVISE,
            )

    def returned_formal_cells(function, call, callee_id, caller_id, actual):
        """The exact callsite's incumbent formal/result/storage relation."""
        site = call.attributes.get("plan_callsite_id")
        if site is None:
            return ()
        callee = str(call.attributes.get("callee") or "")
        page = book.page(CALL_RECORD)
        cells = []
        for row in page.rows():
            if len(row) != 2 or row[1] != function.name:
                continue
            for record in page.latest(row) or ():
                if (record.caller != function.name or record.callee_symbol != callee
                        or int(record.callsite_id) != int(site)):
                    continue
                bindings = [binding for binding in record.frame_bindings
                            if int(binding[0]) == int(callee_id)]
                if (len(bindings) != 1
                        or bindings[0][1] not in {"caller_value", "caller_alias", "caller_storage"}
                        or int(bindings[0][2]) != int(actual.id)
                        or (int(callee_id), int(caller_id)) not in record.result_bindings):
                    return ()
                cells.append(book.latest_ref(CALL_RECORD, row))
        if not cells:
            return ()
        # A compiler-owned actual may have an Unresolved argument binding
        # whose dependency is its exact result-storage allocation. Keep both
        # existing cells; no name or signature-position proxy replaces them.
        cells.extend((
            book.latest_ref(ARGUMENT_BINDING, (callee, function.name, int(callee_id), int(site))),
            book.latest_ref(RESULT_STORAGE_BINDING, (function.name, int(site), int(callee_id), 0)),
        ))
        return tuple(dict.fromkeys(cell for cell in cells if cell is not None))

    def transport_returned_sequence(function, call, callee_id, caller_id, cells, *, record_field=False):
        """Project the whole returned frame through its existing call record.

        A sequence's column alias alone is not its storage identity. Length,
        capacity, status, live flags, owner and nested pool travel together,
        using the same incumbent remapper as record-return materialization.
        """
        nonlocal changed
        from .ssa_record_return_state import map_sequence_descriptor, map_child_pool
        from ..transmogrifier.ssa import sequence_member_roles

        callee_name = str(call.attributes.get("callee") or "")
        source_table = module.sequence_tables.get(callee_name)
        target_table = module.sequence_tables.get(function.name)
        source = None if source_table is None else source_table.by_id(int(callee_id))
        if source is None:
            return True
        if target_table is None or not cells:
            return False
        incumbent = target_table.by_id(int(caller_id))
        if incumbent is None:
            return False
        frame = {}
        for cell in cells:
            if cell.page != CALL_RECORD:
                continue
            for record in book.page(CALL_RECORD).cell(cell.row, cell.column) or ():
                if (record.caller != function.name or record.callee_symbol != callee_name
                        or int(record.callsite_id) != int(call.attributes["plan_callsite_id"])):
                    continue
                for formal, kind, actual in record.frame_bindings:
                    if kind in {"caller_value", "caller_alias", "caller_storage"}:
                        old = frame.setdefault(int(formal), int(actual))
                        if old != int(actual):
                            return False
        # Incumbent result-storage rows also name members materialized from
        # authored constants rather than passed as native formals.
        result_page = book.page(RESULT_STORAGE_BINDING)
        for row in result_page.rows():
            if row[:2] != (function.name, int(call.attributes["plan_callsite_id"])):
                continue
            ref = result_page.latest(row)
            if not hasattr(ref, "page") or ref.page.name != "ssa_value":
                continue
            old = frame.setdefault(int(row[2]), int(ref.row[1]))
            if old != int(ref.row[1]):
                return False
        physical = {
            member for member, claims in sequence_member_roles(source).items()
            if any(role != ("handle",) for _sequence, role in claims)
        }
        if not physical.issubset(frame):
            return False
        if record_field:
            layout = next(
                book.page(RECORD_RETURN_LAYOUT).cell(cell.row, cell.column)
                for cell in cells if cell.page == RECORD_RETURN_LAYOUT
            )
            if not physical.issubset(layout):
                return False
            native_inputs = dict(zip(
                map(int, call.attributes.get("callee_input_ids", ())),
                (int(argument.id) for argument in call.args),
            ))
            if any(frame[member] != native_inputs.get(member) for member in physical):
                # An authored callee may return a newly allocated sequence
                # or select between several sequences. Only exact forwarded
                # input storage is interchangeable with the result here.
                return False
        mapped = map_sequence_descriptor(
            source, frame, sequence_id=int(caller_id),
            child_table_pool=map_child_pool(source.child_table_pool, frame),
        )
        descriptor_cell = _frame_table_cell(
            source_table, source.sequence_id, SEQUENCE_DESCRIPTOR,
            function=module.functions.get(callee_name),
        )
        if descriptor_cell is None:
            return False
        proof = (*cells, descriptor_cell)
        # Match physical members by their declared role, never by field names
        # or allocation positions. The semantic handle keeps its caller ID.
        old_roles = {role: value for value, claims in sequence_member_roles(incumbent).items()
                     for _sequence, role in claims if role != ("handle",)}
        new_roles = {role: value for value, claims in sequence_member_roles(mapped).items()
                     for _sequence, role in claims if role != ("handle",)}
        if not set(old_roles).issubset(new_roles):
            return False
        resident = _function_values(function)
        replacements = {}
        for role, old_id in old_roles.items():
            new_id = new_roles[role]
            if replacements.setdefault(old_id, new_id) != new_id:
                # Two incumbent roles may share a cell. Rebinding that cell
                # to two different addresses would require role-tagged uses.
                return False
            if old_id == new_id or (old_id == caller_id and not record_field):
                continue
            original, replacement = resident.get(old_id), resident.get(new_id)
            if original is None or replacement is None:
                return False
        if incumbent != mapped:
            _frame_register_sequence(
                function, target_table, mapped, *proof,
                stage=AGGREGATE_ABI_LEGALIZATION, revise=True,
            )
            changed = True
        for old_id, new_id in replacements.items():
            if old_id != new_id and (old_id != caller_id or record_field):
                _replace_exact_uses(
                    function, resident[old_id], resident[new_id],
                    via=(callee_name, old_id), sources=proof,
                )
        return True

    def transport_returned_record_fields(function, call, record, call_cell):
        callee_name = record.callee_symbol
        callee = module.functions.get(callee_name)
        source_table = module.sequence_tables.get(callee_name)
        callee_records = module.record_tables.get(callee_name)
        caller_records = module.record_tables.get(function.name)
        if callee is None or source_table is None or callee_records is None or caller_records is None:
            return
        for source, result, callee_id, caller_id in returned_record_sequence_pairs(
            callee_records, caller_records, record.result_bindings,
        ):
            descriptor = source_table.by_id(source)
            layout_cell = book.latest_ref(RECORD_RETURN_LAYOUT, (function_scope_of(callee), callee_id))
            if descriptor is None or not descriptor.key_columns or layout_cell is None:
                continue
            cells = (
                call_cell, layout_cell,
                _frame_table_cell(callee_records, callee_id, RECORD_DESCRIPTOR, function=callee),
                _frame_table_cell(caller_records, caller_id, RECORD_DESCRIPTOR),
            )
            if all(cell is not None for cell in cells):
                transport_returned_sequence(
                    function, call, source, result, cells, record_field=True,
                )

    for function in module.functions.values():
        from .ssa_record_return_state import accepted_ssa_component
        if accepted_ssa_component(function):
            # An accepted body and its descriptor proof remain on their
            # verified owner book. Only the enclosing caller's views link.
            continue
        call_page = book.page(CALL_RECORD)
        return_records = {}
        for row in call_page.rows():
            if row[1] != function.name:
                continue
            cell = book.latest_ref(CALL_RECORD, row)
            for record in call_page.latest(row) or ():
                if record.caller != function.name:
                    continue
                return_records.setdefault(
                    (record.callee_symbol, record.callsite_id), [],
                ).append((record, cell))
        for block in function.blocks.values():
            for call in block.instrs:
                if call.op not in {"Call", "call"}:
                    continue
                callee_name = str(call.attributes.get("callee") or "")
                callsite_id = call.attributes.get("plan_callsite_id")
                records = return_records.get((callee_name, callsite_id), ())
                if len(records) == 1:
                    record, cell = records[0]
                    transport_returned_record_fields(function, call, record, cell)
                if (
                    call.res is None
                    or call.attributes.get("result_convention") != "ssa.aggregate"
                ):
                    continue
                caller_ids = tuple(map(
                    int, call.attributes.get("output_ids", ())
                ))
                if not caller_ids:
                    continue
                call_id = int(call.res.id)
                debug_callsite = os.environ.get(
                    "TURING_DEBUG_AGGREGATE_CALLSITE"
                )
                debug_this_call = bool(
                    debug_callsite
                    and int(call.attributes.get("plan_callsite_id", -1))
                    == int(debug_callsite)
                )
                if debug_this_call:
                    print(
                        "DEBUG-AGGREGATE-BEFORE "
                        f"function={function.name!r} "
                        f"attributes={dict(call.attributes)!r}",
                        file=sys.stderr,
                    )
                table = module.tensor_tables.get(callee_name)
                # Native output ports may already have folded their column
                # projections. The complete semantic return relation remains
                # the call record; project its whole sequence frames before
                # materializing the remaining native-output view below.
                native_inputs = dict(zip(
                    map(int, call.attributes.get("callee_input_ids", ())),
                    call.args,
                ))
                for record, _cell in records:
                    for callee_id, caller_id in record.result_bindings:
                        actual = native_inputs.get(int(callee_id))
                        if actual is not None:
                            cells = returned_formal_cells(function, call, callee_id, caller_id, actual)
                            transport_returned_sequence(function, call, callee_id, caller_id, cells)
                authored = tuple(map(
                    int,
                    call.attributes.get("callee_output_ids", caller_ids),
                ))
                if len(authored) != len(caller_ids):
                    # A derived callee list of the wrong length is stale;
                    # the caller list is the authority.  Recompute rather
                    # than leaving the two in disagreement.
                    authored = caller_ids
                canonical: list[int] = []
                output_descriptors: list[Any] = []
                for output_id in authored:
                    current = int(output_id)
                    output_descriptors.append(None if table is None else table.by_id(current))
                    seen: set[int] = set()
                    while current not in seen:
                        seen.add(current)
                        descriptor = None if table is None else table.by_id(current)
                        if descriptor is None:
                            break
                        storage = int(descriptor.data_value_id)
                        if storage == current:
                            break
                        current = storage
                    canonical.append(current)
                settled = tuple(canonical)
                target = module.functions.get(callee_name)
                formal_positions = {
                    int(formal.id): position
                    for position, formal in enumerate(target.args)
                } if target is not None else {}
                output_positions = tuple(map(
                    int,
                    call.attributes.get(
                        "output_positions", range(len(caller_ids))
                    ),
                ))
                projections = _aggregate_projections(
                    function, call.res,
                )
                retained: list[int] = []
                passthrough_bindings = []
                prior_passthrough_bindings = tuple(call.attributes.get(
                    "aggregate_output_passthrough_bindings", (),
                ))
                removed: set[int] = set()
                constant_candidates: list[SSAValue] = []
                for index, (caller_id, callee_id, output_position) in enumerate(
                    zip(caller_ids, settled, output_positions)
                ):
                    output_descriptor = (
                        None if table is None else table.by_id(caller_id)
                    )
                    target = module.functions.get(callee_name)
                    view_row = (
                        (function_scope_of(target), target.name, int(caller_id))
                        if target is not None else None
                    )
                    reshape_proof = (
                        book.latest_ref(TENSOR_RUNTIME_RESHAPE_VALIDITY,
                                        view_row)
                        if view_row is not None else None
                    )
                    unsqueeze_proof = (
                        book.latest_ref(TENSOR_RUNTIME_VIEW_GEOMETRY,
                                        view_row)
                        if view_row is not None else None
                    )
                    unsqueeze_source = (
                        int(book.page(TENSOR_RUNTIME_VIEW_GEOMETRY).cell(
                            unsqueeze_proof.row, unsqueeze_proof.column,
                        )[1]) if unsqueeze_proof is not None else None
                    )
                    prefix_proof = (
                        book.latest_ref(
                            TENSOR_RUNTIME_PREFIX_SLICE_GEOMETRY, view_row,
                        ) if view_row is not None else None
                    )
                    prefix_source = (
                        int(book.page(
                            TENSOR_RUNTIME_PREFIX_SLICE_GEOMETRY,
                        ).cell(prefix_proof.row, prefix_proof.column)[0])
                        if prefix_proof is not None else None
                    )
                    source_descriptor = (
                        table.by_id(
                            unsqueeze_source if unsqueeze_source is not None
                            else prefix_source
                        )
                        if table is not None and (
                            unsqueeze_source is not None
                            or prefix_source is not None
                        )
                        else None
                    )
                    runtime_view = (
                        output_descriptor is not None
                        and output_descriptor.metadata_state == "dynamic"
                        and output_descriptor.data_value_id == callee_id
                        and (
                            (reshape_proof is not None
                             and output_descriptor.alias_of == callee_id)
                            or (unsqueeze_proof is not None
                                and output_descriptor.alias_of
                                == unsqueeze_source
                                and source_descriptor is not None
                                and source_descriptor.data_value_id
                                == callee_id)
                            or (prefix_proof is not None
                                and output_descriptor.alias_of
                                == prefix_source
                                and source_descriptor is not None
                                and source_descriptor.data_value_id
                                == callee_id)
                        )
                    )
                    # Program: declared Sum(k*x) over a tensor x; region 5
                    # returns ``arange(count).unsqueeze(-1)``, a runtime view
                    # of the arange storage its caller owns and passes in.
                    # Wrong record: the view stayed a region output, and no
                    # native lane can return a view of its input's storage
                    # (LLVM copied one element, C found no count origin,
                    # Fortran mismatched ranks). Rule: an unsqueeze view's
                    # data IS the caller's actual; its runtime geometry is
                    # the Call's own metadata outputs, which stay projected.
                    # The consumer reads the caller's storage as that view
                    # (``ssa_storage_view`` with the runtime geometry ids).
                    # Reshape and prefix-slice views keep their refusal.
                    runtime_unsqueeze_geometry = None
                    if (runtime_view and unsqueeze_proof is not None
                            and reshape_proof is None and prefix_proof is None
                            and call.res is not None):
                        geometry_fact = book.page(
                            TENSOR_METADATA_RESULT_BINDING,
                        ).latest((
                            function_scope_of(function), int(call.res.id),
                            str(callee_name), int(caller_id),
                        ))
                        live_caller_ids = {
                            int(value.id)
                            for value in (
                                *function.args,
                                *(instruction.res
                                  for live_block in function.blocks.values()
                                  for instruction in live_block.instrs
                                  if instruction.res is not None),
                            )
                        }
                        if (isinstance(geometry_fact, tuple)
                                and len(geometry_fact) == 3
                                and int(geometry_fact[0]) == int(caller_id)
                                and len(tuple(geometry_fact[2])) == 3
                                and all(int(value_id) in live_caller_ids
                                        for value_id in geometry_fact[2])):
                            runtime_unsqueeze_geometry = tuple(
                                map(int, geometry_fact[2]),
                            )
                    if runtime_view and runtime_unsqueeze_geometry is None:
                        # The exact reshape validity receipt gives this view
                        # runtime geometry distinct from its input storage.
                        # Folding its aggregate slot to that storage would
                        # make its metadata projections feed their own Call.
                        retained.append(index)
                        continue
                    formal_position = formal_positions.get(callee_id)
                    if (
                        formal_position is None
                        or formal_position >= len(call.args)
                    ):
                        retained.append(index)
                        continue
                    actual = call.args[formal_position]
                    projection = projections.get(output_position)
                    if projection is None:
                        # A tensor descriptor can identify an output with an
                        # input formal even when the caller consumes that
                        # output directly (not through an aggregate
                        # projection).  There is no adapter to remove in that
                        # case, and dropping the output would also drop its
                        # producer from the call ABI.  Prune only projections
                        # whose uses are concretely rebound below.
                        retained.append(index)
                        continue
                    binding_cells = returned_formal_cells(
                        function, call, callee_id, caller_id, actual,
                    )
                    if runtime_unsqueeze_geometry is not None:
                        # The view keeps its own caller identity and uses;
                        # only its data projection goes. The caller's tensor
                        # table states that its data is the actual (as the
                        # callee's table states it of the formal), with the
                        # runtime geometry the Call still projects.
                        from ..transmogrifier.ssa import (
                            SSATensorDescriptor, SSATensorTable,
                        )

                        caller_table = module.tensor_tables.setdefault(
                            function.name, SSATensorTable(),
                        )
                        caller_table.tensors.pop(int(caller_id), None)
                        caller_table.register(SSATensorDescriptor(
                            tensor_id=int(caller_id),
                            data_value_id=int(actual.id),
                            dtype=str(output_descriptor.dtype),
                            shape=(),
                            shape_value_id=runtime_unsqueeze_geometry[0],
                            rank_value_id=runtime_unsqueeze_geometry[1],
                            element_count_value_id=runtime_unsqueeze_geometry[2],
                            storage="view", metadata_state="dynamic",
                            arena_id=int(actual.id),
                            allocation_owner=int(actual.id),
                            owns_allocation=False,
                            alias_of=int(actual.id), writable=False,
                        ))
                        # As an in-region runtime view is spelled (the
                        # unsqueeze lowering's alias): every consumer reads
                        # the storage's id with the view's accounting --
                        # its runtime geometry, rank and ``ssa_storage_view``
                        # -- and the table names the view id an alias of it.
                        replacement = SSAValue(
                            int(actual.id),
                            dtype=projection.value.dtype or actual.dtype,
                            shape=(),
                            device=projection.value.device or actual.device,
                            accounting={
                                # The physical fields under this id are the
                                # storage's posted fact (rank 1 here); the
                                # view's rank is its runtime geometry below.
                                **{
                                    key: value
                                    for key, value in dict(
                                        projection.value.accounting or {},
                                    ).items()
                                    if key not in {
                                        "physical_dtype", "program_abi_storage",
                                        "program_abi_rank", "sequence_arena",
                                        "device",
                                    }
                                },
                                "tensor_metadata_state": "dynamic",
                                "tensor_shape_value_id": runtime_unsqueeze_geometry[0],
                                "tensor_rank_value_id": runtime_unsqueeze_geometry[1],
                                "tensor_element_count_value_id": runtime_unsqueeze_geometry[2],
                                "ssa_storage_alias": int(actual.id),
                                "ssa_aggregate_passthrough": (
                                    callee_name, int(caller_id),
                                ),
                                "ssa_storage_view": {
                                    "storage_value_id": int(actual.id),
                                    "view_shape": (),
                                    "operation": "unsqueeze",
                                    "folded_view_id": int(caller_id),
                                    "view_rank": int(
                                        (projection.value.accounting or {}).get(
                                            "program_abi_rank",
                                        ) or posted_ssa_value_fact(
                                            target, int(callee_id), book=book,
                                        ).rank + 1
                                    ),
                                },
                            },
                        )
                        _replace_exact_uses(
                            function, projection.value, replacement,
                            via=(callee_name, int(caller_id)),
                            sources=binding_cells,
                        )
                        passthrough_bindings.append((
                            int(output_position), int(caller_id),
                            int(callee_id), int(actual.id),
                            "runtime_view_storage",
                            "incumbent_on_equal_priority",
                        ))
                        removed.update((
                            id(projection.address), id(projection.load),
                        ))
                        if len(projection.address.args) > 1:
                            constant_candidates.append(
                                projection.address.args[1]
                            )
                        changed = True
                        continue
                    # Posted occurrences can share the projection's identity
                    # only across this exact recorded caller/callee binding.
                    # Raw standalone SSA retains the incumbent object path.
                    allow_posted_views = bool(binding_cells)
                    has_direct_consumer = any(
                        int(argument.id) == int(caller_id)
                        and argument is not projection.value
                        and not is_storage_view(
                            argument, projection.value,
                            function=function if allow_posted_views else None,
                        )
                        for consumer_block in function.blocks.values()
                        for consumer in consumer_block.instrs
                        if consumer is not projection.address
                        and consumer is not projection.load
                        for argument in consumer.args
                    )
                    if has_direct_consumer:
                        # Some linked callers consume a physical output
                        # directly while another path projects the enclosing
                        # aggregate at the same position.  The projection can
                        # be folded only if doing so does not erase that
                        # independent call result from the ABI.
                        retained.append(index)
                        continue
                    if not transport_returned_sequence(
                        function, call, callee_id, caller_id, binding_cells,
                    ):
                        retained.append(index)
                        continue
                    # Program: ``valid.reshape((-1, 1, 1))`` planned as a call
                    # whose output is a view of the formal ``valid`` and
                    # consumed by a later region.  Wrong record: the fold
                    # rebound the output to the actual's bare id, dropping the
                    # callee descriptor's declared view, so call-metadata
                    # propagation restamped the occurrence to the storage's
                    # own extents and recorded ``proven_shape conflicting``
                    # against the consumer's ``(8, 1, 1)`` formal.  Rule: a
                    # declared view of a storage is part of the value's
                    # identity and travels with every rebinding of it; the
                    # declaration is derived from the descriptor this pass
                    # read (as tensor_ssa_lowering declares a descriptor
                    # view) and the rebinding row states the view shape.
                    view_accounting: dict[str, Any] = {}
                    output_descriptor = output_descriptors[index]
                    storage_descriptor = None if table is None else table.by_id(int(callee_id))
                    if (
                        output_descriptor is not None
                        and storage_descriptor is not None
                        and (
                            output_descriptor.storage == "view"
                            or output_descriptor.alias_of is not None
                        )
                        and tuple(output_descriptor.shape or ())
                        and tuple(output_descriptor.shape)
                        != tuple(storage_descriptor.shape or ())
                    ):
                        view_accounting["ssa_storage_view"] = {
                            "storage_value_id": int(actual.id),
                            "view_shape": tuple(
                                int(extent)
                                for extent in output_descriptor.shape
                            ),
                            "operation": "tensor_descriptor",
                        }
                    replacement = SSAValue(
                        int(actual.id),
                        dtype=projection.value.dtype or actual.dtype,
                        shape=tuple(
                            projection.value.shape or actual.shape or ()
                        ),
                        device=projection.value.device or actual.device,
                        accounting={
                            **dict(actual.accounting or {}),
                            **dict(projection.value.accounting or {}),
                            "ssa_storage_alias": int(actual.id),
                            "ssa_aggregate_passthrough": (
                                callee_name, int(caller_id),
                            ),
                            **view_accounting,
                        },
                    )
                    _replace_exact_uses(
                        function, projection.value, replacement,
                        via=(callee_name, int(caller_id)),
                        sources=binding_cells,
                    )
                    bind_rebound_region_input(
                        function, projection.value, replacement,
                        book.latest_ref(
                            AGGREGATE_PASSTHROUGH_REBINDING,
                            (function_scope_of(function), int(projection.value.id)),
                        ),
                    )
                    passthrough_bindings.append((
                        int(output_position), int(caller_id),
                        int(callee_id), int(actual.id),
                        "exact_callee_output_formal",
                        "incumbent_on_equal_priority",
                    ))
                    removed.update((
                        id(projection.address), id(projection.load),
                    ))
                    if len(projection.address.args) > 1:
                        constant_candidates.append(
                            projection.address.args[1]
                        )
                    changed = True
                if len(retained) != len(caller_ids):
                    _remove_instructions(function, removed)
                    _remove_dead_projection_constants(
                        function, constant_candidates,
                    )
                    for key, values in (
                        ("output_ids", caller_ids),
                        ("output_positions", output_positions),
                        ("callee_output_ids", settled),
                    ):
                        call.attributes[key] = tuple(
                            values[index] for index in retained
                        )
                    for key in ("output_slots",):
                        values = tuple(call.attributes.get(key, ()))
                        if len(values) == len(caller_ids):
                            call.attributes[key] = tuple(
                                values[index] for index in retained
                            )
                        elif not values:
                            # Program: declared Sum over a tensor; region 5's
                            # view slot 0 and region 6's mask geometry slots
                            # were folded out of the middle of the Ret. With
                            # no recorded slots, a lane reading slots took
                            # the default 0..n-1 and published the folded
                            # slots into the retained outputs. The retained
                            # Ret positions ARE the slots.
                            call.attributes[key] = tuple(
                                output_positions[index] for index in retained
                            )
                    if not retained and not any(
                        argument is call.res
                        for consumer_block in function.blocks.values()
                        for consumer in consumer_block.instrs
                        for argument in consumer.args
                    ):
                        # Every semantic result is now the recorded actual
                        # storage. The empty abstract tuple has no consumer;
                        # retaining it invents an output parameter on the
                        # native call after its callee's outputs were folded.
                        from .ir_identities import _post_dead_structural_retirement
                        from .concordance_declarations import (
                            AGGREGATE_PASSTHROUGH_REBINDING,
                            DEAD_STRUCTURAL_RETIREMENT,
                        )
                        from .ssa_record_return_state import function_scope_of

                        _post_dead_structural_retirement(
                            function, call, sources=tuple(
                                cell for binding in (*prior_passthrough_bindings, *passthrough_bindings)
                                for cell in (book.latest_ref(
                                    AGGREGATE_PASSTHROUGH_REBINDING,
                                    (function_scope_of(function), int(binding[1])),
                                ),) if cell is not None
                            ),
                        )
                        # Input metadata was bound to this exact aggregate
                        # Call before its identity return was folded. Keep
                        # the existing retirement receipt on the surviving
                        # void Call, so replay/audit can still identify it.
                        call.attributes["aggregate_retired_result"] = book.latest_ref(
                            DEAD_STRUCTURAL_RETIREMENT,
                            (function_scope_of(function), int(call.res.id)),
                        )
                        call.res = None
                        call.attributes["result_convention"] = "void"
                elif settled != authored:
                    call.attributes["callee_output_ids"] = settled
                    changed = True
                if settled != authored or len(retained) != len(caller_ids):
                    call.attributes["aggregate_output_views_legalized"] = True
                if passthrough_bindings:
                    # Program: flux_spring_step's computed length and its
                    # unsqueeze view. An earlier round folded the view's
                    # storage onto the borrowed length; a later round folded
                    # the count metadata and replaced the Call's recorded
                    # rebindings with that one new member. The heap lifetime
                    # reader could no longer prove the view's same owner.
                    # Every folded output remains part of this Call's record.
                    # Propagate only the newly changed metadata below.
                    call.attributes[
                        "aggregate_output_passthrough_bindings"
                    ] = tuple(dict.fromkeys((*prior_passthrough_bindings, *passthrough_bindings)))
                    project_metadata_passthrough(
                        function, int(call_id), callee_name,
                        passthrough_bindings,
                    )
                if debug_this_call:
                    print(
                        "DEBUG-AGGREGATE-AFTER "
                        f"function={function.name!r} retained={retained!r} "
                        f"attributes={dict(call.attributes)!r}",
                        file=sys.stderr,
                    )
    # The first fold can precede computed metadata publication. Revisit its
    # exact native-wrap rebinding when the incumbent aggregate legalizer is
    # called again on the settled module; the projection is already gone,
    # while the booked rebinding and authored region signature remain.
    for function in module.functions.values():
        scope = function_scope_of(function)
        for row in tuple(book.page(AGGREGATE_PASSTHROUGH_REBINDING).rows()):
            if row[0] != scope or book.latest_ref(
                NATIVE_TENSOR_WRAP, (scope, int(row[1])),
            ) is None:
                continue
            rebinding = book.latest_ref(AGGREGATE_PASSTHROUGH_REBINDING, row)
            fact = book.page(AGGREGATE_PASSTHROUGH_REBINDING).cell(
                rebinding.row, rebinding.column,
            )
            bind_rebound_region_input(
                function, int(row[1]), int(fact[0]), rebinding,
            )
    return changed


def retire_passthrough_aggregate_outputs(functions: Mapping[str, Function]) -> int:
    """Retire a returned tuple member that every caller rebound to its actual.

    Program: GLSL ``vec3 recorded; int hits; void begin(vec3 d){ recorded =
    d; hits += 1; }`` becomes ``def begin(d, recorded, hits): recorded = d;
    hits += 1; return (recorded, hits)``.  Wrong record: the caller's member 0
    was folded to its own actual (``aggregate_output_passthrough_bindings``,
    ``exact_callee_output_formal``, booked on AGGREGATE_PASSTHROUGH_REBINDING),
    yet the callee still returned formal ``d`` at position 0, so ``d`` stayed
    live and main passed its fields-only ``vec3(...)`` construction as an
    opaque handle no instruction defines.  Rule: when every call into a callee
    folded Ret position ``k`` as the callee's own formal and no call selects
    ``k``, that member is no output of the callee: it leaves every Ret, and
    every call's selected positions, slots and result contract are re-indexed
    in the same transaction.  The formal is then judged by the ordinary
    unused-formal prune.  Returns the number of retired members.
    """

    from .concordance_declarations import (
        AGGREGATE_ABI_LEGALIZATION, AGGREGATE_PASSTHROUGH_REBINDING,
        PASSTHROUGH_OUTPUT_RETIREMENT, SSA_BLOCK_GEOMETRY,
    )
    from .identity_concordance import Mode, current_identity_book
    from .precompile_to_ssa import _post_derived_or_raw
    from .ssa_record_return_state import function_scope_of, identity_cells

    book = current_identity_book()
    returns = {"Ret", "ret", "Return", "return"}
    retired_total = 0
    for callee_name, callee in functions.items():
        if callee.metadata.get("native_interface") or callee.metadata.get(
            "linked_piece_interface"
        ):
            continue
        rets = [
            instruction
            for block in callee.blocks.values()
            for instruction in block.instrs
            if instruction.op in returns
        ]
        if not rets or len({len(ret.args) for ret in rets}) != 1:
            continue
        arity = len(rets[0].args)
        if arity < 2:
            continue
        calls = [
            (caller, instruction)
            for caller in functions.values()
            for block in caller.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Call", "call"}
            and str(instruction.attributes.get("callee") or "") == str(callee_name)
        ]
        if not calls:
            continue
        formal_ids = {int(formal.id) for formal in callee.args}
        retire: list[int] = []
        rebinding_cells: dict[int, list] = {}
        for position in range(arity):
            member_ids = {int(ret.args[position].id) for ret in rets}
            if len(member_ids) != 1:
                continue
            member_id = next(iter(member_ids))
            if member_id not in formal_ids:
                continue
            folded_everywhere = True
            for caller, call in calls:
                attributes = call.attributes
                if attributes.get("result_convention") != "ssa.aggregate":
                    folded_everywhere = False
                    break
                selected = {
                    *map(int, attributes.get("output_positions", ())),
                    *map(int, attributes.get("output_slots", ())),
                }
                bindings = tuple(
                    binding
                    for binding in attributes.get(
                        "aggregate_output_passthrough_bindings", ()
                    )
                    if int(binding[0]) == position
                    and int(binding[2]) == member_id
                    and str(binding[4]) == "exact_callee_output_formal"
                )
                rebinding = None if position in selected or len(bindings) != 1 else (
                    book.latest_ref(
                        AGGREGATE_PASSTHROUGH_REBINDING,
                        (function_scope_of(caller), int(bindings[0][1])),
                    )
                )
                if rebinding is None:
                    folded_everywhere = False
                    break
                rebinding_cells.setdefault(position, []).append(rebinding)
            if folded_everywhere:
                retire.append(position)
        if not retire:
            continue
        retired = set(retire)
        # The retirement is this pass's decision: one book row per retired
        # Ret slot, DERIVED from every call's passthrough rebinding of it,
        # the member's identity and the Ret block's prior geometry.  The
        # block's next geometry derives from these rows
        # (``_post_ssa_block_geometry``), as it does from a removed pure call.
        callee_scope = function_scope_of(callee)
        for label, block in callee.blocks.items():
            if not any(instruction.op in returns for instruction in block.instrs):
                continue
            prior_geometry = book.latest_ref(
                SSA_BLOCK_GEOMETRY, (callee_scope, str(callee.name), str(label)),
            )
            for position in sorted(retire):
                member = rets[0].args[position]
                _post_derived_or_raw(
                    book, PASSTHROUGH_OUTPUT_RETIREMENT,
                    ((callee_scope, str(callee.name)), str(label), int(position)),
                    int(member.id),
                    tuple(dict.fromkeys((
                        *rebinding_cells.get(position, ()),
                        *identity_cells(callee, member),
                        *(() if prior_geometry is None else (prior_geometry,)),
                    ))),
                    stage=AGGREGATE_ABI_LEGALIZATION, mode=Mode.CONCORD,
                )
        retired_ids = {int(rets[0].args[position].id) for position in retire}
        retired_members = tuple(
            (int(position), int(rets[0].args[position].id))
            for position in sorted(retire)
        )

        def shift(position: int) -> int:
            return int(position) - sum(1 for k in retired if k < int(position))

        for ret in rets:
            ret.args = [
                value for index, value in enumerate(ret.args)
                if index not in retired
            ]
        # Program: GLSL ``begin(vec3 d){ recorded = d; hits += 1; }`` read
        # with value copies returns ``(vec3(d.x, d.y, d.z), hits)``: ONE
        # source output (the copied record) spread over three Ret slots by
        # its record return layout, every one of them a retired formal.
        # Wrong record: the source outputs were trimmed only when they
        # matched the Ret one to one, so the copy stayed a source output
        # with no Ret slot ("source-output-arity-short").  Rule: each source
        # output occupies its record layout's slots (one slot otherwise); an
        # output all of whose slots retired leaves with them.
        from .ssa_record_return_state import record_return_layouts

        layouts = record_return_layouts(callee)
        for key in ("semantic_output_ids", "source_output_value_ids", "ssa_aggregate_outputs"):
            values = tuple(callee.metadata.get(key, ()) or ())
            if len(values) == arity:
                callee.metadata[key] = tuple(
                    value for index, value in enumerate(values)
                    if index not in retired
                )
                continue
            try:
                widths = [len(layouts.get(int(value), ())) or 1 for value in values]
            except (TypeError, ValueError):
                continue
            if not values or sum(widths) != arity:
                continue
            kept, start = [], 0
            for value, width in zip(values, widths):
                if not all(slot in retired for slot in range(start, start + width)):
                    kept.append(value)
                start += width
            callee.metadata[key] = tuple(kept)
        if callee.metadata.get("named_outputs"):
            callee.metadata["named_outputs"] = tuple(
                (name, value_id)
                for name, value_id in callee.metadata["named_outputs"]
                if int(value_id) not in retired_ids
            )
        callee.metadata["retired_passthrough_outputs"] = (
            *callee.metadata.get("retired_passthrough_outputs", ()),
            *retired_members,
        )
        for caller, call in calls:
            attributes = call.attributes
            for key in ("output_positions", "output_slots"):
                if key in attributes:
                    attributes[key] = tuple(
                        shift(position) for position in attributes[key]
                    )
            contract = tuple(attributes.get("native_result_contract", ()) or ())
            if len(contract) == arity:
                attributes["native_result_contract"] = tuple(
                    entry for index, entry in enumerate(contract)
                    if index not in retired
                )
            if attributes.get("physical_result_bindings"):
                attributes["physical_result_bindings"] = tuple(
                    pair for pair in attributes["physical_result_bindings"]
                    if int(pair[0]) not in retired_ids
                )
            # The caller's projections address the result by member index
            # (the GEP's ``aggregate_index`` and its constant operand).
            if call.res is not None:
                instructions = [
                    instruction
                    for block in caller.blocks.values()
                    for instruction in block.instrs
                ]
                constants = {
                    int(instruction.res.id): instruction
                    for instruction in instructions
                    if instruction.op in {"Const", "const"}
                    and instruction.res is not None
                }
                projections = [
                    instruction for instruction in instructions
                    if instruction.op in {"GetElementPtr", "getelementptr"}
                    and instruction.args
                    and int(instruction.args[0].id) == int(call.res.id)
                    and instruction.attributes.get("aggregate_index") is not None
                ]
                for projection in projections:
                    old = int(projection.attributes["aggregate_index"])
                    new = shift(old)
                    if new == old:
                        continue
                    projection.attributes["aggregate_index"] = new
                    if len(projection.args) < 2:
                        continue
                    index_id = int(projection.args[1].id)
                    constant = constants.get(index_id)
                    if constant is None or int(
                        constant.attributes.get("value", -1)
                    ) != old:
                        raise ValueError(
                            "retired passthrough member: projection index "
                            f"{index_id} of call {int(call.res.id)} in "
                            f"{caller.name!r} is not the constant {old}"
                        )
                    if any(
                        instruction is not projection
                        and any(int(arg.id) == index_id for arg in instruction.args)
                        for instruction in instructions
                    ):
                        raise ValueError(
                            "retired passthrough member: projection index "
                            f"constant {index_id} in {caller.name!r} is shared"
                        )
                    constant.attributes["value"] = new
            attributes["retired_passthrough_outputs"] = tuple(
                book.latest_ref(
                    AGGREGATE_PASSTHROUGH_REBINDING,
                    (function_scope_of(caller), int(binding[1])),
                )
                for binding in attributes.get(
                    "aggregate_output_passthrough_bindings", ()
                )
                if int(binding[0]) in retired
            )
        retired_total += len(retire)
    return retired_total


__all__ = [
    "AggregateABIAnalysis", "AggregateCallRecord", "AggregateProjection",
    "analyze_aggregate_abi", "is_storage_view", "legalize_aggregate_adapters",
    "legalize_aggregate_output_views", "retire_passthrough_aggregate_outputs",
]
